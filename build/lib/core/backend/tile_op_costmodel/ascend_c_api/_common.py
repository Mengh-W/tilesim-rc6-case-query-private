# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from __future__ import annotations

import math

from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


_UNARY_STRIDES = {
    "dstBlockStride": 1,
    "srcBlockStride": 1,
    "dstRepeatStride": 8,
    "srcRepeatStride": 8,
}
_BINARY_STRIDES = {
    "dstBlockStride": 1,
    "src0BlockStride": 1,
    "src1BlockStride": 1,
    "dstRepeatStride": 8,
    "src0RepeatStride": 8,
    "src1RepeatStride": 8,
}


def evaluate_transfer_latency(tile_op: TileOpEntity, cce_list: list[CceInst]) -> TileOpLatency:
    """Price API transfers and retain their physical byte counts and geometry.

    Instruction lowering and bandwidth timing are separate coverage claims:
    these GM/Fixpipe paths have no calibrated DMA completion/setup curve.
    """
    result = evaluate_cce_latency(tile_op, cce_list)
    transfers = []
    for item in cce_list:
        src, dst = item.args.get("src_mem"), item.args.get("dst_mem")
        if not isinstance(src, MemLoc) or not isinstance(dst, MemLoc):
            continue
        path = (src, dst)
        if not result.metadata.get("small_packet_transfers"):
            result.data_transfer[path] = result.data_transfer.get(path, 0) + item.args["bytes"]
        transfers.append({"instruction": item.inst.value, **{
            key: getattr(value, "value", value) for key, value in item.args.items()
        }})
    result.metadata.update({
        "model_status": "bandwidth_only",
        "transfer_instructions": transfers,
        "unmodeled_boundary": "GM cache/NoC residency, DMA completion and Fixpipe setup have no fitted timing curve",
    })
    return result


def element_count(tile_op: TileOpEntity) -> int:
    """处理 `element_count` 的职责。"""

    if tile_op.attrs.get("count") is not None:
        count = tile_op.attrs["count"]
        if not isinstance(count, int):
            raise TypeError(f"{tile_op.opcode.value} count must be int, got {type(count).__name__}")
        if count < 0:
            raise ValueError(f"{tile_op.opcode.value} count must be non-negative")
        return count
    operands = tile_op.o_operand or tile_op.i_operand
    if not operands:
        raise ValueError(f"{tile_op.opcode.value} requires an operand or attrs['count']")
    return int(math.prod(int(dim) for dim in operands[0].shape)) if operands[0].shape else 1


def operand_dtype(tile_op: TileOpEntity) -> DType:
    # Most existing handlers historically derive dtype from the output.  The
    # packed-mask Compare API is the exception: its UINT8 output does not
    # change the FP16/FP32 VCMP compute type.
    operands = (
        tile_op.i_operand
        if tile_op.opcode is TileOpCode.COMPARE and tile_op.i_operand
        else tile_op.o_operand or tile_op.i_operand
    )
    if not operands:
        raise ValueError(f"{tile_op.opcode.value} requires a tensor operand")
    dtype = operands[0].data_type_str
    if not isinstance(dtype, DType):
        raise TypeError(f"{tile_op.opcode.value} dtype must be DType, got {type(dtype).__name__}")
    return dtype


def require_dtype(tile_op: TileOpEntity, supported: set[DType]) -> DType:
    """处理 `require_dtype` 的职责。"""
    dtype = operand_dtype(tile_op)
    if dtype not in supported:
        names = ", ".join(item.name for item in sorted(supported, key=lambda item: item.name))
        raise NotImplementedError(f"{tile_op.opcode.value} does not support {dtype.name}; supported: {names}")
    return dtype


def lower_count_mode(
    tile_op: TileOpEntity,
    inst: VInst,
    *,
    supported: set[DType],
    operand_kind: str,
    wrapper_mask: bool = False,
) -> TileOpLatency:
    """下沉count mode相关内容。"""

    dtype = require_dtype(tile_op, supported)
    count = element_count(tile_op)
    intrinsic_args = _intrinsic_args(tile_op, operand_kind)

    cce_list: list[CceInst] = []
    if wrapper_mask and tile_op.attrs.get("is_set_mask", True) is False:
        cce_list.append(CceInst(inst, dtype=dtype, repeat=1, args=intrinsic_args))
        return evaluate_cce_latency(tile_op, cce_list)

    cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_COUNT).cce_list)
    mask_opcode = TileOpCode.SET_MASK if wrapper_mask else TileOpCode.SET_VECTOR_MASK
    cce_list.extend(lower_child(tile_op, mask_opcode, attrs={"cce_args": [0, count]}).cce_list)
    cce_list.append(CceInst(inst, dtype=dtype, repeat=1, args=intrinsic_args))
    if wrapper_mask:
        cce_list.extend(lower_child(tile_op, TileOpCode.RESET_MASK).cce_list)
        cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_NORM).cce_list)
    else:
        cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_NORM).cce_list)
        cce_list.extend(
            lower_child(tile_op, TileOpCode.SET_VECTOR_MASK, attrs={"cce_args": [-1, -1]}).cce_list
        )
    return evaluate_cce_latency(tile_op, cce_list)


def lower_mask_mode(
    tile_op: TileOpEntity,
    inst: VInst,
    *,
    supported: set[DType],
    operand_kind: str,
) -> TileOpLatency:
    """下沉mask mode相关内容。"""

    dtype = require_dtype(tile_op, supported)
    repeat = tile_op.attrs.get("repeat_time", 1)
    if repeat is None:
        repeat = 1
    if not isinstance(repeat, int) or not 0 <= repeat <= 255:
        raise ValueError(f"{tile_op.opcode.value} repeat_time must be an int in [0, 255]")
    cce_list: list[CceInst] = []
    if tile_op.attrs.get("is_set_mask", True):
        mask = tile_op.attrs.get("mask")
        if mask is None:
            mask = 256 // dtype.size
        if isinstance(mask, int):
            mask_attrs = {"len": mask, "dtype": dtype}
        elif isinstance(mask, (list, tuple)) and len(mask) == 2:
            mask_attrs = {"cce_args": [mask[1], mask[0]]}
        else:
            raise TypeError(f"{tile_op.opcode.value} mask must be int or a two-item sequence")
        cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK, attrs=mask_attrs).cce_list)
    intrinsic_args = _intrinsic_args(tile_op, operand_kind)
    intrinsic_args["mask_overload"] = True
    cce_list.append(CceInst(inst, dtype=dtype, repeat=repeat, args=intrinsic_args))
    return evaluate_cce_latency(tile_op, cce_list)


def lower_child(
    tile_op: TileOpEntity,
    opcode: TileOpCode,
    *,
    attrs: dict | None = None,
    version: int = 0,
) -> TileOpLatency:
    """下沉child相关内容。"""
    child = TileOpEntity(
        magic=f"{tile_op.magic}:{opcode.value}",
        opcode=opcode,
        i_operand=tile_op.i_operand,
        o_operand=tile_op.o_operand,
        context=tile_op.context,
        attrs=attrs or {},
    )
    return tile_op_dispatch_cce(child, TileOpType.ASCEND_C_API, version=version)


def is_last_axis_broadcast_binary(tile_op: TileOpEntity) -> bool:
    """判断last axis broadcast binary相关内容。"""

    if len(tile_op.i_operand) < 2:
        return False
    lhs_shape = [int(dim) for dim in tile_op.i_operand[0].shape]
    rhs_shape = [int(dim) for dim in tile_op.i_operand[1].shape]
    if len(lhs_shape) < 2 or len(rhs_shape) < 2:
        return False
    lhs_m = math.prod(lhs_shape[:-1])
    rhs_m = math.prod(rhs_shape[:-1])
    return lhs_m == rhs_m and lhs_shape[-1] > 1 and rhs_shape[-1] == 1


def lower_legacy_broadcast(tile_op: TileOpEntity) -> TileOpLatency:
    """下沉legacy broadcast相关内容。"""

    # Version 0 is a complete logical TileOp model rather than a child API.
    # Preserve its established evaluate/non-evaluate boundary during migration.
    dispatch = tile_op_dispatch if tile_op.context.evaluate_cce else tile_op_dispatch_cce
    return dispatch(tile_op, TileOpType.ASCEND_C_API, version=0)


def _intrinsic_args(tile_op: TileOpEntity, operand_kind: str) -> dict:
    """处理 `_intrinsic_args` 的职责。"""
    if operand_kind == "unary":
        args = dict(_UNARY_STRIDES)
    elif operand_kind == "binary":
        args = dict(_BINARY_STRIDES)
    elif operand_kind == "scalar":
        args = dict(_UNARY_STRIDES)
        if "scalar" in tile_op.attrs:
            args["scalar"] = tile_op.attrs["scalar"]
    elif operand_kind == "duplicate":
        args = {"dstBlockStride": 1, "dstRepeatStride": 8}
        if "scalar" in tile_op.attrs:
            args["scalar"] = tile_op.attrs["scalar"]
    else:
        raise ValueError(f"unknown vector operand kind: {operand_kind}")
    return args


class _DimHelpers:
    """处理 `_DimHelpers` 的职责。"""

    min = staticmethod(min)
    max = staticmethod(max)

    @staticmethod
    def ceildiv(a, b):
        """处理 `ceildiv` 的职责。"""
        return -(-a // b)


def resolve_symbolic_int(value, attrs: dict, name: str, *, lo: int, hi: int) -> int:
    """解析symbolic int相关内容。"""

    if isinstance(value, int) and not isinstance(value, bool):
        if not lo <= value <= hi:
            raise ValueError(f"{name} must be an int in [{lo}, {hi}], got {value}")
        return value
    if not isinstance(value, str):
        raise TypeError(f"{name} must be int or a symbolic str expr, got {type(value).__name__}")
    env = dict(attrs.get("_eval_env") or {})
    scope = {
        "__builtins__": {},
        "min": min,
        "max": max,
        "ceildiv": lambda a, b: -(-a // b),
        "T": _DimHelpers(),
    }
    try:
        evaluated = eval(compile(value, "<symbolic_int>", "eval"), scope, env)  # noqa: S307
    except Exception as error:
        raise ValueError(
            f"{name}={value!r} could not be evaluated; provide attrs['_eval_env'] "
            "or a concrete int"
        ) from error
    if not isinstance(evaluated, int) or not lo <= evaluated <= hi:
        raise ValueError(f"{name}={value!r} must evaluate to an int in [{lo}, {hi}], got {evaluated!r}")
    return evaluated


__all__ = [
    "element_count",
    "is_last_axis_broadcast_binary",
    "lower_child",
    "lower_count_mode",
    "lower_legacy_broadcast",
    "lower_mask_mode",
    "operand_dtype",
    "require_dtype",
    "resolve_symbolic_int",
]
