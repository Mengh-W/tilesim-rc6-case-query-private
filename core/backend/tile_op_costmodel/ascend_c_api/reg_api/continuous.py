# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Source templates that compose dav_c310 Reg APIs into complete VF segments."""

from collections.abc import Callable
import math

from core.backend.tile_op_costmodel.ascend_c_api._common import element_count, require_dtype
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api.create_mask import lower_reg_create_mask
from core.backend.tile_op_costmodel.ascend_c_api.reg_api.duplicate import lower_reg_duplicate
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._instruction import lower_source_instruction
from core.backend.tile_op_costmodel.ascend_c_api.reg_api.load_align import lower_reg_load_align
from core.backend.tile_op_costmodel.ascend_c_api.reg_api.mul import lower_reg_mul
from core.backend.tile_op_costmodel.ascend_c_api.reg_api.store_align import lower_reg_store_align
from core.backend.tile_op_costmodel.ascend_c_api.reg_api.update_mask import lower_reg_update_mask
from core.backend.tile_op_costmodel.entity import CceInst, TileEntity, TileOpEntity, TileOpLatency
from core.common.entity import DType, MemLoc
from ._segment import lower_segment
from core.common.vinst import VInst
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp, VfNode, VfSegment

UnaryLowerer = Callable[[Value, Value, Value, DType], VfInstOp]
BinaryLowerer = Callable[[Value, Value, Value, Value, DType], VfInstOp]
ScalarLowerer = Callable[[Value, Value, Value, Value, DType], VfInstOp]


def lower_continuous_unary(
    tile_op: TileOpEntity,
    *,
    api_name: str,
    terminal: VInst,
    lowerer: UnaryLowerer,
    supported: set[DType],
) -> TileOpLatency:
    require_count_overload(tile_op, api_name)
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError(f"A5 {api_name} requires one input and one output tensor")
    dtype, count, repeat_stride, repeat_time = continuous_shape(tile_op, supported, api_name)
    src_mem = continuous_tensor_value(tile_op.i_operand[0], dtype, "src", api_name, repeat_stride)
    dst_mem = continuous_tensor_value(tile_op.o_operand[0], dtype, "dst", api_name, repeat_stride)
    src_reg = reg_value(dtype, "src_reg")
    dst_reg = reg_value(dtype, "dst_reg")
    mask, scalar = mask_state(dtype, count=count)
    if dtype.size == 8:
        body = [
            _lower_b64_update_mask(mask, scalar),
            _lower_b64_load(src_reg, src_mem),
            lower_source_instruction(
                f"Reg::{api_name}",
                "AbsB64Impl",
                src=[src_reg, mask],
                dst=[dst_reg],
                config={"reg_trait": "RegTraitNumTwo"},
                reason="b64_compound_instruction_not_supported_by_vfsimulator",
            ),
            _lower_b64_store(dst_mem, dst_reg, mask),
        ]
        return evaluate_segment(
            tile_op,
            api_name,
            "VecUnaryLevel2ImplTemplate",
            terminal,
            dtype,
            count,
            repeat_stride,
            repeat_time,
            body,
            config={"reg_trait": "RegTraitNumTwo"},
        )
    body = [
        lower_reg_update_mask(mask, scalar, dtype),
        lower_reg_load_align(src_reg, src_mem),
        lowerer(dst_reg, src_reg, mask, dtype),
        lower_reg_store_align(dst_mem, dst_reg, mask),
    ]
    return evaluate_segment(
        tile_op, api_name, "VecUnaryLevel2ImplTemplate", terminal, dtype,
        count, repeat_stride, repeat_time, body,
    )


def lower_continuous_binary(
    tile_op: TileOpEntity,
    *,
    api_name: str,
    terminal: VInst,
    lowerer: BinaryLowerer,
    supported: set[DType],
) -> TileOpLatency:
    require_count_overload(tile_op, api_name)
    if len(tile_op.i_operand) != 2 or len(tile_op.o_operand) != 1:
        raise ValueError(f"A5 {api_name} requires two inputs and one output tensor")
    dtype, count, repeat_stride, repeat_time = continuous_shape(tile_op, supported, api_name)
    src0_mem = continuous_tensor_value(tile_op.i_operand[0], dtype, "src0", api_name, repeat_stride)
    src1_mem = continuous_tensor_value(tile_op.i_operand[1], dtype, "src1", api_name, repeat_stride)
    dst_mem = continuous_tensor_value(tile_op.o_operand[0], dtype, "dst", api_name, repeat_stride)
    src0_reg = reg_value(dtype, "src0_reg")
    src1_reg = reg_value(dtype, "src1_reg")
    dst_reg = reg_value(dtype, "dst_reg")
    mask, scalar = mask_state(dtype, count=count)
    if dtype.size == 8 and api_name == "Add":
        return evaluate_segment(
            tile_op, api_name, "BinaryContinuousImplTemplate", terminal, dtype,
            count, repeat_stride, repeat_time,
            _lower_add_b64_body(src0_mem, src1_mem, dst_mem, dtype, mask, scalar),
            config={"reg_trait": "RegTraitNumTwo"},
        )
    if dtype.size == 8:
        b64_impl = {
            "Add": "AddB64Impl",
            "Sub": "SubB64Impl",
            "Mul": "MulB64Impl",
            "Div": "DivB64Impl",
            "Max": "MaxOperator",
            "Min": "MinOperator",
        }[api_name]
        body = [
            _lower_b64_update_mask(mask, scalar),
            _lower_b64_load(src0_reg, src0_mem),
            _lower_b64_load(src1_reg, src1_mem),
            lower_source_instruction(
                f"Reg::{api_name}",
                b64_impl,
                src=[src0_reg, src1_reg, mask],
                dst=[dst_reg],
                config={"reg_trait": "RegTraitNumTwo"},
                reason="b64_compound_instruction_not_supported_by_vfsimulator",
            ),
            _lower_b64_store(dst_mem, dst_reg, mask),
        ]
        return evaluate_segment(
            tile_op,
            api_name,
            "BinaryContinuousImplTemplate",
            terminal,
            dtype,
            count,
            repeat_stride,
            repeat_time,
            body,
            config={"reg_trait": "RegTraitNumTwo"},
        )
    body = [
        lower_reg_update_mask(mask, scalar, dtype),
        lower_reg_load_align(src0_reg, src0_mem),
        lower_reg_load_align(src1_reg, src1_mem),
        lowerer(dst_reg, src0_reg, src1_reg, mask, dtype),
        lower_reg_store_align(dst_mem, dst_reg, mask),
    ]
    return evaluate_segment(
        tile_op, api_name, "BinaryContinuousImplTemplate", terminal, dtype,
        count, repeat_stride, repeat_time, body,
    )


def lower_continuous_compound_unary(
    tile_op: TileOpEntity,
    *,
    api_name: str,
    terminal: VInst,
    source_op: str,
    supported: set[DType],
    config: dict,
) -> TileOpLatency:
    """Preserve one source-confirmed compound Reg unary branch.

    The dav_c310 precision helpers expand to instructions which are not all
    understood by vfsimulator.  Keep the load, helper and dependent store in
    source order, but mark the latter two as diagnostic leaves so the model
    cannot accidentally claim instruction-level timing accuracy.
    """

    require_count_overload(tile_op, api_name)
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError(f"A5 {api_name} requires one input and one output tensor")
    dtype, count, repeat_stride, repeat_time = continuous_shape(
        tile_op, supported, api_name
    )
    src_mem = continuous_tensor_value(tile_op.i_operand[0], dtype, "src", api_name, repeat_stride)
    dst_mem = continuous_tensor_value(tile_op.o_operand[0], dtype, "dst", api_name, repeat_stride)
    src_reg = reg_value(dtype, "src_reg")
    dst_reg = reg_value(dtype, "dst_reg")
    mask, scalar = mask_state(dtype, count=count)
    body = [
        lower_reg_update_mask(mask, scalar, dtype),
        lower_reg_load_align(src_reg, src_mem),
        lower_source_instruction(
            f"Reg::{api_name}", source_op, src=[src_reg, mask], dst=[dst_reg],
            config=config,
            reason="compound_precision_helper_not_supported_by_vfsimulator",
        ),
        lower_source_instruction(
            "Reg::StoreAlign", "VSTS", src=[dst_reg, mask], dst=[dst_mem],
            config={"store_dist": "DIST_NORM"},
            reason="store_depends_on_unsupported_compound_precision_helper",
        ),
    ]
    return evaluate_segment(
        tile_op, api_name, "VecUnaryLevel2ImplTemplate", terminal, dtype,
        count, repeat_stride, repeat_time, body, config=config,
    )


def lower_continuous_compound_binary(
    tile_op: TileOpEntity,
    *,
    api_name: str,
    terminal: VInst,
    source_op: str,
    supported: set[DType],
    config: dict,
) -> TileOpLatency:
    """Preserve one source-confirmed compound Reg binary branch."""

    require_count_overload(tile_op, api_name)
    if len(tile_op.i_operand) != 2 or len(tile_op.o_operand) != 1:
        raise ValueError(f"A5 {api_name} requires two inputs and one output tensor")
    dtype, count, repeat_stride, repeat_time = continuous_shape(
        tile_op, supported, api_name
    )
    src0_mem = continuous_tensor_value(tile_op.i_operand[0], dtype, "src0", api_name, repeat_stride)
    src1_mem = continuous_tensor_value(tile_op.i_operand[1], dtype, "src1", api_name, repeat_stride)
    dst_mem = continuous_tensor_value(tile_op.o_operand[0], dtype, "dst", api_name, repeat_stride)
    src0_reg = reg_value(dtype, "src0_reg")
    src1_reg = reg_value(dtype, "src1_reg")
    dst_reg = reg_value(dtype, "dst_reg")
    mask, scalar = mask_state(dtype, count=count)
    body = [
        lower_reg_update_mask(mask, scalar, dtype),
        lower_reg_load_align(src0_reg, src0_mem),
        lower_reg_load_align(src1_reg, src1_mem),
        lower_source_instruction(
            f"Reg::{api_name}", source_op,
            src=[src0_reg, src1_reg, mask], dst=[dst_reg], config=config,
            reason="compound_precision_helper_not_supported_by_vfsimulator",
        ),
        lower_source_instruction(
            "Reg::StoreAlign", "VSTS", src=[dst_reg, mask], dst=[dst_mem],
            config={"store_dist": "DIST_NORM"},
            reason="store_depends_on_unsupported_compound_precision_helper",
        ),
    ]
    return evaluate_segment(
        tile_op, api_name, "BinaryContinuousImplTemplate", terminal, dtype,
        count, repeat_stride, repeat_time, body, config=config,
    )


def lower_continuous_scalar(
    tile_op: TileOpEntity,
    *,
    api_name: str,
    terminal: VInst,
    lowerer: ScalarLowerer,
    supported: set[DType],
) -> TileOpLatency:
    require_count_overload(tile_op, api_name)
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError(f"A5 {api_name} requires one input and one output tensor")
    if "scalar" not in tile_op.attrs:
        raise ValueError(f"A5 {api_name} requires attrs['scalar']")
    dtype, count, repeat_stride, repeat_time = continuous_shape(tile_op, supported, api_name)
    src_mem = continuous_tensor_value(tile_op.i_operand[0], dtype, "src", api_name, repeat_stride)
    dst_mem = continuous_tensor_value(tile_op.o_operand[0], dtype, "dst", api_name, repeat_stride)
    src_reg = reg_value(dtype, "src_reg")
    dst_reg = reg_value(dtype, "dst_reg")
    scalar_arg = Value(
        "scalar",
        attrs={"dtype": dtype, "storage": "Scalar", "value": tile_op.attrs["scalar"]},
    )
    mask, count_scalar = mask_state(dtype, count=count)
    if dtype.size == 8:
        b64_terminal = VInst.VADD if terminal is VInst.VADDS else VInst.VMUL
        body = _lower_b64_immediate_scalar_body(
            api_name, b64_terminal, dtype, src_mem, dst_mem, src_reg, dst_reg,
            scalar_arg, mask, count_scalar,
        )
        return evaluate_segment(
            tile_op, api_name, "VecBinaryScalarLevel2ImplTemplate", b64_terminal, dtype,
            count, repeat_stride, repeat_time, body,
            config={"reg_trait": "RegTraitNumTwo"},
        )
    if api_name == "Muls" and dtype is DType.BF16:
        body = [
            lower_reg_update_mask(mask, count_scalar, dtype),
            lower_reg_load_align(src_reg, src_mem),
            lower_reg_duplicate(
                dst_reg, scalar_arg, mask, dtype, source_kind="scalar"
            ),
            lower_reg_mul(dst_reg, src_reg, dst_reg, mask, dtype),
            lower_reg_store_align(dst_mem, dst_reg, mask),
        ]
        return evaluate_segment(
            tile_op,
            api_name,
            "VecBinaryScalarLevel2ImplTemplate",
            VInst.VMUL,
            dtype,
            count,
            repeat_stride,
            repeat_time,
            body,
            config={"source_helper": "RegMuls::Muls"},
        )
    body = [
        lower_reg_update_mask(mask, count_scalar, dtype),
        lower_reg_load_align(src_reg, src_mem),
        lowerer(dst_reg, src_reg, scalar_arg, mask, dtype),
        lower_reg_store_align(dst_mem, dst_reg, mask),
    ]
    return evaluate_segment(
        tile_op, api_name, "VecBinaryScalarLevel2ImplTemplate", terminal, dtype,
        count, repeat_stride, repeat_time, body,
    )


def lower_mask_unary(
    tile_op: TileOpEntity,
    *,
    api_name: str,
    terminal: VInst,
    lowerer: UnaryLowerer,
    supported: set[DType],
) -> TileOpLatency:
    """Lower a dav_c310 unary mask/repeat overload as one VF segment."""

    dtype, repeat, strides, mask_arg = _level0_shape(
        tile_op, api_name, supported, input_count=1
    )
    src_mem = tensor_value(tile_op.i_operand[0], dtype, "src")
    dst_mem = tensor_value(tile_op.o_operand[0], dtype, "dst")
    src_reg = reg_value(dtype, "src_reg")
    dst_reg = reg_value(dtype, "dst_reg")
    mask = mask_value(dtype)
    prefix = [_lower_static_mask(mask, mask_arg, dtype, tile_op)]
    body = [
        lower_reg_load_align(
            src_reg, src_mem, post_update_stride=strides["src_repeat_stride"] * 32 // dtype.size
        ),
        lowerer(dst_reg, src_reg, mask, dtype),
        lower_reg_store_align(
            dst_mem, dst_reg, mask,
            post_update_stride=strides["dst_repeat_stride"] * 32 // dtype.size,
        ),
    ]
    return evaluate_segment(
        tile_op, api_name, "VecUnaryLevel0Template", terminal, dtype,
        repeat * (256 // dtype.size), 256 // dtype.size, repeat, body,
        prefix=prefix, config={"overload": "mask", **strides},
    )


def lower_mask_binary(
    tile_op: TileOpEntity,
    *,
    api_name: str,
    terminal: VInst,
    lowerer: BinaryLowerer,
    supported: set[DType],
) -> TileOpLatency:
    """Lower a dav_c310 binary mask/repeat overload as one VF segment."""

    dtype, repeat, strides, mask_arg = _level0_shape(
        tile_op, api_name, supported, input_count=2
    )
    src0_mem = tensor_value(tile_op.i_operand[0], dtype, "src0")
    src1_mem = tensor_value(tile_op.i_operand[1], dtype, "src1")
    dst_mem = tensor_value(tile_op.o_operand[0], dtype, "dst")
    src0_reg = reg_value(dtype, "src0_reg")
    src1_reg = reg_value(dtype, "src1_reg")
    dst_reg = reg_value(dtype, "dst_reg")
    mask = mask_value(dtype)
    prefix = [_lower_static_mask(mask, mask_arg, dtype, tile_op)]
    body = [
        lower_reg_load_align(
            src0_reg, src0_mem,
            post_update_stride=strides["src0_repeat_stride"] * 32 // dtype.size,
        ),
        lower_reg_load_align(
            src1_reg, src1_mem,
            post_update_stride=strides["src1_repeat_stride"] * 32 // dtype.size,
        ),
        lowerer(dst_reg, src0_reg, src1_reg, mask, dtype),
        lower_reg_store_align(
            dst_mem, dst_reg, mask,
            post_update_stride=strides["dst_repeat_stride"] * 32 // dtype.size,
        ),
    ]
    return evaluate_segment(
        tile_op, api_name, "VecBinaryImplTemplate", terminal, dtype,
        repeat * (256 // dtype.size), 256 // dtype.size, repeat, body,
        prefix=prefix, config={"overload": "mask", **strides},
    )


def lower_mask_scalar(
    tile_op: TileOpEntity,
    *,
    api_name: str,
    terminal: VInst,
    lowerer: ScalarLowerer,
    supported: set[DType],
) -> TileOpLatency:
    """Lower a dav_c310 tensor-immediate mask/repeat overload."""

    if "scalar" not in tile_op.attrs:
        raise ValueError(f"A5 {api_name} requires attrs['scalar']")
    dtype, repeat, strides, mask_arg = _level0_shape(
        tile_op, api_name, supported, input_count=1
    )
    src_mem = tensor_value(tile_op.i_operand[0], dtype, "src")
    dst_mem = tensor_value(tile_op.o_operand[0], dtype, "dst")
    src_reg = reg_value(dtype, "src_reg")
    dst_reg = reg_value(dtype, "dst_reg")
    scalar = scalar_value("scalar", dtype=dtype, value=tile_op.attrs["scalar"])
    mask = mask_value(dtype)
    prefix = [_lower_static_mask(mask, mask_arg, dtype, tile_op)]
    body = [
        lower_reg_load_align(
            src_reg, src_mem, post_update_stride=strides["src_repeat_stride"] * 32 // dtype.size
        ),
        lowerer(dst_reg, src_reg, scalar, mask, dtype),
        lower_reg_store_align(
            dst_mem, dst_reg, mask,
            post_update_stride=strides["dst_repeat_stride"] * 32 // dtype.size,
        ),
    ]
    return evaluate_segment(
        tile_op, api_name, "VecBinaryScalarLevel0Template", terminal, dtype,
        repeat * (256 // dtype.size), 256 // dtype.size, repeat, body,
        prefix=prefix, config={"overload": "mask", **strides},
    )


def _level0_shape(
    tile_op: TileOpEntity,
    api_name: str,
    supported: set[DType],
    *,
    input_count: int,
) -> tuple[DType, int, dict[str, int], object]:
    overload = tile_op.attrs.get("overload")
    if overload not in {"mask", "mask_array", "mask_scalar"}:
        raise NotImplementedError(
            f"A5 {api_name} expected a mask overload, got {overload!r}"
        )
    if len(tile_op.i_operand) != input_count or len(tile_op.o_operand) != 1:
        raise ValueError(
            f"A5 {api_name} mask overload requires {input_count} inputs and one output"
        )
    dtype = require_dtype(tile_op, supported)
    require_matching_ub_operands([*tile_op.i_operand, *tile_op.o_operand], dtype, api_name)
    repeat = tile_op.attrs.get("repeat_time", 1)
    if not isinstance(repeat, int) or isinstance(repeat, bool) or not 0 <= repeat <= 255:
        raise ValueError(f"A5 {api_name} repeat_time must be an int in [0, 255]")
    strides = {"dst_repeat_stride": _stride_attr(tile_op, "dst_repeat_stride", 8)}
    if input_count == 1:
        strides["src_repeat_stride"] = _stride_attr(tile_op, "src_repeat_stride", 8)
    else:
        strides["src0_repeat_stride"] = _stride_attr(tile_op, "src0_repeat_stride", 8)
        strides["src1_repeat_stride"] = _stride_attr(tile_op, "src1_repeat_stride", 8)
    mask_arg = tile_op.attrs.get("mask", 256 // dtype.size)
    if not isinstance(mask_arg, int) and not (
        isinstance(mask_arg, (list, tuple)) and len(mask_arg) == 2
    ):
        raise TypeError(f"A5 {api_name} mask must be int or a two-item sequence")
    return dtype, repeat, strides, mask_arg


def _stride_attr(tile_op: TileOpEntity, name: str, default: int) -> int:
    value = tile_op.attrs.get(name, default)
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 255:
        raise ValueError(f"A5 {tile_op.opcode.value} {name} must be an int in [0, 255]")
    return value


def _lower_static_mask(mask: Value, mask_arg: object, dtype: DType, tile_op: TileOpEntity) -> VfInstOp:
    return lower_source_instruction(
        tile_op.opcode.value,
        "VecMicroGetMaskReg",
        dst=[mask],
        config={
            "mask": mask_arg,
            "mask_kind": "continuous" if isinstance(mask_arg, int) else "bitmap",
            "dtype": dtype.name,
            "is_set_mask": bool(tile_op.attrs.get("is_set_mask", True)),
        },
        reason="predicate_instruction_not_supported_by_vfsimulator",
    )


def lower_continuous_tensor_scalar(
    tile_op: TileOpEntity,
    *,
    api_name: str,
    terminal: VInst,
    lowerer: BinaryLowerer,
    supported: set[DType],
) -> TileOpLatency:
    """Lower the two-tensor overload whose ``scalar_idx`` input is broadcast."""

    require_count_overload(tile_op, api_name)
    if len(tile_op.i_operand) != 2 or len(tile_op.o_operand) != 1:
        raise ValueError(f"A5 {api_name} tensor-scalar overload requires two inputs and one output")
    if "scalar" in tile_op.attrs:
        raise ValueError(f"A5 {api_name} tensor-scalar overload must not provide attrs['scalar']")
    scalar_idx = tile_op.attrs.get("scalar_idx", 1)
    if scalar_idx not in {0, 1}:
        raise ValueError(f"A5 {api_name} scalar_idx must be 0 or 1")

    dtype, count, repeat_stride, repeat_time = continuous_shape(tile_op, supported, api_name)
    src_mem = [tensor_value(tensor) for tensor in tile_op.i_operand]
    dst_mem = tensor_value(tile_op.o_operand[0])
    src_reg = [reg_value(dtype, f"src{index}_reg") for index in range(2)]
    dst_reg = reg_value(dtype, "dst_reg")
    mask, count_scalar = mask_state(dtype)

    if dtype.size == 8:
        body, prefix = _lower_b64_tensor_scalar_body(
            api_name, terminal, dtype, src_mem, dst_mem, src_reg, dst_reg,
            scalar_idx, mask, count_scalar,
        )
        return evaluate_segment(
            tile_op, api_name, "BinaryScalarOpTemplateCntB64", terminal, dtype,
            count, repeat_stride, repeat_time, body, prefix=prefix,
            config={"reg_trait": "RegTraitNumTwo", "scalar_idx": scalar_idx},
        )

    load_dist = f"DIST_BRC_B{dtype.size * 8}"
    loads = [
        lower_reg_load_align(
            src_reg[index], src_mem[index],
            load_dist=load_dist if index == scalar_idx else "DIST_NORM",
        )
        for index in range(2)
    ]
    body = [
        lower_reg_update_mask(mask, count_scalar, dtype),
        *loads,
        lowerer(dst_reg, src_reg[0], src_reg[1], mask, dtype),
        lower_reg_store_align(dst_mem, dst_reg, mask),
    ]
    return evaluate_segment(
        tile_op, api_name, "BinaryScalarOpTemplateCnt", terminal, dtype,
        count, repeat_stride, repeat_time, body,
        config={"scalar_idx": scalar_idx, "scalar_load_dist": load_dist},
    )


def _lower_b64_immediate_scalar_body(
    api_name: str,
    terminal: VInst,
    dtype: DType,
    src_mem: Value,
    dst_mem: Value,
    src_reg: Value,
    dst_reg: Value,
    scalar_arg: Value,
    mask: Value,
    count_scalar: Value,
) -> list[VfInstOp]:
    scalar_reg = reg_value(dtype, "scalar_reg", reg_kind="RegTensorTraitTwo")
    return [
        _lower_b64_update_mask(mask, count_scalar),
        _lower_b64_load(src_reg, src_mem),
        lower_source_instruction(
            "Reg::Duplicate", "VDUP_B64", src=[scalar_arg, mask], dst=[scalar_reg],
            reason="b64_duplicate_not_supported_by_vfsimulator",
        ),
        _lower_b64_binary(api_name, terminal, dst_reg, src_reg, scalar_reg, mask),
        _lower_b64_store(dst_mem, dst_reg, mask),
    ]


def _lower_b64_tensor_scalar_body(
    api_name: str,
    terminal: VInst,
    dtype: DType,
    src_mem: list[Value],
    dst_mem: Value,
    src_reg: list[Value],
    dst_reg: Value,
    scalar_idx: int,
    mask: Value,
    count_scalar: Value,
) -> tuple[list[VfInstOp], list[VfInstOp]]:
    mask_full = mask_value(DType.INT32, "mask_full")
    zero_reg = reg_value(DType.INT32, "zero_reg")
    pre_reg = reg_value(dtype, "scalar_pre_reg")
    duplicate_reg = reg_value(dtype, "scalar_duplicate_reg", reg_kind="RegTensorTraitTwo")
    unalign = reg_value(dtype, "scalar_unalign", reg_kind="UnalignReg")
    scalar_reg = src_reg[scalar_idx]
    vector_idx = 1 - scalar_idx
    prefix = [
        lower_source_instruction(
            "Reg::CreateMask", "PLT_B32", dst=[mask_full],
            reason="predicate_instruction_not_supported_by_vfsimulator",
        ),
        lower_source_instruction(
            "Reg::Duplicate", "VDUP", src=[scalar_value("zero", value=0), mask_full],
            dst=[zero_reg], inst=VInst.VDUP,
        ),
        lower_source_instruction(
            "Reg::LoadUnAlignPre", "VLDAS", src=[src_mem[scalar_idx]], dst=[unalign],
            reason="unaligned_load_not_supported_by_vfsimulator",
        ),
        lower_source_instruction(
            "Reg::LoadUnAlign", "VLDUS", src=[unalign, src_mem[scalar_idx]],
            dst=[pre_reg, unalign], reason="unaligned_load_not_supported_by_vfsimulator",
        ),
        lower_source_instruction(
            "Reg::DeInterleave", "VDINTLV", src=[pre_reg, zero_reg], dst=[duplicate_reg],
            reason="deinterleave_not_supported_by_vfsimulator",
        ),
        lower_source_instruction(
            "Reg::Duplicate", "VDUP_B64", src=[duplicate_reg, mask_full], dst=[scalar_reg],
            reason="b64_duplicate_not_supported_by_vfsimulator",
        ),
    ]
    body = [
        _lower_b64_update_mask(mask, count_scalar),
        _lower_b64_load(src_reg[vector_idx], src_mem[vector_idx]),
        _lower_b64_binary(api_name, terminal, dst_reg, src_reg[0], src_reg[1], mask),
        _lower_b64_store(dst_mem, dst_reg, mask),
    ]
    return body, prefix


def _lower_add_b64_body(src0, src1, dst, dtype, mask, scalar):
    """dav_c310 AddB64Impl and its paired load/store leaves.

    Each logical B64 vector contains 64 elements in two B32 registers. The
    low-word carry feeds the high-word addition. StoreAlign interleaves both
    words and the predicate before issuing two B32 stores. These are real
    terminal instructions, even where the VFSim adapter cannot execute them.
    """
    def word(name):
        value = reg_value(DType.INT32, name)
        value.attrs["vf_dtype"] = "uint32" if dtype is DType.UINT64 else "int32"
        return value

    def store_view(index):
        # Offsets are in the view's element units. Retain the allocation and
        # byte base while reinterpreting the B64 view as B32 words.
        attrs = dict(dst.attrs)
        attrs.update(dtype=DType.INT32, vf_dtype="uint32",
                     shape=[2 * dst.attrs["shape"][0]],
                     storage_shape=[2 * dst.attrs["storage_shape"][0]],
                     region={"offsets": [f"2 * ({dst.attrs['region']['offsets'][0]}) + {64 * index}"]})
        return Value(f"{dst.name}_words{index}", attrs=attrs)

    a0, a1, b0, b1 = [word(n) for n in ("src0_lo", "src0_hi", "src1_lo", "src1_hi")]
    lo, hi = word("sum_lo"), word("sum_hi")
    carry, carry_out = mask_value(DType.INT32, "carry"), mask_value(DType.INT32, "carry_out")
    masks = [mask_value(DType.INT32, f"store_mask{i}") for i in range(2)]
    packed = [word(f"packed{i}") for i in range(2)]
    form = "u32" if dtype is DType.UINT64 else "s32"
    leaf = lower_source_instruction
    return [
        _lower_b64_update_mask(mask, scalar),
        *[leaf("Reg::LoadAlign", "VLDS_DIST_DINTLV_B32", src=[mem], dst=pair,
               config={"load_dist": "DIST_DINTLV_B32", "distribution_encoding": 19,
                       "access_bytes": 512, "paired_destinations": True})
          for mem, pair in ((src0, [a0, a1]), (src1, [b0, b1]))],
        leaf("Reg::Add", "VADDC", src=[a0, b0, mask], dst=[lo, carry],
             config={"arithmetic_form": form, "mask_merge_mode": "ZEROING"}),
        leaf("Reg::AddC", "VADDCS", src=[a1, b1, carry, mask], dst=[hi, carry_out],
             config={"arithmetic_form": form, "mask_merge_mode": "ZEROING",
                     "tied_operands": [{"src": 2, "dst": 1}]}),
        leaf("Reg::StoreAlign", "PINTLV_B32", src=[mask, mask], dst=masks,
             config={"element_bits": 32, "paired_destinations": True}),
        leaf("Reg::Interleave", "VINTLV_B32", src=[lo, hi], dst=packed,
             config={"element_bits": 32, "paired_destinations": True}),
        *[leaf("Reg::StoreAlign", "VSTS", src=[packed[i], masks[i]], dst=[store_view(i)],
               config={"store_dist": "DIST_NORM", "distribution_encoding": 2,
                       "access_bytes": 256},
               reason="store_depends_on_unsupported_b64_instructions") for i in range(2)],
    ]


def _lower_b64_update_mask(mask: Value, count_scalar: Value) -> VfInstOp:
    return lower_source_instruction(
        "Reg::UpdateMask", "PLT_B32", src=[count_scalar], dst=[mask, count_scalar],
        config={"reg_trait": "RegTraitNumTwo", "updates_scalar": True},
        reason="predicate_instruction_not_supported_by_vfsimulator",
    )


def _lower_b64_load(dst: Value, src: Value) -> VfInstOp:
    return lower_source_instruction(
        "Reg::LoadAlign", "VLDS_DIST_DINTLV_B32", src=[src], dst=[dst],
        config={"load_dist": "DIST_DINTLV_B32", "reg_trait": "RegTraitNumTwo"},
        reason="b64_interleaved_load_not_supported_by_vfsimulator",
    )


def _lower_b64_binary(
    api_name: str,
    terminal: VInst,
    dst: Value,
    src0: Value,
    src1: Value,
    mask: Value,
) -> VfInstOp:
    source_op = "VADD_VADDC_B64" if terminal is VInst.VADD else "VMUL_B64"
    source_api = "Reg::Add" if terminal is VInst.VADD else "Reg::Mul"
    return lower_source_instruction(
        source_api, source_op, src=[src0, src1, mask], dst=[dst],
        config={"parent_api": api_name, "reg_trait": "RegTraitNumTwo"},
        reason="b64_compound_instruction_not_supported_by_vfsimulator",
    )


def _lower_b64_store(dst: Value, src: Value, mask: Value) -> VfInstOp:
    return lower_source_instruction(
        "Reg::StoreAlign", "VSTS_B64", src=[src, mask], dst=[dst],
        config={"reg_trait": "RegTraitNumTwo"},
        reason="b64_store_not_supported_by_vfsimulator",
    )


def lower_continuous_duplicate(
    tile_op: TileOpEntity,
    *,
    supported: set[DType],
) -> TileOpLatency:
    api_name = "Duplicate"
    require_count_overload(tile_op, api_name)
    if len(tile_op.i_operand) > 1 or len(tile_op.o_operand) != 1:
        raise ValueError("A5 Duplicate requires zero or one input and one output tensor")
    dtype, count, repeat_stride, repeat_time = continuous_shape(tile_op, supported, api_name)
    dst_mem = continuous_tensor_value(tile_op.o_operand[0], dtype, "dst", api_name, repeat_stride)
    dst_reg = reg_value(dtype, "dst_reg")
    mask, count_scalar = mask_state(dtype, count=count)
    full_mask = Value(
        "mask_full",
        attrs={"dtype": dtype, "mem_loc": MemLoc.REG, "reg_kind": "MaskReg"},
    )
    if dtype.size == 8:
        dst_reg = reg_value(dtype, "dst_reg", reg_kind="RegTensorTraitTwo")
        full_mask_op = lower_source_instruction(
            "Reg::CreateMask",
            "PLT_B32",
            dst=[full_mask],
            config={
                "mask_pattern": "ALL",
                "reg_trait": "RegTraitNumTwo",
            },
            reason="predicate_instruction_not_supported_by_vfsimulator",
        )
        if tile_op.i_operand:
            if "scalar" in tile_op.attrs:
                raise ValueError("A5 Duplicate tensor overload must not also provide attrs['scalar']")
            src_mem = tensor_value(tile_op.i_operand[0], dtype, "src")
            src_reg = reg_value(dtype, "src_reg", reg_kind="RegTensorTraitTwo")
            source_impl = "DuplicateFromTensorImpl"
            prefix = [
                _lower_b64_load(src_reg, src_mem),
                full_mask_op,
                lower_reg_duplicate(
                    dst_reg, src_reg, full_mask, dtype, source_kind="RegTensor"
                ),
            ]
        else:
            if "scalar" not in tile_op.attrs:
                raise ValueError("A5 Duplicate scalar overload requires attrs['scalar']")
            scalar_arg = Value(
                "scalar",
                attrs={"dtype": dtype, "storage": "Scalar", "value": tile_op.attrs["scalar"]},
            )
            source_impl = "DuplicateFromScalarImpl"
            prefix = [
                full_mask_op,
                lower_reg_duplicate(
                    dst_reg, scalar_arg, full_mask, dtype, source_kind="scalar"
                ),
            ]
        loop_body = [
            _lower_b64_update_mask(mask, count_scalar),
            _lower_b64_store(dst_mem, dst_reg, mask),
        ]
        return evaluate_segment(
            tile_op,
            api_name,
            source_impl,
            VInst.VDUP,
            dtype,
            count,
            repeat_stride,
            repeat_time,
            loop_body,
            prefix=prefix,
            config={"reg_trait": "RegTraitNumTwo"},
        )
    if tile_op.i_operand:
        if "scalar" in tile_op.attrs:
            raise ValueError("A5 Duplicate tensor overload must not also provide attrs['scalar']")
        src_mem = tensor_value(tile_op.i_operand[0], dtype, "src")
        src_reg = reg_value(dtype, "src_reg")
        source_impl = "DuplicateFromTensorImpl"
        prefix = [
            lower_reg_load_align(src_reg, src_mem),
            lower_reg_create_mask(full_mask, dtype),
            lower_reg_duplicate(
                dst_reg, src_reg, full_mask, dtype, source_kind="RegTensor"
            ),
        ]
    else:
        if "scalar" not in tile_op.attrs:
            raise ValueError("A5 Duplicate scalar overload requires attrs['scalar']")
        scalar_arg = Value(
            "scalar",
            attrs={"dtype": dtype, "storage": "Scalar", "value": tile_op.attrs["scalar"]},
        )
        source_impl = "DuplicateFromScalarImpl"
        prefix = [
            lower_reg_create_mask(full_mask, dtype),
            lower_reg_duplicate(
                dst_reg, scalar_arg, full_mask, dtype, source_kind="scalar"
            ),
        ]
    loop_body = [
        lower_reg_update_mask(mask, count_scalar, dtype),
        lower_reg_store_align(dst_mem, dst_reg, mask),
    ]
    return evaluate_segment(
        tile_op, api_name, source_impl, VInst.VDUP, dtype,
        count, repeat_stride, repeat_time, loop_body, prefix=prefix,
    )


def continuous_shape(
    tile_op: TileOpEntity, supported: set[DType], api_name: str
) -> tuple[DType, int, int, int]:
    dtype = require_dtype(tile_op, supported)
    require_matching_ub_operands([*tile_op.i_operand, *tile_op.o_operand], dtype, api_name)
    count = element_count(tile_op)
    repeat_stride, repeat_time = repeat_geometry(tile_op, count, dtype)
    if dtype.size == 8:
        # dav_c310 count templates select RegTraitNumTwo for B64 tensors.
        repeat_stride *= 2
        repeat_time = (count + repeat_stride - 1) // repeat_stride
    return dtype, count, repeat_stride, repeat_time


def evaluate_segment(
    tile_op: TileOpEntity,
    api_name: str,
    source_impl: str,
    terminal: VInst,
    dtype: DType,
    count: int,
    repeat_stride: int,
    repeat_time: int,
    body: list[VfInstOp],
    *,
    prefix: list[VfInstOp] | None = None,
    config: dict | None = None,
) -> TileOpLatency:
    loop = VfLoopOp(count=repeat_time, unroll=1, body=body, name=f"{api_name}Impl_repeat")
    # These count templates call a VF even for runtime count=0. The generated
    # VF branches around all vector work; keep the boundary and zero-trip loop.
    preserve_empty_vf = source_impl in {
        "BinaryContinuousImplTemplate", "VecUnaryLevel2ImplTemplate",
        "VecBinaryScalarLevel2ImplTemplate", "DuplicateFromScalarImpl",
        "CastIntrinsicsImplVF",
    }
    return evaluate_structured_segment(
        tile_op,
        api_name=api_name,
        source_impl=source_impl,
        terminal=terminal,
        dtype=dtype,
        count=count,
        repeat=repeat_time,
        repeat_stride=repeat_stride,
        body=[*((prefix or []) if count or not preserve_empty_vf else []), loop],
        config=config,
        preserve_empty_vf=preserve_empty_vf,
    )


def evaluate_structured_segment(
    tile_op: TileOpEntity,
    *,
    api_name: str,
    source_impl: str,
    terminal: VInst,
    dtype: DType,
    count: int,
    repeat: int,
    repeat_stride: int,
    body: list[VfNode],
    config: dict | None = None,
    preserve_empty_vf: bool = False,
) -> TileOpLatency:
    """Evaluate one source-level ``__simd_vf__`` body as a single VF segment."""

    if count == 0 and not preserve_empty_vf:
        return evaluate_cce_latency(tile_op, [])
    cce_inst = build_structured_cce_inst(
        api_name=api_name,
        source_impl=source_impl,
        terminal=terminal,
        dtype=dtype,
        count=count,
        repeat=repeat,
        repeat_stride=repeat_stride,
        body=body,
        config=config,
    )
    result = evaluate_cce_latency(tile_op, [cce_inst])
    result.vf_entity = cce_inst.vf_entity
    return result


def build_structured_cce_inst(
    *,
    api_name: str,
    source_impl: str,
    terminal: VInst,
    dtype: DType,
    count: int,
    repeat: int,
    repeat_stride: int,
    body: list[VfNode],
    config: dict | None = None,
) -> CceInst:
    """Build the CCE anchor for one complete source-level vector function."""

    segment = VfSegment(
        body=body,
        config={
            "vf_id": f"a5_ascend_c_{api_name}",
            "has_barrier": False,
            "source_api": api_name,
            "source_impl": source_impl,
            "cal_count": count,
            "repeat_stride": repeat_stride,
            "tail_elements": count % repeat_stride,
            "reg_trait": "RegTraitNumOne",
            "mask_merge_mode": "ZEROING",
            **(config or {}),
        },
    )
    return CceInst(terminal, dtype=dtype, repeat=repeat, vf_entity=lower_segment(segment, dtype))


def require_count_overload(tile_op: TileOpEntity, api_name: str) -> None:
    overload = tile_op.attrs.get("overload", "count")
    if overload not in {None, "count"}:
        raise NotImplementedError(
            f"A5 {api_name} Reg API model currently supports the count overload, got {overload!r}"
        )


def require_matching_ub_operands(
    operands: list[TileEntity], dtype: DType, api_name: str
) -> None:
    for operand in operands:
        if operand.data_type_str is not dtype:
            raise ValueError(f"A5 {api_name} input and output dtypes must match")
    require_ub_operands(operands, api_name)


def require_ub_operands(operands: list[TileEntity], api_name: str) -> None:
    for operand in operands:
        if operand.buffer_type is not MemLoc.UB:
            raise NotImplementedError(
                f"A5 {api_name} Reg API model requires UB operands, got {operand.buffer_type.value}"
            )


def repeat_geometry(tile_op: TileOpEntity, count: int, dtype: DType) -> tuple[int, int]:
    vector_bytes = int(tile_op.context.arc_config.vec_config.vec_size_single_repeat[dtype])
    repeat_stride = vector_bytes // dtype.size
    if repeat_stride <= 0:
        raise ValueError(
            f"A5 {tile_op.opcode.value} has invalid vector length {vector_bytes} for {dtype.name}"
        )
    return repeat_stride, (count + repeat_stride - 1) // repeat_stride


def tensor_value(
    tensor: TileEntity,
    dtype: DType | None = None,
    fallback_name: str | None = None,
) -> Value:
    return Value(
        str(fallback_name or tensor.magic or "tensor"),
        attrs={"dtype": dtype or tensor.data_type_str, "mem_loc": MemLoc.UB,
               "shape": list(tensor.shape),
               "storage_object_id": str(tensor.raw_magic if tensor.raw_magic is not None else tensor.magic),
               "byte_base": tensor.start_addr,
               "storage_shape": list(tensor.raw_shape or tensor.shape),
               "region": {"offsets": list(tensor.offset or ())}},
    )


def continuous_tensor_value(tensor, dtype, name, api_name, repeat_stride):
    """SDK count templates address ``base + i * repeatStride`` in elements.

    Flatten a view's origin before adding the induction variable. The byte
    base and storage identity are retained independently in the backend IR.
    This helper is for contiguous count paths, not block-strided mask paths.
    """
    return indexed_tensor_value(tensor, f"{api_name}Impl_repeat * {repeat_stride}", dtype, name)


def indexed_tensor_value(tensor, index, dtype=None, name=None):
    """A flat element address relative to a tensor view, preserving its origin."""
    value = tensor_value(tensor, dtype, name)
    shape = tensor.raw_shape or tensor.shape
    offset = tensor.offset or [0] * len(shape)
    if len(offset) != len(shape):
        raise ValueError("Tensor offset rank must match its storage shape")
    flat = 0
    for dimension, origin in zip(shape, offset):
        if isinstance(flat, int) and isinstance(dimension, int) and isinstance(origin, int):
            flat = flat * dimension + origin
        else:
            flat = f"({flat}) * ({dimension}) + ({origin})"
    unit = (dtype or tensor.data_type_str).size
    old_unit = tensor.data_type_str.size
    if old_unit != unit:
        flat = flat * old_unit // unit if isinstance(flat, int) else f"(({flat}) * {old_unit}) // {unit}"
    value.attrs["shape"] = [math.prod(tensor.shape) * old_unit // unit]
    value.attrs["storage_shape"] = [math.prod(shape) * old_unit // unit]
    value.attrs["region"] = {"offsets": [f"({flat}) + {index}"]}
    return value


def reg_value(dtype: DType, name: str, *, reg_kind: str = "RegTensor") -> Value:
    if reg_kind == "UnalignReg":
        return Value(name, attrs={"dtype": DType.UINT8, "mem_loc": MemLoc.REG,
                     "reg_kind": reg_kind, "shape": [32],
                     "initializer": "llvm.hivm.init.vector.align.data"})
    return Value(name, attrs={"dtype": dtype, "mem_loc": MemLoc.REG, "reg_kind": reg_kind})


def mask_value(dtype: DType, name: str = "mask") -> Value:
    return reg_value(dtype, name, reg_kind="MaskReg")


def scalar_value(name: str, *, dtype: DType = DType.INT32, value=None) -> Value:
    attrs = {"dtype": dtype, "storage": "Scalar", "reg_kind": "ScalarReg"}
    if value is not None:
        attrs["value"] = value
    return Value(name, attrs=attrs)


def mask_state(dtype: DType, *, count=None) -> tuple[Value, Value]:
    return mask_value(dtype), scalar_value("sreg", value=count)


__all__ = [
    "lower_continuous_binary",
    "lower_continuous_compound_binary",
    "lower_continuous_compound_unary",
    "lower_continuous_duplicate",
    "lower_continuous_scalar",
    "lower_continuous_tensor_scalar",
    "lower_continuous_unary",
    "lower_mask_binary",
    "lower_mask_scalar",
    "lower_mask_unary",
    "continuous_shape",
    "build_structured_cce_inst",
    "evaluate_segment",
    "evaluate_structured_segment",
    "mask_state",
    "mask_value",
    "reg_value",
    "require_count_overload",
    "require_matching_ub_operands",
    "require_ub_operands",
    "repeat_geometry",
    "scalar_value",
    "tensor_value",
]
