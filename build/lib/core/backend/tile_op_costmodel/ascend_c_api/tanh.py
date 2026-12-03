# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Ascend C ``Tanh`` lowering for dav_c220 and dav_c310."""

import math

from .reg_api.continuous import indexed_tensor_value
from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._child_api import lower_api_child
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    evaluate_structured_segment,
    lower_reg_abs,
    lower_reg_adds,
    lower_reg_cast,
    lower_reg_compare_scalar,
    lower_reg_div,
    lower_reg_duplicate,
    lower_reg_exp,
    lower_reg_fused_mul_dst_add,
    lower_reg_load_align,
    lower_reg_mul,
    lower_reg_maxs,
    lower_reg_mins,
    lower_reg_muls,
    lower_reg_select,
    lower_reg_store_align,
    lower_reg_update_mask,
    mask_value,
    reg_value,
    repeat_geometry,
    require_ub_operands,
    scalar_value,
)
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.cce_vinst import CcePipe
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfLoopEntity
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


def _api_count(tile_op: TileOpEntity) -> int:
    value = tile_op.attrs.get("cal_count", tile_op.attrs.get("count"))
    if value is not None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("Tanh count must be int")
        return value
    tensor = tile_op.o_operand[0] if tile_op.o_operand else tile_op.i_operand[0]
    return int(math.prod(int(dim) for dim in tensor.shape)) if tensor.shape else 1


def _cal_count(tile_op: TileOpEntity, tensor: TileEntity) -> int:
    value = tile_op.attrs.get("cal_count", tile_op.attrs.get("count"))
    if value is None:
        value = int(math.prod(int(dim) for dim in tensor.shape)) if tensor.shape else 1
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("A5 Tanh count must be a positive int")
    return value


def _temp_tensor(tile_op: TileOpEntity, name: str, like: TileEntity) -> TileEntity:
    return TileEntity(
        f"{tile_op.magic}:{name}", like.data_type_str, MemLoc.UB, list(like.shape)
    )


def _lower_pipe(tile_op: TileOpEntity) -> list:
    return lower_api_child(
        tile_op, TileOpCode.PIPE_BARRIER, inputs=[], outputs=[], attrs={"pipe": CcePipe.PIPE_V}
    )


def _lower_unary(
    tile_op: TileOpEntity, opcode: TileOpCode, src: TileEntity, dst: TileEntity, count: int
) -> list:
    return lower_api_child(
        tile_op, opcode, inputs=[src], outputs=[dst], attrs={"count": count}
    )


def _lower_binary(
    tile_op: TileOpEntity,
    opcode: TileOpCode,
    lhs: TileEntity,
    rhs: TileEntity,
    dst: TileEntity,
    count: int,
) -> list:
    return lower_api_child(
        tile_op, opcode, inputs=[lhs, rhs], outputs=[dst], attrs={"count": count}
    )


def _lower_scalar(
    tile_op: TileOpEntity,
    opcode: TileOpCode,
    src: TileEntity,
    dst: TileEntity,
    value: float,
    count: int,
) -> list:
    inputs = [] if opcode is TileOpCode.DUPLICATE else [src]
    return lower_api_child(
        tile_op,
        opcode,
        inputs=inputs,
        outputs=[dst],
        attrs={"count": count, "scalar": value},
    )


@tile_op_handler(
    TileOpCode.TANH,
    TileOpType.ASCEND_C_API,
    version=1,
    arch=ArchFamily.A5,
)
def ascend_c_api_tanh(tile_op: TileOpEntity) -> TileOpLatency:
    builder = VfSegmentBuilder()
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError("Tanh requires one input and one output")
    src = tile_op.i_operand[0]
    dst = tile_op.o_operand[0]
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        return _lower_a5_tanh(tile_op, src, dst, builder=builder)

    count = _api_count(tile_op)
    neg2x = _temp_tensor(tile_op, "neg2x", dst)
    denom = _temp_tensor(tile_op, "denom", dst)
    one = _temp_tensor(tile_op, "one", dst)
    cce_list = []
    cce_list.extend(_lower_scalar(tile_op, TileOpCode.MULS, src, neg2x, -2.0, count))
    cce_list.extend(_lower_pipe(tile_op))
    cce_list.extend(_lower_unary(tile_op, TileOpCode.EXP, neg2x, denom, count))
    cce_list.extend(_lower_scalar(tile_op, TileOpCode.ADDS, denom, denom, 1.0, count))
    cce_list.extend(_lower_scalar(tile_op, TileOpCode.DUPLICATE, dst, one, 1.0, count))
    cce_list.extend(_lower_binary(tile_op, TileOpCode.DIV, one, denom, dst, count))
    cce_list.extend(_lower_scalar(tile_op, TileOpCode.MULS, dst, dst, 2.0, count))
    cce_list.extend(_lower_scalar(tile_op, TileOpCode.ADDS, dst, dst, -1.0, count))
    return evaluate_cce_latency(tile_op, cce_list)


def _lower_a5_tanh(tile_op: TileOpEntity, src: TileEntity, dst: TileEntity, *, builder=None) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    dtype = src.data_type_str
    if dtype not in {DType.FP16, DType.FP32} or dst.data_type_str is not dtype:
        raise NotImplementedError("A5 Tanh supports matching FP16/FP32 src and dst")
    require_ub_operands([src, dst], "Tanh")
    count = _cal_count(tile_op, dst)
    repeat_stride, repeat_times = repeat_geometry(tile_op, count, DType.FP32)
    algo = tile_op.attrs.get("algo", "INTRINSIC")
    if algo not in {"INTRINSIC", "COMPENSATION"}:
        raise NotImplementedError(f"A5 Tanh algorithm {algo!r} is not modeled")

    source_impl = "TanhIntrinsicImpl" if algo == "INTRINSIC" else "TanhCompensationImpl"
    src_mem = indexed_tensor_value(src, f"{source_impl}_repeat * {repeat_stride}", builder=builder)
    dst_mem = indexed_tensor_value(dst, f"{source_impl}_repeat * {repeat_stride}", builder=builder)
    preg = mask_value(DType.FP32, "preg", builder=builder)
    sreg = scalar_value("cal_count", value=count, builder=builder)
    src_t = reg_value(dtype, "src_reg", builder=builder)
    x = reg_value(DType.FP32, "x", builder=builder)
    tmp = reg_value(DType.FP32, "tmp", builder=builder)
    out = reg_value(DType.FP32, "out", builder=builder)
    body = [lower_reg_update_mask(preg, sreg, DType.FP32)]
    prefix = []
    if dtype is DType.FP16:
        body.extend([
            lower_reg_load_align(src_t, src_mem, load_dist="DIST_UNPACK_B16"),
            lower_reg_cast(x, src_t, preg, DType.FP16, DType.FP32),
        ])
    else:
        body.append(lower_reg_load_align(x, src_mem))

    if algo == "INTRINSIC":
        body.extend([
            lower_reg_mins(x, x, scalar_value("max_exp", dtype=DType.FP32,
                                               value="FP32_MAX_EXP", builder=builder), preg, DType.FP32),
            lower_reg_maxs(x, x, scalar_value("min_exp", dtype=DType.FP32,
                                               value="FP32_MIN_EXP", builder=builder), preg, DType.FP32),
            lower_reg_muls(tmp, x, scalar_value("two", dtype=DType.FP32, value=2.0, builder=builder), preg, DType.FP32),
            lower_reg_exp(x, tmp, preg, DType.FP32),
            lower_reg_adds(out, x, scalar_value("minus_one", dtype=DType.FP32, value=-1.0, builder=builder), preg, DType.FP32),
            lower_reg_adds(tmp, x, scalar_value("plus_one", dtype=DType.FP32, value=1.0, builder=builder), preg, DType.FP32),
            lower_reg_div(out, out, tmp, preg, DType.FP32),
        ])
        source_impl = "TanhIntrinsicImpl"
    else:
        x2 = reg_value(DType.FP32, "x_squared", builder=builder)
        rational = reg_value(DType.FP32, "rational", builder=builder)
        abs_x = reg_value(DType.FP32, "abs_x", builder=builder)
        exp_path = reg_value(DType.FP32, "exp_path", builder=builder)
        cmp_mask = mask_value(DType.FP32, "cmp_mask", builder=builder)
        scalar1 = reg_value(DType.FP32, "scalar_0133", builder=builder)
        scalar2 = reg_value(DType.FP32, "scalar_neg_0333", builder=builder)
        prefix.extend([
            lower_reg_duplicate(
                scalar1,
                scalar_value("c0133", dtype=DType.FP32, value="FP32_ZERO_133", builder=builder),
                None,
                DType.FP32,
                source_kind="Scalar",
            ),
            lower_reg_duplicate(
                scalar2,
                scalar_value("c0333", dtype=DType.FP32, value="FP32_ZERO_NEG_333", builder=builder),
                None,
                DType.FP32,
                source_kind="Scalar",
            ),
        ])
        body.extend([
            lower_reg_mul(x2, x, x, preg, DType.FP32),
            lower_reg_muls(rational, x2, scalar_value("c015", dtype=DType.FP32, value="FP32_ZERO_015", builder=builder),
                           preg, DType.FP32),
            lower_reg_adds(rational, rational, scalar_value("c052", dtype=DType.FP32,
                                                       value="FP32_ZERO_NEG_052", builder=builder), preg, DType.FP32),
            lower_reg_fused_mul_dst_add(rational, x2, scalar1, preg, DType.FP32),
            lower_reg_fused_mul_dst_add(rational, x2, scalar2, preg, DType.FP32),
            lower_reg_mul(rational, rational, x2, preg, DType.FP32),
            lower_reg_fused_mul_dst_add(rational, x, x, preg, DType.FP32),
            lower_reg_abs(abs_x, x, preg, DType.FP32),
            lower_reg_mins(x, x, scalar_value("twenty", dtype=DType.FP32, value=20.0, builder=builder), preg, DType.FP32),
            lower_reg_muls(x, x, scalar_value("two", dtype=DType.FP32, value=2.0, builder=builder), preg, DType.FP32),
            lower_reg_exp(x, x, preg, DType.FP32),
            lower_reg_adds(exp_path, x, scalar_value("minus_one", dtype=DType.FP32, value=-1.0, builder=builder), preg, DType.FP32),
            lower_reg_adds(x2, x, scalar_value("plus_one", dtype=DType.FP32, value=1.0, builder=builder), preg, DType.FP32),
            lower_reg_div(exp_path, exp_path, x2, preg, DType.FP32),
            lower_reg_compare_scalar(
                cmp_mask, abs_x,
                scalar_value("switch", dtype=DType.FP32, value="FP32_ZERO_55", builder=builder),
                preg, DType.FP32, mode="LT",
            ),
            lower_reg_select(out, rational, exp_path, cmp_mask, DType.FP32),
        ])
        source_impl = "TanhCompensationImpl"

    if dtype is DType.FP16:
        body.extend([
            lower_reg_cast(src_t, out, preg, DType.FP32, DType.FP16),
            lower_reg_store_align(dst_mem, src_t, preg, store_dist="DIST_PACK_B32"),
        ])
    else:
        body.append(lower_reg_store_align(dst_mem, out, preg))
    return evaluate_structured_segment(
        tile_op,
        api_name="Tanh",
        source_impl=source_impl,
        terminal=VInst.VEXP,
        dtype=dtype,
        count=count,
        repeat=repeat_times,
        repeat_stride=repeat_stride,
        body=[*prefix, VfLoopEntity(count=repeat_times, unroll=1, body=body, name=f"{source_impl}_repeat")],
        config={"algo": algo},
        builder=builder,
    )


__all__ = ["ascend_c_api_tanh"]
