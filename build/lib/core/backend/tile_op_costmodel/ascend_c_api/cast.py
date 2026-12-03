# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import element_count, lower_child
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api.continuous import continuous_tensor_value
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    evaluate_segment,
    lower_reg_cast,
    lower_reg_load_align,
    lower_reg_store_align,
    lower_reg_truncate,
    lower_reg_update_mask,
    mask_value,
    reg_value,
    require_count_overload,
    require_matching_ub_operands,
    scalar_value,
)
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


_A5_CAST_PAIRS = {
    (DType.INT8, DType.INT16),
    (DType.INT16, DType.INT32),
    (DType.INT32, DType.INT64),
    (DType.FP16, DType.FP32),
    (DType.BF16, DType.FP32),
    (DType.UINT8, DType.FP16),
    (DType.INT8, DType.FP16),
    (DType.INT16, DType.FP32),
    (DType.INT16, DType.UINT8),
    (DType.INT32, DType.INT16),
    (DType.INT64, DType.INT32),
    (DType.INT32, DType.UINT8),
    (DType.FP32, DType.INT16),
    (DType.FP16, DType.UINT8),
    (DType.FP16, DType.INT8),
    (DType.BF16, DType.INT32),
    (DType.FP32, DType.INT64),
    (DType.FP32, DType.FP16),
    (DType.FP32, DType.BF16),
    (DType.FP32, DType.INT32),
    (DType.FP16, DType.INT16),
    (DType.BF16, DType.FP16),
    (DType.FP16, DType.INT32),
    (DType.INT64, DType.FP32),
    (DType.INT16, DType.FP16),
    (DType.INT32, DType.FP32),
    (DType.FP16, DType.BF16),
}


@tile_op_handler(TileOpCode.CAST, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_cast(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_cast` 的职责。"""
    builder = VfSegmentBuilder()
    if not tile_op.i_operand or not tile_op.o_operand:
        raise ValueError("Cast requires one input and one output tensor")
    src_dtype = tile_op.i_operand[0].data_type_str
    dst_dtype = tile_op.o_operand[0].data_type_str
    if not isinstance(src_dtype, DType) or not isinstance(dst_dtype, DType):
        raise TypeError("Cast input and output dtype must be DType")
    round_mode = tile_op.attrs.get("round_mode", "CAST_NONE")
    if not isinstance(round_mode, str):
        raise TypeError(f"Cast round_mode must be str, got {type(round_mode).__name__}")
    arch = getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3)
    if arch is ArchFamily.A5:
        return _lower_a5_cast(tile_op, src_dtype, dst_dtype, round_mode, builder=builder)

    # dav_c220/A2A3
    if src_dtype is dst_dtype and round_mode == "CAST_NONE":
        return evaluate_cce_latency(tile_op, [])
    inst = _cast_vinst(src_dtype, dst_dtype, round_mode)
    count = element_count(tile_op)
    cost_dtype = (
        dst_dtype
        if dst_dtype is DType.FP16 and src_dtype in {DType.INT8, DType.UINT8, DType.INT16}
        else src_dtype
    )
    intrinsic = CceInst(
        inst,
        dtype=cost_dtype,
        repeat=tile_op.attrs.get("repeat_time", 1),
        args={
            "roundMode": round_mode,
            "dstBlockStride": tile_op.attrs.get("dst_block_stride", 1),
            "srcBlockStride": tile_op.attrs.get("src_block_stride", 1),
            "dstRepeatStride": tile_op.attrs.get(
                "dst_repeat_stride",
                8 if dst_dtype.size == src_dtype.size else 4 if dst_dtype.size < src_dtype.size else 8,
            ),
            "srcRepeatStride": tile_op.attrs.get(
                "src_repeat_stride",
                8 if dst_dtype.size == src_dtype.size else 8 if dst_dtype.size < src_dtype.size else 4,
            ),
        },
    )
    if tile_op.attrs.get("overload") == "mask":
        if tile_op.attrs.get("is_set_mask", True):
            raise NotImplementedError("Cast mask overload currently requires is_set_mask=False")
        return evaluate_cce_latency(tile_op, [intrinsic])

    cce_list = []
    cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_COUNT).cce_list)
    cce_list.extend(
        lower_child(tile_op, TileOpCode.SET_VECTOR_MASK, attrs={"cce_args": [0, count]}).cce_list
    )
    cce_list.append(intrinsic)
    cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_NORM).cce_list)
    cce_list.extend(
        lower_child(tile_op, TileOpCode.SET_VECTOR_MASK, attrs={"cce_args": [-1, -1]}).cce_list
    )
    return evaluate_cce_latency(tile_op, cce_list)


def _lower_a5_cast(
    tile_op: TileOpEntity, src_dtype: DType, dst_dtype: DType, round_mode: str,
    *,
    builder=None,
) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    require_count_overload(tile_op, "Cast")
    require_matching_ub_operands(tile_op.i_operand, src_dtype, "Cast")
    require_matching_ub_operands(tile_op.o_operand, dst_dtype, "Cast")
    if (src_dtype, dst_dtype) not in _A5_CAST_PAIRS | {(DType.FP32, DType.FP32)}:
        raise NotImplementedError(
            f"A5 Cast public Reg API model is not closed for {src_dtype.name}->{dst_dtype.name}"
        )
    effective_round_mode = _a5_round_mode(src_dtype, dst_dtype, round_mode)

    count = element_count(tile_op)
    vector_bytes = int(tile_op.context.arc_config.vec_config.vec_size_single_repeat[DType.FP32])
    repeat_stride = vector_bytes // max(src_dtype.size, dst_dtype.size)
    repeat_time = (count + repeat_stride - 1) // repeat_stride
    src_mem = continuous_tensor_value(tile_op.i_operand[0], src_dtype, "src", "Cast", repeat_stride, builder=builder)
    dst_mem = continuous_tensor_value(tile_op.o_operand[0], dst_dtype, "dst", "Cast", repeat_stride, builder=builder)
    src_reg = reg_value(src_dtype, "src_reg", builder=builder)
    dst_reg = reg_value(dst_dtype, "dst_reg", builder=builder)
    count_scalar = scalar_value("sreg", value=count, builder=builder)

    mask_dtype = dst_dtype if src_dtype.size < dst_dtype.size else src_dtype
    execute_mask = mask_value(mask_dtype, "mask", builder=builder)
    body = [
        lower_reg_update_mask(execute_mask, count_scalar, mask_dtype),
        lower_reg_load_align(src_reg, src_mem, load_dist=_a5_load_dist(src_dtype, dst_dtype)),
    ]
    store_dist = _a5_store_dist(src_dtype, dst_dtype)

    if src_dtype is dst_dtype is DType.FP32:
        compute = lower_reg_truncate(
            dst_reg, src_reg, execute_mask, src_dtype, round_mode=effective_round_mode
        )
    else:
        compute = lower_reg_cast(
            dst_reg,
            src_reg,
            execute_mask,
            src_dtype,
            dst_dtype,
            round_mode=effective_round_mode,
            sat_mode="SAT",
            layout="ZERO",
        )
    body.extend(
        [
            compute,
            lower_reg_store_align(dst_mem, dst_reg, execute_mask, store_dist=store_dist),
        ]
    )
    return evaluate_segment(
        tile_op,
        "Cast",
        "CastIntrinsicsImplVF",
        VInst.from_str(compute.name),
        dst_dtype,
        count,
        repeat_stride,
        repeat_time,
        body,
        builder=builder,
    )


def _a5_round_mode(src_dtype: DType, dst_dtype: DType, round_mode: str) -> str:
    common = {"CAST_RINT", "CAST_FLOOR", "CAST_CEIL", "CAST_ROUND", "CAST_TRUNC"}
    pair_modes = {
        (DType.FP16, DType.FP32): {"CAST_NONE"},
        (DType.FP32, DType.FP16): common | {"CAST_NONE", "CAST_ODD"},
        (DType.INT32, DType.FP32): common | {"CAST_NONE"},
        (DType.FP32, DType.INT32): common,
        (DType.FP32, DType.FP32): common,
    }
    allowed = pair_modes.get(
        (src_dtype, dst_dtype), common | {"CAST_NONE", "CAST_ODD"}
    )
    if round_mode not in allowed:
        raise NotImplementedError(
            f"A5 Cast {src_dtype.name}->{dst_dtype.name} does not support {round_mode}"
        )
    if round_mode == "CAST_NONE" and (src_dtype, dst_dtype) in {
        (DType.FP32, DType.FP16),
        (DType.INT32, DType.FP32),
    }:
        return "CAST_RINT"
    return round_mode


def _a5_load_dist(src_dtype: DType, dst_dtype: DType) -> str:
    if src_dtype.size == 1 and dst_dtype.size == 4:
        return "DIST_UNPACK4_B8"
    if src_dtype.size == 1 and dst_dtype.size == 2:
        return "DIST_UNPACK_B8"
    if src_dtype.size == 2 and dst_dtype.size == 4:
        return "DIST_UNPACK_B16"
    return "DIST_NORM"


def _a5_store_dist(src_dtype: DType, dst_dtype: DType) -> str:
    if src_dtype.size == 4 and dst_dtype.size == 1:
        return "DIST_PACK4_B32"
    if src_dtype.size == 2 and dst_dtype.size == 1:
        return "DIST_PACK_B16"
    if src_dtype.size == 4 and dst_dtype.size == 2:
        return "DIST_PACK_B32"
    return "DIST_NORM"


def _cast_vinst(src: DType, dst: DType, round_mode: str) -> VInst:
    """处理 `_cast_vinst` 的职责。"""
    direct = {
        (DType.FP16, DType.FP32): VInst.VCONV_F162F32,
        (DType.BF16, DType.FP32): VInst.VCONV_BF162F32,
        (DType.INT32, DType.FP32): VInst.VCONV_S322F32,
        (DType.INT8, DType.FP16): VInst.VCONV_S82F16,
        (DType.UINT8, DType.FP16): VInst.VCONV_U82F16,
        (DType.INT16, DType.FP16): VInst.VCONV_S162F16,
    }
    if (src, dst) in direct:
        if round_mode != "CAST_NONE":
            raise NotImplementedError(f"Cast {src.name}->{dst.name} only supports CAST_NONE")
        return direct[(src, dst)]

    if src is DType.FP32 and dst is DType.FP16:
        if round_mode == "CAST_NONE":
            return VInst.VCONV_F322F16
        if round_mode == "CAST_ODD":
            return VInst.VCONV_F322F16O
    if src is DType.FP32 and dst is DType.FP32 and round_mode == "CAST_FLOOR":
        return VInst.VCONV_F322F32F
    measured_variants = {
        (DType.FP32, DType.FP16, "CAST_ROUND"): VInst.VCONV_F322F16A,
        (DType.FP32, DType.BF16, "CAST_ROUND"): VInst.VCONV_F322BF16A,
        (DType.FP32, DType.BF16, "CAST_RINT"): VInst.VCONV_F322BF16R,
        (DType.FP32, DType.INT32, "CAST_RINT"): VInst.VCONV_F322S32R,
        (DType.FP16, DType.INT8, "CAST_RINT"): VInst.VCONV_F162S8R,
    }
    if (src, dst, round_mode) in measured_variants:
        return measured_variants[(src, dst, round_mode)]
    raise NotImplementedError(
        f"Cast {src.name}->{dst.name} with {round_mode} has no calibrated CCE mapping"
    )


__all__ = ["ascend_c_api_cast"]
