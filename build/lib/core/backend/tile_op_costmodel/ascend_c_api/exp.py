# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供当前模块的相关实现。"""

import math

from .reg_api.continuous import indexed_tensor_value
from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import (
    element_count,
    lower_count_mode,
    lower_mask_mode,
)
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    evaluate_structured_segment,
    lower_continuous_compound_unary,
    lower_continuous_unary,
    lower_mask_unary,
    lower_reg_add,
    lower_reg_adds,
    lower_reg_arange,
    lower_reg_cast,
    lower_reg_compare_scalar,
    lower_reg_create_mask,
    lower_reg_div,
    lower_reg_exp,
    lower_reg_load_align,
    lower_reg_mul,
    lower_reg_select,
    lower_reg_store_align,
    lower_reg_sub,
    lower_reg_truncate,
    lower_reg_update_mask,
    mask_value,
    reg_value,
    repeat_geometry,
    scalar_value,
)
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce, tile_op_handler
from core.common.entity import DType, MemLoc, VfMembarType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import CcePipe, VInst
from core.backend.vf_costmodel.entity import VfInstEntity, VfLoopEntity, VfMembarEntity
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


@tile_op_handler(TileOpCode.EXP, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_exp(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_exp` 的职责。"""
    if getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3) is ArchFamily.A5:
        algo = tile_op.attrs.get("algo", "INTRINSIC")
        if tile_op.attrs.get("overload", "count") not in {None, "count"}:
            if algo not in {"INTRINSIC", "PRECISION_1ULP_FTZ_TRUE"}:
                raise NotImplementedError(
                    "A5 Exp compound precision mode is currently represented for the count overload"
                )
            return lower_mask_unary(
                tile_op, api_name="Exp", terminal=VInst.VEXP, lowerer=lower_reg_exp,
                supported={DType.FP16, DType.FP32},
            )
        if algo == "PRECISION_1ULP_FTZ_FALSE":
            return lower_continuous_compound_unary(
                tile_op,
                api_name="Exp",
                terminal=VInst.VEXP,
                source_op="ExpImpl<PRECISION_1ULP_FTZ_FALSE>",
                supported={DType.FP16, DType.FP32},
                config={"algo": algo, "source_helper": "ExpPrecision"},
            )
        if algo not in {"INTRINSIC", "PRECISION_1ULP_FTZ_TRUE"}:
            raise NotImplementedError(f"A5 Exp algorithm {algo!r} is not supported by dav_c310")
        return lower_continuous_unary(
            tile_op, api_name="Exp", terminal=VInst.VEXP, lowerer=lower_reg_exp,
            supported={DType.FP16, DType.FP32},
        )
    if tile_op.attrs.get("overload") == "mask":
        return lower_mask_mode(
            tile_op, VInst.VEXP, supported={DType.FP16, DType.FP32}, operand_kind="unary"
        )
    return lower_count_mode(
        tile_op, VInst.VEXP, supported={DType.FP16, DType.FP32}, operand_kind="unary"
    )


@tile_op_handler(TileOpCode.EXP, TileOpType.ASCEND_C_API, version=2, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_exp_high_level(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_exp_high_level` 的职责。"""

    builder = VfSegmentBuilder()
    level = tile_op.attrs.get("taylor_expand_level", 0)
    if not isinstance(level, int) or isinstance(level, bool) or not 0 <= level <= 255:
        raise ValueError("Exp taylor_expand_level must be an int in [0, 255]")
    if not tile_op.i_operand or not tile_op.o_operand:
        raise ValueError("Exp requires one input and one output tensor")
    src = tile_op.i_operand[0]
    dst = tile_op.o_operand[0]
    dtype = src.data_type_str
    if dtype not in {DType.FP16, DType.FP32} or dst.data_type_str is not dtype:
        raise NotImplementedError("dav_c220 high-level Exp supports matching FP16 or FP32 tensors")
    count = tile_op.attrs.get("cal_count")
    if count is None:
        count = element_count(tile_op)
    if not isinstance(count, int) or count < 0:
        raise ValueError("Exp cal_count must be a non-negative int")
    if count > _tensor_elements(src) or count > _tensor_elements(dst):
        raise ValueError("Exp cal_count exceeds the input or output tensor size")

    # ExpImpl returns through the basic count overload before touching the
    # workspace when taylorExpandLevel == 0.
    if level == 0:
        child = TileOpEntity(
            magic=f"{tile_op.magic}:ExpBasic",
            opcode=TileOpCode.EXP,
            i_operand=[src],
            o_operand=[dst],
            context=tile_op.context,
            attrs={"count": count},
        )
        lowered = tile_op_dispatch_cce(child, TileOpType.ASCEND_C_API, version=1)
        return evaluate_cce_latency(tile_op, lowered.cce_list)

    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        _workspace_bytes(tile_op)
        return _lower_a5_exp_high_level(tile_op, src, dst, count, level, builder=builder)

    is_reuse_source = tile_op.attrs.get("is_reuse_source", False)
    if not isinstance(is_reuse_source, bool):
        raise TypeError("Exp is_reuse_source must be bool")
    workspace_bytes = _workspace_bytes(tile_op)
    tmp_count = 4 if dtype is DType.FP16 else 2 if is_reuse_source else 3
    align_num = 32 // dtype.size
    stack_fp32_count = workspace_bytes // DType.FP32.size
    one_tmp_size = (stack_fp32_count // tmp_count // align_num) * align_num
    if one_tmp_size <= 0:
        raise ValueError(
            f"Exp workspace is too small: {workspace_bytes} bytes cannot hold {tmp_count} aligned temporaries"
        )

    cce_list = []
    cce_list.extend(_lower(tile_op, TileOpCode.SET_MASK_COUNT).cce_list)
    offset = 0
    while offset < count:
        mask_length = min(one_tmp_size, count - offset)
        cce_list.extend(
            _lower_exp_chunk(tile_op, dtype, level, mask_length, offset, is_reuse_source)
        )
        offset += mask_length
    cce_list.extend(_lower(tile_op, TileOpCode.SET_MASK_NORM).cce_list)
    cce_list.extend(_lower(tile_op, TileOpCode.RESET_MASK).cce_list)
    return evaluate_cce_latency(tile_op, cce_list)


def _lower_a5_exp_high_level(
    tile_op: TileOpEntity,
    src: TileEntity,
    dst: TileEntity,
    count: int,
    level: int,
    *,
    builder=None,
) -> TileOpLatency:
    """Lower dav_c310 ``ExpCompute`` as its single source VF segment."""

    if builder is None:
        builder = VfSegmentBuilder()
    dtype = src.data_type_str
    repeat_stride, repeat_times = repeat_geometry(tile_op, count, DType.FP32)
    src_mem = indexed_tensor_value(src, f"ExpCompute_repeat * {repeat_stride}", builder=builder)
    dst_mem = indexed_tensor_value(dst, f"ExpCompute_repeat * {repeat_stride}", builder=builder)
    workspace = (tile_op.i_operand[1] if len(tile_op.i_operand) > 1 else
                 TileEntity(f"{tile_op.magic}:taylor_tmp", DType.FP32, MemLoc.UB, [repeat_stride]))
    workspace_mem = indexed_tensor_value(workspace, 0, DType.FP32, builder=builder)

    preg = mask_value(DType.FP32, "mask", builder=builder)
    cmp_inf = mask_value(DType.FP32, "cmp_inf", builder=builder)
    cmp_ninf = mask_value(DType.FP32, "cmp_ninf", builder=builder)
    sreg = scalar_value("cal_count", value=count, builder=builder)
    full_mask = mask_value(DType.FP32, "full_mask", builder=builder)
    zero = scalar_value("zero", dtype=DType.FP32, value=0.0, builder=builder)
    one = scalar_value("one", dtype=DType.FP32, value=1.0, builder=builder)
    two = scalar_value("two", dtype=DType.FP32, value=2.0, builder=builder)
    pos_inf = scalar_value("pos_inf_bits", dtype=DType.INT32, value=2139095040, builder=builder)
    neg_inf = scalar_value("neg_inf_bits", dtype=DType.INT32, value=-8388608, builder=builder)

    vreg0 = reg_value(DType.FP32, "vreg0", builder=builder)
    vreg1 = reg_value(DType.FP32, "vreg1", builder=builder)
    tmp = reg_value(DType.FP32, "tmp", builder=builder)
    factorial = reg_value(DType.FP32, "factorial", builder=builder)
    prefix = [
        VfInstEntity(VInst.VBR.mnemonic, src=[value.value_id for value in [zero]], dst=[value.value_id for value in [vreg0]],
                 attrs={"source_api": "Reg::Duplicate", "source_op": "VBR"}),
        VfInstEntity(VInst.VBR.mnemonic, src=[value.value_id for value in [pos_inf]], dst=[value.value_id for value in [vreg1]],
                 attrs={"source_api": "Reg::Duplicate", "source_op": "VBR", "form": "b32"}),
        lower_reg_create_mask(full_mask, DType.FP32),
        VfInstEntity(VInst.VBR.mnemonic, src=[value.value_id for value in [one]], dst=[value.value_id for value in [tmp]],
                 attrs={"source_api": "Reg::Duplicate", "source_op": "VBR"}),
        lower_reg_arange(factorial, two, DType.FP32),
        lower_reg_div(factorial, tmp, factorial, full_mask, DType.FP32),
        lower_reg_store_align(workspace_mem, factorial, full_mask),
        # The compiled ExpCompute contains MEM_BAR.VST_VLD here.  Preserve
        # it as a supported scheduling barrier so Taylor loads cannot run
        # before the reciprocal-table store completes.
        VfMembarEntity(VfMembarType.VST_VLD),
    ]

    src_t = reg_value(dtype, "src_t", builder=builder)
    src_f = reg_value(DType.FP32, "src_f", builder=builder)
    int_x = reg_value(DType.FP32, "int_x", builder=builder)
    decimal_x = reg_value(DType.FP32, "decimal_x", builder=builder)
    exp_int = reg_value(DType.FP32, "exp_int", builder=builder)
    exp_decimal = reg_value(DType.FP32, "exp_decimal", builder=builder)
    pow_reg = reg_value(DType.FP32, "pow", builder=builder)
    denominator = reg_value(DType.FP32, "denominator", builder=builder)
    result = reg_value(DType.FP32, "result", builder=builder)
    dst_t = reg_value(dtype, "dst_t", builder=builder)

    loop_body = [lower_reg_update_mask(preg, sreg, DType.FP32)]
    if dtype is DType.FP16:
        loop_body.extend([
            lower_reg_load_align(src_t, src_mem, load_dist="DIST_UNPACK_B16"),
            lower_reg_cast(src_f, src_t, preg, DType.FP16, DType.FP32),
        ])
    else:
        loop_body.append(lower_reg_load_align(src_f, src_mem))
    loop_body.extend([
        # The source compares the FP32 register through a uint32_t alias so
        # that +/-INF are matched by their exact bit patterns.
        lower_reg_compare_scalar(cmp_inf, src_f, pos_inf, preg, DType.INT32, mode="EQ"),
        lower_reg_compare_scalar(cmp_ninf, src_f, neg_inf, preg, DType.INT32, mode="EQ"),
        lower_reg_truncate(int_x, src_f, preg, DType.FP32, round_mode="CAST_FLOOR"),
        lower_reg_sub(decimal_x, src_f, int_x, preg, DType.FP32),
        lower_reg_exp(exp_int, int_x, preg, DType.FP32),
        lower_reg_adds(exp_decimal, decimal_x, one, preg, DType.FP32),
    ])
    for node in loop_body:
        if node.attrs.get("source_op") == "VCMPS_EQ":
            node.attrs.update(operand_dtype="uint32", reinterpret_src0=True, form="u32")
    # Taylor level is a template constant. CANN unrolls these terms; the
    # first power reads decimal_x directly (the source assignment is an alias).
    for term in range(level - 1):
        coefficient = indexed_tensor_value(workspace, term, DType.FP32, f"taylor_{term}", builder=builder)
        loop_body.extend([
            lower_reg_load_align(denominator, coefficient, load_dist="DIST_BRC_B32"),
            lower_reg_mul(pow_reg, decimal_x if term == 0 else pow_reg, decimal_x, preg, DType.FP32),
            lower_reg_mul(pow_reg, pow_reg, denominator, preg, DType.FP32),
            lower_reg_add(exp_decimal, exp_decimal, pow_reg, preg, DType.FP32),
        ])
    loop_body.extend([
        lower_reg_mul(result, exp_int, exp_decimal, preg, DType.FP32),
        lower_reg_select(result, vreg0, result, cmp_ninf, DType.FP32),
        lower_reg_select(result, vreg1, result, cmp_inf, DType.FP32),
    ])
    if dtype is DType.FP16:
        loop_body.extend([
            lower_reg_cast(dst_t, result, preg, DType.FP32, DType.FP16, round_mode="CAST_RINT", sat_mode="SAT"),
            lower_reg_store_align(dst_mem, dst_t, preg, store_dist="DIST_PACK_B32"),
        ])
    else:
        loop_body.append(lower_reg_store_align(dst_mem, result, preg))

    return evaluate_structured_segment(
        tile_op,
        api_name="Exp",
        source_impl="ExpCompute",
        terminal=VInst.VEXP,
        dtype=dtype,
        count=count,
        repeat=repeat_times,
        repeat_stride=repeat_stride,
        body=[*prefix, VfLoopEntity(count=repeat_times, unroll=1, body=loop_body, name="ExpCompute_repeat")],
        config={"taylor_expand_level": level},
        builder=builder,
    )


def _lower_exp_chunk(
    tile_op: TileOpEntity,
    dtype: DType,
    level: int,
    count: int,
    offset: int,
    is_reuse_source: bool,
) -> list:
    """下沉exp chunk相关内容。"""

    src = _tensor(tile_op, f"src@{offset}", dtype, count)
    dst = _tensor(tile_op, f"dst@{offset}", dtype, count)
    floor_x = src if dtype is DType.FP32 and is_reuse_source else _tensor(
        tile_op, "floor_x", DType.FP32, count
    )
    floor_pow = _tensor(tile_op, "floor_pow", DType.FP32, count)
    result = dst if dtype is DType.FP32 else _tensor(tile_op, "result", DType.FP32, count)
    int_part = _tensor(tile_op, "int_part", DType.FP32, count)
    cce_list = []

    # GetExpInputInTmp.
    cce_list.extend(_mask(tile_op, count))
    if dtype is DType.FP16:
        cce_list.extend(_lower(
            tile_op,
            TileOpCode.CAST,
            inputs=[src],
            outputs=[floor_x],
            attrs={
                "overload": "mask",
                "is_set_mask": False,
                "round_mode": "CAST_NONE",
                "repeat_time": 1,
                "src_repeat_stride": 4,
            },
        ).cce_list)
    else:
        cce_list.extend(_scalar(tile_op, TileOpCode.ADDS, floor_x, src, 0.0, count))
    cce_list.extend(_barrier(tile_op))

    # GetExpFloorInput (__NPU_ARCH__ == 2201 / 910B3).
    cce_list.extend(_mask(tile_op, count))
    cce_list.extend(_lower(
        tile_op,
        TileOpCode.CAST,
        inputs=[floor_x],
        outputs=[int_part],
        attrs={
            "overload": "mask",
            "is_set_mask": False,
            "round_mode": "CAST_FLOOR",
            "repeat_time": 1,
        },
    ).cce_list)
    cce_list.extend(_barrier(tile_op))
    cce_list.extend(_binary(tile_op, TileOpCode.SUB, floor_x, floor_x, int_part, count))
    cce_list.extend(_barrier(tile_op))
    cce_list.extend(_lower(
        tile_op,
        TileOpCode.EXP,
        inputs=[int_part],
        outputs=[int_part],
        attrs={"overload": "mask", "is_set_mask": False, "repeat_time": 1},
        version=1,
    ).cce_list)
    cce_list.extend(_barrier(tile_op))

    # ExpHighPrecisionExec.
    cce_list.extend(_mask(tile_op, count))
    cce_list.extend(_scalar(tile_op, TileOpCode.ADDS, floor_pow, floor_x, 0.0, count))
    cce_list.extend(_barrier(tile_op))
    cce_list.extend(_scalar(tile_op, TileOpCode.ADDS, result, floor_x, 0.0, count))
    cce_list.extend(_barrier(tile_op))
    cce_list.extend(_scalar(tile_op, TileOpCode.ADDS, result, result, 1.0, count))
    cce_list.extend(_barrier(tile_op))
    for index in range(2, level + 1):
        cce_list.extend(_binary(tile_op, TileOpCode.MUL, floor_pow, floor_x, floor_pow, count))
        cce_list.extend(_barrier(tile_op))
        cce_list.extend(_scalar(tile_op, TileOpCode.MULS, floor_pow, floor_pow, 1.0 / index, count))
        cce_list.extend(_barrier(tile_op))
        cce_list.extend(_binary(tile_op, TileOpCode.ADD, result, result, floor_pow, count))
        cce_list.extend(_barrier(tile_op))
    cce_list.extend(_binary(tile_op, TileOpCode.MUL, result, result, int_part, count))
    cce_list.extend(_barrier(tile_op))

    # GetExpCastedResult.
    if dtype is DType.FP16:
        cce_list.extend(_mask(tile_op, count))
        cce_list.extend(_lower(
            tile_op,
            TileOpCode.CAST,
            inputs=[result],
            outputs=[dst],
            attrs={
                "overload": "mask",
                "is_set_mask": False,
                "round_mode": "CAST_NONE",
                "repeat_time": 1,
                "dst_repeat_stride": 4,
            },
        ).cce_list)
        cce_list.extend(_barrier(tile_op))
    return cce_list


def _workspace_bytes(tile_op: TileOpEntity) -> int:
    """处理 `_workspace_bytes` 的职责。"""
    mode = tile_op.attrs.get("tmp_buffer_mode", "framework")
    configured = tile_op.attrs.get("tmp_buffer_bytes")
    if mode == "explicit":
        if len(tile_op.i_operand) != 2:
            raise ValueError("Exp explicit workspace mode requires exactly one workspace tensor")
        actual = _tensor_elements(tile_op.i_operand[1]) * tile_op.i_operand[1].data_type_str.size
        if configured is not None and configured != actual:
            raise ValueError("Exp tmp_buffer_bytes must match the explicit workspace tensor size")
        return actual
    if mode != "framework":
        raise ValueError("Exp tmp_buffer_mode must be framework or explicit")
    if len(tile_op.i_operand) != 1:
        raise ValueError("Exp framework workspace mode must not receive an explicit workspace tensor")
    if not isinstance(configured, int) or isinstance(configured, bool) or configured <= 0:
        raise ValueError("Exp high-precision framework mode requires positive tmp_buffer_bytes")
    return configured


def _tensor_elements(tensor: TileEntity) -> int:
    """处理 `_tensor_elements` 的职责。"""
    return int(math.prod(int(dim) for dim in tensor.shape)) if tensor.shape else 1


def _tensor(tile_op: TileOpEntity, name: str, dtype: DType, count: int) -> TileEntity:
    """处理 `_tensor` 的职责。"""
    return TileEntity(f"{tile_op.magic}:{name}", dtype, MemLoc.UB, [count])


def _lower(
    tile_op: TileOpEntity,
    opcode: TileOpCode,
    *,
    inputs: list[TileEntity] | None = None,
    outputs: list[TileEntity] | None = None,
    attrs: dict | None = None,
    version: int | None = None,
) -> TileOpLatency:
    """下沉当前对象相关内容。"""
    child = TileOpEntity(
        magic=f"{tile_op.magic}:{opcode.value}",
        opcode=opcode,
        i_operand=inputs or [],
        o_operand=outputs or [],
        context=tile_op.context,
        attrs=attrs or {},
    )
    return tile_op_dispatch_cce(child, TileOpType.ASCEND_C_API, version=version)


def _mask(tile_op: TileOpEntity, count: int) -> list:
    """处理 `_mask` 的职责。"""
    return _lower(
        tile_op, TileOpCode.SET_VECTOR_MASK, attrs={"cce_args": [0, count]}
    ).cce_list


def _barrier(tile_op: TileOpEntity) -> list:
    """处理 `_barrier` 的职责。"""
    return _lower(
        tile_op, TileOpCode.PIPE_BARRIER, attrs={"pipe": CcePipe.PIPE_V}
    ).cce_list


def _scalar(
    tile_op: TileOpEntity,
    opcode: TileOpCode,
    dst: TileEntity,
    src: TileEntity,
    scalar: float,
    count: int,
) -> list:
    """处理 `_scalar` 的职责。"""
    return _lower(
        tile_op,
        opcode,
        inputs=[src],
        outputs=[dst],
        attrs={"count": count, "scalar": scalar, "is_set_mask": False},
        version=1,
    ).cce_list


def _binary(
    tile_op: TileOpEntity,
    opcode: TileOpCode,
    dst: TileEntity,
    lhs: TileEntity,
    rhs: TileEntity,
    count: int,
) -> list:
    """处理 `_binary` 的职责。"""
    return _lower(
        tile_op,
        opcode,
        inputs=[lhs, rhs],
        outputs=[dst],
        attrs={
            "overload": "mask",
            "count": count,
            "is_set_mask": False,
            "repeat_time": 1,
        },
        version=1,
    ).cce_list


__all__ = ["ascend_c_api_exp", "ascend_c_api_exp_high_level"]
