# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Ascend C ``Power`` lowering for dav_c220 and dav_c310."""

import math

from ._power_special import power_special_cases

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._child_api import lower_api_child
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    evaluate_structured_segment,
    lower_reg_abs,
    lower_reg_cast,
    lower_reg_duplicate,
    lower_reg_exp,
    lower_reg_ln,
    lower_reg_load_align,
    lower_reg_mul,
    lower_reg_store_align,
    lower_reg_update_mask,
    lower_source_instruction,
    mask_value,
    reg_value,
    repeat_geometry,
    require_ub_operands,
    scalar_value,
    tensor_value,
)
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.cce_vinst import CcePipe
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfInstEntity, VfLoopEntity
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


def _api_count(tile_op: TileOpEntity) -> int:
    value = tile_op.attrs.get("cal_count", tile_op.attrs.get("count"))
    if value is not None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("Power count must be int")
        return value
    tensor = tile_op.o_operand[0] if tile_op.o_operand else tile_op.i_operand[0]
    return int(math.prod(int(dim) for dim in tensor.shape)) if tensor.shape else 1


def _cal_count(tile_op: TileOpEntity, tensor: TileEntity) -> int:
    value = tile_op.attrs.get("cal_count", tile_op.attrs.get("count"))
    if value is None:
        value = int(math.prod(int(dim) for dim in tensor.shape)) if tensor.shape else 1
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("A5 Power count must be a positive int")
    return value


def _temp_tensor(
    tile_op: TileOpEntity,
    name: str,
    like: TileEntity,
    *,
    dtype: DType | None = None,
) -> TileEntity:
    return TileEntity(
        f"{tile_op.magic}:{name}", dtype or like.data_type_str, MemLoc.UB, list(like.shape)
    )


def _lower_pipe(tile_op: TileOpEntity) -> list:
    return lower_api_child(
        tile_op, TileOpCode.PIPE_BARRIER, inputs=[], outputs=[], attrs={"pipe": CcePipe.PIPE_V}
    )


def _lower_unary(
    tile_op: TileOpEntity,
    opcode: TileOpCode,
    src: TileEntity,
    dst: TileEntity,
    count: int,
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
    TileOpCode.POWER,
    TileOpType.ASCEND_C_API,
    version=1,
    arch=ArchFamily.A5,
)
def ascend_c_api_power(tile_op: TileOpEntity) -> TileOpLatency:
    builder = VfSegmentBuilder()
    if not tile_op.i_operand or len(tile_op.o_operand) != 1:
        raise ValueError("Power requires tensor operands and one output")
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        return _lower_a5_power(tile_op, builder=builder)

    dst = tile_op.o_operand[0]
    count = _api_count(tile_op)
    scalar_side = tile_op.attrs.get("scalar_side")
    scalar_arg_value = tile_op.attrs.get("scalar")
    cce_list = []
    if scalar_side == "base":
        if scalar_arg_value is None or float(scalar_arg_value) <= 0:
            raise NotImplementedError("Power scalar-base path requires positive scalar base")
        exponent = tile_op.i_operand[0]
        log_base = _temp_tensor(tile_op, "log_base", dst)
        cce_list.extend(_lower_scalar(
            tile_op, TileOpCode.DUPLICATE, exponent, log_base, math.log(float(scalar_arg_value)), count
        ))
        cce_list.extend(_lower_binary(tile_op, TileOpCode.MUL, log_base, exponent, dst, count))
    else:
        base = tile_op.i_operand[0]
        log_base = _temp_tensor(
            tile_op, "log_base", dst, dtype=DType.FP32 if base.data_type_str is DType.FP16 else None
        )
        cce_list.extend(_lower_unary(tile_op, TileOpCode.LN, base, log_base, count))
        if scalar_side == "exponent":
            if scalar_arg_value is None:
                raise ValueError("Power tensor-scalar path requires attrs['scalar']")
            cce_list.extend(_lower_scalar(
                tile_op, TileOpCode.MULS, log_base, dst, float(scalar_arg_value), count
            ))
        else:
            if len(tile_op.i_operand) < 2:
                raise ValueError("Power tensor-tensor path requires base and exponent tensors")
            cce_list.extend(_lower_binary(
                tile_op, TileOpCode.MUL, log_base, tile_op.i_operand[1], dst, count
            ))
    cce_list.extend(_lower_pipe(tile_op))
    cce_list.extend(_lower_unary(tile_op, TileOpCode.EXP, dst, dst, count))
    return evaluate_cce_latency(tile_op, cce_list)


def _lower_a5_power(tile_op: TileOpEntity, *, builder=None) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    dst = tile_op.o_operand[0]
    dtype = dst.data_type_str
    scalar_side = tile_op.attrs.get("scalar_side")
    scalar_arg = tile_op.attrs.get("scalar")
    if scalar_side not in {None, "base", "exponent"}:
        raise ValueError("A5 Power scalar_side must be base, exponent, or omitted")
    has_workspace = bool(tile_op.attrs.get("has_shared_tmp", False))
    data_inputs = tile_op.i_operand[:-1] if has_workspace else tile_op.i_operand
    workspace = tile_op.i_operand[-1] if has_workspace and tile_op.i_operand else None
    expected_inputs = 1 if scalar_side in {"base", "exponent"} else 2
    if len(data_inputs) != expected_inputs:
        raise ValueError(f"A5 Power requires {expected_inputs} tensor input(s) for this overload")
    if scalar_side is not None and not isinstance(scalar_arg, (int, float)):
        raise TypeError("A5 Power scalar overload requires a numeric attrs['scalar']")
    tensors = [*data_inputs, dst]
    if workspace is not None:
        tensors.append(workspace)
    require_ub_operands(tensors, "Power")
    if any(t.data_type_str is not dtype for t in [*data_inputs, dst]):
        raise ValueError("A5 Power tensor dtypes must match")
    count = _cal_count(tile_op, dst)
    algo = tile_op.attrs.get("power_algo", tile_op.attrs.get("algo", "DEFAULT"))
    if algo == "DEFAULT":
        algo = "INTRINSIC"
    if algo not in {"INTRINSIC", "DOUBLE_FLOAT_TECH"}:
        raise NotImplementedError(f"A5 Power algorithm {algo!r} is not modeled")
    if algo == "DOUBLE_FLOAT_TECH":
        return _lower_a5_power_double_float(
            tile_op, data_inputs, dst, workspace, dtype, scalar_side, scalar_arg, count
        ,    builder=builder,
        )

    calc_dtype = DType.FP32 if dtype in {DType.FP16, DType.FP32} else dtype
    repeat_stride, repeat_times = repeat_geometry(tile_op, count, calc_dtype)
    if dtype not in {
        DType.FP16, DType.FP32, DType.INT8, DType.UINT8, DType.INT16, DType.INT32,
    }:
        raise NotImplementedError(f"A5 Power INTRINSIC is not modeled for {dtype.name}")

    if dtype in {DType.FP16, DType.FP32} and tile_op.context.evaluate_cce:
        raise NotImplementedError(
            "A5 Power special-value leaves are expanded, but masked MERGING Duplicate, "
            "bitcast operands and predicate/VLN/VTRC leaves cannot yet execute in VFSim"
        )

    dst_mem = tensor_value(dst, builder=builder)
    base_mem = tensor_value(data_inputs[0], builder=builder) if scalar_side != "base" else None
    exp_mem = tensor_value(data_inputs[-1], builder=builder) if scalar_side != "exponent" else None
    active = mask_value(calc_dtype, "mask", builder=builder)
    sreg = scalar_value("cal_count", value=count, builder=builder)
    base = reg_value(calc_dtype, "base", builder=builder)
    exponent = reg_value(calc_dtype, "exponent", builder=builder)
    result = reg_value(calc_dtype, "result", builder=builder)
    r10 = reg_value(DType.INT32, "r10", builder=builder)
    r12 = reg_value(DType.INT32, "r12", builder=builder)
    two = reg_value(DType.FP32, "two", builder=builder)

    def broadcast(dst, scalar, broadcast_dtype):
        if dtype not in {DType.FP16, DType.FP32}:
            return lower_reg_duplicate(dst, scalar, None, broadcast_dtype, source_kind="Scalar")
        return VfInstEntity(VInst.VBR.mnemonic, src=[value.value_id for value in [scalar]], dst=[value.value_id for value in [dst]], attrs={
            "source_api": "Reg::Duplicate", "source_op": "VBR",
            "form": "b32" if broadcast_dtype is DType.INT32 else "fp32",
        })

    prefix = [
        broadcast(
            r10, scalar_value("r10_coeff", dtype=DType.INT32, value=0x7f800000, builder=builder),
            DType.INT32,
        ),
        broadcast(
            r12, scalar_value("r12_coeff", dtype=DType.INT32, value=0x7fffffff, builder=builder),
            DType.INT32,
        ),
        broadcast(
            two, scalar_value("minus_two", dtype=DType.FP32, value=-2.0, builder=builder),
            DType.FP32,
        ),
    ]
    if scalar_side == "base":
        prefix.append(broadcast(
            base, scalar_value("base_scalar", dtype=calc_dtype, value=scalar_arg, builder=builder),
            calc_dtype,
        ))
    elif scalar_side == "exponent":
        prefix.append(broadcast(
            exponent, scalar_value("exp_scalar", dtype=calc_dtype, value=scalar_arg, builder=builder),
            calc_dtype,
        ))

    loop = [lower_reg_update_mask(active, sreg, calc_dtype)]
    if base_mem is not None:
        if dtype is DType.FP16:
            base_t = reg_value(dtype, "base_t", builder=builder)
            loop.extend([
                lower_reg_load_align(base_t, base_mem, load_dist="DIST_UNPACK_B16"),
                lower_reg_cast(base, base_t, active, DType.FP16, DType.FP32),
            ])
        else:
            loop.append(lower_reg_load_align(base, base_mem))
    if exp_mem is not None:
        if dtype is DType.FP16:
            exp_t = reg_value(dtype, "exp_t", builder=builder)
            loop.extend([
                lower_reg_load_align(exp_t, exp_mem, load_dist="DIST_UNPACK_B16"),
                lower_reg_cast(exponent, exp_t, active, DType.FP16, DType.FP32),
            ])
        else:
            loop.append(lower_reg_load_align(exponent, exp_mem))

    if dtype in {DType.FP16, DType.FP32}:
        tmp = reg_value(DType.FP32, "abs_log_base", builder=builder)
        loop.extend([
            lower_reg_abs(tmp, base, active, DType.FP32),
            lower_reg_ln(tmp, tmp, active, DType.FP32),
            lower_reg_mul(result, exponent, tmp, active, DType.FP32),
            lower_reg_exp(result, result, active, DType.FP32),
            *power_special_cases(result, base, exponent, r10, r12, two, active, builder=builder),
        ])
        source_impl = {
            None: "PowFIntrinsicTensorTensorImpl",
            "exponent": "PowFIntrinsicTensorScalarImpl",
            "base": "PowFIntrinsicScalarTensorImpl",
        }[scalar_side]
        terminal = VInst.VEXP
    else:
        loop.append(lower_source_instruction(
            "Power", "GetPowICompute", src=[base, exponent, active], dst=[result],
            reason="integer_power_bit_loop_requires_shift_and_mask_reg_isa_support",
        ))
        source_impl = "PowIComputeImpl"
        terminal = VInst.VPLACEHOLDER

    if dtype is DType.FP16:
        dst_t = reg_value(dtype, "dst_t", builder=builder)
        loop.extend([
            lower_reg_cast(dst_t, result, active, DType.FP32, DType.FP16),
            lower_reg_store_align(dst_mem, dst_t, active, store_dist="DIST_PACK_B32"),
        ])
    else:
        loop.append(lower_reg_store_align(dst_mem, result, active))
    # Source advances tensor pointers by one FP32 compute register (64
    # elements), including the half unpack/pack overloads.
    loop_name = f"{source_impl}_repeat"
    for memory in (base_mem, exp_mem, dst_mem):
        if memory is not None:
            memory = builder.update_operand(memory, offsets=tuple([f'{loop_name} * {repeat_stride}']), storage_shape=tuple(list(memory.shape)))
    return evaluate_structured_segment(
        tile_op,
        api_name="Power",
        source_impl=source_impl,
        terminal=terminal,
        dtype=dtype,
        count=count,
        repeat=repeat_times,
        repeat_stride=repeat_stride,
        body=[*prefix, VfLoopEntity(count=repeat_times, unroll=1, body=loop, name=loop_name)],
        config={"algo": algo, "scalar_side": scalar_side},
        builder=builder,
    )


def _lower_a5_power_double_float(
    tile_op: TileOpEntity,
    data_inputs: list[TileEntity],
    dst: TileEntity,
    workspace: TileEntity | None,
    dtype: DType,
    scalar_side: str | None,
    scalar_arg,
    count: int,
    *,
    builder=None,
) -> TileOpLatency:
    """Preserve the four dav_c310 double-float VF calls per workspace chunk."""

    if builder is None:
        builder = VfSegmentBuilder()
    if dtype not in {DType.FP16, DType.BF16, DType.FP32}:
        raise NotImplementedError(
            f"A5 Power DOUBLE_FLOAT_TECH does not support {dtype.name}"
        )
    if workspace is None:
        raise ValueError("A5 Power DOUBLE_FLOAT_TECH requires a shared UB workspace")
    if workspace.buffer_type is not MemLoc.UB or workspace.data_type_str is not DType.UINT8:
        raise ValueError("A5 Power DOUBLE_FLOAT_TECH workspace must be UB uint8")
    workspace_bytes = math.prod(int(dim) for dim in workspace.shape)
    if workspace_bytes < 12:
        raise ValueError("A5 Power DOUBLE_FLOAT_TECH workspace must contain at least 12 bytes")
    chunk_size = math.ceil((workspace_bytes // 12) / 32) * 32
    chunk_count = math.ceil(count / chunk_size)

    base = (
        scalar_value("base_scalar", dtype=dtype, value=scalar_arg, builder=builder)
        if scalar_side == "base"
        else tensor_value(data_inputs[0], builder=builder)
    )
    exponent = (
        scalar_value("exp_scalar", dtype=dtype, value=scalar_arg, builder=builder)
        if scalar_side == "exponent"
        else tensor_value(data_inputs[-1], builder=builder)
    )
    dst_mem = tensor_value(dst, builder=builder)
    tmp_mem = tensor_value(workspace, builder=builder)
    tmp_high = reg_value(DType.FP32, "tmp_high", builder=builder)
    tmp_low = reg_value(DType.FP32, "tmp_low", builder=builder)
    tmp_log = reg_value(DType.FP32, "tmp_log", builder=builder)
    tmp_exp = reg_value(DType.FP32, "tmp_exp", builder=builder)
    body = [
        lower_source_instruction(
            "Power", "ComputePowFBaseLogStepOneImpl",
            src=[base, tmp_mem], dst=[tmp_high, tmp_low, tmp_log],
            reason="double_float_source_vf_not_supported_by_vfsimulator",
        ),
        lower_source_instruction(
            "Power", "ComputePowFBaseLogStepTwoImpl",
            src=[base, tmp_high, tmp_low, tmp_log], dst=[tmp_high, tmp_low],
            reason="double_float_source_vf_not_supported_by_vfsimulator",
        ),
        lower_source_instruction(
            "Power", "ComputePowFExpImpl",
            src=[tmp_high, tmp_low, exponent], dst=[tmp_exp],
            reason="double_float_source_vf_not_supported_by_vfsimulator",
        ),
        lower_source_instruction(
            "Power", "ComputePowFSpecialCaseImpl",
            src=[base, exponent, tmp_exp], dst=[dst_mem],
            reason="double_float_source_vf_not_supported_by_vfsimulator",
        ),
    ]
    source_impl = {
        None: "PowFComputeImplTensorTensor",
        "exponent": "PowFComputeImplTensorScalar",
        "base": "PowFComputeImplScalarTensor",
    }[scalar_side]
    result = evaluate_structured_segment(
        tile_op,
        api_name="Power",
        source_impl=source_impl,
        terminal=VInst.VPLACEHOLDER,
        dtype=dtype,
        count=count,
        repeat=chunk_count * 4,
        repeat_stride=chunk_size,
        body=[VfLoopEntity(count=chunk_count, unroll=1, body=body, name="PowFComputeImpl_chunks")],
        config={
            "algo": "DOUBLE_FLOAT_TECH",
            "scalar_side": scalar_side,
            "workspace_bytes": workspace_bytes,
            "shared_tmp_buffer_size": chunk_size,
            "source_vf_count_per_chunk": 4,
            "structure_only": True,
        },
        builder=builder,
    )
    result.metadata["model_status"] = "structural_vf"
    return result


__all__ = ["ascend_c_api_power"]
