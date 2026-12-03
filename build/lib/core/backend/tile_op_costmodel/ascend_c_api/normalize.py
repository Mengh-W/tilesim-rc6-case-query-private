# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

import math

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import lower_child
from core.backend.tile_op_costmodel.ascend_c_api._child_api import lower_api_child
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    evaluate_structured_segment,
    lower_reg_add,
    lower_reg_adds,
    lower_reg_cast,
    lower_reg_create_mask,
    lower_reg_fused_mul_dst_add,
    lower_reg_load_align,
    lower_reg_local_mem_bar,
    lower_reg_mul,
    lower_reg_store_align,
    lower_reg_sub,
    lower_reg_update_mask,
    lower_source_instruction,
    mask_value,
    reg_value,
    repeat_geometry,
    require_ub_operands,
    scalar_value,
    tensor_value,
)
from core.backend.tile_op_costmodel.entity import CceInst, TileEntity, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.cce_vinst import CceHardEvent, CcePipe
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfLoopEntity
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


def _mask(tile_op: TileOpEntity, cce_list: list[CceInst], count: int) -> None:
    """处理 `_mask` 的职责。"""
    cce_list.extend(
        lower_child(
            tile_op,
            TileOpCode.SET_VECTOR_MASK,
            attrs={"cce_args": [0, count]},
        ).cce_list
    )


def _event(tile_op: TileOpEntity, cce_list: list[CceInst], event: CceHardEvent) -> None:
    """处理 `_event` 的职责。"""
    attrs = {"event": event, "event_id": 0}
    cce_list.extend(lower_child(tile_op, TileOpCode.SET_FLAG, attrs=attrs).cce_list)
    cce_list.extend(lower_child(tile_op, TileOpCode.WAIT_FLAG, attrs=attrs).cce_list)


def _temp(tile_op: TileOpEntity, name: str, count: int) -> TileEntity:
    """处理 `_temp` 的职责。"""
    return TileEntity(f"{tile_op.magic}:{name}", DType.FP32, MemLoc.UB, [count])


def _api(
    tile_op: TileOpEntity,
    opcode: TileOpCode,
    *,
    inputs: list[TileEntity],
    outputs: list[TileEntity],
    attrs: dict,
) -> list[CceInst]:
    """处理 `_api` 的职责。"""
    return list(lower_api_child(
        tile_op,
        opcode,
        inputs=inputs,
        outputs=outputs,
        attrs=attrs,
        version=1,
    ))


def _barrier(tile_op: TileOpEntity, cce_list: list[CceInst]) -> None:
    """处理 `_barrier` 的职责。"""
    cce_list.extend(lower_child(
        tile_op,
        TileOpCode.PIPE_BARRIER,
        attrs={"pipe": CcePipe.PIPE_V},
    ).cce_list)


def _mask_attrs(**attrs) -> dict:
    """处理 `_mask_attrs` 的职责。"""
    return {"overload": "mask", "is_set_mask": False, "repeat_time": 1, **attrs}


@tile_op_handler(TileOpCode.NORMALIZE, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_normalize(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_normalize` 的职责。"""
    builder = VfSegmentBuilder()
    if len(tile_op.i_operand) != 6 or len(tile_op.o_operand) != 2:
        raise ValueError("Normalize requires mean, variance, x, gamma, beta, workspace and output, rstd")
    mean, variance, src, gamma, beta, workspace = tile_op.i_operand
    output, output_rstd = tile_op.o_operand
    if src.data_type_str not in {DType.FP16, DType.FP32}:
        raise NotImplementedError("A2/A3 Normalize supports FP16/FP32 input")
    if mean.data_type_str is not DType.FP32 or variance.data_type_str is not DType.FP32:
        raise ValueError("Normalize mean and variance must be FP32")
    if output_rstd.data_type_str is not DType.FP32:
        raise ValueError("Normalize outputRstd must be FP32")
    a = tile_op.attrs.get("a_length")
    r = tile_op.attrs.get("r_length")
    rwp = tile_op.attrs.get("r_length_with_padding")
    if not all(isinstance(value, int) and value > 0 for value in (a, r, rwp)) or r > rwp:
        raise ValueError("Normalize requires positive A/R/RWP and R <= RWP")
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        return _lower_a5_normalize(
            tile_op, mean, variance, src, gamma, beta, workspace, output, output_rstd,
            a=a, r=r, rwp=rwp,
            builder=builder,
        )
    workspace_float_count = math.prod(int(dim) for dim in workspace.shape) * workspace.data_type_str.size // 4
    r2 = 2 * rwp
    if gamma.data_type_str is DType.FP32:
        n = min(a, workspace_float_count // r2)
    elif gamma.data_type_str is DType.FP16:
        n = min(a, (workspace_float_count - r2) // r2)
    else:
        raise NotImplementedError("A2/A3 Normalize gamma/beta must be FP16 or FP32")
    if n <= 0:
        raise ValueError("Normalize workspace is too small for one A-row chunk")

    cce_list: list[CceInst] = []
    # CANN normalize_common_impl.h:GetNormalizeOutputRstd:
    # Adds(variance, epsilon) -> Duplicate(1) -> Sqrt -> Div(1, sqrt).
    rstd_one = _temp(tile_op, "rstd_one", a)
    cce_list.extend(_api(
        tile_op,
        TileOpCode.ADDS,
        inputs=[variance],
        outputs=[output_rstd],
        attrs=_mask_attrs(scalar=tile_op.attrs.get("epsilon", 1e-5), count=a),
    ))
    _barrier(tile_op, cce_list)
    cce_list.extend(_api(
        tile_op,
        TileOpCode.DUPLICATE,
        inputs=[],
        outputs=[rstd_one],
        attrs=_mask_attrs(scalar=1.0, count=a),
    ))
    _barrier(tile_op, cce_list)
    cce_list.extend(_api(
        tile_op,
        TileOpCode.SQRT,
        inputs=[output_rstd],
        outputs=[output_rstd],
        attrs=_mask_attrs(count=a),
    ))
    _barrier(tile_op, cce_list)
    cce_list.extend(_api(
        tile_op,
        TileOpCode.DIV,
        inputs=[rstd_one, output_rstd],
        outputs=[output_rstd],
        attrs=_mask_attrs(count=a),
    ))
    _barrier(tile_op, cce_list)

    gamma_fp32 = gamma
    beta_fp32 = beta
    if gamma.data_type_str is DType.FP16:
        _mask(tile_op, cce_list, r)
        if not tile_op.attrs.get("is_no_gamma", False):
            gamma_fp32 = _temp(tile_op, "gamma_fp32", rwp)
            cce_list.extend(_api(
                tile_op,
                TileOpCode.CAST,
                inputs=[gamma],
                outputs=[gamma_fp32],
                attrs=_mask_attrs(round_mode="CAST_NONE", count=r),
            ))
            _barrier(tile_op, cce_list)
        if not tile_op.attrs.get("is_no_beta", False):
            beta_fp32 = _temp(tile_op, "beta_fp32", rwp)
            cce_list.extend(_api(
                tile_op,
                TileOpCode.CAST,
                inputs=[beta],
                outputs=[beta_fp32],
                attrs=_mask_attrs(round_mode="CAST_NONE", count=r),
            ))
            _barrier(tile_op, cce_list)

    remaining = a
    row_base = 0
    while remaining:
        rows = min(n, remaining)
        count = rows * rwp
        temp_a = _temp(tile_op, f"temp_a_{row_base}", count)
        temp_b = _temp(tile_op, f"temp_b_{row_base}", count)
        _mask(tile_op, cce_list, count)
        if src.data_type_str is DType.FP32:
            cce_list.extend(_api(
                tile_op,
                TileOpCode.ADDS,
                inputs=[src],
                outputs=[temp_a],
                attrs=_mask_attrs(scalar=0.0),
            ))
        else:
            cce_list.extend(_api(
                tile_op,
                TileOpCode.CAST,
                inputs=[src],
                outputs=[temp_a],
                attrs=_mask_attrs(round_mode="CAST_NONE"),
            ))
        _barrier(tile_op, cce_list)

        _mask(tile_op, cce_list, r)
        _event(tile_op, cce_list, CceHardEvent.V_S)
        for row in range(rows):
            _event(tile_op, cce_list, CceHardEvent.S_V)
            cce_list.extend(_api(
                tile_op,
                TileOpCode.DUPLICATE,
                inputs=[],
                outputs=[temp_b],
                attrs=_mask_attrs(scalar=f"input_mean[{row_base + row}]"),
            ))
        _barrier(tile_op, cce_list)
        _mask(tile_op, cce_list, count)
        cce_list.extend(_api(
            tile_op,
            TileOpCode.SUB,
            inputs=[temp_a, temp_b],
            outputs=[temp_a],
            attrs=_mask_attrs(),
        ))
        _barrier(tile_op, cce_list)

        _mask(tile_op, cce_list, r)
        for row in range(rows):
            _event(tile_op, cce_list, CceHardEvent.S_V)
            cce_list.extend(_api(
                tile_op,
                TileOpCode.DUPLICATE,
                inputs=[],
                outputs=[temp_b],
                attrs=_mask_attrs(scalar=f"output_rstd[{row_base + row}]"),
            ))
        _barrier(tile_op, cce_list)
        _mask(tile_op, cce_list, count)
        cce_list.extend(_api(
            tile_op,
            TileOpCode.MUL,
            inputs=[temp_a, temp_b],
            outputs=[temp_a],
            attrs=_mask_attrs(),
        ))
        _barrier(tile_op, cce_list)

        _mask(tile_op, cce_list, r)
        for row in range(rows):
            row_tensor = _temp(tile_op, f"output_row_{row_base + row}", r)
            if not tile_op.attrs.get("is_no_gamma", False):
                cce_list.extend(_api(
                    tile_op,
                    TileOpCode.MUL,
                    inputs=[row_tensor, gamma_fp32],
                    outputs=[row_tensor],
                    attrs=_mask_attrs(),
                ))
                _barrier(tile_op, cce_list)
            if not tile_op.attrs.get("is_no_beta", False):
                cce_list.extend(_api(
                    tile_op,
                    TileOpCode.ADD,
                    inputs=[row_tensor, beta_fp32],
                    outputs=[row_tensor],
                    attrs=_mask_attrs(),
                ))
                _barrier(tile_op, cce_list)
        _mask(tile_op, cce_list, count)
        if output.data_type_str is DType.FP32:
            cce_list.extend(_api(
                tile_op,
                TileOpCode.ADDS,
                inputs=[temp_a],
                outputs=[output],
                attrs=_mask_attrs(scalar=0.0),
            ))
        else:
            cce_list.extend(_api(
                tile_op,
                TileOpCode.CAST,
                inputs=[temp_a],
                outputs=[output],
                attrs=_mask_attrs(round_mode="CAST_NONE"),
            ))
        _barrier(tile_op, cce_list)
        remaining -= rows
        row_base += rows

    cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_NORM).cce_list)
    cce_list.extend(lower_child(tile_op, TileOpCode.RESET_MASK).cce_list)
    result = evaluate_cce_latency(tile_op, cce_list)
    result.metadata.update({
        "chunk_rows": n,
        "source_reference": "cann_include/highlevel_api/impl/normalization/normalize/normalize_common_impl.h",
    })
    return result


def _lower_a5_normalize(
    tile_op: TileOpEntity,
    mean: TileEntity,
    variance: TileEntity,
    src: TileEntity,
    gamma: TileEntity,
    beta: TileEntity,
    workspace: TileEntity,
    output: TileEntity,
    output_rstd: TileEntity,
    *,
    a: int,
    r: int,
    rwp: int,
    builder=None,
) -> TileOpLatency:
    """Lower the paired-row dav_c310 ``NormalizeVFImpl`` structure."""

    if builder is None:
        builder = VfSegmentBuilder()
    dtype = src.data_type_str
    param_dtype = gamma.data_type_str
    if dtype not in {DType.FP16, DType.FP32} or output.data_type_str is not dtype:
        raise NotImplementedError("A5 Normalize supports matching FP16/FP32 input/output")
    if param_dtype not in {DType.FP16, DType.BF16, DType.FP32} or beta.data_type_str is not param_dtype:
        raise NotImplementedError("A5 Normalize gamma/beta support matching FP16/BF16/FP32")
    require_ub_operands([mean, variance, src, gamma, beta, workspace, output, output_rstd], "Normalize")
    if dtype is DType.FP32 and param_dtype is DType.FP32 and r <= 64 and a % 2 == 0:
        from ._normalization_vf import normalize_64
        return normalize_64(tile_op, mean, variance, src, gamma, beta, output, output_rstd, a, r, rwp, builder=builder)
    repeat_stride, repeat_times = repeat_geometry(tile_op, r, DType.FP32)
    full = mask_value(DType.FP32, "preg_full", builder=builder)
    one = mask_value(DType.FP32, "preg_one", builder=builder)
    active = mask_value(DType.FP32, "preg", builder=builder)
    sreg = scalar_value("r_length", value=r, builder=builder)
    epsilon = scalar_value("epsilon", dtype=DType.FP32, value=tile_op.attrs.get("epsilon", 1e-5), builder=builder)
    mean_mem, variance_mem = tensor_value(mean, builder=builder), tensor_value(variance, builder=builder)
    src_mem, output_mem = tensor_value(src, builder=builder), tensor_value(output, builder=builder)
    gamma_mem, beta_mem = tensor_value(gamma, builder=builder), tensor_value(beta, builder=builder)
    rstd_mem, work_mem = tensor_value(output_rstd, builder=builder), tensor_value(workspace, builder=builder)

    variance_1, variance_2 = reg_value(DType.FP32, "variance_1", builder=builder), reg_value(DType.FP32, "variance_2", builder=builder)
    rstd_1, rstd_2 = reg_value(DType.FP32, "rstd_1", builder=builder), reg_value(DType.FP32, "rstd_2", builder=builder)
    rstd_rows = [
        lower_reg_load_align(variance_1, variance_mem, load_dist="DIST_BRC_B32"),
        lower_reg_load_align(variance_2, variance_mem, load_dist="DIST_BRC_B32"),
        lower_reg_adds(variance_1, variance_1, epsilon, full, DType.FP32),
        lower_reg_adds(variance_2, variance_2, epsilon, full, DType.FP32),
        lower_source_instruction("Normalize", "RsqrtUtil", src=[variance_1, full], dst=[rstd_1],
                    reason="RsqrtUtil expansion is not represented by an independent Reg API lowerer"),
        lower_source_instruction("Normalize", "RsqrtUtil", src=[variance_2, full], dst=[rstd_2],
                    reason="RsqrtUtil expansion is not represented by an independent Reg API lowerer"),
        lower_source_instruction("Normalize", "StoreRstd", src=[rstd_1, one], dst=[rstd_mem],
                    reason="consumer of structurally modeled RsqrtUtil output"),
        lower_source_instruction("Normalize", "StoreRstd", src=[rstd_2, one], dst=[rstd_mem],
                    reason="consumer of structurally modeled RsqrtUtil output"),
    ]

    mean_1, mean_2 = reg_value(DType.FP32, "mean_1", builder=builder), reg_value(DType.FP32, "mean_2", builder=builder)
    input_1, input_2 = reg_value(DType.FP32, "input_1", builder=builder), reg_value(DType.FP32, "input_2", builder=builder)
    gamma_reg, beta_reg = reg_value(DType.FP32, "gamma", builder=builder), reg_value(DType.FP32, "beta", builder=builder)
    dst_1, dst_2 = reg_value(DType.FP32, "dst_1", builder=builder), reg_value(DType.FP32, "dst_2", builder=builder)
    inner = [lower_reg_update_mask(active, sreg, DType.FP32)]
    inner.extend(_normalize_load(input_1, src_mem, active, dtype, "input_1", builder=builder))
    inner.extend(_normalize_load(input_2, src_mem, active, dtype, "input_2", builder=builder))
    if not bool(tile_op.attrs.get("is_no_gamma", False)):
        inner.extend(_normalize_load(gamma_reg, gamma_mem, active, param_dtype, "gamma", builder=builder))
    if not bool(tile_op.attrs.get("is_no_beta", False)):
        inner.extend(_normalize_load(beta_reg, beta_mem, active, param_dtype, "beta", builder=builder))
    inner.extend([
        lower_reg_sub(dst_1, input_1, mean_1, active, DType.FP32),
        lower_reg_mul(dst_1, dst_1, rstd_1, active, DType.FP32),
        lower_reg_sub(dst_2, input_2, mean_2, active, DType.FP32),
        lower_reg_mul(dst_2, dst_2, rstd_2, active, DType.FP32),
    ])
    if not bool(tile_op.attrs.get("is_no_gamma", False)):
        if not bool(tile_op.attrs.get("is_no_beta", False)):
            inner.extend([
                lower_reg_fused_mul_dst_add(dst_1, gamma_reg, beta_reg, full, DType.FP32),
                lower_reg_fused_mul_dst_add(dst_2, gamma_reg, beta_reg, full, DType.FP32),
            ])
        else:
            inner.extend([
                lower_reg_mul(dst_1, dst_1, gamma_reg, active, DType.FP32),
                lower_reg_mul(dst_2, dst_2, gamma_reg, active, DType.FP32),
            ])
    elif not bool(tile_op.attrs.get("is_no_beta", False)):
        inner.extend([
            lower_reg_add(dst_1, dst_1, beta_reg, active, DType.FP32),
            lower_reg_add(dst_2, dst_2, beta_reg, active, DType.FP32),
        ])
    inner.extend(_normalize_store(output_mem, dst_1, active, dtype, "output_1", builder=builder))
    inner.extend(_normalize_store(output_mem, dst_2, active, dtype, "output_2", builder=builder))
    pair_body = [
        lower_reg_load_align(rstd_1, rstd_mem, load_dist="DIST_BRC_B32"),
        lower_reg_load_align(rstd_2, rstd_mem, load_dist="DIST_BRC_B32"),
        lower_reg_load_align(mean_1, mean_mem, load_dist="DIST_BRC_B32"),
        lower_reg_load_align(mean_2, mean_mem, load_dist="DIST_BRC_B32"),
        VfLoopEntity(count=repeat_times, unroll=1, body=inner, name="r_repeats"),
    ]
    half_a = a // 2
    body = [
        lower_reg_create_mask(full, DType.FP32),
        lower_reg_create_mask(one, DType.FP32, pattern="VL1"),
        VfLoopEntity(count=half_a, unroll=1, body=rstd_rows, name="paired_rstd"),
        lower_reg_local_mem_bar("VEC_STORE", "VEC_LOAD", dependencies=[rstd_mem, work_mem]),
        VfLoopEntity(count=half_a, unroll=1, body=pair_body, name="paired_normalize"),
    ]
    if a % 2:
        body.append(lower_source_instruction(
            "Normalize",
            "NormalizeVFImpl_tail_row",
            src=[mean_mem, variance_mem, src_mem, gamma_mem, beta_mem, full],
            dst=[output_mem, rstd_mem],
            reason="odd-A tail duplicates the paired-row body with tail-specific addresses",
        ))
    return evaluate_structured_segment(
        tile_op,
        api_name="Normalize",
        source_impl="NormalizeVFImpl",
        terminal=VInst.VMUL,
        dtype=dtype,
        count=a * r,
        repeat=max(1, a * repeat_times),
        repeat_stride=repeat_stride,
        body=body,
        config={
            "a_length": a,
            "r_length": r,
            "r_length_with_padding": rwp,
            "paired_rows": half_a,
            "tail_rows": a % 2,
        },
        builder=builder,
    )


def _normalize_load(dst, src, active, dtype, name, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    if dtype is DType.FP32:
        return [lower_reg_load_align(dst, src)]
    packed = reg_value(dtype, f"{name}_packed", builder=builder)
    return [
        lower_reg_load_align(packed, src, load_dist="DIST_UNPACK_B16"),
        lower_reg_cast(dst, packed, active, dtype, DType.FP32),
    ]


def _normalize_store(dst, src, active, dtype, name, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    if dtype is DType.FP32:
        return [lower_reg_store_align(dst, src, active)]
    packed = reg_value(dtype, f"{name}_packed", builder=builder)
    return [
        lower_reg_cast(packed, src, active, DType.FP32, dtype),
        lower_reg_store_align(dst, packed, active, store_dist="DIST_PACK_B32"),
    ]


__all__ = ["ascend_c_api_normalize"]
