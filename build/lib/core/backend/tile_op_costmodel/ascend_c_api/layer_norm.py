# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

import math
from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import lower_child
from core.backend.tile_op_costmodel.ascend_c_api._child_api import lower_api_child
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    build_structured_cce_inst,
    evaluate_structured_segment,
    lower_reg_create_mask,
    lower_reg_duplicate,
    lower_source_instruction,
    mask_value,
    reg_value,
    repeat_geometry,
    require_ub_operands,
    tensor_value,
)
from core.backend.tile_op_costmodel.entity import CceInst, TileEntity, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce, tile_op_handler
from core.common.cce_vinst import CceHardEvent, CcePipe
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfLoopEntity
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


def _events(tile_op: TileOpEntity, event: CceHardEvent) -> list[CceInst]:
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        src_pipe, dst_pipe = event.pipes
        attrs = {"src_pipe": src_pipe, "dst_pipe": dst_pipe, "event_id": 0}
    else:
        attrs = {"event": event, "event_id": 0}
    cce_list = list(lower_child(tile_op, TileOpCode.SET_FLAG, attrs=attrs).cce_list)
    cce_list.extend(lower_child(tile_op, TileOpCode.WAIT_FLAG, attrs=attrs).cce_list)
    return cce_list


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


def _barrier(tile_op: TileOpEntity) -> list[CceInst]:
    """处理 `_barrier` 的职责。"""
    return list(lower_child(
        tile_op,
        TileOpCode.PIPE_BARRIER,
        attrs={"pipe": CcePipe.PIPE_V},
    ).cce_list)


def _load_src(
    tile_op: TileOpEntity,
    src: TileEntity,
    dst: TileEntity,
    count: int,
) -> list[CceInst]:
    """加载src相关内容。"""
    if src.data_type_str is DType.FP16:
        cce_list = _api(
            tile_op,
            TileOpCode.CAST,
            inputs=[src],
            outputs=[dst],
            attrs={"count": count, "round_mode": "CAST_NONE"},
        )
    else:
        cce_list = _api(
            tile_op,
            TileOpCode.DATA_COPY,
            inputs=[src],
            outputs=[dst],
            attrs={"overload": "count", "count": count},
        )
    cce_list.extend(_barrier(tile_op))
    return cce_list


def _layer_norm_reduce_sum_impl(tile_op: TileOpEntity, *, bs_length: int, h_length: int) -> list[CceInst]:
    """处理 `_layer_norm_reduce_sum_impl` 的职责。"""

    cce_list = []
    cce_list.extend(lower_child(tile_op, TileOpCode.RESET_MASK).cce_list)
    cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_NORM).cce_list)
    whole_h = min(h_length, 64)
    if h_length > 64:
        add_repeat = (h_length >> 6) - 1
        add_tail = h_length & 0x3F
        row_count = bs_length
        if add_tail == 0:
            if add_repeat > 0:
                cce_list.extend(_api(
                    tile_op,
                    TileOpCode.ADD,
                    inputs=[_temp(tile_op, "ln_reduce_src_tail", whole_h), _temp(tile_op, "ln_reduce_dst", whole_h)],
                    outputs=[_temp(tile_op, "ln_reduce_dst", whole_h)],
                    attrs={"count": whole_h, "repeat_time": add_repeat * row_count},
                ))
                cce_list.extend(_barrier(tile_op))
        elif add_repeat > 0:
            cce_list.extend(_api(
                tile_op,
                TileOpCode.ADD,
                inputs=[_temp(tile_op, "ln_reduce_src_mid", whole_h), _temp(tile_op, "ln_reduce_dst", whole_h)],
                outputs=[_temp(tile_op, "ln_reduce_dst", whole_h)],
                attrs={"count": whole_h, "repeat_time": add_repeat * row_count},
            ))
            cce_list.extend(_barrier(tile_op))
            cce_list.extend(_api(
                tile_op,
                TileOpCode.ADD,
                inputs=[_temp(tile_op, "ln_reduce_src_tail", add_tail), _temp(tile_op, "ln_reduce_dst", add_tail)],
                outputs=[_temp(tile_op, "ln_reduce_dst", add_tail)],
                attrs={"count": add_tail, "repeat_time": row_count},
            ))
            cce_list.extend(_barrier(tile_op))
        else:
            cce_list.extend(_api(
                tile_op,
                TileOpCode.ADD,
                inputs=[_temp(tile_op, "ln_reduce_src_tail", add_tail), _temp(tile_op, "ln_reduce_dst", add_tail)],
                outputs=[_temp(tile_op, "ln_reduce_dst", add_tail)],
                attrs={"count": add_tail, "repeat_time": row_count},
            ))
            cce_list.extend(_barrier(tile_op))

    remaining = bs_length
    while remaining >= 255:
        cce_list.extend(_api(
            tile_op,
            TileOpCode.WHOLE_REDUCE_SUM,
            inputs=[_temp(tile_op, "ln_reduce_src", whole_h)],
            outputs=[_temp(tile_op, "ln_reduce_mv", 255)],
            attrs={
                "mask": whole_h,
                "repeat_time": 255,
                "dst_repeat_stride": 1,
                "src_repeat_stride": h_length >> 3,
            },
        ))
        cce_list.extend(_api(
            tile_op,
            TileOpCode.WHOLE_REDUCE_SUM,
            inputs=[_temp(tile_op, "ln_reduce_src", whole_h)],
            outputs=[_temp(tile_op, "ln_reduce_dst", 255 * h_length)],
            attrs={
                "mask": whole_h,
                "repeat_time": 255,
                "dst_repeat_stride": h_length,
                "src_repeat_stride": h_length >> 3,
            },
        ))
        cce_list.extend(_barrier(tile_op))
        remaining -= 255
    if remaining > 0:
        cce_list.extend(_api(
            tile_op,
            TileOpCode.WHOLE_REDUCE_SUM,
            inputs=[_temp(tile_op, "ln_reduce_src", whole_h)],
            outputs=[_temp(tile_op, "ln_reduce_mv", remaining)],
            attrs={
                "mask": whole_h,
                "repeat_time": remaining,
                "dst_repeat_stride": 1,
                "src_repeat_stride": h_length >> 3,
            },
        ))
        cce_list.extend(_api(
            tile_op,
            TileOpCode.WHOLE_REDUCE_SUM,
            inputs=[_temp(tile_op, "ln_reduce_src", whole_h)],
            outputs=[_temp(tile_op, "ln_reduce_dst", remaining * h_length)],
            attrs={
                "mask": whole_h,
                "repeat_time": remaining,
                "dst_repeat_stride": h_length,
                "src_repeat_stride": h_length >> 3,
            },
        ))
        cce_list.extend(_barrier(tile_op))
    cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_COUNT).cce_list)
    return cce_list


@tile_op_handler(TileOpCode.LAYER_NORM, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_layer_norm(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_layer_norm` 的职责。"""
    builder = VfSegmentBuilder()
    if len(tile_op.i_operand) != 4 or len(tile_op.o_operand) != 3:
        raise ValueError("LayerNorm requires x, gamma, beta, workspace and output, mean, rstd")
    src, gamma, beta, workspace = tile_op.i_operand
    output, output_mean, output_rstd = tile_op.o_operand
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        if tile_op.attrs.get("output_mode", "rstd") == "variance":
            return _lower_a5_layer_norm_variance(
                tile_op, src, gamma, beta, workspace, output, output_mean, output_rstd
            ,    builder=builder,
            )
        return _lower_a5_layer_norm_rstd(
            tile_op, src, gamma, beta, workspace, output, output_mean, output_rstd
        ,    builder=builder,
        )
    if src.data_type_str not in {DType.FP16, DType.FP32}:
        raise NotImplementedError("A2/A3 LayerNorm supports FP16/FP32 input")
    a = tile_op.attrs.get("a_length")
    r = tile_op.attrs.get("r_length")
    rwp = tile_op.attrs.get("r_length_with_padding")
    if not all(isinstance(value, int) and value > 0 for value in (a, r, rwp)) or r > rwp:
        raise ValueError("LayerNorm requires positive A/R/RWP and R <= RWP")
    if tile_op.attrs.get("loop_round", 1) != 1:
        raise NotImplementedError(
            "LayerNorm loop_round > 1 requires the complete LayerNormSeparateTiling fields"
        )
    count = a * rwp
    temp_a = _temp(tile_op, "temp_a", count)
    cce_list: list[CceInst] = []

    cce_list.extend(_load_src(tile_op, src, temp_a, count))
    cce_list.extend(_api(
        tile_op,
        TileOpCode.MULS,
        inputs=[temp_a],
        outputs=[temp_a],
        attrs={"count": count, "scalar": 1.0 / r},
    ))
    cce_list.extend(_barrier(tile_op))
    cce_list.extend(_layer_norm_reduce_sum_impl(tile_op, bs_length=a, h_length=rwp))
    cce_list.extend(_events(tile_op, CceHardEvent.V_S))
    if src.data_type_str is DType.FP16:
        cce_list.extend(_barrier(tile_op))
    cce_list.extend(_load_src(tile_op, src, temp_a, count))
    for row in range(a):
        cce_list.extend(_events(tile_op, CceHardEvent.S_V))
        row_tensor = _temp(tile_op, f"temp_a_row_{row}", r)
        cce_list.extend(_api(
            tile_op,
            TileOpCode.ADDS,
            inputs=[row_tensor],
            outputs=[row_tensor],
            attrs={"count": r, "scalar": f"-output_mean[{row}]"},
        ))
    cce_list.extend(_barrier(tile_op))
    cce_list.extend(_api(
        tile_op,
        TileOpCode.MUL,
        inputs=[temp_a, temp_a],
        outputs=[temp_a],
        attrs={"count": count},
    ))
    cce_list.extend(_barrier(tile_op))
    cce_list.extend(_api(
        tile_op,
        TileOpCode.MULS,
        inputs=[temp_a],
        outputs=[temp_a],
        attrs={"count": count, "scalar": 1.0 / r},
    ))
    cce_list.extend(_barrier(tile_op))
    cce_list.extend(_layer_norm_reduce_sum_impl(tile_op, bs_length=a, h_length=rwp))
    cce_list.extend(_barrier(tile_op))

    variance = TileEntity(f"{tile_op.magic}:variance", DType.FP32, MemLoc.UB, [a])
    normalize = TileOpEntity(
        magic=f"{tile_op.magic}:Normalize", opcode=TileOpCode.NORMALIZE,
        i_operand=[output_mean, variance, src, gamma, beta, workspace],
        o_operand=[output, output_rstd], context=tile_op.context,
        attrs={
            "epsilon": tile_op.attrs.get("epsilon"), "a_length": a, "r_length": r,
            "r_length_with_padding": rwp, "is_reuse_source": False,
            "is_no_gamma": tile_op.attrs.get("is_no_gamma", False),
            "is_no_beta": tile_op.attrs.get("is_no_beta", False),
        },
    )
    cce_list.extend(
        tile_op_dispatch_cce(
            normalize,
            TileOpType.ASCEND_C_API,
            version=1,
        ).cce_list
    )
    result = evaluate_cce_latency(tile_op, cce_list)
    result.metadata.update({
        "model_scope": "single-round LayerNormSeparate visible source path",
        "source_gap": (
            "loop_round > 1 requires the complete LayerNormSeparateTiling fields"
        ),
    })
    return result


def _lower_a5_layer_norm_rstd(
    tile_op: TileOpEntity,
    src: TileEntity,
    gamma: TileEntity,
    beta: TileEntity,
    workspace: TileEntity,
    output: TileEntity,
    output_mean: TileEntity,
    output_rstd: TileEntity,
    *,
    builder=None,
) -> TileOpLatency:
    """Lower the dav_c310 ``LayerNormSeparate`` rstd overload.

    CANN 9.1 exposes ComputeMeanVariance64VF and NormalizeVFImpl. The
    measured FP32 R<=64 path expands these bodies; other dtype/shape paths
    retain explicit diagnostics and must not be treated as source-closed.
    """

    if builder is None:
        builder = VfSegmentBuilder()
    dtype = src.data_type_str
    if dtype not in {DType.FP16, DType.FP32} or output.data_type_str is not dtype:
        raise NotImplementedError("A5 LayerNorm rstd overload supports matching FP16/FP32 input/output")
    param_dtypes = {dtype, DType.FP32} if dtype is DType.FP16 else {DType.FP32}
    if gamma.data_type_str not in param_dtypes or beta.data_type_str is not gamma.data_type_str:
        raise NotImplementedError(
            "A5 LayerNorm rstd gamma/beta must be matching FP16/FP32 for FP16 input or FP32 for FP32 input"
        )
    if output_mean.data_type_str is not DType.FP32 or output_rstd.data_type_str is not DType.FP32:
        raise ValueError("A5 LayerNorm rstd mean and rstd outputs must be FP32")
    require_ub_operands(
        [src, gamma, beta, workspace, output, output_mean, output_rstd], "LayerNorm"
    )

    a = tile_op.attrs.get("a_length")
    r = tile_op.attrs.get("r_length")
    rwp = tile_op.attrs.get("r_length_with_padding")
    if not all(isinstance(value, int) and value > 0 for value in (a, r, rwp)) or r > rwp:
        raise ValueError("A5 LayerNorm rstd requires positive A/R/RWP and R <= RWP")
    loop_round = tile_op.attrs.get("loop_round", 1)
    if loop_round != 1:
        raise NotImplementedError(
            "A5 LayerNorm rstd loop_round > 1 requires the complete LayerNormSeparateTiling fields"
        )

    count = a * rwp
    work_shape = workspace.raw_shape or workspace.shape
    work_origin = sum(value * math.prod(work_shape[i + 1:])
                      for i, value in enumerate(workspace.offset or []))
    work_origin_bytes = work_origin * workspace.data_type_str.size
    variance = TileEntity(f"{tile_op.magic}:variance", DType.FP32, MemLoc.UB, [a],
                          raw_magic=workspace.raw_magic if workspace.raw_magic is not None else workspace.magic,
                          start_addr=workspace.start_addr,
                          raw_shape=[math.prod(workspace.raw_shape or workspace.shape) * workspace.data_type_str.size // 4],
                          offset=[work_origin_bytes // 4])
    mean_variance = build_structured_cce_inst(
        api_name="LayerNorm",
        source_impl="ComputeMeanVariance",
        terminal=VInst.VPLACEHOLDER,
        dtype=DType.FP32,
        count=count,
        repeat=loop_round,
        repeat_stride=64,
        body=[
            lower_source_instruction(
                "LayerNorm",
                "ComputeMeanVariance",
                src=[tensor_value(src, builder=builder)],
                dst=[tensor_value(output_mean, builder=builder), tensor_value(variance, builder=builder), tensor_value(output, builder=builder)],
                config={
                    "a_length": a,
                    "r_length": r,
                    "r_length_with_padding": rwp,
                    "loop_round": loop_round,
                },
                reason="complete_dav_c310_Reg_body_is_not_available_in_the_source_library",
            )
        ],
        config={
            "overload": "rstd",
            "a_length": a,
            "r_length": r,
            "r_length_with_padding": rwp,
            "structure_only": True,
        },
        builder=builder,
    )

    source_closed = dtype is DType.FP32 and r <= 64
    if source_closed:
        from ._normalization_vf import mean_variance_64
        mean_variance = mean_variance_64(tile_op, src, output_mean, variance, a, r, rwp, builder=builder)
    if tile_op.context.evaluate_cce and source_closed:
        raise NotImplementedError("A5 LayerNorm expanded mean/variance and Normalize VFs require predicate/fused arithmetic backend support")

    normalize = TileOpEntity(
        magic=f"{tile_op.magic}:Normalize",
        opcode=TileOpCode.NORMALIZE,
        i_operand=[output_mean, variance, src, gamma, beta, workspace],
        o_operand=[output, output_rstd],
        context=tile_op.context,
        attrs={
            "epsilon": tile_op.attrs.get("epsilon", 1e-5),
            "a_length": a,
            "r_length": r,
            "r_length_with_padding": rwp,
            "is_reuse_source": False,
            "is_no_gamma": tile_op.attrs.get("is_no_gamma", False),
            "is_no_beta": tile_op.attrs.get("is_no_beta", False),
        },
    )
    normalize_cce = tile_op_dispatch_cce(
        normalize, TileOpType.ASCEND_C_API, version=1
    ).cce_list
    result = evaluate_cce_latency(tile_op, [mean_variance, *normalize_cce])
    result.metadata.update({
        "model_scope": "dav_c310 LayerNormSeparate rstd dispatcher",
        "source_gap": None if source_closed else "complete dav_c310 ComputeMeanVariance Reg body",
    })
    return result


def _lower_a5_layer_norm_variance(
    tile_op: TileOpEntity,
    src: TileEntity,
    gamma: TileEntity,
    beta: TileEntity,
    workspace: TileEntity,
    output: TileEntity,
    output_mean: TileEntity,
    output_variance: TileEntity,
    *,
    builder=None,
) -> TileOpLatency:
    """Lower the legacy dav_c310 ``LayerNormImplVf`` variance overload."""

    if builder is None:
        builder = VfSegmentBuilder()
    dtype = src.data_type_str
    tensors = [src, gamma, beta, workspace, output, output_mean, output_variance]
    require_ub_operands(tensors, "LayerNorm")
    if dtype not in {DType.FP16, DType.FP32}:
        raise NotImplementedError("A5 LayerNorm variance overload supports FP16/FP32")
    if any(t.data_type_str is not dtype for t in [gamma, beta, output, output_mean, output_variance]):
        raise ValueError("A5 LayerNorm variance overload requires matching tensor dtypes")
    b = tile_op.attrs.get("b_length", 1)
    s = tile_op.attrs.get("s_length", tile_op.attrs.get("a_length"))
    h = tile_op.attrs.get("h_length", tile_op.attrs.get("r_length"))
    if not all(isinstance(value, int) and value > 0 for value in (b, s, h)):
        raise ValueError("A5 LayerNorm variance overload requires positive B/S/H lengths")
    repeat_stride, repeat_times = repeat_geometry(tile_op, h, DType.FP32)
    src_mem, gamma_mem, beta_mem = tensor_value(src, builder=builder), tensor_value(gamma, builder=builder), tensor_value(beta, builder=builder)
    output_mem = tensor_value(output, builder=builder)
    mean_mem, variance_mem = tensor_value(output_mean, builder=builder), tensor_value(output_variance, builder=builder)
    full = mask_value(DType.FP32, "full", builder=builder)
    one = mask_value(DType.FP32, "one", builder=builder)
    mean_reg, variance_reg = reg_value(DType.FP32, "mean", builder=builder), reg_value(DType.FP32, "variance", builder=builder)
    mean_brc, variance_brc = reg_value(DType.FP32, "mean_brc", builder=builder), reg_value(DType.FP32, "variance_brc", builder=builder)
    row = [
        lower_source_instruction(
            "LayerNorm", "CalcHMean", src=[src_mem, full], dst=[mean_reg],
            reason="simd_callee contains dynamic H repeat/tail reduction loops",
            config={"h_length": h, "h_repeats": repeat_times},
        ),
        lower_reg_duplicate(mean_brc, mean_reg, full, DType.FP32, source_kind="RegTensor"),
        lower_source_instruction(
            "LayerNorm", "StoreOutputMean", src=[mean_reg, one], dst=[mean_mem],
            reason="dtype-dependent first-element cast/store helper",
        ),
        lower_source_instruction(
            "LayerNorm", "CalcHVariance", src=[src_mem, mean_brc, full], dst=[variance_reg],
            reason="simd_callee contains dynamic H repeat/tail reduction loops",
            config={"h_length": h, "h_repeats": repeat_times},
        ),
        lower_reg_duplicate(variance_brc, variance_reg, full, DType.FP32, source_kind="RegTensor"),
        lower_source_instruction(
            "LayerNorm", "StoreOutputVariance", src=[variance_reg, one], dst=[variance_mem],
            reason="dtype-dependent first-element cast/store helper",
        ),
        lower_source_instruction(
            "LayerNorm", "CalcHOutPut",
            src=[src_mem, gamma_mem, beta_mem, mean_brc, variance_brc, full],
            dst=[output_mem],
            reason="simd_callee contains sqrt/div and dtype-dependent load/store loops",
            config={"epsilon": tile_op.attrs.get("epsilon", 1e-5), "h_repeats": repeat_times},
        ),
    ]
    return evaluate_structured_segment(
        tile_op,
        api_name="LayerNorm",
        source_impl="LayerNormImplVf",
        terminal=VInst.VPLACEHOLDER,
        dtype=dtype,
        count=b * s * h,
        repeat=b * s,
        repeat_stride=repeat_stride,
        body=[
            lower_reg_create_mask(full, DType.FP32),
            lower_reg_create_mask(one, DType.FP32, pattern="VL1"),
            VfLoopEntity(count=b, unroll=1, body=[
                VfLoopEntity(count=s, unroll=1, body=row, name="s_rows")
            ], name="b_batches"),
        ],
        config={"output_mode": "variance", "b_length": b, "s_length": s, "h_length": h},
        builder=builder,
    )


__all__ = ["ascend_c_api_layer_norm"]
