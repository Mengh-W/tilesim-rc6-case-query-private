# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Ascend C ``TopK`` lowering for dav_c220 and dav_c310."""

import math

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import resolve_symbolic_int
from core.backend.tile_op_costmodel.ascend_c_api._child_api import lower_api_child
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    build_structured_cce_inst,
    lower_reg_load_align,
    lower_source_instruction,
    reg_value,
    repeat_geometry,
    require_ub_operands,
    tensor_value,
)
from core.backend.tile_op_costmodel.entity import CceInst, TileEntity, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.cce_vinst import CcePipe
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


def _tensor_elements(tensor: TileEntity) -> int:
    return int(math.prod(int(dim) for dim in tensor.shape)) if tensor.shape else 1


def _temp_tensor(
    tile_op: TileOpEntity,
    name: str,
    like: TileEntity,
    *,
    dtype: DType | None = None,
    shape: list[int] | None = None,
) -> TileEntity:
    return TileEntity(
        f"{tile_op.magic}:{name}",
        dtype or like.data_type_str,
        MemLoc.UB,
        list(shape or like.shape),
    )


@tile_op_handler(
    TileOpCode.TOPK,
    TileOpType.ASCEND_C_API,
    version=1,
    arch=ArchFamily.A5,
)
def ascend_c_api_topk(tile_op: TileOpEntity) -> TileOpLatency:
    builder = VfSegmentBuilder()
    if len(tile_op.i_operand) < 2 or len(tile_op.o_operand) < 2:
        raise ValueError("TopK requires value/index inputs and value/index outputs")
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        return _lower_a5_topk(tile_op, builder=builder)
    return _lower_a2_topk(tile_op)


def _shape_attrs(tile_op: TileOpEntity) -> tuple[int, int]:
    inner = tile_op.attrs.get("inner")
    k = tile_op.attrs.get("k", tile_op.attrs.get("n"))
    if isinstance(inner, str):
        inner = resolve_symbolic_int(inner, tile_op.attrs, "TopK inner", lo=1, hi=2**31 - 1)
    if isinstance(k, str):
        k = resolve_symbolic_int(k, tile_op.attrs, "TopK k", lo=1, hi=2**31 - 1)
    if not isinstance(inner, int) or not isinstance(k, int) or inner <= 0 or k <= 0:
        raise ValueError("TopK requires positive integer inner and k/n attrs")
    if k > inner:
        raise ValueError("TopK requires k <= inner")
    return inner, k


def _lower_a2_topk(tile_op: TileOpEntity) -> TileOpLatency:
    src, src_index = tile_op.i_operand[:2]
    dst, dst_index = tile_op.o_operand[:2]
    inner, _ = _shape_attrs(tile_op)
    sort_dst = _temp_tensor(tile_op, "sort_values", dst, shape=list(src.shape))
    sort_idx = _temp_tensor(
        tile_op, "sort_index", dst_index, dtype=DType.INT32, shape=list(src_index.shape)
    )
    cce_list = lower_api_child(
        tile_op,
        TileOpCode.SORT,
        inputs=[src, src_index],
        outputs=[sort_dst, sort_idx],
        attrs={"cal_count": inner},
    )
    cce_list.extend(lower_api_child(
        tile_op, TileOpCode.DATA_COPY_UB2UB, inputs=[sort_dst], outputs=[dst], attrs={}
    ))
    cce_list.extend(lower_api_child(
        tile_op, TileOpCode.DATA_COPY_UB2UB, inputs=[sort_idx], outputs=[dst_index], attrs={}
    ))
    return evaluate_cce_latency(tile_op, cce_list)


def _lower_a5_topk(tile_op: TileOpEntity, *, builder=None) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    if len(tile_op.i_operand) < 4:
        raise ValueError("A5 TopK requires src, src_index, finish, and workspace inputs")
    src, src_index = tile_op.i_operand[:2]
    finish = tile_op.i_operand[2]
    dst, dst_index = tile_op.o_operand[:2]
    workspace = tile_op.i_operand[-1]
    require_ub_operands([src, src_index, finish, workspace, dst, dst_index], "TopK")
    if src.data_type_str is not dst.data_type_str:
        raise ValueError("A5 TopK value dtypes must match")
    if src_index.data_type_str is not DType.INT32 or dst_index.data_type_str is not DType.INT32:
        raise NotImplementedError("A5 TopK currently models int32 indexes")
    mode = tile_op.attrs.get("topk_mode", "TOPK_NORMAL")
    if mode not in {"TOPK_NORMAL", "TOPK_NSMALL"}:
        raise NotImplementedError(f"A5 TopK mode {mode!r} is not modeled")
    inner, k = _shape_attrs(tile_op)
    if inner % 32:
        raise ValueError("A5 TopK inner must be aligned to 32")
    if mode == "TOPK_NORMAL" and inner > 4096:
        raise ValueError("A5 TOPK_NORMAL inner must not exceed 4096")
    if mode == "TOPK_NSMALL" and inner != 32:
        raise ValueError("A5 TOPK_NSMALL requires inner == 32")
    algo = tile_op.attrs.get("algo", "DEFAULT")
    if algo not in {"DEFAULT", "RADIX_SORT", "RADIX_SELECT", "MERGE_SORT"}:
        raise NotImplementedError(f"A5 TopK algorithm {algo!r} is not modeled")
    outer = tile_op.attrs.get("outter", tile_op.attrs.get("outer", _tensor_elements(src) // inner))
    if not isinstance(outer, int) or outer <= 0 or outer * inner > _tensor_elements(src):
        raise ValueError("A5 TopK outer/inner do not fit the source tensor")
    real_count = tile_op.attrs.get("n", inner)
    if not isinstance(real_count, int) or not 0 < real_count <= inner:
        raise ValueError("A5 TopK n must be in (0, inner]")
    dtype = src.data_type_str
    if dtype not in {DType.INT8, DType.UINT8, DType.INT16, DType.FP16, DType.BF16,
                     DType.INT32, DType.FP32, DType.INT64, DType.UINT64}:
        raise NotImplementedError(f"A5 TopK is not modeled for {dtype.name}")
    if algo == "MERGE_SORT" and dtype not in {DType.FP16, DType.FP32}:
        raise ValueError("A5 TopK MERGE_SORT config supports FP16/FP32 only")
    repeat_stride, repeat = repeat_geometry(tile_op, real_count, DType.FP32)
    src_mem, src_idx_mem = tensor_value(src, builder=builder), tensor_value(src_index, builder=builder)
    dst_mem, dst_idx_mem = tensor_value(dst, builder=builder), tensor_value(dst_index, builder=builder)
    work_mem = tensor_value(workspace, builder=builder)
    gathered_values_tensor = TileEntity(
        f"{tile_op.magic}:gathered_values", dtype, MemLoc.UB, [outer, real_count]
    )
    gathered_indices_tensor = TileEntity(
        f"{tile_op.magic}:gathered_indices", DType.INT32, MemLoc.UB, [outer, real_count]
    )
    gathered_values = tensor_value(gathered_values_tensor, builder=builder)
    gathered_indices = tensor_value(gathered_indices_tensor, builder=builder)
    result_values_tensor = dst if mode == "TOPK_NORMAL" else _temp_tensor(
        tile_op, "nsmall_values", dst, shape=list(dst.shape)
    )
    result_indices_tensor = dst_index if mode == "TOPK_NORMAL" else _temp_tensor(
        tile_op, "nsmall_indices", dst_index, dtype=DType.INT32, shape=list(dst_index.shape)
    )
    histogram = tensor_value(TileEntity(
        f"{tile_op.magic}:histogram", DType.INT16, MemLoc.UB, [256]
    ), builder=builder)
    expanded_scope = dtype is DType.FP32 and mode == "TOPK_NORMAL" and outer == 1 and not tile_op.attrs.get("sorted", True)
    if expanded_scope:
        # TopKNormal puts generated indexes before the radix scratch buffer.
        # Histogram storage is reused for gathered indexes after the search.
        aligned = ((real_count + 31) // 32) * 32
        base_bytes = 0 if tile_op.attrs.get("is_init_index", False) else inner * 4
        def workspace_view(name, dtype, byte_offset, elements, vf_dtype):
            value = tensor_value(workspace, dtype, name, builder=builder)
            value = builder.update_operand(value, shape=tuple([elements]), dtype=vf_dtype, offsets=tuple([byte_offset // dtype.size]))
            return value
        if not tile_op.attrs.get("is_init_index", False):
            src_idx_mem = workspace_view("generated_index", DType.INT32, 0, inner, "int32")
        gathered_values = workspace_view("gathered_values", DType.INT32, base_bytes, aligned, "uint32")
        gathered_indices = workspace_view("gathered_indices", DType.INT32, base_bytes + 4*aligned, aligned, "int32")
        histogram = workspace_view("histogram", DType.INT16, base_bytes + 4*aligned, 256, "uint16")
        work_mem = workspace_view("twiddled_values", DType.INT32,
                                  base_bytes + 4*aligned + max(4*aligned,512), aligned, "uint32")
    cce_list: list[CceInst] = []
    if not bool(tile_op.attrs.get("is_init_index", False)):
        cce_list.append(_vf_inst(
            tile_op, "CreateVecIndex", dtype, inner, repeat, repeat_stride,
            [work_mem], [src_idx_mem],
            "source helper is not an exported Reg API VF",
            builder=builder,
        ))
    for row in range(outer):
        is_largest = bool(tile_op.attrs.get("is_largest", True))
        needs_twiddle = (not is_largest) or dtype not in {DType.UINT8, DType.UINT64}
        if needs_twiddle:
            cce_list.append(_vf_inst(
                tile_op,
                "TwiddleInData",
                dtype,
                real_count,
                repeat,
                repeat_stride,
                [src_mem],
                [work_mem],
                "Internal::TwiddleInData is a source helper outside the public Reg API surface",
                config={"row": row, "reverse": not is_largest},
                builder=builder,
            ))
        active_src = work_mem if needs_twiddle else src_mem
        for byte_index in range(dtype.size, 0, -1):
            cce_list.append(_vf_inst(
                tile_op,
                "GenerateAccumulateData",
                dtype,
                real_count,
                repeat,
                repeat_stride,
                [active_src, work_mem],
                [histogram],
                "VF uses Reg::Gather and mask prefix-sum instructions not supported by vfsimulator",
                config={"row": row, "byte_index": byte_index},
                builder=builder,
            ))
            attrs = {
                "src_pipe": CcePipe.PIPE_V,
                "dst_pipe": CcePipe.PIPE_S,
                "event_id": 0,
            }
            cce_list.extend(lower_api_child(
                tile_op, TileOpCode.SET_FLAG, inputs=[], outputs=[], attrs=attrs
            ))
            cce_list.extend(lower_api_child(
                tile_op, TileOpCode.WAIT_FLAG, inputs=[], outputs=[], attrs=attrs
            ))
        cce_list.extend([
            _vf_inst(
                tile_op, "GatherGreaterAndEqualKData", dtype, real_count, repeat, repeat_stride,
                [active_src, histogram], [gathered_values],
                "VF uses AR state, mask count and unaligned stores not fully supported by vfsimulator",
                config={"row": row},
                builder=builder,
            ),
            _vf_inst(
                tile_op, "GatherGreaterAndEqualKIndex", dtype, real_count, repeat, repeat_stride,
                [active_src, src_idx_mem, histogram], [gathered_indices],
                "VF uses AR state, mask count and unaligned stores not fully supported by vfsimulator",
                config={"row": row},
                builder=builder,
            ),
        ])
        if bool(tile_op.attrs.get("sorted", True)):
            sort_work = workspace
            cce_list.extend(lower_api_child(
                tile_op,
                TileOpCode.SORT,
                inputs=[gathered_values_tensor, gathered_indices_tensor, sort_work],
                outputs=[result_values_tensor, result_indices_tensor],
                attrs={"cal_count": k, "sort_type": "RADIX_SORT", "is_descend": True},
            ))
        else:
            cce_list.append(_vf_inst(
                tile_op, "SaveData", dtype, k, repeat, repeat_stride,
                [gathered_values, gathered_indices],
                [tensor_value(result_values_tensor, builder=builder), tensor_value(result_indices_tensor, builder=builder)],
                "unaligned dual-output store is only structurally modeled",
                config={"row": row},
                builder=builder,
            ))
        if needs_twiddle:
            cce_list.append(_vf_inst(
                tile_op,
                "TwiddleOutData",
                dtype,
                k,
                repeat,
                repeat_stride,
                [tensor_value(result_values_tensor, builder=builder)],
                [tensor_value(result_values_tensor, builder=builder)],
                "Internal::TwiddleOutData is a source helper outside the public Reg API surface",
                config={"row": row, "reverse": not is_largest},
                builder=builder,
            ))
    if mode == "TOPK_NSMALL":
        cce_list.append(_vf_inst(
            tile_op,
            "SaveDataUnAlign",
            dtype,
            outer * k,
            repeat,
            repeat_stride,
            [tensor_value(result_values_tensor, builder=builder), tensor_value(result_indices_tensor, builder=builder)],
            [dst_mem, dst_idx_mem],
            "TopKNSmall final dual-output unaligned store is structurally modeled",
            builder=builder,
        ))
    if expanded_scope:
        from ._topk_control import attach_search
        cce_list = attach_search(cce_list, k, histogram, f"{tile_op.magic}:radix", builder=builder)
        if k <= 64 and needs_twiddle:
            from ._topk_vf import fuse_save_twiddle
            cce_list[-2:] = [fuse_save_twiddle(*cce_list[-2:])]
    if expanded_scope and tile_op.context.evaluate_cce:
        raise NotImplementedError("A5 TopK VFs expanded; histogram-search execution guards and unsigned/AR adapter require runtime state")
    result = evaluate_cce_latency(tile_op, cce_list)
    result.metadata.update({
        "source_impl": "TopKRaidxSelect",
        "outer": outer,
        "inner": inner,
        "k": k,
        "topk_mode": mode,
        "algo": algo,
        "source_gap": "radix histogram/gather VFs retain unsupported Reg leaves as placeholders",
        "scalar_control": "explicit LABEL/BRANCH edges, remainK/kthValue feedback and conditional VF scalar bindings" if expanded_scope else None,
    })
    return result


def _vf_inst(
    tile_op: TileOpEntity,
    source_impl: str,
    dtype: DType,
    count: int,
    repeat: int,
    repeat_stride: int,
    inputs,
    outputs,
    reason: str,
    *,
    config: dict | None = None,
    builder=None,
) -> CceInst:
    if builder is None:
        builder = VfSegmentBuilder()
    if dtype is DType.FP32:
        from ._topk_vf import lower_helper
        expanded = lower_helper(source_impl, inputs, outputs, count, config or {}, builder=builder)
        if expanded is not None:
            expanded.vf_entity.attrs["source_api"] = "TopK"
            expanded.vf_entity.attrs.update(config or {})
            return expanded
    loaded = [reg_value(DType[value.dtype.upper()], f'{source_impl}_src_{index}', builder=builder)
              for index, value in enumerate(inputs)]
    body = [
        *(lower_reg_load_align(dst_reg, src_mem) for dst_reg, src_mem in zip(loaded, inputs)),
        lower_source_instruction(
            "TopK", source_impl, src=loaded, dst=list(outputs), reason=reason, config=config
        ),
    ]
    return build_structured_cce_inst(
        api_name="TopK",
        source_impl=source_impl,
        terminal=VInst.VPLACEHOLDER,
        dtype=dtype,
        count=count,
        repeat=repeat,
        repeat_stride=repeat_stride,
        body=body,
        config={"arch": "dav_c310", **(config or {})},
        builder=builder,
    )


__all__ = ["ascend_c_api_topk"]
