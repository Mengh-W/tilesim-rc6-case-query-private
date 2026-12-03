# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import CoreType, DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(
    TileOpCode.LOAD_DATA_WITH_TRANSPOSE, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5]
)
def ascend_c_api_load_data_with_transpose(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_load_data_with_transpose` 的职责。"""
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError("LoadDataWithTranspose requires one source and one destination")
    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    if src.buffer_type is not MemLoc.L1 or dst.buffer_type not in {MemLoc.L0A, MemLoc.L0B}:
        raise ValueError("LoadDataWithTranspose requires L1 -> L0A/L0B")
    if tile_op.attrs.get("params_version") == 2:
        raise NotImplementedError(
            "LoadDataWithTranspose with LoadData2dTransposeParamsV2 is unsupported on dav_c220"
        )

    repeat = tile_op.attrs.get("repeat_time", 1)
    if isinstance(repeat, str):
        repeat = _eval_symbolic(repeat, tile_op.attrs)
    if not isinstance(repeat, int) or isinstance(repeat, bool) or not 1 <= repeat <= 255:
        raise ValueError("LoadDataWithTranspose repeat_time must be an int in [1, 255]")
    dtype = src.data_type_str
    if not isinstance(dtype, DType):
        raise TypeError("LoadDataWithTranspose dtype must be DType")
    # LoadData2DL12L0A/BTransposeCal SupportType sets. int4b_t has no DType
    # equivalent here, so L0B keeps the same non-int4 branch.
    supported = {DType.FP16, DType.BF16, DType.FP32, DType.INT32, DType.INT8, DType.UINT8}
    if dtype not in supported:
        raise NotImplementedError("LoadDataWithTranspose supports fp16/bf16/fp32/int32/int8/uint8 only")

    # One repeat covers one logical 16x16 fractal. Expressing the work as bytes
    # lets the shared L1 bandwidth model price both destination paths without
    # a LoadData-specific cycle intercept.
    byte_count = repeat * 16 * 16 * dtype.size
    cce_list = [
        CceInst(
            VInst.LOAD_CBUF_TO_CA_TRANSPOSE if dst.buffer_type is MemLoc.L0A else VInst.LOAD_CBUF_TO_CB_TRANSPOSE,
            dtype=dtype,
            repeat=repeat,
            args={
                "startIndex": tile_op.attrs.get("start_index", 0),
                "srcStride": tile_op.attrs.get("src_stride", 0),
                "dstGap": tile_op.attrs.get("dst_gap", 0),
                "dstFracGap": tile_op.attrs.get("dst_frac_gap", 0),
                "blockCount": repeat,
                "bytes": byte_count,
                "src_mem": MemLoc.L1,
                "dst_mem": dst.buffer_type,
                "core_type": CoreType.AIC,
                "core_count": tile_op.context.core_num,
            },
        )
    ]
    result = evaluate_cce_latency(tile_op, cce_list)
    result.metadata.update({
        "model_status": "steady_state_bandwidth",
        "unmodeled_boundary": "MTE1 startup/completion intercept has no admitted constant-cycle term",
    })
    return result


def _eval_symbolic(expr: str, attrs: dict) -> int:
    """处理 `_eval_symbolic` 的职责。"""
    env = attrs.get("_eval_env") or {}
    scope = {"__builtins__": {}, "min": min, "max": max, "ceildiv": lambda a, b: -(-a // b)}
    try:
        evaluated = eval(compile(expr, "<ldwt_dim>", "eval"), scope, dict(env))  # noqa: S307
    except Exception as error:
        raise ValueError(
            f"LoadDataWithTranspose repeat_time={expr!r} could not be evaluated; "
            "provide attrs['_eval_env'] or a concrete int"
        ) from error
    return evaluated


__all__ = ["ascend_c_api_load_data_with_transpose"]
