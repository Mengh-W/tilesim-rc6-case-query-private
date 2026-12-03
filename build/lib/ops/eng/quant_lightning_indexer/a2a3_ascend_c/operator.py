"""Engineering wrapper for Atlas A3 QuantLightningIndexer (arch22)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.arch import ArchName
from core.backend.planning.core_mapping import CoreBinding, MappingContext
from core.common.backend_config import CostModelSelection, CostModelSuite
from core.common.entity import BackendType, DType, OpType
from core.common.op_registry import op_registry
from core.pipeline.basic_operator import OperatorExtraParam
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.quant_lightning_indexer.a2a3_ascend_c.dsl import quant_lightning_indexer
from ops.eng.quant_lightning_indexer.a2a3_ascend_c.tiling import (
    BASE_TOPK,
    HEAD_DIM,
    L0_M_SIZE,
    L0_N_SIZE,
    M_BASE_SIZE,
    S2_BASE_SIZE,
    replay_arch22_tiling,
)


_INT64_MAX = 2**63 - 1
_A3_CMP_RATIOS = {1, 2, 4, 8, 16, 32, 64, 128}


@dataclass
class QuantLightningIndexerExtraParam(OperatorExtraParam):
    layout_query: str = "BSND"
    layout_key: str = "BSND"
    sparse_count: int = 2048
    sparse_mode: int = 3
    pre_tokens: int = _INT64_MAX
    next_tokens: int = _INT64_MAX
    cmp_ratio: int = 1
    query_quant_mode: int = 0
    key_quant_mode: int = 0
    return_value: bool = False
    actual_seq_lengths_query: list[int] | None = None
    actual_seq_lengths_key: list[int] | None = None
    pipe_capacity: int = 2
    metadata_splits_s2: bool = False


@op_registry.register(OpType.QuantLightningIndexer, BackendType.ENG)
class EngQuantLightningIndexer(EngineeringOperator):
    """Source-grounded uniform-length branch of the arch22 A3 implementation."""

    operator_dsl = quant_lightning_indexer
    extra_param_class = QuantLightningIndexerExtraParam
    costmodel_selection = CostModelSelection(
        suite=CostModelSuite.ASCEND_C_API,
        fallback_suite=CostModelSuite.DEFAULT,
    )

    @property
    def tiling(self):
        shape = self._shape_values()
        return replay_arch22_tiling(
            batch=shape["b"],
            query_seq=shape["q_seq"],
            key_seq=shape["key_seq"],
            query_heads=shape["query_heads"],
            available_cv_groups=max(1, self.op_input.aic_core_num),
        )

    @property
    def core_mapping(self):
        shape = self._shape_values()
        groups_per_batch = _ceildiv(shape["q_seq"], self.tiling.s1_base)
        fragments = self.tiling.fragments_per_query_group

        def quant_lightning_indexer_mapping(ctx: MappingContext) -> CoreBinding:
            if len(ctx.index) < 2:
                return CoreBinding()
            b, qg = int(ctx.index[0]), int(ctx.index[1])
            if ctx.task_name == "qli_vec1_topk":
                fragment = int(ctx.index[3])
            elif ctx.task_name == "qli_vec1_ld":
                fragment = 0
            else:
                fragment = int(ctx.index[2])
            cv_group = (b * groups_per_batch + qg) * fragments + fragment
            if ctx.core_type == "AIV":
                lane = int(ctx.index[2]) if ctx.task_name in {"qli_vec1_topk", "qli_vec1_ld"} else 0
                return CoreBinding(cv_group=cv_group, lane=lane)
            return CoreBinding(cv_group=cv_group)

        quant_lightning_indexer_mapping.__name__ = "quant_lightning_indexer_arch22_group_owner"
        return quant_lightning_indexer_mapping

    def _input_check(self):
        shape = self._shape_values()
        if self.op_input.hardware.arch is not ArchName.N910B3:
            raise ValueError("QuantLightningIndexer arch22 model supports Atlas A3/910B3 only")
        if shape["layout_query"] != "BSND" or shape["layout_key"] not in {"BSND", "PA_BSND"}:
            raise ValueError("A3 model requires layout_query=BSND and layout_key=BSND or PA_BSND")
        if shape["query_dtype"] is not DType.INT8 or shape["key_dtype"] is not DType.INT8:
            raise ValueError("A3 query and key must both be INT8")
        if any(dtype is not DType.FP16 for dtype in (
            shape["weights_dtype"], shape["query_scale_dtype"], shape["key_scale_dtype"],
        )):
            raise ValueError("A3 weights/query scale/key scale must all be FP16")
        if shape["query_heads"] != 64 or shape["key_heads"] != 1 or shape["head_dim"] != HEAD_DIM:
            raise ValueError("A3 requires query heads=64, key heads=1, and head dimension=128")
        if shape["query_quant_mode"] != 0 or shape["key_quant_mode"] != 0:
            raise ValueError("A3 supports only per-token-head quant mode 0")
        if shape["sparse_mode"] not in {0, 3}:
            raise ValueError("A3 supports sparse_mode 0 or 3")
        if shape["pre_tokens"] != _INT64_MAX or shape["next_tokens"] != _INT64_MAX:
            raise ValueError("pre_tokens and next_tokens must use INT64_MAX")
        if shape["cmp_ratio"] not in _A3_CMP_RATIOS:
            raise ValueError(f"cmp_ratio must be one of {sorted(_A3_CMP_RATIOS)}")
        if not 1 <= shape["sparse_count"] <= 2048:
            raise ValueError("sparse_count must be in [1, 2048]")
        if shape["return_value"]:
            raise ValueError("A3 currently does not support sparse_values output")
        if shape["metadata_splits_s2"]:
            raise NotImplementedError("metadata S2 splitting requires the cross-core LD branch")
        if len(set(shape["actual_query_lengths"])) != 1 or len(set(shape["actual_key_lengths"])) != 1:
            raise NotImplementedError("non-uniform batch lengths require metadata-exact task replay")
        if shape["q_seq"] % self.tiling.s1_base:
            raise NotImplementedError("query tail groups are not modeled; S1 must be a multiple of s1_base")
        if shape["key_seq"] % 128 or (shape["key_seq"] > S2_BASE_SIZE and shape["key_seq"] % S2_BASE_SIZE):
            raise NotImplementedError(
                "key tail blocks are not modeled; K_SEQ must be a 128 multiple up to 2048, "
                "or a 2048 multiple above 2048"
            )
        if shape["sparse_mode"] == 3:
            first_row_valid_k = max(1, shape["key_seq"] - shape["q_seq"] + 1)
            if _ceildiv(first_row_valid_k, S2_BASE_SIZE) != self.tiling.key_tiles:
                raise NotImplementedError(
                    "causal rows spanning different S2 tile domains require conditional base-block replay"
                )
        if shape["layout_key"] == "PA_BSND":
            if shape["block_size"] % 16 or not 16 <= shape["block_size"] <= 1024:
                raise ValueError("PA block_size must be a 16 multiple in [16, 1024]")
            if shape["max_blocks"] * shape["block_size"] < shape["key_seq"]:
                raise ValueError("block table capacity is smaller than the effective key sequence")
        _validate_output(shape)

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        shape = self._shape_values()
        tiling = self.tiling
        sort_groups = S2_BASE_SIZE // 32
        sort_full_merge_stages = 0
        while sort_groups > 4:
            sort_groups //= 4
            sort_full_merge_stages += 1
        sort_merge_stages = sort_full_merge_stages + (1 if sort_groups > 1 else 0)
        return {
            "B": shape["b"],
            "Q_SEQ": shape["q_seq"],
            "K_SEQ": shape["key_seq"],
            "Q_HEADS": shape["query_heads"],
            "SPARSE_COUNT": shape["sparse_count"],
            "S1_BASE": tiling.s1_base,
            "QUERY_GROUPS_PER_BATCH": _ceildiv(shape["q_seq"], tiling.s1_base),
            "KEY_TILES": tiling.key_tiles,
            "FRAGMENTS_PER_GROUP": tiling.fragments_per_query_group,
            "TILES_PER_FRAGMENT": tiling.key_tiles_per_fragment,
            "LD_ENABLED": int(tiling.needs_ld),
            "MAX_BLOCKS": shape["max_blocks"],
            "BLOCK_SIZE": shape["block_size"],
            "PIPE_CAP": shape["pipe_capacity"],
            "CAUSAL": int(shape["sparse_mode"] == 3),
            "M_BASE": M_BASE_SIZE,
            "S2_BASE": S2_BASE_SIZE,
            "HEAD_DIM": HEAD_DIM,
            "L0_M": L0_M_SIZE,
            "L0_N": L0_N_SIZE,
            "BASE_TOPK": BASE_TOPK,
            "BLOCK_CUBE": 16,
            "SORT_FULL_MERGE_STAGES": sort_full_merge_stages,
            "SORT_FINAL_QUEUES": sort_groups,
            "SORT_NEEDS_COPY": int(sort_merge_stages % 2 == 0),
            "SORT_STAGE0_ENABLED": int(sort_full_merge_stages >= 1),
            "SORT_STAGE1_ENABLED": int(sort_full_merge_stages >= 2),
            "SORT_STAGE0_REPEAT": S2_BASE_SIZE // 128,
            "SORT_STAGE1_REPEAT": S2_BASE_SIZE // 512,
            "SORT_STAGE0_LENGTH": 32,
            "SORT_STAGE1_LENGTH": 128,
        }

    def branch_summary(self) -> dict[str, Any]:
        shape = self._shape_values()
        tiling = self.tiling
        return {
            "branch_id": (
                f"arch22_bsnd_{shape['layout_key'].lower()}_int8_"
                f"sparse{shape['sparse_mode']}_{'ld' if tiling.needs_ld else 'no_ld'}"
            ),
            "launch_topology": "1AIC+2AIV per CV group",
            "s1_base": tiling.s1_base,
            "s2_base": tiling.s2_base,
            "query_groups": tiling.query_groups,
            "key_tiles": tiling.key_tiles,
            "fragments_per_query_group": tiling.fragments_per_query_group,
            "key_tiles_per_fragment": tiling.key_tiles_per_fragment,
            "needs_ld": tiling.needs_ld,
            "active_cv_groups": tiling.active_cv_groups,
            "mm1_workspace_bytes_per_core": tiling.mm1_workspace_bytes_per_core,
            "weight_workspace_bytes_per_core": tiling.weight_workspace_bytes_per_core,
            "metadata_replay": "uniform lengths; even base-block partition; ProcessLD when a group is split",
            "substitutions": [
                "LoadData2D -> generic COPY",
                "INT32 Duplicate/Adds/ArithProgression -> FP32 Duplicate/Adds",
                "CrossCoreSetFlag/WaitFlag -> task pipes",
                "output DataCopyPad -> generic COPY",
            ],
        }

    def _shape_values(self) -> dict[str, Any]:
        if self.op_input.input_dict:
            return _from_input_dict(self.op_input.input_dict)
        return _from_formal_input(self.op_input)


def _from_input_dict(data: dict[str, Any]) -> dict[str, Any]:
    query_shape = list(data.get("query_shape") or [
        int(data["b"]), int(data["s1"]), int(data.get("query_heads", data.get("n1", 64))), HEAD_DIM,
    ])
    if len(query_shape) != 4:
        raise ValueError("query_shape must be [B,S1,N1,D]")
    b, q_seq, query_heads, head_dim = map(int, query_shape)
    actual_q = list(data.get("actual_seq_lengths_query") or [q_seq] * b)
    actual_k = list(data.get("actual_seq_lengths_key") or [int(data.get("s2", 0))] * b)
    if not actual_k or max(actual_k) <= 0:
        raise ValueError("input_dict must provide positive s2 or actual_seq_lengths_key")
    cmp_ratio = int(data.get("cmp_ratio", 1))
    if cmp_ratio <= 0:
        raise ValueError("cmp_ratio must be positive")
    key_seq = max(map(int, actual_k)) // cmp_ratio
    layout_key = str(data.get("layout_key", "BSND")).upper()
    block_size = int(data.get("block_size", 128))
    max_blocks = int(data.get("max_blocks", _ceildiv(key_seq, block_size)))
    default_key_shape = (
        [b, key_seq, 1, HEAD_DIM]
        if layout_key == "BSND"
        else [b * max_blocks, block_size, 1, HEAD_DIM]
    )
    key_shape = list(data.get("key_shape") or default_key_shape)
    if len(key_shape) != 4:
        raise ValueError("key_shape must be rank 4")
    if layout_key == "BSND":
        if [int(key_shape[0]), int(key_shape[1]), int(key_shape[3])] != [b, key_seq, head_dim]:
            raise ValueError("BSND key_shape must be [B,S2,N2,D]")
    elif layout_key == "PA_BSND":
        if int(key_shape[0]) <= 0 or int(key_shape[1]) != block_size or int(key_shape[3]) != head_dim:
            raise ValueError("PA key_shape block_size/head dimension does not match the normalized input")
    else:
        raise ValueError("layout_key must be BSND or PA_BSND")
    key_heads = int(key_shape[2])
    expected_aux_shape = [b, q_seq, query_heads]
    if data.get("weights_shape") is not None and list(data["weights_shape"]) != expected_aux_shape:
        raise ValueError("weights_shape must be [B,S1,N1]")
    if data.get("query_scale_shape") is not None and list(data["query_scale_shape"]) != expected_aux_shape:
        raise ValueError("query_scale_shape must be [B,S1,N1]")
    if any(int(value) % cmp_ratio for value in actual_k):
        raise ValueError("actual_seq_lengths_key values must be divisible by cmp_ratio")
    output_shape = list(data.get("indices_shape") or [b, q_seq, 1, int(data.get("sparse_count", 2048))])
    return {
        "b": b, "q_seq": q_seq, "key_seq": key_seq,
        "query_heads": query_heads, "key_heads": key_heads, "head_dim": head_dim,
        "query_dtype": _dtype(data.get("query_dtype", "INT8")),
        "key_dtype": _dtype(data.get("key_dtype", "INT8")),
        "weights_dtype": _dtype(data.get("weights_dtype", "FP16")),
        "query_scale_dtype": _dtype(data.get("query_scale_dtype", "FP16")),
        "key_scale_dtype": _dtype(data.get("key_scale_dtype", "FP16")),
        "layout_query": str(data.get("layout_query", "BSND")).upper(),
        "layout_key": layout_key,
        "sparse_count": int(data.get("sparse_count", 2048)),
        "sparse_mode": int(data.get("sparse_mode", 3)),
        "pre_tokens": int(data.get("pre_tokens", _INT64_MAX)),
        "next_tokens": int(data.get("next_tokens", _INT64_MAX)),
        "cmp_ratio": cmp_ratio,
        "query_quant_mode": int(data.get("query_quant_mode", 0)),
        "key_quant_mode": int(data.get("key_quant_mode", 0)),
        "return_value": bool(data.get("return_value", False)),
        "actual_query_lengths": list(map(int, actual_q)),
        "actual_key_lengths": [int(value) // cmp_ratio for value in actual_k],
        "block_size": block_size, "max_blocks": max_blocks,
        "output_shape": output_shape,
        "pipe_capacity": int(data.get("pipe_capacity", 2)),
        "metadata_splits_s2": bool(data.get("metadata_splits_s2", False)),
    }


def _from_formal_input(op_input) -> dict[str, Any]:
    if len(op_input.input_shapes or []) != 9 or len(op_input.input_dtypes or []) != 9:
        raise ValueError("formal QuantLightningIndexer requires 9 input shape/dtype slots")
    if len(op_input.output_shapes or []) != 1 or len(op_input.output_dtypes or []) != 1:
        raise ValueError("formal QuantLightningIndexer requires one sparse_indices output")
    if op_input.output_dtypes[0] is not DType.INT32:
        raise ValueError("sparse_indices output dtype must be INT32")
    param = op_input.param or QuantLightningIndexerExtraParam()
    query_shape, key_shape, weights_shape, qscale_shape, kscale_shape = map(list, op_input.input_shapes[:5])
    if len(query_shape) != 4 or len(key_shape) != 4:
        raise ValueError("query and key must both be rank 4")
    b, q_seq, query_heads, head_dim = map(int, query_shape)
    layout_key = str(param.layout_key).upper()
    key_dim = int(key_shape[3])
    if key_dim != head_dim:
        raise ValueError("query/key head dimensions must match")
    if layout_key == "BSND":
        key_batch, stored_key_seq, key_heads, _ = map(int, key_shape)
        if key_batch != b:
            raise ValueError("BSND key must be [B,S2,N2,D]")
        block_size = 128
    elif layout_key == "PA_BSND":
        _, block_size, key_heads, _ = map(int, key_shape)
        stored_key_seq = 0
    else:
        raise ValueError("layout_key must be BSND or PA_BSND")
    if weights_shape != [b, q_seq, query_heads] or qscale_shape != weights_shape:
        raise ValueError("weights and query scale must be [B,S1,N1]")
    if len(kscale_shape) != 3 or kscale_shape[:2] != key_shape[:2] or kscale_shape[2] != key_heads:
        raise ValueError("key scale must match the first three key dimensions")
    actual_q = list(param.actual_seq_lengths_query or [q_seq] * b)
    if layout_key == "PA_BSND" and param.actual_seq_lengths_key is None:
        raise ValueError("PA formal input requires actual_seq_lengths_key values in extra_param")
    cmp_ratio = int(param.cmp_ratio)
    if cmp_ratio <= 0:
        raise ValueError("cmp_ratio must be positive")
    raw_actual_k = list(param.actual_seq_lengths_key or [stored_key_seq * cmp_ratio] * b)
    if any(int(value) % cmp_ratio for value in raw_actual_k):
        raise ValueError("actual_seq_lengths_key values must be divisible by cmp_ratio")
    actual_k = [int(value) // cmp_ratio for value in raw_actual_k]
    key_seq = max(actual_k)
    block_table_shape = list(op_input.input_shapes[7])
    if layout_key == "PA_BSND" and (len(block_table_shape) != 2 or block_table_shape[0] != b):
        raise ValueError("PA block_table must be [B,max_blocks]")
    if list(op_input.input_shapes[8]) not in ([], [1024]):
        raise ValueError("metadata must have shape [1024]")
    for shape, dtype in zip(op_input.input_shapes[5:9], op_input.input_dtypes[5:9]):
        if shape and dtype is not DType.INT32:
            raise ValueError("present actual lengths, block table, and metadata inputs must be INT32")
    max_blocks = int(block_table_shape[1]) if block_table_shape else _ceildiv(key_seq, block_size)
    return {
        "b": b, "q_seq": q_seq, "key_seq": key_seq,
        "query_heads": query_heads, "key_heads": key_heads, "head_dim": head_dim,
        "query_dtype": op_input.input_dtypes[0], "key_dtype": op_input.input_dtypes[1],
        "weights_dtype": op_input.input_dtypes[2], "query_scale_dtype": op_input.input_dtypes[3],
        "key_scale_dtype": op_input.input_dtypes[4],
        "layout_query": str(param.layout_query).upper(), "layout_key": layout_key,
        "sparse_count": int(param.sparse_count), "sparse_mode": int(param.sparse_mode),
        "pre_tokens": int(param.pre_tokens), "next_tokens": int(param.next_tokens),
        "cmp_ratio": cmp_ratio, "query_quant_mode": int(param.query_quant_mode),
        "key_quant_mode": int(param.key_quant_mode), "return_value": bool(param.return_value),
        "actual_query_lengths": list(map(int, actual_q)), "actual_key_lengths": actual_k,
        "block_size": block_size, "max_blocks": max_blocks,
        "output_shape": list(op_input.output_shapes[0]), "pipe_capacity": int(param.pipe_capacity),
        "metadata_splits_s2": bool(param.metadata_splits_s2),
    }


def _validate_output(shape: dict[str, Any]) -> None:
    if len(shape["actual_query_lengths"]) != shape["b"] or len(shape["actual_key_lengths"]) != shape["b"]:
        raise ValueError("actual sequence length lists must contain B entries")
    if any(value <= 0 or value > shape["q_seq"] for value in shape["actual_query_lengths"]):
        raise ValueError("actual query lengths must be in [1,S1]")
    if any(value <= 0 or value > shape["key_seq"] for value in shape["actual_key_lengths"]):
        raise ValueError("effective actual key lengths must be in [1,K_SEQ]")
    expected = [shape["b"], shape["q_seq"], 1, shape["sparse_count"]]
    if shape["output_shape"] != expected:
        raise ValueError(f"sparse_indices shape must be {expected}")


def _dtype(value: Any) -> DType:
    return value if isinstance(value, DType) else DType.from_str(str(value).upper())


def _ceildiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


__all__ = ["EngQuantLightningIndexer", "QuantLightningIndexerExtraParam"]
