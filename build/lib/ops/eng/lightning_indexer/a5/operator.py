# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""LightningIndexer engineering model for A5 (DAV_3510/arch35)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.backend.planning.core_mapping import CoreBinding, MappingContext
from core.common.entity import BackendType, DType, OpType
from core.common.op_registry import op_registry
from core.arch.loader import load_arc_config
from core.pipeline.basic_operator import OperatorExtraParam
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.lightning_indexer.a5.tiling import (
    HEAD_DIM,
    LightningIndexerTiling,
    pipeline_offsets,
    query_group_ranges,
    replay_a5_tiling,
    valid_sparse_count,
)
from ops.eng.lightning_indexer.a5.dsl import lightning_indexer, lightning_indexer_empty


_INT64_MAX = 2**63 - 1
_A5_HEAD_COUNTS = {8, 16, 24, 32, 64}


@dataclass
class LightningIndexerExtraParam(OperatorExtraParam):
    layout_query: str = "BSND"
    layout_key: str = "BSND"
    sparse_count: int = 2048
    sparse_mode: int = 0
    pre_tokens: int = _INT64_MAX
    next_tokens: int = _INT64_MAX
    return_values: bool = False
    actual_seq_lengths_query: list[int] | None = None
    actual_seq_lengths_key: list[int] | None = None
    block_table_shape: list[int] | None = None
    pipe_capacity: int = 2
    model_notes: list[str] = field(default_factory=list)


@op_registry.register(OpType.LightningIndexer, BackendType.ENG)
class EngLightningIndexer(EngineeringOperator):
    """Source-faithful structural/functional A5 model without CAModel fitting."""

    extra_param_class = LightningIndexerExtraParam
    @property
    def operator_dsl(self):
        return getattr(self, "_selected_dsl", lightning_indexer)

    @property
    def tiling(self) -> LightningIndexerTiling:
        shape = self._shape_values()
        arc_config = load_arc_config(self.op_input.target)
        cube_core_num, vec_core_num = self._effective_core_nums(arc_config)
        return replay_a5_tiling(
            batch=shape["b"],
            q_seq=shape["q_seq"],
            key_seq=shape["key_seq"],
            heads=shape["heads"],
            sparse_count=shape["sparse_count"],
            actual_query_lengths=shape["actual_query_lengths"],
            cube_core_num=cube_core_num,
            vec_core_num=vec_core_num,
        )

    @property
    def core_mapping(self):
        shape = self._shape_values()
        arc_config = load_arc_config(self.op_input.target)
        cube_core_num, _ = self._effective_core_nums(arc_config)
        s1_base = self.tiling.s1_base
        groups_per_batch = _ceildiv(shape["q_seq"], s1_base)
        total_groups = shape["b"] * groups_per_batch
        owners = [
            core for core, groups in enumerate(query_group_ranges(total_groups, cube_core_num)) for _ in groups
        ]

        def lightning_indexer_mapping(ctx: MappingContext) -> CoreBinding:
            if len(ctx.index) < 2:
                return CoreBinding()
            b = int(ctx.index[0])
            if ctx.task_name == "li_vector_topk":
                row = int(ctx.index[1])
                qg = row // s1_base
                group_rows = min(s1_base, shape["q_seq"] - qg * s1_base)
                lane = (row % s1_base) // _ceildiv(group_rows, 2)
            else:
                qg = int(ctx.index[1])
                lane = int(ctx.index[-1]) if ctx.core_type == "AIV" else 0
            logical = b * groups_per_batch + qg
            cv_group = owners[logical]
            if ctx.core_type == "AIV":
                return CoreBinding(cv_group=cv_group, lane=lane)
            return CoreBinding(cv_group=cv_group)

        lightning_indexer_mapping.__name__ = "lightning_indexer_arch35_split_core"
        return lightning_indexer_mapping

    def _effective_core_nums(self, arc_config=None) -> tuple[int, int]:
        arc_config = arc_config or load_arc_config(self.op_input.target)
        cube_core_num = int(self.op_input.aic_core_num or arc_config.core_config.cube_core_num)
        vec_core_num = int(self.op_input.aiv_core_num or arc_config.core_config.vec_core_num)
        if cube_core_num <= 0 or vec_core_num <= 0:
            raise ValueError("AIC and AIV core counts must be positive")
        return cube_core_num, vec_core_num

    def _input_check(self):
        shape = self._shape_values()
        if shape["layout_query"] not in {"BSND", "TND"}:
            raise ValueError("layout_query must be BSND or TND")
        if shape["layout_key"] not in {"BSND", "TND", "PA_BSND"}:
            raise ValueError("layout_key must be BSND, TND or PA_BSND")
        if shape["layout_key"] != "PA_BSND" and shape["layout_query"] != shape["layout_key"]:
            raise ValueError("non-PA query/key layouts must match")
        if shape["query_dtype"] not in {DType.FP16, DType.BF16}:
            raise ValueError("A5 query/key dtype must be FP16 or BF16")
        if shape["query_dtype"] != shape["key_dtype"] or shape["query_dtype"] != shape["weights_dtype"]:
            raise ValueError("A5 requires query, key and weights to use the same dtype")
        if shape["heads"] not in _A5_HEAD_COUNTS:
            raise ValueError(f"A5 query head count must be one of {sorted(_A5_HEAD_COUNTS)}")
        if shape["key_heads"] != 1 or shape["head_dim"] != HEAD_DIM:
            raise ValueError("A5 requires key head count 1 and head dimension 128")
        if not valid_sparse_count(shape["sparse_count"]):
            raise ValueError("sparse_count must be 1..2048 or a 1024 multiple in 3072..8192")
        if shape["sparse_mode"] not in {0, 3}:
            raise ValueError("A5 sparse_mode must be 0 or 3")
        if shape["pre_tokens"] != _INT64_MAX or shape["next_tokens"] != _INT64_MAX:
            raise ValueError("A5 requires pre_tokens and next_tokens to be INT64_MAX")
        if shape["is_page"] and shape["return_values"]:
            raise ValueError("return_values=True is not reachable for PA_BSND")
        if shape["b"] <= 0 or shape["q_seq"] <= 0 or shape["key_seq"] <= 0:
            raise ValueError("A5 input shapes must be non-empty")
        _validate_actual_lengths(shape)
        _validate_public_output_shapes(self.op_input, shape)

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        shape = self._shape_values()
        tiling = self.tiling
        max_blocks = max(1, shape["max_blocks"])
        valid_key_max = max(shape["actual_key_lengths"])
        self._selected_dsl = (
            lightning_indexer_empty
            if max(shape["actual_query_lengths"]) == 0 or valid_key_max == 0
            else lightning_indexer
        )
        single_pass_limit = (
            tiling.sparse_count_align
            if shape["sparse_count"] > tiling.trunk_len
            else tiling.trunk_len
        )
        return {
            "B": shape["b"],
            "Q_SEQ": shape["q_seq"],
            "K_SEQ": shape["key_seq"],
            "K_SEQ_ALIGN": _ceildiv(shape["key_seq"], 128) * 128,
            "G": shape["heads"],
            "Q_TYPE": shape["query_dtype"],
            "W_TYPE": shape["weights_dtype"],
            # dtype symbols are DType enums, not strings. Keep instruction
            # selection explicit; query/key/weights share a validated dtype.
            "IS_FP16": int(shape["query_dtype"] == DType.FP16),
            "S1_BASE": tiling.s1_base,
            "M_BASE": tiling.m_base,
            "SPARSE_COUNT": shape["sparse_count"],
            "SPARSE_ALIGN": tiling.sparse_count_align,
            "QUERY_GROUPS_PER_BATCH": _ceildiv(shape["q_seq"], tiling.s1_base),
            "KEY_TILES": tiling.key_tiles,
            "TRUNK_LEN": tiling.trunk_len,
            "SINGLE_PASS_LIMIT": single_pass_limit,
            "LARGE_K": int(shape["sparse_count"] > tiling.trunk_len),
            "RETURN_VALUES": int(shape["return_values"]),
            "IS_PAGE": int(shape["is_page"]),
            "CAUSAL": int(shape["sparse_mode"] == 3),
            "SPLIT_M": int(tiling.split_m),
            "MAX_BLOCKS": max_blocks,
            "BLOCK_SIZE": max(1, shape["block_size"]),
            **pipeline_offsets(
                tiling, shape["b"], shape["q_seq"], shape["key_seq"], shape["heads"], shape["sparse_mode"] == 3
            ),
        }

    def branch_summary(self) -> dict[str, Any]:
        shape = self._shape_values()
        tiling = self.tiling
        empty = max(shape["actual_query_lengths"]) == 0 or max(shape["actual_key_lengths"]) == 0
        branch_id = "_".join(
            (
                shape["layout_query"].lower(),
                shape["layout_key"].lower(),
                shape["query_dtype"].desc.lower(),
                f"sm{shape['sparse_mode']}",
                "empty" if empty else ("splitm" if tiling.split_m else "main"),
                f"trunk{tiling.trunk_len}",
                "values" if shape["return_values"] else "indices",
            )
        )
        arc_config = load_arc_config(self.op_input.target)
        cube_core_num, vec_core_num = self._effective_core_nums(arc_config)
        return {
            "branch_id": branch_id,
            "arch": arc_config.spec_name,
            "layout_pair": (shape["layout_query"], shape["layout_key"]),
            "dtype": shape["query_dtype"].desc,
            "sparse_mode": shape["sparse_mode"],
            "return_values": shape["return_values"],
            "s1_base": tiling.s1_base,
            "m_base": tiling.m_base,
            "split_m": tiling.split_m,
            "trunk_len": tiling.trunk_len,
            "single_pass_limit": (
                tiling.sparse_count_align
                if shape["sparse_count"] > tiling.trunk_len
                else tiling.trunk_len
            ),
            "active_cv_groups": tiling.active_cv_groups,
            "launch_topology": _format_launch_topology(cube_core_num, vec_core_num),
            "workspace_payload_bytes": tiling.workspace_payload_bytes,
            "runtime_length_model": "exact for uniform batches; shape-envelope for non-uniform actual lengths",
        }

    def _shape_values(self) -> dict[str, Any]:
        if self.op_input.input_dict:
            return _from_input_dict(self.op_input.input_dict)
        return _from_formal_input(self.op_input)


def _from_input_dict(data: dict[str, Any]) -> dict[str, Any]:
    p = data
    layout_query = str(p.get("layout_query", "BSND")).upper()
    layout_key = str(p.get("layout_key", "BSND")).upper()
    query_shape = _shape(p, "query_shape")
    key_shape = _shape(p, "key_shape")
    weights_shape = _shape(p, "weights_shape")
    return _normalize(
        query_shape=query_shape,
        key_shape=key_shape,
        weights_shape=weights_shape,
        query_dtype=_dtype(p.get("query_dtype", p.get("dtype", "FP16"))),
        key_dtype=_dtype(p.get("key_dtype", p.get("dtype", "FP16"))),
        weights_dtype=_dtype(p.get("weights_dtype", p.get("dtype", "FP16"))),
        layout_query=layout_query,
        layout_key=layout_key,
        sparse_count=int(p.get("sparse_count", 2048)),
        sparse_mode=int(p.get("sparse_mode", 0)),
        pre_tokens=int(p.get("pre_tokens", _INT64_MAX)),
        next_tokens=int(p.get("next_tokens", _INT64_MAX)),
        return_values=bool(p.get("return_values", False)),
        actual_q=p.get("actual_seq_lengths_query"),
        actual_k=p.get("actual_seq_lengths_key"),
        block_table_shape=p.get("block_table_shape"),
        output_shapes=(p.get("indices_shape"), p.get("values_shape")),
    )


def _from_formal_input(op_input) -> dict[str, Any]:
    if len(op_input.input_shapes or []) != 6:
        raise ValueError("LightningIndexer formal input requires 6 input shape slots")
    if len(op_input.output_shapes or []) != 2:
        raise ValueError("LightningIndexer formal input requires 2 output shape slots")
    if len(op_input.input_dtypes or []) != 6 or len(op_input.output_dtypes or []) != 2:
        raise ValueError("LightningIndexer formal input requires 6 input and 2 output dtypes")
    param = op_input.param or LightningIndexerExtraParam()
    shape = _normalize(
        query_shape=op_input.input_shapes[0],
        key_shape=op_input.input_shapes[1],
        weights_shape=op_input.input_shapes[2],
        query_dtype=op_input.input_dtypes[0],
        key_dtype=op_input.input_dtypes[1],
        weights_dtype=op_input.input_dtypes[2],
        layout_query=str(getattr(param, "layout_query", "BSND")).upper(),
        layout_key=str(getattr(param, "layout_key", "BSND")).upper(),
        sparse_count=int(getattr(param, "sparse_count", 2048)),
        sparse_mode=int(getattr(param, "sparse_mode", 0)),
        pre_tokens=int(getattr(param, "pre_tokens", _INT64_MAX)),
        next_tokens=int(getattr(param, "next_tokens", _INT64_MAX)),
        return_values=bool(getattr(param, "return_values", False)),
        actual_q=getattr(param, "actual_seq_lengths_query", None),
        actual_k=getattr(param, "actual_seq_lengths_key", None),
        block_table_shape=op_input.input_shapes[5] or getattr(param, "block_table_shape", None),
        output_shapes=tuple(op_input.output_shapes),
    )
    _validate_optional_formal_inputs(op_input, shape)
    return shape


def _normalize(**raw) -> dict[str, Any]:
    q_shape, k_shape, w_shape = map(list, (raw["query_shape"], raw["key_shape"], raw["weights_shape"]))
    lq, lk = raw["layout_query"], raw["layout_key"]
    if lq not in {"BSND", "TND"}:
        raise ValueError("layout_query must be BSND or TND")
    if lk not in {"BSND", "TND", "PA_BSND"}:
        raise ValueError("layout_key must be BSND, TND or PA_BSND")
    if lk != "PA_BSND" and lq != lk:
        raise ValueError("non-PA query/key layouts must match")
    if lk != "PA_BSND" and raw["block_table_shape"]:
        raise ValueError("block_table is only reachable for PA_BSND")
    actual_q, actual_k = raw["actual_q"], raw["actual_k"]
    if lq == "BSND":
        if len(q_shape) != 4:
            raise ValueError("BSND query must be rank 4")
        b, q_seq, heads, dim = q_shape
        if w_shape != [b, q_seq, heads]:
            raise ValueError("BSND weights shape must be [B,Q_S,Q_N]")
        q_lengths = list(actual_q) if actual_q is not None else [q_seq] * b
    elif lq == "TND":
        if len(q_shape) != 3 or actual_q is None:
            raise ValueError("TND query must be rank 3 and provide prefix actual_seq_lengths_query")
        q_total, heads, dim = q_shape
        if w_shape != [q_total, heads]:
            raise ValueError("TND weights shape must be [Q_T,Q_N]")
        q_prefix = list(actual_q)
        q_lengths = _prefix_to_lengths(q_prefix, "actual_seq_lengths_query")
        b, q_seq = len(q_lengths), max(q_lengths)
        if q_prefix[-1] != q_total:
            raise ValueError("last query prefix length must equal Q_T")
    else:
        b = q_seq = heads = dim = 0
        q_lengths = []

    is_page = lk == "PA_BSND"
    block_size = 1
    max_blocks = 1
    key_heads = 0
    if lk == "BSND":
        if len(k_shape) != 4:
            raise ValueError("BSND key must be rank 4")
        kb, key_seq, key_heads, key_dim = k_shape
        if kb != b:
            raise ValueError("query and key batch sizes must match")
        k_lengths = list(actual_k) if actual_k is not None else [key_seq] * b
    elif lk == "TND":
        if len(k_shape) != 3 or actual_k is None:
            raise ValueError("TND key must be rank 3 and provide prefix actual_seq_lengths_key")
        k_total, key_heads, key_dim = k_shape
        k_prefix = list(actual_k)
        if len(k_prefix) != b:
            raise ValueError("query/key actual length arrays must have the same batch count")
        k_lengths = _prefix_to_lengths(k_prefix, "actual_seq_lengths_key")
        key_seq = max(1, max(k_lengths))
        if k_prefix[-1] != k_total:
            raise ValueError("last key prefix length must equal K_T")
    elif lk == "PA_BSND":
        if len(k_shape) != 4 or actual_k is None:
            raise ValueError("PA_BSND key must be rank 4 and provide actual_seq_lengths_key")
        block_num, block_size, key_heads, key_dim = k_shape
        k_lengths = list(actual_k)
        if len(k_lengths) != b:
            raise ValueError("PA actual_seq_lengths_key length must equal B")
        key_seq = max(1, max(k_lengths))
        table = list(raw["block_table_shape"] or [])
        if len(table) != 2 or table[0] != b:
            raise ValueError("PA_BSND block_table must have shape [B,max_blocks]")
        max_blocks = table[1]
        if max_blocks * block_size < key_seq or block_num <= 0 or block_size <= 0 or block_size > 1024 or block_size % 16:
            raise ValueError("invalid PA block capacity or block_size (must be a 16 multiple <=1024)")
    else:
        key_seq = key_heads = key_dim = 0
        k_lengths = []

    return {
        "b": int(b), "q_seq": int(q_seq), "key_seq": int(key_seq),
        "heads": int(heads), "key_heads": int(key_heads), "head_dim": int(dim),
        "key_dim": int(key_dim), "query_dtype": raw["query_dtype"],
        "key_dtype": raw["key_dtype"], "weights_dtype": raw["weights_dtype"],
        "layout_query": lq, "layout_key": lk, "is_page": is_page,
        "sparse_count": raw["sparse_count"], "sparse_mode": raw["sparse_mode"],
        "pre_tokens": raw["pre_tokens"], "next_tokens": raw["next_tokens"],
        "return_values": raw["return_values"], "actual_query_lengths": q_lengths,
        "actual_key_lengths": k_lengths, "block_size": int(block_size),
        "max_blocks": int(max_blocks), "output_shapes": raw["output_shapes"],
    }


def _validate_actual_lengths(shape: dict[str, Any]) -> None:
    if len(shape["actual_query_lengths"]) != shape["b"] or len(shape["actual_key_lengths"]) != shape["b"]:
        raise ValueError("actual sequence length arrays must have B entries")
    if any(v < 0 or v > shape["q_seq"] for v in shape["actual_query_lengths"]):
        raise ValueError("actual query length is outside the normalized query envelope")
    if any(v < 0 or v > shape["key_seq"] for v in shape["actual_key_lengths"]):
        raise ValueError("actual key length is outside the normalized key envelope")
    if shape["key_dim"] != HEAD_DIM:
        raise ValueError("query and key head dimension must both be 128")


def _validate_public_output_shapes(op_input, shape: dict[str, Any]) -> None:
    indices_shape, values_shape = shape["output_shapes"]
    if indices_shape is None:
        return
    if shape["layout_query"] == "BSND":
        expected = [shape["b"], shape["q_seq"], 1, shape["sparse_count"]]
    else:
        total = sum(shape["actual_query_lengths"])
        expected = [total, 1, shape["sparse_count"]]
    if list(indices_shape) != expected:
        raise ValueError(f"sparse_indices shape must be {expected}")
    if shape["return_values"] and (values_shape is None or list(values_shape) != expected):
        raise ValueError(f"sparse_values shape must be {expected} when return_values=True")
    if not op_input.input_dict:
        if op_input.output_dtypes[0] != DType.INT32:
            raise ValueError("sparse_indices dtype must be INT32")
        if shape["return_values"] and op_input.output_dtypes[1] != shape["query_dtype"]:
            raise ValueError("sparse_values dtype must match query")


def _validate_optional_formal_inputs(op_input, shape: dict[str, Any]) -> None:
    seq_q_shape, seq_k_shape, block_shape = op_input.input_shapes[3:6]
    seq_q_dtype, seq_k_dtype, block_dtype = op_input.input_dtypes[3:6]

    if seq_q_shape and list(seq_q_shape) != [shape["b"]]:
        raise ValueError("actual_seq_lengths_query shape must be [B]")
    if seq_k_shape and list(seq_k_shape) != [shape["b"]]:
        raise ValueError("actual_seq_lengths_key shape must be [B]")
    if seq_q_shape and seq_q_dtype != DType.INT32:
        raise ValueError("actual_seq_lengths_query dtype must be INT32")
    if seq_k_shape and seq_k_dtype != DType.INT32:
        raise ValueError("actual_seq_lengths_key dtype must be INT32")
    if shape["layout_query"] == "TND" and not seq_q_shape:
        raise ValueError("TND requires the actual_seq_lengths_query tensor")
    if shape["layout_key"] in {"TND", "PA_BSND"} and not seq_k_shape:
        raise ValueError(f"{shape['layout_key']} requires the actual_seq_lengths_key tensor")
    if shape["is_page"]:
        if list(block_shape or []) != [shape["b"], shape["max_blocks"]]:
            raise ValueError("PA_BSND block_table formal shape mismatch")
        if block_dtype != DType.INT32:
            raise ValueError("block_table dtype must be INT32")
    elif block_shape:
        raise ValueError("block_table is only reachable for PA_BSND")


def _prefix_to_lengths(values: list[int], name: str) -> list[int]:
    if not values:
        raise ValueError(f"{name} cannot be empty")
    if any(curr < prev for prev, curr in zip([0] + values[:-1], values)):
        raise ValueError(f"{name} must be non-decreasing prefix sums")
    return [curr - prev for prev, curr in zip([0] + values[:-1], values)]


def _shape(data: dict[str, Any], key: str) -> list[int]:
    if key not in data:
        raise ValueError(f"input_dict must contain {key}")
    return list(data[key])


def _dtype(value: Any) -> DType:
    return value if isinstance(value, DType) else DType.from_str(str(value).upper())


def _ceildiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _format_launch_topology(cube_core_num: int, vec_core_num: int) -> str:
    if vec_core_num % cube_core_num == 0:
        return f"{cube_core_num}C{vec_core_num}V (1C{vec_core_num // cube_core_num}V)"
    return f"{cube_core_num}C{vec_core_num}V ({vec_core_num}/{cube_core_num} V/C)"
