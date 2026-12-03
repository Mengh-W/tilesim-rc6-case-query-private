# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""SparseFlashAttention functional engineering model for the arch35 MLA path."""
from __future__ import annotations

from typing import Any

from core.backend.planning.core_mapping import CoreBinding, MappingContext
from core.common.backend_config import CostModelSelection, CostModelSuite
from core.common.entity import BackendType, DType, OpType
from core.common.op_registry import op_registry
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.sparse_flash_attention.a5.dsl import (
    sparse_flash_attention,
    sparse_flash_attention_empty,
)
from ops.eng.sparse_flash_attention.a5.access_identity import active_query_rows, sparse_physical_rows

_BLOCK_N = 128
_D = 512
_D_ROPE = 64
_LAYOUT_PA = "PA_BSND"
_LEGAL_LAYOUTS = {("BSND", "BSND"), ("BSND", _LAYOUT_PA), ("TND", "TND"), ("TND", _LAYOUT_PA)}


@op_registry.register(OpType.SparseFlashAttention, BackendType.ENG)
class EngSparseFlashAttention(EngineeringOperator):
    """Functional model for the reachable Ascend 950 SparseFlashAttention branches.

    The model covers FP16/BF16, BSND/TND query layouts, continuous/paged KV,
    Split-G, sparse modes 0/3 and optional LSE on non-paged KV.  The four input
    layouts are normalized to a flattened query-token representation inside the
    engineering DSL; the wrapper remains responsible for validating the public
    shapes and preserving their branch-specific semantics.
    """

    costmodel_selection = CostModelSelection(
        suite=CostModelSuite.PLAIN, fallback_suite=CostModelSuite.ASCEND_C_API,
    )

    @property
    def operator_dsl(self):
        shape = self._shape_values()
        if shape["selected_k"] == 0 or shape["q_items"] == 0:
            return sparse_flash_attention_empty
        return sparse_flash_attention

    @property
    def core_mapping(self):
        shape = self._shape_values()
        g_parts = shape["g_parts"]

        def sfa_mapping(ctx: MappingContext) -> CoreBinding:
            index = dict(zip(ctx.index_names, ctx.index))
            q = int(index.get("q", 0))
            gp = int(index.get("gp", 0))
            cv_group = (q * g_parts + gp) % max(1, ctx.cv_group_num)
            if ctx.core_type == "AIV":
                lane = int(index.get("lane", 0)) % max(1, ctx.aiv_lanes_per_group)
                return CoreBinding(cv_group=cv_group, lane=lane)
            return CoreBinding(cv_group=cv_group)

        sfa_mapping.__name__ = "sfa_query_gpart_cv_mapping"
        return sfa_mapping

    def _input_check(self):
        shape = self._shape_values()
        if shape["b"] <= 0 or shape["q_total"] <= 0:
            raise ValueError("SparseFlashAttention query batch/token dimensions must be positive")
        if not 0 <= shape["q_items"] <= shape["q_total"]:
            raise ValueError("actual query lengths must describe between 0 and all query tokens")
        if shape["dtype"] not in {DType.FP16, DType.BF16}:
            raise ValueError("SparseFlashAttention arch35 supports FP16 or BF16 only")
        if shape["n2"] != 1:
            raise ValueError("SparseFlashAttention MLA path requires KV_N/N2 == 1")
        if shape["n1"] % shape["n2"] != 0:
            raise ValueError("Q_N/N1 must be divisible by KV_N/N2")
        if not 1 <= shape["g"] <= 128:
            raise ValueError("SparseFlashAttention arch35 requires 1 <= G <= 128")
        if shape["d"] != _D or shape["d_rope"] != _D_ROPE:
            raise ValueError("SparseFlashAttention arch35 MLA path requires D=512 and D_ROPE=64")
        if shape["selected_k"] < 0 or shape["selected_k"] > shape["sparse_size"]:
            raise ValueError("selected_k must be within [0, sparse_size]")
        if shape["sparse_size"] <= 0:
            raise ValueError("sparse_indices K dimension must be positive")
        if shape["sparse_mode"] not in {0, 3}:
            raise ValueError("SparseFlashAttention supports sparse_mode=0 or sparse_mode=3")
        if shape["sparse_block_size"] != 1:
            raise ValueError("Ascend 950 requires sparse_block_size=1")
        if shape["attention_mode"] != 2:
            raise ValueError("SparseFlashAttention currently supports MLA attention_mode=2 only")
        if shape["flash_decode"] != 0:
            raise ValueError("FLASH_DECODE=1 is not reachable from the current host tiling path")
        if shape["pipe_cap"] <= 0:
            raise ValueError("pipe_cap must be positive")
        if shape["page_attention"]:
            if shape["block_num"] <= 0 or shape["max_blocks"] <= 0:
                raise ValueError("PA cache and block table dimensions must be positive")
            if shape["block_size"] <= 0 or shape["block_size"] > 1024 or shape["block_size"] % 16 != 0:
                raise ValueError("PA block_size must be in [16, 1024] and a multiple of 16")
            if shape["return_lse"]:
                raise ValueError("return_softmax_lse=true is not supported with PA_BSND KV")
        elif shape["kv_tokens"] <= 0:
            raise ValueError("continuous KV storage must contain at least one token")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        shape = self._shape_values()
        inputs = self._input_metadata()
        rows = sparse_physical_rows(shape, inputs)
        active = active_query_rows(shape)
        active_set = set(active)
        kv_tiles = _ceildiv(shape["selected_k"], _BLOCK_N) if shape["selected_k"] else 0
        return {
            "Q_TOTAL": max(1, shape["q_total"]),
            "Q_ITEMS": len(active),
            "ACTIVE_QUERY_ROWS": active,
            "PADDING_QUERY_ROWS": tuple(q for q in range(shape["q_total"]) if q not in active_set),
            "G": shape["g"],
            "G_PARTS": shape["g_parts"],
            "G_TILE": shape["g_tile"],
            "D": shape["d"],
            "D_ROPE": shape["d_rope"],
            "D_KV": shape["d"] + shape["d_rope"],
            "KV_TOKENS": max(1, shape["kv_tokens"]),
            "N2": shape["n2"],
            "BATCHES": max(1, shape["b"]),
            "MAX_BLOCKS": max(1, shape["max_blocks"]),
            "SPARSE_SIZE": max(1, shape["sparse_size"]),
            "SELECTED_K": shape["selected_k"],
            "SEQ_ITEMS": max(1, shape["b"]),
            "BLOCK_N": _BLOCK_N,
            "PIPE_CAP": shape["pipe_cap"],
            "IS_PAGE_ATTENTION": int(shape["page_attention"]),
            "SPARSE_MODE": shape["sparse_mode"],
            "SPARSE_START": shape["sparse_start"],
            "RETURN_LSE": int(shape["return_lse"]),
            "HAS_KV": int(kv_tiles > 0),
            "SINGLE_TILE": int(kv_tiles == 1),
            "MULTI_TILE": int(kv_tiles > 1),
            "NEED_INIT": int(shape["q_items"] < shape["q_total"] or kv_tiles == 0),
            "C_TYPE": shape["dtype"],
            "V_TYPE": DType.FP32,
            "INDEX_TYPE": DType.INT32,
            "IS_FP16": int(shape["dtype"] is DType.FP16),
            "SM_SCALE": shape["scale_value"],
            "WORKSPACE_GROUPS": max(1, self.op_input.aic_core_num // shape["g_parts"]),
            "SPARSE_PHYSICAL_ROWS": rows,
            "SPARSE_ROWS_KNOWN": int(rows is not None),
        }

    def _input_metadata(self):
        if self.op_input.input_dict:
            return self.op_input.input_dict
        candidate = (self.op_input.param.tuning_candidates or [{}])[0]
        return {str(key).lower(): value for key, value in candidate.items()}

    def _shape_values(self) -> dict[str, Any]:
        if self.op_input.input_dict:
            return self._shape_values_from_dict(self.op_input.input_dict)
        return self._shape_values_from_formal()

    def _shape_values_from_dict(self, input_dict: dict[str, Any]) -> dict[str, Any]:
        layout_q = str(input_dict.get("layout_query", "BSND")).upper()
        layout_kv = str(input_dict.get("layout_kv", _LAYOUT_PA)).upper()
        _check_layout_pair(layout_q, layout_kv)
        page_attention = layout_kv == _LAYOUT_PA
        dtype = _dtype(input_dict.get("dtype", "bfloat16"))
        b = int(input_dict.get("b", 1))
        if layout_q == "BSND":
            s1 = int(input_dict["s1"])
            q_total = b * s1
            q_lengths = _lengths(input_dict.get("actual_q_lengths"), b, s1, required=False, name="actual_q_lengths")
            _check_length_bound(q_lengths, s1, "actual_q_lengths")
            q_items = sum(q_lengths)
        else:
            q_total = int(input_dict.get("t1", input_dict.get("s1", 0)))
            q_lengths = _lengths(
                input_dict.get("actual_q_lengths"), b, q_total if b == 1 else None,
                required=b > 1, cumulative=True, name="actual_q_lengths"
            )
            if q_lengths[-1] != q_total:
                raise ValueError("TND actual_q_lengths must be cumulative and end at T1")
            q_items = q_total
        q_batch_lengths = _batch_lengths(q_lengths, cumulative=layout_q == "TND")

        if page_attention:
            block_size = int(input_dict.get("block_size", 256))
            block_num = int(input_dict.get("block_num", 1))
            kv_tokens = block_num * block_size
            max_blocks = int(input_dict.get("max_blocks", block_num))
            actual_kv = _lengths(
                input_dict.get("actual_kv_lengths", input_dict.get("actual_kv_len")),
                b,
                None,
                required=True,
                name="actual_kv_lengths",
            )
            _check_length_bound(actual_kv, max_blocks * block_size, "actual_kv_lengths")
        elif layout_kv == "BSND":
            s2 = int(input_dict.get("s2", input_dict.get("actual_kv_len", 0)))
            block_size, block_num, max_blocks = 1, b, 1
            kv_tokens = b * s2
            actual_kv = _lengths(input_dict.get("actual_kv_lengths"), b, s2, required=False, name="actual_kv_lengths")
            _check_length_bound(actual_kv, s2, "actual_kv_lengths")
        else:
            t2 = int(input_dict.get("t2", input_dict.get("actual_kv_len", 0)))
            block_size, block_num, max_blocks = 1, 1, 1
            kv_tokens = t2
            actual_kv = _lengths(
                input_dict.get("actual_kv_lengths"), b, t2 if b == 1 else None,
                required=b > 1, cumulative=True, name="actual_kv_lengths"
            )
            if actual_kv[-1] != t2:
                raise ValueError("TND actual_kv_lengths must be cumulative and end at T2")

        sparse_size = int(input_dict.get("sparse_size", input_dict.get("k", 2048)))
        sparse_mode = int(input_dict.get("sparse_mode", 0))
        valid_sparse = int(input_dict.get("valid_sparse_count", sparse_size))
        kv_batch_lengths = _batch_lengths(actual_kv, cumulative=layout_kv == "TND")
        max_actual_kv = max(
            (kv_len for q_len, kv_len in zip(q_batch_lengths, kv_batch_lengths) if q_len > 0),
            default=0,
        )
        selected_k = min(max_actual_kv, sparse_size, valid_sparse)
        sparse_start = 0

        n1 = int(input_dict.get("n1", input_dict.get("g", 1)))
        n2 = int(input_dict.get("n2", 1))
        if n2 <= 0:
            raise ValueError("KV_N/N2 must be positive")
        g = n1 // n2
        g_parts = 1 if g <= 64 else 2
        return {
            "layout_q": layout_q,
            "layout_kv": layout_kv,
            "page_attention": page_attention,
            "b": b,
            "q_total": q_total,
            "q_items": q_items,
            "q_batch_lengths": q_batch_lengths,
            "kv_batch_lengths": kv_batch_lengths,
            "n1": n1,
            "n2": n2,
            "g": g,
            "g_parts": g_parts,
            "g_tile": _ceildiv(g, g_parts),
            "d": int(input_dict.get("d", _D)),
            "d_rope": int(input_dict.get("d_rope", _D_ROPE)),
            "block_num": block_num,
            "block_size": block_size,
            "max_blocks": max_blocks,
            "kv_tokens": kv_tokens,
            "sparse_size": sparse_size,
            "selected_k": selected_k,
            "sparse_start": sparse_start,
            "sparse_mode": sparse_mode,
            "sparse_block_size": int(input_dict.get("sparse_block_size", 1)),
            "return_lse": bool(input_dict.get("return_softmax_lse", False)),
            "attention_mode": int(input_dict.get("attention_mode", 2)),
            "flash_decode": int(input_dict.get("flash_decode", 0)),
            "pipe_cap": int(input_dict.get("pipe_cap", 3)),
            "scale_value": float(
                input_dict.get("scale_value", (1.0 / (_D + _D_ROPE)) ** 0.5)
            ),
            "dtype": dtype,
        }

    def _shape_values_from_formal(self) -> dict[str, Any]:
        inputs = self.op_input.input_shapes or []
        outputs = self.op_input.output_shapes or []
        dtypes = self.op_input.input_dtypes or []
        out_dtypes = self.op_input.output_dtypes or []
        if (
            len(inputs) != 9
            or len(dtypes) != 9
            or len(outputs) not in {1, 3}
            or len(out_dtypes) != len(outputs)
        ):
            raise ValueError("SparseFlashAttention expects metadata for 9 inputs and 1 or 3 outputs")
        attrs = self._input_metadata()
        layout_q = str(attrs.get("layout_query", "BSND")).upper()
        layout_kv = str(attrs.get("layout_kv", _LAYOUT_PA)).upper()
        _check_layout_pair(layout_q, layout_kv)
        page_attention = layout_kv == _LAYOUT_PA
        q, key, value, sparse, block_table, actual_q, actual_kv, q_rope, key_rope = inputs
        if key != value:
            raise ValueError("key and value cache shapes must match")

        if layout_q == "BSND":
            if len(q) != 4 or len(q_rope) != 4 or len(sparse) != 4:
                raise ValueError("BSND query/query_rope/sparse_indices must be rank-4")
            b, s1, n1, d = q
            q_total = q_items = b * s1
            if q_rope[:3] != [b, s1, n1] or sparse[:3] != [b, s1, 1]:
                raise ValueError("BSND query/RoPE/sparse dimensions are inconsistent")
            if actual_q != [b]:
                raise ValueError("BSND actual_seq_lengths_query must have shape [B]")
        else:
            if len(q) != 3 or len(q_rope) != 3 or len(sparse) != 3:
                raise ValueError("TND query/query_rope/sparse_indices must be rank-3")
            q_total, n1, d = q
            q_items = q_total
            if len(actual_q) != 1 or actual_q[0] <= 0:
                raise ValueError("TND actual_seq_lengths_query must be a non-empty rank-1 tensor")
            b = actual_q[0]
            if q_rope[:2] != [q_total, n1] or sparse[:2] != [q_total, 1]:
                raise ValueError("TND query/RoPE/sparse dimensions are inconsistent")

        if page_attention:
            if len(key) != 4 or len(key_rope) != 4 or len(block_table) != 2:
                raise ValueError("PA_BSND KV requires rank-4 caches and a rank-2 block_table")
            block_num, block_size, n2, kd = key
            kv_tokens = block_num * block_size
            max_blocks = block_table[1]
            if block_table[0] != b or actual_kv != [b] or key_rope[:3] != key[:3]:
                raise ValueError("PA_BSND requires block_table[B,*] and actual_seq_lengths_kv[B]")
        elif layout_kv == "BSND":
            if len(key) != 4 or len(key_rope) != 4:
                raise ValueError("BSND KV caches must be rank-4")
            kb, s2, n2, kd = key
            if kb != b or key_rope[:3] != key[:3] or actual_kv != [b]:
                raise ValueError("BSND query and KV batch dimensions must match")
            block_num, block_size, max_blocks, kv_tokens = b, 1, 1, b * s2
        else:
            if len(key) != 3 or len(key_rope) != 3:
                raise ValueError("TND KV caches must be rank-3")
            t2, n2, kd = key
            if key_rope[:2] != key[:2] or actual_kv != [b]:
                raise ValueError("TND key/RoPE/actual sequence dimensions are inconsistent")
            block_num, block_size, max_blocks, kv_tokens = 1, 1, 1, t2

        if kd != d or q_rope[-1] != _D_ROPE or key_rope[-1] != _D_ROPE:
            raise ValueError("query/KV/RoPE dimensions are inconsistent")
        # Paged capacity is not an actual sequence length. Packed multi-batch
        # layouts also need cumulative lengths to locate each batch.
        q_lengths = _lengths(
            attrs.get("actual_q_lengths"),
            b,
            q[1] if layout_q == "BSND" else (q_total if b == 1 else None),
            required=layout_q == "TND" and b > 1,
            cumulative=layout_q == "TND",
            name="actual_q_lengths",
        )
        kv_lengths = _lengths(
            attrs.get("actual_kv_lengths"),
            b,
            key[1] if layout_kv == "BSND" else (kv_tokens if layout_kv == "TND" and b == 1 else None),
            required=page_attention or (layout_kv == "TND" and b > 1),
            cumulative=layout_kv == "TND",
            name="actual_kv_lengths",
        )
        if layout_q == "BSND":
            _check_length_bound(q_lengths, q[1], "actual_q_lengths")
            q_items = sum(q_lengths)
        elif q_lengths[-1] != q_total:
            raise ValueError("TND actual_q_lengths must be cumulative and end at T1")
        if layout_kv == "BSND":
            _check_length_bound(kv_lengths, key[1], "actual_kv_lengths")
        elif page_attention:
            _check_length_bound(kv_lengths, max_blocks * block_size, "actual_kv_lengths")
        elif kv_lengths[-1] != kv_tokens:
            raise ValueError("TND actual_kv_lengths must be cumulative and end at T2")
        sparse_size = sparse[-1]
        selected_k = min(int(attrs.get("valid_sparse_count", sparse_size)), sparse_size)
        q_batch_lengths = _batch_lengths(q_lengths, cumulative=layout_q == "TND")
        kv_batch_lengths = _batch_lengths(kv_lengths, cumulative=layout_kv == "TND")
        max_actual_kv = max(
            (length for q_length, length in zip(q_batch_lengths, kv_batch_lengths)
             if q_length > 0), default=0,
        )
        selected_k = min(selected_k, max_actual_kv)
        return_lse = bool(attrs.get("return_softmax_lse", len(outputs) == 3))
        expected_out = q
        if outputs[0] != expected_out:
            raise ValueError("attention output shape must match query")
        if return_lse:
            expected_lse = [b, n2, q[1], n1 // n2] if layout_q == "BSND" else [n2, q_total, n1 // n2]
            if len(outputs) != 3 or outputs[1:] != [expected_lse, expected_lse]:
                raise ValueError("softmax max/sum output shapes do not match the selected layout")
        if dtypes[0] not in {DType.FP16, DType.BF16}:
            raise ValueError("query dtype must be FP16 or BF16")
        if any(dtypes[index] is not dtypes[0] for index in (1, 2, 7, 8)):
            raise ValueError("query/KV/RoPE dtypes must match")
        if any(dtypes[index] is not DType.INT32 for index in (3, 4, 5, 6)):
            raise ValueError("indices, block table and actual lengths must be INT32")
        if out_dtypes[0] is not dtypes[0] or (return_lse and out_dtypes[1:] != [DType.FP32, DType.FP32]):
            raise ValueError("attention output must match input dtype and LSE outputs must be FP32")
        if n2 <= 0:
            raise ValueError("KV_N/N2 must be positive")
        g = n1 // n2
        g_parts = 1 if g <= 64 else 2
        return {
            "layout_q": layout_q,
            "layout_kv": layout_kv,
            "page_attention": page_attention,
            "b": b,
            "q_total": q_total,
            "q_items": q_items,
            "q_batch_lengths": _batch_lengths(q_lengths, cumulative=layout_q == "TND"),
            "kv_batch_lengths": _batch_lengths(
                kv_lengths, cumulative=layout_kv == "TND"
            ),
            "n1": n1,
            "n2": n2,
            "g": g,
            "g_parts": g_parts,
            "g_tile": _ceildiv(g, g_parts),
            "d": d,
            "d_rope": q_rope[-1],
            "block_num": block_num,
            "block_size": block_size,
            "max_blocks": max_blocks,
            "kv_tokens": kv_tokens,
            "sparse_size": sparse_size,
            "selected_k": selected_k,
            "sparse_start": int(attrs.get("causal_sparse_start", 0)),
            "sparse_mode": int(attrs.get("sparse_mode", 0)),
            "sparse_block_size": int(attrs.get("sparse_block_size", 1)),
            "return_lse": return_lse,
            "attention_mode": int(attrs.get("attention_mode", 2)),
            "flash_decode": int(attrs.get("flash_decode", 0)),
            "pipe_cap": int(attrs.get("pipe_cap", 3)),
            "scale_value": float(
                attrs.get("scale_value", (1.0 / (d + q_rope[-1])) ** 0.5)
            ),
            "dtype": dtypes[0],
        }


def _check_layout_pair(layout_q: str, layout_kv: str) -> None:
    if (layout_q, layout_kv) not in _LEGAL_LAYOUTS:
        raise ValueError(
            "legal layout pairs are BSND+BSND, BSND+PA_BSND, TND+TND and TND+PA_BSND"
        )


def _lengths(
    value: Any,
    batch: int,
    default: int | None,
    *,
    required: bool,
    cumulative: bool = False,
    name: str,
) -> list[int]:
    if value is None:
        if required:
            raise ValueError(f"{name} values are required for this layout")
        return [int(default or 0)] * batch
    if isinstance(value, int):
        if cumulative and batch != 1:
            raise ValueError("cumulative actual sequence lengths must contain one value per batch")
        return [int(value)] * batch
    lengths = [int(item) for item in value]
    if len(lengths) != batch:
        raise ValueError(f"actual sequence lengths must contain {batch} elements")
    if any(item < 0 for item in lengths):
        raise ValueError("actual sequence lengths must be non-negative")
    if cumulative and any(current < previous for previous, current in zip(lengths, lengths[1:])):
        raise ValueError("cumulative actual sequence lengths must be non-decreasing")
    return lengths


def _batch_lengths(lengths: list[int], *, cumulative: bool) -> list[int]:
    if not cumulative:
        return lengths
    previous = 0
    result = []
    for current in lengths:
        result.append(current - previous)
        previous = current
    return result


def _check_length_bound(lengths: list[int], maximum: int, name: str) -> None:
    if maximum < 0 or any(length > maximum for length in lengths):
        raise ValueError(f"{name} entries must not exceed the layout's sequence capacity")


def _ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _dtype(value: Any) -> DType:
    if isinstance(value, DType):
        return value
    return DType.from_str(str(value).upper())
