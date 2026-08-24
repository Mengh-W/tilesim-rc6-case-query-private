# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
import math
from dataclasses import dataclass
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.basic_operator import OperatorExtraParam
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator


@dataclass
class SparseAttnSharedkvExtraParam(OperatorExtraParam):
    seqused_kv: list[int] | int | None = None
    seqused_kv_cmp_window: list[int] | int | None = None
    cmp_ratio: int | None = None
    ori_win_left: int | None = None
    ori_win_right: int = 0
    layout_q: str | None = None
    layout_kv: str | None = None
    softmax_scale: float | None = None
    return_softmax_lse: bool = False
    # The Zhanlu converter may merge runtime keyword arguments into extra_param.
    ori_kv: Any = None
    cmp_kv: Any = None
    ori_block_table: Any = None
    cmp_block_table: Any = None
    cmp_sparse_indices: Any = None
    cu_seqlens_q: list[int] | None = None
    sinks: Any = None
    metadata: Any = None

    @classmethod
    def from_dict(cls, data: dict):
        field_names = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in field_names}
        return cls(**filtered)


Q_ROWS, KV_TOKENS, D, data_dtype, out_dtype = T.define_symbol(5)


def sparse_attn_sharedkv(
    q: Tensor(shape=[Q_ROWS, D], dtype=data_dtype, mem_loc=MemLoc.GM),
    kv: Tensor(shape=[KV_TOKENS, D], dtype=data_dtype, mem_loc=MemLoc.GM),
    attention_out: Tensor(shape=[Q_ROWS, D], dtype=out_dtype, mem_loc=MemLoc.GM),
):
    """Theoretical attention flow for SparseAttnSharedkv effective windows."""
    scores = Tensor(shape=[Q_ROWS, KV_TOKENS], dtype=DType.FP32, mem_loc=MemLoc.GM)
    scores_ub = Tensor(shape=[Q_ROWS, KV_TOKENS], dtype=DType.FP32, mem_loc=MemLoc.UB)
    row_reduce = Tensor(shape=[Q_ROWS, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    probs = Tensor(shape=[Q_ROWS, KV_TOKENS], dtype=DType.FP32, mem_loc=MemLoc.UB)
    probs_cast = Tensor(shape=[Q_ROWS, KV_TOKENS], dtype=data_dtype, mem_loc=MemLoc.UB)
    probs_workspace = Tensor(shape=[Q_ROWS, KV_TOKENS], dtype=data_dtype, mem_loc=MemLoc.GM)
    out_acc = Tensor(shape=[Q_ROWS, D], dtype=DType.FP32, mem_loc=MemLoc.GM)
    out_acc_ub = Tensor(shape=[Q_ROWS, D], dtype=DType.FP32, mem_loc=MemLoc.UB)
    out_ub = Tensor(shape=[Q_ROWS, D], dtype=out_dtype, mem_loc=MemLoc.UB)

    T.TensorOp.gemm(scores, q, kv, config={})
    T.TensorOp.null_op(scores_ub, scores)
    T.TensorOp.reduce_max(row_reduce, scores_ub, config={"reduce_axis": 1})
    T.TensorOp.broadcast(probs, row_reduce)
    T.TensorOp.sub(probs, scores_ub, probs)
    T.TensorOp.exp(probs, probs)
    T.TensorOp.reduce_sum(row_reduce, probs, config={"reduce_axis": 1})
    T.TensorOp.broadcast(scores_ub, row_reduce)
    T.TensorOp.div(probs, probs, scores_ub)
    T.TensorOp.cast(probs_cast, probs)
    T.TensorOp.store(probs_cast)
    T.TensorOp.null_op(probs_workspace, probs_cast)
    T.TensorOp.gemm(out_acc, probs_workspace, kv, config={})
    T.TensorOp.null_op(out_acc_ub, out_acc)
    T.TensorOp.cast(out_ub, out_acc_ub)
    T.TensorOp.store(out_ub)


@op_registry.register(OpType.SparseAttnSharedkv, BackendType.THEO)
class TheoSparseAttnSharedkv(TheoreticalOperator):
    operator_dsl = sparse_attn_sharedkv
    extra_param_class = SparseAttnSharedkvExtraParam

    def _input_check(self):
        input_dict = getattr(self.op_input, "input_dict", None)
        if input_dict:
            self._parse_input_dict(input_dict)
            return
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) < 2:
            raise ValueError(f"[TheoOp.{TheoSparseAttnSharedkv.op_name}]: inputs len must be >= 2")
        if len(output_shapes) not in (1, 2):
            raise ValueError(f"[TheoOp.{TheoSparseAttnSharedkv.op_name}]: outputs len must be 1 or 2")
        if len(input_dtypes) != len(input_shapes) or len(output_dtypes) != len(output_shapes):
            raise ValueError(f"[TheoOp.{TheoSparseAttnSharedkv.op_name}]: dtype count mismatch")

        q_shape = input_shapes[0]
        if len(q_shape) not in (3, 4):
            raise ValueError(f"[TheoOp.{TheoSparseAttnSharedkv.op_name}]: q rank must be 3 or 4")
        if output_shapes[0] != q_shape:
            raise ValueError(f"[TheoOp.{TheoSparseAttnSharedkv.op_name}]: attention_out shape must match q")
        if input_dtypes[0] not in (DType.BF16, DType.FP16):
            raise ValueError(f"[TheoOp.{TheoSparseAttnSharedkv.op_name}]: q dtype must be BF16 or FP16")
        if output_dtypes[0] != input_dtypes[0]:
            raise ValueError(f"[TheoOp.{TheoSparseAttnSharedkv.op_name}]: output dtype must match q")

        for idx in (1, 2):
            if idx < len(input_shapes) and input_shapes[idx]:
                if input_dtypes[idx] != input_dtypes[0]:
                    raise ValueError(f"[TheoOp.{TheoSparseAttnSharedkv.op_name}]: kv dtype must match q")
                if len(input_shapes[idx]) not in (3, 4):
                    raise ValueError(f"[TheoOp.{TheoSparseAttnSharedkv.op_name}]: kv rank must be 3 or 4")
        for idx in (3, 4, 5, 6, 7, 8, 9, 10, 11, 13):
            if idx < len(input_shapes) and input_shapes[idx] and input_dtypes[idx] not in (DType.INT32, DType.INT64):
                raise ValueError(f"[TheoOp.{TheoSparseAttnSharedkv.op_name}]: index input {idx} must be INT32 or INT64")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, "input_dict", None)
        if input_dict:
            return self._parse_input_dict(input_dict)
        q_shape = self.op_input.input_shapes[0]
        q_tokens, q_heads, head_dim = self._parse_q_shape(q_shape)
        summary = self._source_loop_summary(q_tokens, q_heads, head_dim, self.op_input.input_shapes)
        q_rows = max(1, int(summary["q_rows"]))
        kv_tokens = max(1, math.ceil(summary["m_inner_elems"] / q_rows))
        return {
            "Q_ROWS": q_rows,
            "KV_TOKENS": kv_tokens,
            "D": head_dim,
            "data_dtype": self.op_input.input_dtypes[0],
            "out_dtype": self.op_input.output_dtypes[0],
        }

    @staticmethod
    def _shape_exists(shapes: list[list[int]], index: int) -> bool:
        return len(shapes) > index and isinstance(shapes[index], list) and len(shapes[index]) > 0

    @staticmethod
    def _ceil_div(a: int, b: int) -> int:
        return (a + b - 1) // b

    @staticmethod
    def _value_list(value, fallback: int, count: int) -> list[int]:
        if isinstance(value, list) and value:
            return [int(v) for v in value]
        if value is not None:
            return [int(value)] * count
        return [fallback] * count

    def _parse_q_shape(self, q_shape: list[int]) -> tuple[int, int, int]:
        layout_q = self.op_input.param.layout_q or ""
        if len(q_shape) == 4:
            batch, seq_len, heads, head_dim = q_shape
            return batch * seq_len, heads, head_dim
        if layout_q.upper() == "BSND" and len(q_shape) == 3:
            batch, seq_len, hidden_or_dim = q_shape
            return batch * seq_len, 1, hidden_or_dim
        return q_shape[0], q_shape[1], q_shape[2]

    @staticmethod
    def _dict_int(input_dict: dict, *keys, default=None) -> int:
        for key in keys:
            if key in input_dict:
                return int(input_dict[key])
        if default is not None:
            return int(default)
        raise ValueError(f"[TheoOp.{TheoSparseAttnSharedkv.op_name}]: inputs dict missing one of keys: {keys}")

    def _parse_input_dict(self, input_dict: dict) -> dict[str, Any]:
        if "seq_len" in input_dict:
            seq_len = int(input_dict["seq_len"])
            batch = int(input_dict.get("batch", 1))
            heads = int(input_dict.get("heads", 1))
            q_rows = batch * seq_len * heads
            kv_tokens = int(input_dict.get("seq_len_kv", 1))
        else:
            q_rows = self._dict_int(input_dict, "q_rows", "m", "rows")
            kv_tokens = self._dict_int(input_dict, "kv_tokens", "s2", "n", "cols")
        head_dim = self._dict_int(input_dict, "dim", "d", "head_dim")
        data_dtype = DType.from_str(input_dict.get("input_dtype", input_dict.get("data_dtype", "BFLOAT16")))
        return {
            "Q_ROWS": q_rows,
            "KV_TOKENS": kv_tokens,
            "D": head_dim,
            "data_dtype": data_dtype,
            "out_dtype": DType.from_str(input_dict.get("output_dtype", input_dict.get("out_dtype", data_dtype.desc))),
        }

    def _get_batch(self, shapes: list[list[int]], q_tokens: int) -> int:
        extra: SparseAttnSharedkvExtraParam = self.op_input.param
        if isinstance(extra.seqused_kv, list) and extra.seqused_kv:
            return len(extra.seqused_kv)
        if self._shape_exists(shapes, 7) and shapes[7][0] > 1:
            return shapes[7][0] - 1
        if isinstance(extra.cu_seqlens_q, list) and len(extra.cu_seqlens_q) > 1:
            return len(extra.cu_seqlens_q) - 1
        return 1

    def _template_mode(self, shapes: list[list[int]]) -> str:
        has_cmp_kv = self._shape_exists(shapes, 2)
        has_cmp_sparse_indices = self._shape_exists(shapes, 4)
        if has_cmp_kv and has_cmp_sparse_indices:
            return "SCFA"
        if has_cmp_kv:
            return "CFA"
        return "SWA"

    def _source_loop_summary(self, q_tokens: int, q_heads: int, head_dim: int, shapes: list[list[int]]) -> dict[str, int]:
        extra: SparseAttnSharedkvExtraParam = self.op_input.param
        mode = self._template_mode(shapes)
        kv_heads = max(1, shapes[1][2] if self._shape_exists(shapes, 1) and len(shapes[1]) == 4 else 1)
        group_size = max(1, q_heads // kv_heads)
        batch = max(1, self._get_batch(shapes, q_tokens))
        query_per_batch = max(1, q_tokens // batch)
        seq_used_kv = self._value_list(extra.seqused_kv, shapes[1][0] if self._shape_exists(shapes, 1) else 1, batch)
        ori_win_left = int(extra.ori_win_left if extra.ori_win_left is not None else 127)
        ori_win_right = int(extra.ori_win_right if extra.ori_win_right is not None else 0)
        cmp_ratio = max(1, int(extra.cmp_ratio if extra.cmp_ratio is not None else 1))

        s2_base_size = 512
        m_base_size = group_size if mode == "SCFA" else (256 // group_size) * group_size
        rows_per_gs1 = max(1, m_base_size // group_size)
        sparse_block_count = shapes[4][-1] if mode == "SCFA" and self._shape_exists(shapes, 4) else 0

        total_q_rows = 0
        total_inner = 0
        for batch_idx in range(batch):
            act_s1_size = query_per_batch
            act_ori_s2_size = int(seq_used_kv[min(batch_idx, len(seq_used_kv) - 1)])
            invalid_rows = max(act_s1_size - act_ori_s2_size, 0)
            valid_rows = max(act_s1_size - invalid_rows, 0)
            g_s1_split_num = self._ceil_div(valid_rows * group_size, m_base_size)

            for g_s1_loop_idx in range(g_s1_split_num):
                g_s1_idx = invalid_rows * group_size + g_s1_loop_idx * m_base_size
                s1_start_idx = g_s1_idx // group_size
                s1_end_idx = min(s1_start_idx + rows_per_gs1 - 1, act_s1_size - 1)
                if s1_start_idx > s1_end_idx:
                    continue

                ori_mask_left_ref = s1_end_idx if mode == "SCFA" else s1_start_idx
                ori_mask_right = act_ori_s2_size - act_s1_size + s1_end_idx + ori_win_right
                ori_mask_left = max(act_ori_s2_size - act_s1_size + ori_mask_left_ref - ori_win_left, 0)
                ori_size = max(0, ori_mask_right - ori_mask_left + 1)

                cmp_size = 0
                if mode in ("CFA", "SCFA"):
                    cmp_mask_right = act_ori_s2_size - act_s1_size
                    threshold = max(0, (cmp_mask_right + s1_end_idx + 1) // cmp_ratio)
                    cmp_size = min(sparse_block_count, threshold) if mode == "SCFA" else threshold

                actual_m = min(m_base_size, max(0, (s1_end_idx - s1_start_idx + 1) * group_size))
                total_q_rows += actual_m
                total_inner += actual_m * (ori_size + cmp_size)

        return {
            "q_rows": max(1, total_q_rows),
            "m_inner_elems": max(1, total_inner),
        }
