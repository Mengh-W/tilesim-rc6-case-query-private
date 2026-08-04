# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical lower bound for FusedInferAttentionScore.

The DSL intentionally follows the mathematical FA/SFA skeleton. ``input_dict``
is the preferred interface: it describes normalized logical attention sizes,
while ``extra_param`` carries semantic switches such as sparse mode and page
attention. Kernel-specific tiling, online-pipeline scheduling and workspace
details are outside this theoretical model.
"""

import math
from dataclasses import dataclass
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.basic_operator import OperatorExtraParam
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator


(
    FIA_ROWS,
    FIA_SCORE_COLS,
    FIA_D_QK,
    FIA_D2,
    FIA_LOAD_GROUPS,
    FIA_INPUT_DTYPE,
    FIA_OUTPUT_DTYPE,
    FIA_HAS_MASK,
    FIA_HAS_PAGE,
) = T.define_symbol(9)

ERR_PREFIX = "[TheoOp.FusedInferAttention]"
_MAX_TOKEN_WINDOW = 2147483647


@dataclass
class FusedInferAttentionExtraParam(OperatorExtraParam):
    """FIA semantic attributes.

    Shape and tensor-name fields are retained for compatibility with profiling
    records. Their values are used only to select mathematical branches; the
    theoretical model does not parse tensor contents other than actual lengths.
    """

    input_layout: str | None = None
    block_size: int = 128
    rope_dim: int = 0

    actual_seq_lengths: int | list[int] | None = None
    actual_seq_lengths_kv: int | list[int] | None = None
    actual_seq_qlen: int | list[int] | None = None
    actual_seq_kvlen: int | list[int] | None = None

    num_heads: int | None = None
    num_query_heads: int | None = None
    num_key_value_heads: int | None = None
    scale: float | None = None
    softmax_scale: float | None = None
    sparse_mode: int | None = None
    pre_tokens: int = _MAX_TOKEN_WINDOW
    next_tokens: int = _MAX_TOKEN_WINDOW

    atten_mask: Any = None
    block_table: Any = None
    has_atten_mask: bool | None = None
    has_block_table: bool | None = None

    query_rope: Any = None
    key_rope: Any = None
    has_query_rope: bool | None = None
    has_key_rope: bool | None = None

    # These branches remain outside the non-quant theoretical model.
    pse_shift: Any = None
    learnable_sink: Any = None


def fused_infer_attention(
    q: Tensor(shape=[FIA_ROWS, FIA_D_QK], dtype=FIA_INPUT_DTYPE, mem_loc=MemLoc.GM),
    k: Tensor(shape=[FIA_D_QK, FIA_SCORE_COLS], dtype=FIA_INPUT_DTYPE, mem_loc=MemLoc.GM),
    v: Tensor(shape=[FIA_SCORE_COLS, FIA_D2], dtype=FIA_INPUT_DTYPE, mem_loc=MemLoc.GM),
    out: Tensor(shape=[FIA_ROWS, FIA_D2], dtype=FIA_OUTPUT_DTYPE, mem_loc=MemLoc.GM),
):
    """FIA theoretical DSL: FA math plus optional mask and paged K/V loads."""
    k_l1 = Tensor(
        shape=[FIA_D_QK, FIA_SCORE_COLS], dtype=FIA_INPUT_DTYPE, mem_loc=MemLoc.L1
    )
    v_l1 = Tensor(
        shape=[FIA_SCORE_COLS, FIA_D2], dtype=FIA_INPUT_DTYPE, mem_loc=MemLoc.L1
    )
    scores_l0c = Tensor(
        shape=[FIA_ROWS, FIA_SCORE_COLS], dtype=DType.FP32, mem_loc=MemLoc.L0C
    )
    scores_ub = Tensor(
        shape=[FIA_ROWS, FIA_SCORE_COLS], dtype=FIA_INPUT_DTYPE, mem_loc=MemLoc.UB
    )
    scale_value = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    row_max = Tensor(shape=[FIA_ROWS, 1], dtype=FIA_INPUT_DTYPE, mem_loc=MemLoc.UB)
    row_max_bc = Tensor(
        shape=[FIA_ROWS, FIA_SCORE_COLS], dtype=FIA_INPUT_DTYPE, mem_loc=MemLoc.UB
    )
    row_sum = Tensor(shape=[FIA_ROWS, 1], dtype=FIA_INPUT_DTYPE, mem_loc=MemLoc.UB)
    row_sum_bc = Tensor(
        shape=[FIA_ROWS, FIA_SCORE_COLS], dtype=FIA_INPUT_DTYPE, mem_loc=MemLoc.UB
    )
    probability = Tensor(
        shape=[FIA_ROWS, FIA_SCORE_COLS], dtype=FIA_INPUT_DTYPE, mem_loc=MemLoc.UB
    )
    out_l0c = Tensor(shape=[FIA_ROWS, FIA_D2], dtype=DType.FP32, mem_loc=MemLoc.L0C)
    out_ub = Tensor(shape=[FIA_ROWS, FIA_D2], dtype=FIA_OUTPUT_DTYPE, mem_loc=MemLoc.UB)

    if FIA_HAS_PAGE:
        T.TensorOp.sparse_cube_load(
            k_l1, k, config={"access_groups": FIA_LOAD_GROUPS + 0}
        )
        T.TensorOp.gemm(scores_l0c, q, k_l1)
    else:
        T.TensorOp.gemm(scores_l0c, q, k)

    T.TensorOp.muls(scores_ub, scores_l0c, scale_value)
    if FIA_HAS_MASK:
        mask = Tensor(
            shape=[FIA_ROWS, FIA_SCORE_COLS], dtype=DType.BOOL, mem_loc=MemLoc.GM
        )
        mask_value = Tensor(shape=[1], dtype=FIA_INPUT_DTYPE, mem_loc=MemLoc.UB)
        T.TensorOp.select(scores_ub, scores_ub, mask, mask_value)

    T.TensorOp.reduce_max(row_max, scores_ub, config={"reduce_axis": 1})
    T.TensorOp.broadcast(row_max_bc, row_max)
    T.TensorOp.sub(scores_ub, scores_ub, row_max_bc)
    T.TensorOp.exp(scores_ub, scores_ub)
    T.TensorOp.reduce_sum(row_sum, scores_ub, config={"reduce_axis": 1})
    T.TensorOp.broadcast(row_sum_bc, row_sum)
    T.TensorOp.div(probability, scores_ub, row_sum_bc)

    if FIA_HAS_PAGE:
        T.TensorOp.sparse_cube_load(
            v_l1, v, config={"access_groups": FIA_LOAD_GROUPS + 0}
        )
        T.TensorOp.gemm(out_l0c, probability, v_l1)
    else:
        T.TensorOp.gemm(out_l0c, probability, v)

    T.TensorOp.cast(out_ub, out_l0c)
    T.TensorOp.store(out_ub)


def _choose_alias(first, second, first_name: str, second_name: str):
    if first is not None and second is not None and first != second:
        raise ValueError(
            f"{ERR_PREFIX}: conflicting aliases '{first_name}' and '{second_name}'"
        )
    return first if first is not None else second


def _as_int_list(value, name: str) -> list[int] | None:
    if value is None:
        return None
    values = [value] if isinstance(value, int) else list(value)
    if not values:
        raise ValueError(f"{ERR_PREFIX}: {name} must not be empty")
    result = [int(item) for item in values]
    if any(item < 0 for item in result):
        raise ValueError(f"{ERR_PREFIX}: {name} must not contain negative values")
    return result


def _batch_lengths(value, batch: int, name: str, default: int | None = None) -> list[int]:
    values = _as_int_list(value, name)
    if values is None:
        if default is None:
            raise ValueError(f"{ERR_PREFIX}: {name} is required")
        return [default] * batch
    if len(values) == 1:
        return values * batch
    if len(values) != batch:
        raise ValueError(f"{ERR_PREFIX}: {name} length must be 1 or equal batch")
    return values


def _cumulative_lengths(value, total: int, name: str) -> list[int]:
    values = _as_int_list(value, name)
    if values is None:
        return [total]
    if any(cur < prev for prev, cur in zip(values, values[1:])):
        raise ValueError(f"{ERR_PREFIX}: {name} must be non-decreasing")
    if values[-1] != total:
        raise ValueError(f"{ERR_PREFIX}: last {name} value must equal T={total}")
    return [values[0]] + [cur - prev for prev, cur in zip(values, values[1:])]


def _is_present(value, explicit_flag: bool | None = None) -> bool:
    if explicit_flag is not None:
        return bool(explicit_flag)
    return value is not None and value is not False


def _valid_score_pairs(
    q_lengths: list[int],
    kv_lengths: list[int],
    n1: int,
    sparse_mode: int,
    has_mask: bool,
    pre_tokens: int,
    next_tokens: int,
) -> int:
    """Count mathematically valid QK pairs, independent of kernel tiling."""
    total = 0
    for q_len, kv_len in zip(q_lengths, kv_lengths):
        if q_len <= 0 or kv_len <= 0:
            continue
        if not has_mask or sparse_mode in {0, 1, 9}:
            total += q_len * kv_len
            continue

        batch_pairs = 0
        for q_index in range(q_len):
            if sparse_mode == 2:  # left-up causal
                anchor = q_index
                first_kv = anchor - pre_tokens
                last_kv = anchor
            elif sparse_mode == 3:  # right-down causal
                anchor = q_index + kv_len - q_len
                first_kv = anchor - pre_tokens
                last_kv = anchor
            else:  # mode 4: right-down aligned band
                anchor = q_index + kv_len - q_len
                first_kv = anchor - pre_tokens
                last_kv = anchor + next_tokens

            first_kv = max(0, first_kv)
            last_kv = min(kv_len - 1, last_kv)
            if last_kv >= first_kv:
                batch_pairs += last_kv - first_kv + 1
        total += batch_pairs
    return n1 * total


@op_registry.register(OpType.FusedInferAttentionScore, BackendType.THEO)
class TheoFusedInferAttention(TheoreticalOperator):
    operator_dsl = fused_infer_attention
    extra_param_class = FusedInferAttentionExtraParam

    def _slot_present(self, index: int) -> bool:
        shapes = self.op_input.input_shapes or []
        return len(shapes) > index and bool(shapes[index])

    def _attrs(self) -> dict[str, Any]:
        param = self.op_input.param or FusedInferAttentionExtraParam()
        actual_q = _choose_alias(
            param.actual_seq_lengths,
            param.actual_seq_qlen,
            "actual_seq_lengths",
            "actual_seq_qlen",
        )
        actual_kv = _choose_alias(
            param.actual_seq_lengths_kv,
            param.actual_seq_kvlen,
            "actual_seq_lengths_kv",
            "actual_seq_kvlen",
        )
        n1_attr = _choose_alias(
            param.num_heads,
            param.num_query_heads,
            "num_heads",
            "num_query_heads",
        )
        scale = _choose_alias(
            param.softmax_scale,
            param.scale,
            "softmax_scale",
            "scale",
        )

        has_mask = _is_present(param.atten_mask, param.has_atten_mask) or self._slot_present(4)
        has_page = _is_present(param.block_table, param.has_block_table) or self._slot_present(14)
        has_q_rope = _is_present(param.query_rope, param.has_query_rope) or self._slot_present(24)
        has_k_rope = _is_present(param.key_rope, param.has_key_rope) or self._slot_present(25)
        if has_q_rope != has_k_rope:
            raise ValueError(f"{ERR_PREFIX}: query_rope and key_rope must appear together")

        sparse_mode = param.sparse_mode
        if sparse_mode is None:
            mask_shape = self.op_input.input_shapes[4] if self._slot_present(4) else None
            sparse_mode = 3 if mask_shape in (
                [2048, 2048],
                [1, 2048, 2048],
                [1, 1, 2048, 2048],
            ) else 0

        return {
            "layout": param.input_layout.upper() if param.input_layout else None,
            "actual_q": actual_q,
            "actual_kv": actual_kv,
            "n1_attr": None if n1_attr is None else int(n1_attr),
            "n2_attr": (
                None if param.num_key_value_heads is None else int(param.num_key_value_heads)
            ),
            "scale": None if scale is None else float(scale),
            "sparse_mode": int(sparse_mode),
            "pre_tokens": int(param.pre_tokens),
            "next_tokens": int(param.next_tokens),
            "block_size": int(param.block_size or 128),
            "rope_dim_attr": int(param.rope_dim or 0),
            "has_mask": has_mask,
            "has_page": has_page,
            "has_rope": has_q_rope,
        }

    def _resolve_from_input_dict(self, attrs: dict[str, Any]) -> dict[str, Any]:
        data = self.op_input.input_dict
        required = {"b", "n1", "d1", "d2", "input_dtype"}
        missing = sorted(required - data.keys())
        if missing:
            raise ValueError(f"{ERR_PREFIX}: missing input_dict keys {missing}")

        batch = int(data["b"])
        n1 = int(data["n1"])
        n2 = int(data.get("n2", attrs["n2_attr"] or n1))

        q_values = data.get("q_seq_lengths", data.get("q_lengths"))
        kv_values = data.get("kv_seq_lengths", data.get("kv_lengths"))
        q_default = int(data["s1"]) if "s1" in data else None
        kv_default = int(data["s2"]) if "s2" in data else None
        q_lengths = _batch_lengths(q_values, batch, "q_seq_lengths", q_default)
        kv_lengths = _batch_lengths(kv_values, batch, "kv_seq_lengths", kv_default)

        rope_dim = int(data.get("rope_dim", data.get("tail_dim", attrs["rope_dim_attr"])))
        input_dtype = DType.from_str(data["input_dtype"])
        output_dtype = DType.from_str(data.get("output_dtype", data["input_dtype"]))
        return {
            "batch": batch,
            "n1": n1,
            "n2": n2,
            "q_lengths": q_lengths,
            "kv_lengths": kv_lengths,
            "d1": int(data["d1"]),
            "rope_dim": rope_dim,
            "d2": int(data["d2"]),
            "input_dtype": input_dtype,
            "output_dtype": output_dtype,
            "input_source": "input_dict",
        }

    def _page_capacity(self, attrs: dict[str, Any]) -> int | None:
        if self._slot_present(14):
            shape = self.op_input.input_shapes[14]
            if len(shape) == 2:
                return int(shape[1]) * attrs["block_size"]
        return None

    def _resolve_from_shapes(self, attrs: dict[str, Any]) -> dict[str, Any]:
        shapes = self.op_input.input_shapes
        dtypes = self.op_input.input_dtypes
        outputs = self.op_input.output_shapes
        output_dtypes = self.op_input.output_dtypes
        if len(shapes) < 3 or len(dtypes) < 3:
            raise ValueError(f"{ERR_PREFIX}: at least Q, K and V are required")
        if len(shapes) != len(dtypes):
            raise ValueError(f"{ERR_PREFIX}: input shape/dtype count mismatch")
        if len(outputs) != 1 or len(output_dtypes) != 1:
            raise ValueError(f"{ERR_PREFIX}: exactly one output is required")

        q_shape, k_shape, v_shape = shapes[:3]
        layout = attrs["layout"]
        if layout is None:
            ranks = [len(q_shape), len(k_shape), len(v_shape)]
            if attrs["has_page"] and ranks == [4, 4, 4]:
                layout = "BNSD_NBSD"
            elif attrs["has_page"]:
                raise ValueError(
                    f"{ERR_PREFIX}: paged rank-3 inputs require explicit input_layout"
                )
            elif ranks == [3, 3, 3]:
                layout = "TND"
            elif ranks == [4, 4, 4]:
                layout = "BNSD"
            else:
                raise ValueError(f"{ERR_PREFIX}: cannot infer input_layout")

        if layout == "TND":
            if len(q_shape) != 3:
                raise ValueError(f"{ERR_PREFIX}: TND query must be [T,N,D]")
            tq, n1, d1 = q_shape
            q_lengths = _cumulative_lengths(attrs["actual_q"], tq, "actual_seq_lengths")
            batch = len(q_lengths)
            if attrs["has_page"]:
                n2 = attrs["n2_attr"] or 0
                if n2 <= 0:
                    raise ValueError(f"{ERR_PREFIX}: paged TND requires num_key_value_heads")
                if len(k_shape) == 3 and len(v_shape) == 3:
                    kb, k_block, k_hidden = k_shape
                    vb, v_block, v_hidden = v_shape
                    if kb != vb or k_block != v_block or k_hidden % n2 or v_hidden % n2:
                        raise ValueError(f"{ERR_PREFIX}: incompatible paged TND K/V shapes")
                    kd, d2 = k_hidden // n2, v_hidden // n2
                elif len(k_shape) == 4 and len(v_shape) == 4:
                    kb, shape_n2, k_block, kd = k_shape
                    vb, value_n2, v_block, d2 = v_shape
                    if kb != vb or shape_n2 != n2 or value_n2 != n2 or k_block != v_block:
                        raise ValueError(f"{ERR_PREFIX}: incompatible paged TND K/V shapes")
                else:
                    raise ValueError(f"{ERR_PREFIX}: unsupported paged TND K/V rank")
                if kd != d1 or k_block != attrs["block_size"]:
                    raise ValueError(f"{ERR_PREFIX}: paged TND K/V D or block size mismatch")
                kv_lengths = _batch_lengths(
                    attrs["actual_kv"],
                    batch,
                    "actual_seq_lengths_kv",
                    self._page_capacity(attrs),
                )
            else:
                if not all(len(shape) == 3 for shape in (k_shape, v_shape)):
                    raise ValueError(f"{ERR_PREFIX}: non-paged TND K/V must be [T,N,D]")
                tkv, n2, kd = k_shape
                tv, value_n2, d2 = v_shape
                if tkv != tv or n2 != value_n2 or kd != d1:
                    raise ValueError(f"{ERR_PREFIX}: incompatible TND K/V shapes")
                kv_lengths = _cumulative_lengths(
                    attrs["actual_kv"], tkv, "actual_seq_lengths_kv"
                )
                if len(kv_lengths) != batch:
                    raise ValueError(f"{ERR_PREFIX}: TND Q/KV batch counts must match")
            expected_out = [tq, n1, d2]

        elif layout in {"BNSD", "BNSD_NBSD", "BNSD_BSND"}:
            if not all(len(shape) == 4 for shape in (q_shape, k_shape, v_shape)):
                raise ValueError(f"{ERR_PREFIX}: {layout} Q/K/V must be 4-D")
            batch, n1, q_seq, d1 = q_shape
            q_lengths = _batch_lengths(
                attrs["actual_q"], batch, "actual_seq_lengths", q_seq
            )
            if attrs["has_page"]:
                kb, n2, k_block, kd = k_shape
                vb, value_n2, v_block, d2 = v_shape
                if kb != vb or n2 != value_n2 or k_block != v_block or kd != d1:
                    raise ValueError(f"{ERR_PREFIX}: incompatible paged BNSD K/V shapes")
                kv_lengths = _batch_lengths(
                    attrs["actual_kv"],
                    batch,
                    "actual_seq_lengths_kv",
                    self._page_capacity(attrs),
                )
            else:
                kb, n2, kv_seq, kd = k_shape
                vb, value_n2, value_seq, d2 = v_shape
                if (
                    kb != batch
                    or vb != batch
                    or n2 != value_n2
                    or kv_seq != value_seq
                    or kd != d1
                ):
                    raise ValueError(f"{ERR_PREFIX}: incompatible BNSD K/V shapes")
                kv_lengths = _batch_lengths(
                    attrs["actual_kv"], batch, "actual_seq_lengths_kv", kv_seq
                )
            if layout == "BNSD_NBSD":
                expected_out = [n1, batch, q_seq, d2]
            elif layout == "BNSD_BSND":
                expected_out = [batch, q_seq, n1, d2]
            else:
                expected_out = [batch, n1, q_seq, d2]

        elif layout == "BSND":
            if not all(len(shape) == 4 for shape in (q_shape, k_shape, v_shape)):
                raise ValueError(f"{ERR_PREFIX}: BSND Q/K/V must be [B,S,N,D]")
            batch, q_seq, n1, d1 = q_shape
            kb, kv_seq, n2, kd = k_shape
            vb, value_seq, value_n2, d2 = v_shape
            if (
                kb != batch
                or vb != batch
                or kv_seq != value_seq
                or n2 != value_n2
                or kd != d1
            ):
                raise ValueError(f"{ERR_PREFIX}: incompatible BSND K/V shapes")
            q_lengths = _batch_lengths(
                attrs["actual_q"], batch, "actual_seq_lengths", q_seq
            )
            kv_lengths = _batch_lengths(
                attrs["actual_kv"], batch, "actual_seq_lengths_kv", kv_seq
            )
            expected_out = [batch, q_seq, n1, d2]

        elif layout == "BSH":
            if not all(len(shape) == 3 for shape in (q_shape, k_shape, v_shape)):
                raise ValueError(f"{ERR_PREFIX}: BSH Q/K/V must be [B,S,H]")
            batch, q_seq, q_hidden = q_shape
            kb, kv_seq, k_hidden = k_shape
            vb, value_seq, v_hidden = v_shape
            n1 = attrs["n1_attr"] or 0
            n2 = attrs["n2_attr"] or n1
            if n1 <= 0 or n2 <= 0 or q_hidden % n1 or k_hidden % n2 or v_hidden % n2:
                raise ValueError(f"{ERR_PREFIX}: invalid BSH head configuration")
            d1, kd, d2 = q_hidden // n1, k_hidden // n2, v_hidden // n2
            if kb != batch or vb != batch or kv_seq != value_seq or kd != d1:
                raise ValueError(f"{ERR_PREFIX}: incompatible BSH K/V shapes")
            q_lengths = _batch_lengths(
                attrs["actual_q"], batch, "actual_seq_lengths", q_seq
            )
            kv_lengths = _batch_lengths(
                attrs["actual_kv"], batch, "actual_seq_lengths_kv", kv_seq
            )
            expected_out = [batch, q_seq, n1 * d2]
        else:
            raise ValueError(f"{ERR_PREFIX}: unsupported input_layout '{layout}'")

        if outputs[0] != expected_out:
            raise ValueError(
                f"{ERR_PREFIX}: output shape must be {expected_out}, got {outputs[0]}"
            )

        rope_dim = attrs["rope_dim_attr"]
        if attrs["has_rope"]:
            if self._slot_present(24) and self._slot_present(25):
                q_rope_shape = shapes[24]
                k_rope_shape = shapes[25]
                if q_rope_shape[-1] != k_rope_shape[-1]:
                    raise ValueError(f"{ERR_PREFIX}: query/key rope dimensions must match")
                shape_rope_dim = int(q_rope_shape[-1])
                if rope_dim not in (0, shape_rope_dim):
                    raise ValueError(f"{ERR_PREFIX}: rope_dim conflicts with rope tensor shapes")
                rope_dim = shape_rope_dim
            elif rope_dim <= 0:
                raise ValueError(f"{ERR_PREFIX}: rope_dim is required when rope shapes are absent")

        return {
            "batch": batch,
            "n1": n1,
            "n2": n2,
            "q_lengths": q_lengths,
            "kv_lengths": kv_lengths,
            "d1": d1,
            "rope_dim": rope_dim,
            "d2": d2,
            "input_dtype": dtypes[0],
            "output_dtype": output_dtypes[0],
            "input_source": "input_shapes",
        }

    def _resolved_case(self) -> dict[str, Any]:
        attrs = self._attrs()
        case = (
            self._resolve_from_input_dict(attrs)
            if self.op_input.input_dict
            else self._resolve_from_shapes(attrs)
        )
        case.update(attrs)

        n1, n2 = case["n1"], case["n2"]
        if attrs["n1_attr"] is not None and attrs["n1_attr"] != n1:
            raise ValueError(f"{ERR_PREFIX}: num_heads conflicts with N1")
        if attrs["n2_attr"] not in (None, 0) and attrs["n2_attr"] != n2:
            raise ValueError(f"{ERR_PREFIX}: num_key_value_heads conflicts with N2")
        if n1 <= 0 or n2 <= 0 or n1 % n2 != 0 or n1 // n2 > 64:
            raise ValueError(f"{ERR_PREFIX}: N2 must divide N1 and G must be <= 64")
        if case["d1"] <= 0 or case["d2"] <= 0 or case["rope_dim"] < 0:
            raise ValueError(f"{ERR_PREFIX}: D dimensions must be positive")
        if case["input_dtype"] not in {DType.FP16, DType.BF16}:
            raise ValueError(f"{ERR_PREFIX}: current model supports FP16/BF16")
        if case["output_dtype"] not in {DType.FP16, DType.BF16}:
            raise ValueError(f"{ERR_PREFIX}: output must be FP16/BF16")
        if self.op_input.input_dict is None:
            if self.op_input.input_dtypes[:3] != [case["input_dtype"]] * 3:
                raise ValueError(f"{ERR_PREFIX}: Q/K/V dtype must be equal")
            if case["has_rope"]:
                for index in (24, 25):
                    if self._slot_present(index) and self.op_input.input_dtypes[index] != case["input_dtype"]:
                        raise ValueError(f"{ERR_PREFIX}: rope dtype must equal Q/K/V dtype")

        if case["sparse_mode"] not in {0, 1, 2, 3, 4, 9}:
            raise ValueError(f"{ERR_PREFIX}: unsupported sparse_mode")
        if case["sparse_mode"] in {2, 3, 4} and not case["has_mask"]:
            raise ValueError(f"{ERR_PREFIX}: sparse mode 2/3/4 requires atten_mask")
        if case["block_size"] <= 0:
            raise ValueError(f"{ERR_PREFIX}: block_size must be positive")
        if any(q < 0 for q in case["q_lengths"]) or any(k < 0 for k in case["kv_lengths"]):
            raise ValueError(f"{ERR_PREFIX}: sequence lengths must not be negative")

        capacity = self._page_capacity(attrs) if self.op_input.input_dict is None else None
        if case["has_page"] and capacity is not None:
            if any(length > capacity for length in case["kv_lengths"]):
                raise ValueError(f"{ERR_PREFIX}: KV length exceeds block-table capacity")

        param = self.op_input.param or FusedInferAttentionExtraParam()
        if _is_present(param.pse_shift) or _is_present(param.learnable_sink):
            raise ValueError(f"{ERR_PREFIX}: PSE/learnable_sink is not supported")

        d_qk = case["d1"] + case["rope_dim"]
        if case["scale"] is None:
            case["scale"] = 1.0 / math.sqrt(d_qk)
        if case["scale"] <= 0:
            raise ValueError(f"{ERR_PREFIX}: scale must be positive")

        rows = n1 * sum(case["q_lengths"])
        score_pairs = _valid_score_pairs(
            case["q_lengths"],
            case["kv_lengths"],
            n1,
            case["sparse_mode"],
            case["has_mask"],
            case["pre_tokens"],
            case["next_tokens"],
        )
        if rows <= 0 or score_pairs <= 0:
            raise ValueError(f"{ERR_PREFIX}: empty attention is not supported")

        case.update(
            {
                "d_qk": d_qk,
                "rows": rows,
                "score_pairs": score_pairs,
                "score_cols": math.ceil(score_pairs / rows),
                "load_groups": max(1, case["batch"] * n2),
            }
        )
        return case

    def _input_check(self):
        self._resolved_case()

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        case = self._resolved_case()
        return {
            "FIA_ROWS": case["rows"],
            "FIA_SCORE_COLS": case["score_cols"],
            "FIA_D_QK": case["d_qk"],
            "FIA_D2": case["d2"],
            "FIA_LOAD_GROUPS": case["load_groups"],
            "FIA_INPUT_DTYPE": case["input_dtype"],
            "FIA_OUTPUT_DTYPE": case["output_dtype"],
            "FIA_HAS_MASK": case["has_mask"],
            "FIA_HAS_PAGE": case["has_page"],
        }
