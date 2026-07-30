# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from dataclasses import dataclass
from typing import Any

from core.common import OpType, BackendType, MemLoc, DType
from core.common import op_registry
from core.pipeline.basic_operator import OperatorExtraParam
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

S1, S2, D1, D2, KV_BLOCKS, DECODE_SETUP, dtype = T.define_symbol(7)
ERR_PREFIX = "[TheoOp.FusedInferAttention]"


@dataclass
class FusedInferAttentionExtraParam(OperatorExtraParam):
    input_layout: str | None = None
    block_size: int | None = None
    actual_seq_lengths: int | list[int] | None = None
    actual_seq_lengths_kv: int | list[int] | None = None


def _extra_attr(extra_param, name: str, default=None):
    return getattr(extra_param, name, default)


def _first_or_max_seq_len(seq_len):
    if seq_len is None:
        return None
    if isinstance(seq_len, int):
        return seq_len
    if isinstance(seq_len, list) and seq_len:
        return max(int(item) for item in seq_len)
    return None


def fused_infer_attention(
    q: Tensor(shape=[S1, D1], dtype=dtype, mem_loc=MemLoc.GM),
    k: Tensor(shape=[D1, S2], dtype=dtype, mem_loc=MemLoc.GM),
    v: Tensor(shape=[S2, D2], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[S1, D2], dtype=dtype, mem_loc=MemLoc.GM),
):
    """FusedInferAttention 理论极限 DSL 实现（近似）"""
    qk_l0c = Tensor(shape=[S1, S2], dtype=dtype, mem_loc=MemLoc.L0C)
    qk_ub = Tensor(shape=[S1, S2], dtype=dtype, mem_loc=MemLoc.UB)
    reduce_result = Tensor(shape=[S1, 1], dtype=dtype, mem_loc=MemLoc.UB)
    out_l0c = Tensor(shape=[S1, D2], dtype=dtype, mem_loc=MemLoc.L0C)
    block_table = Tensor(shape=[KV_BLOCKS], dtype=dtype, mem_loc=MemLoc.GM)
    block_meta = Tensor(shape=[KV_BLOCKS], dtype=dtype, mem_loc=MemLoc.UB)
    online_state = Tensor(shape=[S1, D2], dtype=dtype, mem_loc=MemLoc.UB)
    merge_scale = Tensor(shape=[S1, 1], dtype=dtype, mem_loc=MemLoc.UB)
    setup_gm = Tensor(shape=[S1, DECODE_SETUP], dtype=dtype, mem_loc=MemLoc.GM)
    setup_ub = Tensor(shape=[S1, DECODE_SETUP], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.gemm(qk_l0c, q, k)
    T.TensorOp.mul(qk_ub, qk_l0c, qk_l0c)
    T.TensorOp.reduce_max(reduce_result, qk_ub)
    T.TensorOp.broadcast(qk_ub, reduce_result)
    T.TensorOp.sub(qk_ub, qk_ub, qk_ub)
    T.TensorOp.exp(qk_ub, qk_ub)
    T.TensorOp.reduce_sum(reduce_result, qk_ub)
    T.TensorOp.broadcast(qk_ub, reduce_result)
    T.TensorOp.div(qk_ub, qk_ub, qk_ub)
    T.TensorOp.gemm(out_l0c, qk_ub, v)

    # Paged decode attention has extra non-GEMM work that is absent from a
    # dense FlashAttention DSL: block-table walks and online softmax/out merges.
    T.TensorOp.tensor_move(block_meta, block_table)
    T.TensorOp.tensor_move(setup_ub, setup_gm)
    T.TensorOp.mul(setup_ub, setup_ub, setup_ub)
    T.TensorOp.add(setup_ub, setup_ub, setup_ub)
    T.TensorOp.reduce_max(merge_scale, qk_ub, config={"reduce_axis": 1})
    T.TensorOp.broadcast(qk_ub, merge_scale)
    T.TensorOp.sub(qk_ub, qk_ub, qk_ub)
    T.TensorOp.exp(qk_ub, qk_ub)
    T.TensorOp.reduce_sum(merge_scale, qk_ub, config={"reduce_axis": 1})
    T.TensorOp.broadcast(qk_ub, merge_scale)
    T.TensorOp.mul(qk_ub, qk_ub, qk_ub)
    T.TensorOp.mul(online_state, online_state, online_state)
    T.TensorOp.add(online_state, online_state, online_state)
    T.TensorOp.div(online_state, online_state, online_state)
    T.TensorOp.store(out_l0c)


@op_registry.register(OpType.FusedInferAttentionScore, BackendType.THEO)
class TheoFusedInferAttention(TheoreticalOperator):
    operator_dsl = fused_infer_attention
    extra_param_class = FusedInferAttentionExtraParam

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"b", "n1", "s1", "s2", "d1", "d2", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"{ERR_PREFIX}: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) < 3:
            raise ValueError(f"{ERR_PREFIX}: inputs len must be at least 3")
        if len(output_shapes) != 1:
            raise ValueError(f"{ERR_PREFIX}: outputs len must be 1")

        extra_param = self.op_input.param or FusedInferAttentionExtraParam()
        input_layout = _extra_attr(extra_param, "input_layout")
        q_shape, k_shape, v_shape = input_shapes[:3]
        out_shape = output_shapes[0]
        if input_layout == "BNSD_NBSD":
            if q_shape[-1] != k_shape[-1]:
                raise ValueError(f"{ERR_PREFIX}: D1 must be equal")
            if v_shape[-1] != out_shape[-1]:
                raise ValueError(f"{ERR_PREFIX}: D2 must be equal")
            return

        if q_shape[0] != out_shape[0]:
            raise ValueError(f"{ERR_PREFIX}: S1 must be equal")
        if k_shape[1] != v_shape[0]:
            raise ValueError(f"{ERR_PREFIX}: S2 must be equal")
        if q_shape[1] != k_shape[0]:
            raise ValueError(f"{ERR_PREFIX}: D1 must be equal")
        if v_shape[1] != out_shape[1]:
            raise ValueError(f"{ERR_PREFIX}: D2 must be equal")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        extra_param = self.op_input.param or FusedInferAttentionExtraParam()
        actual_s1 = _first_or_max_seq_len(
            _extra_attr(extra_param, "actual_seq_lengths")
        )
        actual_s2 = _first_or_max_seq_len(
            _extra_attr(extra_param, "actual_seq_lengths_kv")
        )

        block_size = _extra_attr(extra_param, "block_size") or 128

        if input_dict:
            b = int(input_dict["b"])
            n1 = int(input_dict["n1"])
            s1 = int(input_dict["s1"])
            s2 = int(input_dict["s2"])
            d1 = int(input_dict["d1"])
            d2 = int(input_dict["d2"])
            c_type = DType.from_str(input_dict["input_dtype"])
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes
            q_shape = input_shapes[0]
            k_shape = input_shapes[1]
            v_shape = input_shapes[2]
            if _extra_attr(extra_param, "block_size") is None and len(k_shape) == 4:
                block_size = k_shape[2]
            if len(q_shape) == 4:
                b, q_dim1, q_dim2, d1 = q_shape
                n1 = q_dim1
                s1 = q_dim2
            elif len(q_shape) == 2:
                s1, d1 = q_shape
                b, n1 = 1, 1
            else:
                raise ValueError(f"{ERR_PREFIX}: input shape must be 2 or 4")

            if actual_s2 is not None:
                s2 = actual_s2
            elif (
                _extra_attr(extra_param, "input_layout") == "BNSD_NBSD"
                and len(k_shape) == 4
            ):
                s2 = k_shape[0] * k_shape[2]
            elif len(k_shape) == 4:
                s2 = k_shape[1]
            elif len(k_shape) == 2:
                s2 = k_shape[1]
            else:
                raise ValueError(f"{ERR_PREFIX}: unsupported k shape {k_shape}")
            d2 = v_shape[-1]
            c_type = input_dtypes[0]

        if actual_s1 is not None:
            s1 = actual_s1
        if actual_s2 is not None:
            s2 = actual_s2

        real_s1 = s1 * b * n1
        effective_s1 = max(real_s1, 128) if s1 == 1 else real_s1
        kv_blocks = max(1, math.ceil(s2 / block_size))
        decode_setup = max(4096, 32 * max(d1, d2)) if s1 == 1 else 1

        return {
            "S1": effective_s1,
            "S2": s2,
            "D1": d1,
            "D2": d2,
            "KV_BLOCKS": kv_blocks,
            "DECODE_SETUP": decode_setup,
            "dtype": c_type,
        }
