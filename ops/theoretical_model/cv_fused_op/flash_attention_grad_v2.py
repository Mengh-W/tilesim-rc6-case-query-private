# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from typing import Any

from core.common import OpType, BackendType, DType, MemLoc
from core.common import op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

S1, S2, D1, D2 = 1024, 1024, 128, 80

dtype = DType.FP16
mem_loc = MemLoc.GM


def flash_attention_grad(
    dy: Tensor(shape=[S1, D2], dtype=dtype, mem_loc=mem_loc),
    attn: Tensor(shape=[S1, D2], dtype=dtype, mem_loc=mem_loc),
    q: Tensor(shape=[S1, D1], dtype=dtype, mem_loc=mem_loc),
    k: Tensor(shape=[D1, S2], dtype=dtype, mem_loc=mem_loc),
    v: Tensor(shape=[D2, S2], dtype=dtype, mem_loc=mem_loc),
):
    """FA 算子DSL实现"""
    # NEXT - 部分写法有问题，需要校验

    # 1） dpt = dy * V
    dpt = Tensor(shape=[S1, S2], dtype=DType.FP32, mem_loc=mem_loc)
    T.TensorOp.gemm(dpt, dy, v)

    # 2） softmax grad stage
    attn_fp32 = Tensor(shape=[S1, D2], dtype=DType.FP32, mem_loc=mem_loc)
    attn_sum = Tensor(shape=[S1, 1], dtype=DType.FP32, mem_loc=mem_loc)
    T.TensorOp.cast(attn_fp32, attn)
    T.TensorOp.mul(attn_fp32, attn_fp32, attn_fp32)
    T.TensorOp.reduce_sum(attn_sum, attn_fp32, config={"reduce_axis": 1})
    T.TensorOp.broadcast(attn_fp32, attn_sum)

    # 3） qk = q * k
    qk = Tensor(shape=[S1, S2], dtype=DType.FP32, mem_loc=mem_loc)
    T.TensorOp.gemm(qk, q, k)

    # 4） softmax
    ds = Tensor(shape=[S1, S2], dtype=DType.FP16, mem_loc=mem_loc)
    T.TensorOp.sub(qk, qk, qk)
    T.TensorOp.exp(qk, qk)
    T.TensorOp.div(qk, qk, qk)
    T.TensorOp.sub(qk, qk, qk)
    T.TensorOp.mul(qk, qk, qk)
    T.TensorOp.cast(ds, qk)

    # 5） dq = ds*k
    dq = Tensor(shape=[S1, D1], dtype=DType.FP32, mem_loc=mem_loc)
    T.TensorOp.gemm(dq, ds, k)

    # 6） sum dq
    dq_sum = Tensor(shape=[S1, D1], dtype=DType.FP16, mem_loc=mem_loc)
    T.TensorOp.muls(dq, dq)
    T.TensorOp.cast(dq_sum, dq)

    # 7） dk = ds*q
    dk = Tensor(shape=[S2, D1], dtype=DType.FP32, mem_loc=mem_loc)
    T.TensorOp.gemm(dk, ds, q)

    # 8） sum dk
    dk_sum = Tensor(shape=[S2, D1], dtype=DType.FP16, mem_loc=mem_loc)
    T.TensorOp.muls(dk, dk)
    T.TensorOp.cast(dk_sum, dk)

    # 9） dv = p * dy
    dv = Tensor(shape=[S2, D2], dtype=DType.FP32, mem_loc=mem_loc)
    T.TensorOp.gemm(dv, ds, dy)

    # 10） sum dv
    dv_sum = Tensor(shape=[S2, D2], dtype=DType.FP16, mem_loc=mem_loc)
    T.TensorOp.cast(dv_sum, dv)

    T.TensorOp.store(dv_sum)


@op_registry.register(OpType.FlashAttentionGrad, BackendType.THEO)
class TheoFlashAttentionGrad(TheoreticalOperator):
    operator_dsl = flash_attention_grad

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"b", "n1", "s1", "s2", "d1", "d2", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.{TheoFlashAttentionGrad.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        q, k, v = input_shapes
        out = output_shapes[0]
        if q[1] != k[0] or k[1] != v[0]:
            raise ValueError("input shape D not match")
        if q[0] != out[0]:
            raise ValueError("input shape S1 not match")
        if k[1] != v[0]:
            raise ValueError("input shape S2 not match")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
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
            if len(input_shapes[0]) == 4:
                b, s1, n1, d1 = input_shapes[0]
            elif len(input_shapes[0]) == 2:
                s1, d1 = input_shapes[0]
                b, n1 = 1, 1
            else:
                raise ValueError(
                    f"[TheoOp.{TheoFlashAttentionGrad.op_name}]: input shape must be 2 or 4"
                )
            _, s2, _, _ = input_shapes[1]
            d2 = input_shapes[2][-1]
            c_type = input_dtypes[0]

        dynamic_shape = {
            "S1": s1 * b * n1,
            "S2": s2,
            "D1": d1,
            "D2": d2,
            "dtype": c_type,
            "mem_loc": MemLoc.GM,
        }
        return dynamic_shape
