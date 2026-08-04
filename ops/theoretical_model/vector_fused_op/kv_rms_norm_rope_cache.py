# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, MemLoc, DType
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

ROW, COL, MAX_POS, dtype_x, dtype_y = T.define_symbol(5)


def kv_rms_norm_rope_cache(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    d_inv: Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.GM),
    gamma: Tensor(shape=[COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    cos_table: Tensor(shape=[MAX_POS, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    sin_table: Tensor(shape=[MAX_POS, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    y: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.UB),
):
    """
    KV_RMSNormRoPECache 理论极限 DSL 实现（近似）

    - RMSNorm: y = (x * gamma) / sqrt(reduce_sum(x^2) * d_inv)
    - RoPE: 使用 cos/sin 表对 y 做旋转近似（逐元素 mul + add）
    """
    x_sq = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    sum_sq = Tensor(shape=[ROW, 1], dtype=dtype_x, mem_loc=MemLoc.UB)
    mean_sq = Tensor(shape=[ROW, 1], dtype=dtype_x, mem_loc=MemLoc.UB)
    sqrt_mean_sq = Tensor(shape=[ROW, 1], dtype=dtype_x, mem_loc=MemLoc.UB)
    norm = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    cos_row = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    sin_row = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    x_mul_cos = Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.UB)
    x_mul_sin = Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.UB)

    T.TensorOp.mul(x_sq, x, x)
    T.TensorOp.reduce_sum(sum_sq, x_sq, config={"reduce_axis": 1})
    T.TensorOp.mul(mean_sq, sum_sq, d_inv)
    T.TensorOp.sqrt(sqrt_mean_sq, mean_sq)
    T.TensorOp.div(norm, x, sqrt_mean_sq)
    T.TensorOp.mul(norm, norm, gamma)

    T.TensorOp.broadcast(cos_row, cos_table)
    T.TensorOp.broadcast(sin_row, sin_table)
    T.TensorOp.mul(x_mul_cos, norm, cos_row)
    T.TensorOp.mul(x_mul_sin, norm, sin_row)
    T.TensorOp.add(y, x_mul_cos, x_mul_sin)
    T.TensorOp.store(y)


@op_registry.register(OpType.KvRmsNormRopeCache, BackendType.THEO)
class TheoKvRmsNormRopeCache(TheoreticalOperator):
    operator_dsl = kv_rms_norm_rope_cache

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = ["row", "col", "max_pos", "input_dtype"]
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.{TheoKvRmsNormRopeCache.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) > 11:
            raise ValueError(
                f"[TheoOp.{TheoKvRmsNormRopeCache.op_name}]: inputs len must be <= 11"
            )
        if len(output_shapes) != 4:
            raise ValueError(
                f"[TheoOp.{TheoKvRmsNormRopeCache.op_name}]: outputs len must be 4"
            )
        if input_shapes[2] != output_shapes[2]:
            raise ValueError(
                f"[TheoOp.{TheoKvRmsNormRopeCache.op_name}]: input and output shape must be equal"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "ROW": int(input_dict["row"]),
                "COL": int(input_dict["col"]),
                "MAX_POS": int(input_dict["max_pos"]),
                "dtype_x": DType.from_str(input_dict["input_dtype"]),
                "dtype_y": DType.from_str(
                    input_dict.get("output_dtype", input_dict["input_dtype"])
                ),
            }

        input_shapes = self.op_input.input_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes
        return {
            "ROW": input_shapes[0][0],
            "COL": input_shapes[0][1],
            "MAX_POS": input_shapes[3][0],
            "dtype_x": input_dtypes[0],
            "dtype_y": output_dtypes[0],
        }
