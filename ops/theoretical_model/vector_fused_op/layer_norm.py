# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import math
from typing import Any

from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor


(
    ROW,
    COL,
    dtype_x,
    dtype_gamma,
    dtype_beta,
    dtype_y,
    dtype_mean,
    dtype_rstd,
) = T.define_symbol(8)


def layer_norm(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    gamma: Tensor(shape=[1, COL], dtype=dtype_gamma, mem_loc=MemLoc.GM),
    beta: Tensor(shape=[1, COL], dtype=dtype_beta, mem_loc=MemLoc.GM),
    y_out: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.GM),
    mean_out: Tensor(shape=[ROW, 1], dtype=dtype_mean, mem_loc=MemLoc.GM),
    rstd_out: Tensor(shape=[ROW, 1], dtype=dtype_rstd, mem_loc=MemLoc.GM),
):
    """LayerNorm mathematical semantics with fused UB intermediates."""
    x_ub = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    gamma_ub = Tensor(shape=[1, COL], dtype=dtype_gamma, mem_loc=MemLoc.UB)
    beta_ub = Tensor(shape=[1, COL], dtype=dtype_beta, mem_loc=MemLoc.UB)

    # LayerNorm accumulates in FP32 even when its external tensors are BF16/FP16.
    x_fp32 = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    gamma_fp32 = Tensor(shape=[1, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    beta_fp32 = Tensor(shape=[1, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)

    sum_x = Tensor(shape=[ROW, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    mean = Tensor(shape=[ROW, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    mean_bc = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    centered = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    square = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)

    var_sum = Tensor(shape=[ROW, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    variance = Tensor(shape=[ROW, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    rstd = Tensor(shape=[ROW, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    rstd_bc = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)

    normalized = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    gamma_bc = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    weighted = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    beta_bc = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    y_fp32 = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)

    y = Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.UB)
    mean_result = Tensor(shape=[ROW, 1], dtype=dtype_mean, mem_loc=MemLoc.UB)
    rstd_result = Tensor(shape=[ROW, 1], dtype=dtype_rstd, mem_loc=MemLoc.UB)

    reduce_factor = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    variance_factor = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    epsilon = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)

    # Read each GM input once; all following intermediates stay in UB.
    T.TensorOp.tensor_move(x_ub, x)
    T.TensorOp.tensor_move(gamma_ub, gamma)
    T.TensorOp.tensor_move(beta_ub, beta)
    T.TensorOp.cast(x_fp32, x_ub, config={"barrier": True, "include_head": True})
    T.TensorOp.cast(gamma_fp32, gamma_ub, config={"barrier": True, "include_head": True})
    T.TensorOp.cast(beta_fp32, beta_ub, config={"barrier": True, "include_head": True})

    # mean = reduce_sum(x) / COL
    T.TensorOp.reduce_sum(
        sum_x,
        x_fp32,
        config={
            "reduce_axis": 1,
            "independent_reductions": True,
            "barrier": True,
            "include_head": True,
        },
    )
    T.TensorOp.divs(mean, sum_x, reduce_factor, config={"barrier": True})
    T.TensorOp.broadcast(mean_bc, mean, config={"barrier": True})

    # variance = reduce_sum((x - mean) ** 2) / COL
    T.TensorOp.sub(centered, x_fp32, mean_bc, config={"barrier": True})
    T.TensorOp.mul(square, centered, centered, config={"barrier": True})
    T.TensorOp.reduce_sum(
        var_sum,
        square,
        config={
            "reduce_axis": 1,
            "independent_reductions": True,
            "barrier": True,
            "include_head": True,
        },
    )
    T.TensorOp.divs(variance, var_sum, variance_factor, config={"barrier": True})
    T.TensorOp.adds(variance, variance, epsilon, config={"barrier": True})

    # normalized = (x - mean) * rsqrt(variance + eps)
    T.TensorOp.rsqrt(rstd, variance, config={"barrier": True})
    T.TensorOp.broadcast(rstd_bc, rstd, config={"barrier": True})
    T.TensorOp.mul(normalized, centered, rstd_bc, config={"barrier": True})

    # y = normalized * gamma + beta
    T.TensorOp.broadcast(gamma_bc, gamma_fp32, config={"barrier": True})
    T.TensorOp.mul(weighted, normalized, gamma_bc, config={"barrier": True})
    T.TensorOp.broadcast(beta_bc, beta_fp32, config={"barrier": True})
    T.TensorOp.add(y_fp32, weighted, beta_bc, config={"barrier": True})

    # Cast the FP32 results back to the API output dtypes before storing them.
    T.TensorOp.cast(y, y_fp32, config={"barrier": True, "include_head": True})
    T.TensorOp.cast(mean_result, mean, config={"barrier": True, "include_head": True})
    T.TensorOp.cast(rstd_result, rstd, config={"barrier": True, "include_head": True})

    T.TensorOp.store(y)
    T.TensorOp.store(mean_result)
    T.TensorOp.store(rstd_result)


@op_registry.register(OpType.LayerNorm, BackendType.THEO)
class TheoLayerNorm(TheoreticalOperator):
    operator_dsl = layer_norm

    @classmethod
    def op_input_convert(cls, op_input: dict[str, Any]):
        """Prefer the legacy dict only when its complete schema is present."""
        input_dict = op_input.get("input_dict")
        legacy_keys = {
            "m1",
            "n1",
            "m2",
            "n2",
            "m3",
            "n3",
            "m4",
            "n4",
            "input_dtype",
        }
        dict_keys = {key.lower() for key in input_dict} if input_dict else set()
        if input_dict is None or legacy_keys.issubset(dict_keys):
            return super().op_input_convert(op_input)

        # Some callers attach an unrelated/partial input_dict alongside the
        # ordinary shape interface.  Do not let it hide the usable shapes.
        shape_input = dict(op_input)
        shape_input.pop("input_dict", None)
        if "input_dtypes" not in shape_input and "input_precision" in shape_input:
            shape_input["input_dtypes"] = shape_input["input_precision"]
        if "output_dtypes" not in shape_input and "output_precision" in shape_input:
            shape_input["output_dtypes"] = shape_input["output_precision"]
        return super().op_input_convert(shape_input)

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = [
                "m1",
                "n1",
                "m2",
                "n2",
                "m3",
                "n3",
                "m4",
                "n4",
                "input_dtype",
            ]
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.{TheoLayerNorm.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 3:
            raise ValueError(f"[TheoOp.{TheoLayerNorm.op_name}]: inputs len must be 3")

        if len(output_shapes) != 3:
            raise ValueError(f"[TheoOp.{TheoLayerNorm.op_name}]: outputs len must be 3")
        if input_shapes[0][0] != output_shapes[0][0] and input_shapes[0][0] != 1:
            raise ValueError(
                f"[TheoOp.{TheoLayerNorm.op_name}]: input dim0 not match output"
            )
        if input_shapes[0][1] != output_shapes[0][1] and input_shapes[0][1] != 1:
            raise ValueError(
                f"[TheoOp.{TheoLayerNorm.op_name}]: input dim1 not match output"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            input_dtype = DType.from_str(input_dict["input_dtype"])
            return {
                "ROW": int(input_dict["m1"]),
                "COL": int(input_dict["n1"]),
                "dtype_x": input_dtype,
                "dtype_gamma": input_dtype,
                "dtype_beta": input_dtype,
                "dtype_y": input_dtype,
                "dtype_mean": input_dtype,
                "dtype_rstd": input_dtype,
            }

        x_shape, gamma_shape, _ = self.op_input.input_shapes
        norm_rank = len(gamma_shape)
        row = math.prod(x_shape[:-norm_rank]) if norm_rank < len(x_shape) else 1
        col = math.prod(gamma_shape)

        return {
            "ROW": row,
            "COL": col,
            "dtype_x": self.op_input.input_dtypes[0],
            "dtype_gamma": self.op_input.input_dtypes[1],
            "dtype_beta": self.op_input.input_dtypes[2],
            "dtype_y": self.op_input.output_dtypes[0],
            "dtype_mean": self.op_input.output_dtypes[1],
            "dtype_rstd": self.op_input.output_dtypes[2],
        }
