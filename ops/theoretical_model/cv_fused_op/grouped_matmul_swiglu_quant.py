# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical model for GroupedMatmulSwiGLUQuant with expert NZ weights."""

from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

(
    M,
    K,
    N,
    H,
    EXPERTS,
    N1,
    K1,
    K0,
    N0,
    x_dtype,
    weight_scale_dtype,
    x_scale_dtype,
    group_dtype,
    out_dtype,
    out_scale_dtype,
) = T.define_symbol(15)
ERR_PREFIX = "[TheoOp.GroupedMatmulSwigluQuant]"


def grouped_matmul_swiglu_quant(
    x: Tensor(shape=[M, K], dtype=x_dtype, mem_loc=MemLoc.GM),
    weight_nz: Tensor(
        shape=[EXPERTS, N1, K1, K0, N0], dtype=x_dtype, mem_loc=MemLoc.GM
    ),
    weight_scale: Tensor(
        shape=[EXPERTS, N], dtype=weight_scale_dtype, mem_loc=MemLoc.GM
    ),
    x_scale: Tensor(shape=[M], dtype=x_scale_dtype, mem_loc=MemLoc.GM),
    group_list: Tensor(shape=[EXPERTS], dtype=group_dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[M, H], dtype=out_dtype, mem_loc=MemLoc.GM),
    out_scale: Tensor(shape=[M], dtype=out_scale_dtype, mem_loc=MemLoc.GM),
):
    """Grouped INT8 GEMM, affine dequantization, SwiGLU, and dynamic quant."""
    weight_nd = Tensor(shape=[K, N], dtype=x_dtype, mem_loc=MemLoc.GM)
    accum_l0c = Tensor(shape=[M, N], dtype=DType.INT32, mem_loc=MemLoc.L0C)
    accum_ub = Tensor(shape=[M, N], dtype=DType.INT32, mem_loc=MemLoc.UB)
    accum_fp32 = Tensor(shape=[M, N], dtype=DType.FP32, mem_loc=MemLoc.UB)

    weight_scale_ub = Tensor(
        shape=[EXPERTS, N], dtype=weight_scale_dtype, mem_loc=MemLoc.UB
    )
    x_scale_ub = Tensor(shape=[M], dtype=x_scale_dtype, mem_loc=MemLoc.UB)
    group_list_ub = Tensor(shape=[EXPERTS], dtype=group_dtype, mem_loc=MemLoc.UB)
    weight_scale_fp32 = Tensor(shape=[M, N], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_scale_fp32 = Tensor(shape=[M, N], dtype=DType.FP32, mem_loc=MemLoc.UB)
    dequant = Tensor(shape=[M, N], dtype=DType.FP32, mem_loc=MemLoc.UB)

    gate = Tensor(shape=[M, H], dtype=DType.FP32, mem_loc=MemLoc.UB)
    up = Tensor(shape=[M, H], dtype=DType.FP32, mem_loc=MemLoc.UB)
    sigmoid = Tensor(shape=[M, H], dtype=DType.FP32, mem_loc=MemLoc.UB)
    activated = Tensor(shape=[M, H], dtype=DType.FP32, mem_loc=MemLoc.UB)
    one = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)

    row_max = Tensor(shape=[M, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    row_max_expanded = Tensor(shape=[M, H], dtype=DType.FP32, mem_loc=MemLoc.UB)
    quant_fp32 = Tensor(shape=[M, H], dtype=DType.FP32, mem_loc=MemLoc.UB)
    out_ub = Tensor(shape=[M, H], dtype=out_dtype, mem_loc=MemLoc.UB)
    out_scale_row = Tensor(shape=[M, 1], dtype=out_scale_dtype, mem_loc=MemLoc.UB)
    out_scale_ub = Tensor(shape=[M], dtype=out_scale_dtype, mem_loc=MemLoc.UB)

    # group_list assigns rows to experts. The aggregated matrix dimensions
    # already account for all M rows, while the layout nodes capture selection
    # of the corresponding per-expert NZ weight and scale.
    T.TensorOp.as_strided(weight_nd, weight_nz)
    T.TensorOp.null_op(weight_scale_ub, weight_scale)
    T.TensorOp.null_op(x_scale_ub, x_scale)
    T.TensorOp.null_op(group_list_ub, group_list)
    T.TensorOp.gemm(accum_l0c, x, weight_nd, config={})
    T.TensorOp.null_op(accum_ub, accum_l0c)
    T.TensorOp.cast(accum_fp32, accum_ub)
    T.TensorOp.as_strided(weight_scale_fp32, weight_scale_ub)
    T.TensorOp.as_strided(x_scale_fp32, x_scale_ub)
    T.TensorOp.mul(dequant, accum_fp32, weight_scale_fp32)
    T.TensorOp.mul(dequant, dequant, x_scale_fp32)

    T.TensorOp.as_strided(gate, dequant)
    T.TensorOp.as_strided(up, dequant)
    T.TensorOp.exp(sigmoid, gate)
    T.TensorOp.adds(sigmoid, sigmoid, one)
    T.TensorOp.div(sigmoid, one, sigmoid)
    T.TensorOp.mul(activated, gate, sigmoid)
    T.TensorOp.mul(activated, activated, up)

    T.TensorOp.abs(quant_fp32, activated)
    T.TensorOp.reduce_max(row_max, quant_fp32, config={"reduce_axis": 1})
    T.TensorOp.broadcast(row_max_expanded, row_max)
    T.TensorOp.div(quant_fp32, activated, row_max_expanded)
    T.TensorOp.cast(out_ub, quant_fp32)
    T.TensorOp.cast(out_scale_row, row_max)
    T.TensorOp.as_strided(out_scale_ub, out_scale_row)
    T.TensorOp.tensor_move(out, out_ub)
    T.TensorOp.tensor_move(out_scale, out_scale_ub)
    T.TensorOp.store(out_ub)
    T.TensorOp.store(out_scale_ub)


def _nz_logical_n(weight_shape: list[int], k: int) -> int:
    if weight_shape[2] * weight_shape[3] == k:
        return weight_shape[1] * weight_shape[4]
    if weight_shape[1] * weight_shape[4] == k:
        return weight_shape[2] * weight_shape[3]
    raise ValueError(
        f"{ERR_PREFIX}: expert FRACTAL_NZ shape {weight_shape} is incompatible with K={k}"
    )


@op_registry.register(OpType.GroupedMatmulSwigluQuant, BackendType.THEO)
class TheoGroupedMatmulSwigluQuant(TheoreticalOperator):
    operator_dsl = grouped_matmul_swiglu_quant

    def _input_check(self):
        input_dict = self.op_input.input_dict
        if input_dict:
            required_keys = {
                "m",
                "k",
                "n_dynamic",
                "experts",
                "n1",
                "k1",
                "n0",
                "k0",
                "input_dtype",
                "weight_scale_dtype",
                "x_scale_dtype",
                "group_dtype",
            }
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"{ERR_PREFIX}: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) != 5:
            raise ValueError(f"{ERR_PREFIX}: inputs len must be 5")
        if len(output_shapes) != 2:
            raise ValueError(f"{ERR_PREFIX}: outputs len must be 2")
        if len(input_dtypes) != 5 or len(output_dtypes) != 2:
            raise ValueError(f"{ERR_PREFIX}: dtype count mismatch")

        x, weight_nz, weight_scale, x_scale, group_list = input_shapes
        out, out_scale = output_shapes
        if len(x) != 2 or len(weight_nz) != 5:
            raise ValueError(
                f"{ERR_PREFIX}: x must be 2D and weight must be expert 5D FRACTAL_NZ"
            )
        if len(weight_scale) != 2 or len(x_scale) != 1 or len(group_list) != 1:
            raise ValueError(
                f"{ERR_PREFIX}: weight_scale, x_scale, and group_list ranks must be 2, 1, and 1"
            )
        if len(out) != 2 or len(out_scale) != 1:
            raise ValueError(f"{ERR_PREFIX}: outputs must be [M, H] and [M]")

        n = _nz_logical_n(weight_nz, x[1])
        experts = weight_nz[0]
        if n % 2 != 0:
            raise ValueError(f"{ERR_PREFIX}: fused SwiGLU N must be even")
        if weight_scale != [experts, n]:
            raise ValueError(
                f"{ERR_PREFIX}: weight_scale shape must be [{experts}, {n}]"
            )
        if x_scale[0] != x[0] or group_list[0] != experts:
            raise ValueError(
                f"{ERR_PREFIX}: x_scale length must be M and group_list length must be expert count"
            )
        if out != [x[0], n // 2] or out_scale != [x[0]]:
            raise ValueError(
                f"{ERR_PREFIX}: output shapes must be [{x[0]}, {n // 2}] and [{x[0]}]"
            )
        if input_dtypes[0] != DType.INT8 or input_dtypes[1] != DType.INT8:
            raise ValueError(
                f"{ERR_PREFIX}: x and expert FRACTAL_NZ weight dtypes must be INT8"
            )
        if input_dtypes[4] not in (DType.INT32, DType.INT64):
            raise ValueError(f"{ERR_PREFIX}: group_list dtype must be INT32 or INT64")
        if output_dtypes[0] != DType.INT8:
            raise ValueError(f"{ERR_PREFIX}: quantized output dtype must be INT8")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "M": int(input_dict["m"]),
                "K": int(input_dict["k"]),
                "N": int(input_dict["n_dynamic"]),
                "H": int(input_dict["n_dynamic"]) // 2,
                "EXPERTS": int(input_dict["experts"]),
                "N1": int(input_dict["n1"]),
                "K1": int(input_dict["k1"]),
                "K0": int(input_dict["k0"]),
                "N0": int(input_dict["n0"]),
                "x_dtype": DType.from_str(input_dict["input_dtype"]),
                "weight_scale_dtype": DType.from_str(input_dict["weight_scale_dtype"]),
                "x_scale_dtype": DType.from_str(input_dict["x_scale_dtype"]),
                "group_dtype": DType.from_str(input_dict["group_dtype"]),
                "out_dtype": DType.from_str(
                    input_dict.get("output_dtype", input_dict["input_dtype"])
                ),
                "out_scale_dtype": DType.from_str(
                    input_dict.get("out_scale_dtype", input_dict["x_scale_dtype"])
                ),
            }

        x, weight_nz, _, _, _ = self.op_input.input_shapes
        n = _nz_logical_n(weight_nz, x[1])
        return {
            "M": x[0],
            "K": x[1],
            "N": n,
            "H": n // 2,
            "EXPERTS": weight_nz[0],
            "N1": weight_nz[1],
            "K1": weight_nz[2],
            "K0": weight_nz[3],
            "N0": weight_nz[4],
            "x_dtype": self.op_input.input_dtypes[0],
            "weight_scale_dtype": self.op_input.input_dtypes[2],
            "x_scale_dtype": self.op_input.input_dtypes[3],
            "group_dtype": self.op_input.input_dtypes[4],
            "out_dtype": self.op_input.output_dtypes[0],
            "out_scale_dtype": self.op_input.output_dtypes[1],
        }
