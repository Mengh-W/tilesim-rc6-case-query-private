# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical lower bound for QuantBatchMatmulV3 with a FRACTAL_NZ weight."""

from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

M, K, N, N1, K1, N0, K0, x_dtype, scale_dtype, offset_dtype, out_dtype = (
    T.define_symbol(11)
)
ERR_PREFIX = "[TheoOp.QuantBatchMatmulV3]"


def quant_batch_matmul_v3(
    x: Tensor(shape=[M, K], dtype=x_dtype, mem_loc=MemLoc.GM),
    weight_nz: Tensor(shape=[N1, K1, N0, K0], dtype=x_dtype, mem_loc=MemLoc.GM),
    dequant_scale: Tensor(shape=[N], dtype=scale_dtype, mem_loc=MemLoc.GM),
    dequant_offset: Tensor(shape=[N], dtype=offset_dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[M, N], dtype=out_dtype, mem_loc=MemLoc.GM),
):
    """INT8 x INT8 GEMM followed by per-channel affine dequantization."""
    weight_nd = Tensor(shape=[K, N], dtype=x_dtype, mem_loc=MemLoc.GM)
    accum_l0c = Tensor(shape=[M, N], dtype=DType.INT32, mem_loc=MemLoc.L0C)
    accum_ub = Tensor(shape=[M, N], dtype=DType.INT32, mem_loc=MemLoc.UB)
    accum_fp32 = Tensor(shape=[M, N], dtype=DType.FP32, mem_loc=MemLoc.UB)

    scale_ub = Tensor(shape=[N], dtype=scale_dtype, mem_loc=MemLoc.UB)
    offset_ub = Tensor(shape=[N], dtype=offset_dtype, mem_loc=MemLoc.UB)
    scale_fp32 = Tensor(shape=[N], dtype=DType.FP32, mem_loc=MemLoc.UB)
    offset_fp32 = Tensor(shape=[N], dtype=DType.FP32, mem_loc=MemLoc.UB)
    scale_expanded = Tensor(shape=[M, N], dtype=DType.FP32, mem_loc=MemLoc.UB)
    offset_expanded = Tensor(shape=[M, N], dtype=DType.FP32, mem_loc=MemLoc.UB)
    dequant_fp32 = Tensor(shape=[M, N], dtype=DType.FP32, mem_loc=MemLoc.UB)
    out_ub = Tensor(shape=[M, N], dtype=out_dtype, mem_loc=MemLoc.UB)

    T.TensorOp.as_strided(weight_nd, weight_nz)
    T.TensorOp.gemm(accum_l0c, x, weight_nd, config={})

    T.TensorOp.null_op(accum_ub, accum_l0c)
    T.TensorOp.cast(accum_fp32, accum_ub)
    T.TensorOp.null_op(scale_ub, dequant_scale)
    T.TensorOp.null_op(offset_ub, dequant_offset)
    T.TensorOp.cast(scale_fp32, scale_ub)
    T.TensorOp.cast(offset_fp32, offset_ub)
    T.TensorOp.broadcast(scale_expanded, scale_fp32)
    T.TensorOp.broadcast(offset_expanded, offset_fp32)
    T.TensorOp.add(dequant_fp32, accum_fp32, offset_expanded)
    T.TensorOp.mul(dequant_fp32, dequant_fp32, scale_expanded)
    T.TensorOp.cast(out_ub, dequant_fp32)
    T.TensorOp.tensor_move(out, out_ub)
    T.TensorOp.store(out_ub)


def _nz_logical_n(weight_shape: list[int], k: int) -> int:
    if weight_shape[1] * weight_shape[2] == k:
        return weight_shape[0] * weight_shape[3]
    if weight_shape[0] * weight_shape[3] == k:
        return weight_shape[1] * weight_shape[2]
    raise ValueError(
        f"{ERR_PREFIX}: FRACTAL_NZ shape {weight_shape} is incompatible with K={k}"
    )


@op_registry.register(OpType.QuantBatchMatmulV3, BackendType.THEO)
class TheoQuantBatchMatmulV3(TheoreticalOperator):
    operator_dsl = quant_batch_matmul_v3

    def _input_check(self):
        input_dict = self.op_input.input_dict
        if input_dict:
            required_keys = {
                "m",
                "k",
                "n_dynamic",
                "n1",
                "k1",
                "n0",
                "k0",
                "x_dtype",
                "scale_dtype",
                "offset_dtype",
                "out_dtype",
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

        if len(input_shapes) != 4:
            raise ValueError(f"{ERR_PREFIX}: inputs len must be 4")
        if len(output_shapes) != 1:
            raise ValueError(f"{ERR_PREFIX}: outputs len must be 1")
        if len(input_dtypes) != 4:
            raise ValueError(f"{ERR_PREFIX}: input dtypes len must be 4")
        if len(output_dtypes) != 1:
            raise ValueError(f"{ERR_PREFIX}: output dtypes len must be 1")

        x, weight_nz, dequant_scale, dequant_offset = input_shapes
        out = output_shapes[0]
        if len(x) != 2 or len(out) != 2:
            raise ValueError(f"{ERR_PREFIX}: x and output must be 2D tensors")
        if len(weight_nz) != 4:
            raise ValueError(f"{ERR_PREFIX}: weight must be a 4D FRACTAL_NZ tensor")
        if len(dequant_scale) != 1 or len(dequant_offset) != 1:
            raise ValueError(
                f"{ERR_PREFIX}: dequant scale and offset must be 1D tensors"
            )

        n = _nz_logical_n(weight_nz, x[1])
        if out != [x[0], n]:
            raise ValueError(f"{ERR_PREFIX}: output shape must be [{x[0]}, {n}]")
        if dequant_scale[0] != n or dequant_offset[0] != n:
            raise ValueError(
                f"{ERR_PREFIX}: dequant scale and offset lengths must equal N={n}"
            )
        if input_dtypes[0] != DType.INT8 or input_dtypes[1] != DType.INT8:
            raise ValueError(
                f"{ERR_PREFIX}: x and FRACTAL_NZ weight dtypes must be INT8"
            )
        if output_dtypes[0] not in (DType.FP16, DType.BF16, DType.FP32):
            raise ValueError(f"{ERR_PREFIX}: output dtype must be FP16, BF16, or FP32")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "M": int(input_dict["m"]),
                "K": int(input_dict["k"]),
                "N_Dynamic": int(input_dict["n_dynamic"]),
                "N1": int(input_dict["n1"]),
                "K1": int(input_dict["k1"]),
                "N0": int(input_dict["n0"]),
                "K0": int(input_dict["k0"]),
                "x_dtype": DType.from_str(input_dict["x_dtype"]),
                "scale_dtype": DType.from_str(input_dict["scale_dtype"]),
                "offset_dtype": DType.from_str(input_dict["offset_dtype"]),
                "out_dtype": DType.from_str(input_dict["out_dtype"]),
            }

        x, weight_nz, _, _ = self.op_input.input_shapes
        return {
            "M": x[0],
            "K": x[1],
            "N_Dynamic": _nz_logical_n(weight_nz, x[1]),
            "N1": weight_nz[0],
            "K1": weight_nz[1],
            "N0": weight_nz[2],
            "K0": weight_nz[3],
            "x_dtype": self.op_input.input_dtypes[0],
            "scale_dtype": self.op_input.input_dtypes[2],
            "offset_dtype": self.op_input.input_dtypes[3],
            "out_dtype": self.op_input.output_dtypes[0],
        }
