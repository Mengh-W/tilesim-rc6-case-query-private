# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from dataclasses import dataclass
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.basic_operator import OperatorExtraParam
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator


QBMM_M, QBMM_K, QBMM_N, QBMM_SCALE_DTYPE, QBMM_OUT_DTYPE = T.define_symbol(5)


def quant_batch_matmul_kc(
    x1: Tensor(shape=[QBMM_M, QBMM_K], dtype=DType.INT8, mem_loc=MemLoc.GM),
    x2: Tensor(shape=[QBMM_N, QBMM_K], dtype=DType.INT8, mem_loc=MemLoc.GM),
    scale: Tensor(shape=[QBMM_N], dtype=QBMM_SCALE_DTYPE, mem_loc=MemLoc.GM),
    pertoken_scale: Tensor(shape=[QBMM_M], dtype=DType.FP32, mem_loc=MemLoc.GM),
    output: Tensor(shape=[QBMM_M, QBMM_N], dtype=QBMM_OUT_DTYPE, mem_loc=MemLoc.GM),
):
    """A8W8 K-C path: INT32 GEMM followed by per-channel/per-token dequant."""
    accum = Tensor(shape=[QBMM_M, QBMM_N], dtype=DType.INT32, mem_loc=MemLoc.L0C)
    accum_fp32 = Tensor(shape=[QBMM_M, QBMM_N], dtype=DType.FP32, mem_loc=MemLoc.UB)

    scale_fp32 = Tensor(shape=[QBMM_N], dtype=DType.FP32, mem_loc=MemLoc.UB)
    scale_bc = Tensor(shape=[QBMM_M, QBMM_N], dtype=DType.FP32, mem_loc=MemLoc.UB)
    pertoken_bc = Tensor(shape=[QBMM_M, QBMM_N], dtype=DType.FP32, mem_loc=MemLoc.UB)
    dequantized = Tensor(shape=[QBMM_M, QBMM_N], dtype=DType.FP32, mem_loc=MemLoc.UB)
    output_ub = Tensor(shape=[QBMM_M, QBMM_N], dtype=QBMM_OUT_DTYPE, mem_loc=MemLoc.UB)

    T.TensorOp.gemm(accum, x1, x2)
    T.TensorOp.cast(accum_fp32, accum)
    T.TensorOp.cast(scale_fp32, scale)
    T.TensorOp.broadcast(scale_bc, scale_fp32)
    T.TensorOp.broadcast(pertoken_bc, pertoken_scale)
    T.TensorOp.mul(dequantized, accum_fp32, scale_bc)
    T.TensorOp.mul(dequantized, dequantized, pertoken_bc)
    T.TensorOp.cast(output_ub, dequantized)
    T.TensorOp.store(output_ub)


@dataclass
class QuantBatchMatmulV3ExtraParam(OperatorExtraParam):
    x1_format: str = "ND"
    x2_format: str = "FRACTAL_NZ"
    transpose_x1: bool = False
    transpose_x2: bool = False
    group_size: int = 0


@op_registry.register(OpType.QuantBatchMatmulV3, BackendType.THEO)
class TheoQuantBatchMatmulV3(TheoreticalOperator):
    """Theoretical model for 2-D A8W8 K-C QuantBatchMatmulV3."""

    operator_dsl = quant_batch_matmul_kc
    extra_param_class = QuantBatchMatmulV3ExtraParam

    def _logical_shape(self) -> tuple[int, int, int]:
        x1_shape = self.op_input.input_shapes[0]
        x2_shape = self.op_input.input_shapes[1]
        param = self.op_input.param

        if len(x1_shape) != 2:
            raise ValueError("[TheoOp.quant_batch_matmul]: x1 must be 2-D")
        if param.transpose_x1:
            raise ValueError(
                "[TheoOp.quant_batch_matmul]: current K-C model does not support transpose_x1"
            )
        m_size, k_size = x1_shape

        x2_format = param.x2_format.upper()
        if x2_format == "FRACTAL_NZ":
            if len(x2_shape) != 4:
                raise ValueError(
                    "[TheoOp.quant_batch_matmul]: FRACTAL_NZ x2 must be [N1,K1,K0,N0]"
                )
            n1, k1, k0, n0 = x2_shape
            if k0 != 16 or n0 != 32:
                raise ValueError(
                    "[TheoOp.quant_batch_matmul]: non-transposed NZ x2 must end with [16,32]"
                )
            logical_k, n_size = k1 * k0, n1 * n0
        elif x2_format == "ND":
            if len(x2_shape) != 2:
                raise ValueError("[TheoOp.quant_batch_matmul]: ND x2 must be 2-D")
            if param.transpose_x2:
                n_size, logical_k = x2_shape
            else:
                logical_k, n_size = x2_shape
        else:
            raise ValueError(
                "[TheoOp.quant_batch_matmul]: x2_format must be ND or FRACTAL_NZ"
            )

        if logical_k != k_size:
            raise ValueError("[TheoOp.quant_batch_matmul]: x1 K must match x2 K")
        return m_size, k_size, n_size

    def _kc_input(self) -> tuple[list[int], DType]:
        """Return pertoken_scale for compact-4 or canonical-6 input lists."""
        input_shapes = self.op_input.input_shapes
        input_dtypes = self.op_input.input_dtypes
        if len(input_shapes) == 4:
            return input_shapes[3], input_dtypes[3]
        if len(input_shapes) == 6:
            if input_shapes[3] or input_dtypes[3] != DType.UNDEFINED:
                raise ValueError(
                    "[TheoOp.quant_batch_matmul]: K-C v1 does not support offset"
                )
            if input_shapes[4] or input_dtypes[4] != DType.UNDEFINED:
                raise ValueError(
                    "[TheoOp.quant_batch_matmul]: K-C v1 does not support bias"
                )
            return input_shapes[5], input_dtypes[5]
        raise ValueError(
            "[TheoOp.quant_batch_matmul]: inputs must be compact "
            "[x1,x2,scale,pertoken_scale] or canonical six-slot form"
        )

    def _input_check(self):
        input_shapes = self.op_input.input_shapes
        input_dtypes = self.op_input.input_dtypes
        output_shapes = self.op_input.output_shapes
        output_dtypes = self.op_input.output_dtypes
        param = self.op_input.param

        if len(input_shapes) != len(input_dtypes):
            raise ValueError("[TheoOp.quant_batch_matmul]: input shape/dtype count mismatch")
        if len(output_shapes) != 1 or len(output_dtypes) != 1:
            raise ValueError("[TheoOp.quant_batch_matmul]: exactly one output is required")

        m_size, _, n_size = self._logical_shape()
        pertoken_shape, pertoken_dtype = self._kc_input()

        if input_shapes[2] != [n_size]:
            raise ValueError(
                "[TheoOp.quant_batch_matmul]: K-C scale must be per-channel [N]"
            )
        if pertoken_shape != [m_size]:
            raise ValueError(
                "[TheoOp.quant_batch_matmul]: K-C pertoken_scale must be [M]"
            )
        if output_shapes[0] != [m_size, n_size]:
            raise ValueError("[TheoOp.quant_batch_matmul]: output must be [M,N]")

        if input_dtypes[0:2] != [DType.INT8, DType.INT8]:
            raise ValueError(
                "[TheoOp.quant_batch_matmul]: current K-C model supports A8W8 only"
            )
        if input_dtypes[2] not in (DType.FP32, DType.BF16):
            raise ValueError(
                "[TheoOp.quant_batch_matmul]: scale must be FLOAT32 or BF16"
            )
        if pertoken_dtype != DType.FP32:
            raise ValueError(
                "[TheoOp.quant_batch_matmul]: pertoken_scale must be FLOAT32"
            )
        if output_dtypes[0] not in (DType.BF16, DType.FP16):
            raise ValueError(
                "[TheoOp.quant_batch_matmul]: current K-C output must be BF16 or FP16"
            )

        if param.x1_format.upper() != "ND":
            raise ValueError("[TheoOp.quant_batch_matmul]: current K-C x1_format must be ND")
        if param.transpose_x2:
            raise ValueError(
                "[TheoOp.quant_batch_matmul]: current FRACTAL_NZ K-C model "
                "does not support transpose_x2"
            )
        if param.group_size != 0:
            raise ValueError(
                "[TheoOp.quant_batch_matmul]: current A8W8 K-C group_size must be 0"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        m_size, k_size, n_size = self._logical_shape()
        return {
            "QBMM_M": m_size,
            "QBMM_K": k_size,
            "QBMM_N": n_size,
            "QBMM_SCALE_DTYPE": self.op_input.input_dtypes[2],
            "QBMM_OUT_DTYPE": self.op_input.output_dtypes[0],
        }
