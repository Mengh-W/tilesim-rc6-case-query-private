# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from dataclasses import dataclass, field
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.basic_operator import OperatorExtraParam, OperatorResult
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator


TBMM_BM, TBMM_K, TBMM_N, TBMM_DTYPE = T.define_symbol(4)


def transpose_batch_matmul(
    x1: Tensor(shape=[TBMM_BM, TBMM_K], dtype=TBMM_DTYPE, mem_loc=MemLoc.GM),
    x2: Tensor(shape=[TBMM_N, TBMM_K], dtype=TBMM_DTYPE, mem_loc=MemLoc.GM),
    y: Tensor(shape=[TBMM_BM, TBMM_N], dtype=TBMM_DTYPE, mem_loc=MemLoc.GM),
):
    """Flattened proxy for [B,M,K] x [B,K,N] -> [M,B,N].

    The production kernel implements the input/output permutations through
    address generation inside AIC.  They therefore do not introduce a
    separate vector transpose stage in the theoretical model.
    """
    y_l0c = Tensor(shape=[TBMM_BM, TBMM_N], dtype=TBMM_DTYPE, mem_loc=MemLoc.L0C)
    T.TensorOp.gemm(y_l0c, x1, x2)
    T.TensorOp.store(y_l0c)


@dataclass
class TransposeBatchMatMulExtraParam(OperatorExtraParam):
    x1_format: str = "ND"
    x2_format: str = "ND"
    perm_x1: list[int] = field(default_factory=lambda: [0, 1, 2])
    perm_x2: list[int] = field(default_factory=lambda: [0, 1, 2])
    perm_y: list[int] = field(default_factory=lambda: [1, 0, 2])
    enable_hf32: bool = False
    batch_split_factor: int = 1


@op_registry.register(OpType.TransposeBatchMatMul, BackendType.THEO)
class TheoTransposeBatchMatMul(TheoreticalOperator):
    """Theoretical AIC model for the first-version TransposeBatchMatMul API."""

    operator_dsl = transpose_batch_matmul
    extra_param_class = TransposeBatchMatMulExtraParam

    @staticmethod
    def _permuted_shape(shape: list[int], perm: list[int], name: str) -> list[int]:
        if len(shape) != 3:
            raise ValueError(f"[TheoOp.transpose_batch_matmul]: {name} must be 3-D")
        if sorted(perm) != [0, 1, 2]:
            raise ValueError(
                f"[TheoOp.transpose_batch_matmul]: {name} permutation must contain [0,1,2]"
            )
        return [shape[index] for index in perm]

    def _logical_dimensions(self) -> tuple[int, int, int, int]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return (
                int(input_dict["batch"]),
                int(input_dict["m"]),
                int(input_dict["k"]),
                int(input_dict["n"]),
            )

        param = self.op_input.param
        x1_shape = self._permuted_shape(
            self.op_input.input_shapes[0], param.perm_x1, "x1"
        )
        x2_shape = self._permuted_shape(
            self.op_input.input_shapes[1], param.perm_x2, "x2"
        )
        batch, m_size, k_size = x1_shape
        x2_batch, x2_k, n_size = x2_shape
        if batch != x2_batch:
            raise ValueError(
                "[TheoOp.transpose_batch_matmul]: x1/x2 batch dimensions must match"
            )
        if k_size != x2_k:
            raise ValueError(
                "[TheoOp.transpose_batch_matmul]: x1/x2 K dimensions must match"
            )
        return batch, m_size, k_size, n_size

    def _input_check(self):
        input_dict = self.op_input.input_dict
        if input_dict:
            required_keys = {"batch", "m", "k", "n", "input_dtype"}
            missing_keys = sorted(required_keys - input_dict.keys())
            if missing_keys:
                raise ValueError(
                    "[TheoOp.transpose_batch_matmul]: missing required input_dict "
                    f"keys {missing_keys}"
                )
            if any(int(input_dict[key]) <= 0 for key in ("batch", "m", "k", "n")):
                raise ValueError(
                    "[TheoOp.transpose_batch_matmul]: batch/m/k/n must be positive"
                )
            input_dtype = DType.from_str(input_dict["input_dtype"])
            output_dtype = DType.from_str(
                input_dict.get("output_dtype", input_dict["input_dtype"])
            )
            if input_dtype not in (DType.BF16, DType.FP16):
                raise ValueError(
                    "[TheoOp.transpose_batch_matmul]: current inputs must be BF16 or FP16"
                )
            if output_dtype != input_dtype:
                raise ValueError(
                    "[TheoOp.transpose_batch_matmul]: current output dtype must match inputs"
                )
            return

        input_shapes = self.op_input.input_shapes
        input_dtypes = self.op_input.input_dtypes
        output_shapes = self.op_input.output_shapes
        output_dtypes = self.op_input.output_dtypes
        param = self.op_input.param

        if len(input_shapes) not in (2, 4) or len(input_shapes) != len(input_dtypes):
            raise ValueError(
                "[TheoOp.transpose_batch_matmul]: inputs must be [x1,x2], "
                "or [x1,x2,bias,scale] with empty optional slots"
            )
        if len(input_shapes) == 4 and any(
            shape or dtype != DType.UNDEFINED
            for shape, dtype in zip(input_shapes[2:], input_dtypes[2:])
        ):
            raise ValueError(
                "[TheoOp.transpose_batch_matmul]: current model does not support bias or scale"
            )
        if len(output_shapes) != 1 or len(output_dtypes) != 1:
            raise ValueError(
                "[TheoOp.transpose_batch_matmul]: exactly one output is required"
            )
        if param.x1_format.upper() != "ND" or param.x2_format.upper() != "ND":
            raise ValueError(
                "[TheoOp.transpose_batch_matmul]: current model supports ND inputs only"
            )
        if param.perm_x1 not in ([0, 1, 2], [1, 0, 2]):
            raise ValueError(
                "[TheoOp.transpose_batch_matmul]: perm_x1 must be [0,1,2] or [1,0,2]"
            )
        if param.perm_x2 not in ([0, 1, 2], [0, 2, 1]):
            raise ValueError(
                "[TheoOp.transpose_batch_matmul]: perm_x2 must be [0,1,2] or [0,2,1]"
            )
        if param.perm_y != [1, 0, 2]:
            raise ValueError(
                "[TheoOp.transpose_batch_matmul]: current perm_y must be [1,0,2]"
            )
        if param.enable_hf32:
            raise ValueError(
                "[TheoOp.transpose_batch_matmul]: current model does not support HF32"
            )
        if param.batch_split_factor != 1:
            raise ValueError(
                "[TheoOp.transpose_batch_matmul]: current batch_split_factor must be 1"
            )

        batch, m_size, _, n_size = self._logical_dimensions()
        expected_output = [m_size, batch, n_size]
        if output_shapes[0] != expected_output:
            raise ValueError(
                "[TheoOp.transpose_batch_matmul]: output after perm_y must be "
                f"{expected_output}"
            )
        if input_dtypes[0] != input_dtypes[1]:
            raise ValueError(
                "[TheoOp.transpose_batch_matmul]: x1/x2 dtypes must match"
            )
        if input_dtypes[0] not in (DType.BF16, DType.FP16):
            raise ValueError(
                "[TheoOp.transpose_batch_matmul]: current inputs must be BF16 or FP16"
            )
        if output_dtypes[0] != input_dtypes[0]:
            raise ValueError(
                "[TheoOp.transpose_batch_matmul]: current output dtype must match inputs"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        batch, m_size, k_size, n_size = self._logical_dimensions()
        input_dtype = (
            DType.from_str(self.op_input.input_dict["input_dtype"])
            if self.op_input.input_dict
            else self.op_input.input_dtypes[0]
        )
        return {
            "TBMM_BM": batch * m_size,
            "TBMM_K": k_size,
            "TBMM_N": n_size,
            "TBMM_DTYPE": input_dtype,
        }

    def _batched_b_traffic_ratio(self) -> float:
        """Correct the flattened proxy's shared-B traffic to batch-unique B."""
        batch, m_size, k_size, n_size = self._logical_dimensions()
        a_elements = batch * m_size * k_size
        proxy_b_elements = k_size * n_size
        actual_b_elements = batch * k_size * n_size
        return (a_elements + actual_b_elements) / (a_elements + proxy_b_elements)

    def run(self) -> OperatorResult:
        result = super().run()

        traffic_ratio = self._batched_b_traffic_ratio()
        result.aic_mte2_time *= traffic_ratio
        for path in ("GM_2_L2", "L2_2_L1"):
            if path in result.data_transfer:
                result.data_transfer[path] *= traffic_ratio

        result.aic_time = max(
            result.aic_cube_time,
            result.aic_mte2_time,
            result.aic_fixpipe_time,
        )
        result.latency = max(result.aic_time, result.aiv_time)
        return result
