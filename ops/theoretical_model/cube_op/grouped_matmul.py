# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, MemLoc
from core.common import op_registry
from core.common.entity import DType
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

group_count, group_m, k_size, n_size, input_dtype, output_dtype = T.define_symbol(6)


def grouped_matmul(
    x_group: Tensor(shape=[group_m, k_size], dtype=input_dtype, mem_loc=MemLoc.GM),
    weight_group: Tensor(shape=[n_size, k_size], dtype=input_dtype, mem_loc=MemLoc.GM),
    output_group: Tensor(
        shape=[group_m, n_size], dtype=output_dtype, mem_loc=MemLoc.GM
    ),
):
    """Grouped matmul as repeated per-group GEMMs."""
    output_l0c = Tensor(shape=[group_m, n_size], dtype=output_dtype, mem_loc=MemLoc.L0C)

    for _ in range(group_count):
        T.TensorOp.gemm(output_l0c, x_group, weight_group)
        T.TensorOp.store(output_l0c)


@op_registry.register(OpType.GroupedMatmul, BackendType.THEO)
class TheoGroupedMatmul(TheoreticalOperator):
    operator_dsl = grouped_matmul

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {
                "group_count",
                "group_m",
                "k_size",
                "n_size",
                "input_dtype",
            }
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.grouped_matmul]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) < 2:
            raise ValueError("[TheoOp.grouped_matmul]: inputs len must be >= 2")
        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.grouped_matmul]: outputs len must be 1")
        if len(input_shapes[0]) != 2:
            raise ValueError("[TheoOp.grouped_matmul]: x must be 2D [M, K]")
        if len(input_shapes[1]) != 3:
            raise ValueError("[TheoOp.grouped_matmul]: weight must be 3D [G, K, N]")
        if len(output_shapes[0]) != 2:
            raise ValueError("[TheoOp.grouped_matmul]: output must be 2D [M, N]")

        m_size, x_k = input_shapes[0]
        groups, weight_k, weight_n = input_shapes[1]
        out_m, out_n = output_shapes[0]

        if m_size != out_m:
            raise ValueError("[TheoOp.grouped_matmul]: output M must match x M")
        if x_k != weight_k:
            raise ValueError("[TheoOp.grouped_matmul]: x K must match weight K")
        if weight_n != out_n:
            raise ValueError("[TheoOp.grouped_matmul]: output N must match weight N")
        if groups <= 0:
            raise ValueError("[TheoOp.grouped_matmul]: group count must be positive")
        if m_size % groups != 0:
            raise ValueError(
                "[TheoOp.grouped_matmul]: x M must be divisible by group count"
            )
        if len(input_dtypes) < 2 or len(output_dtypes) != 1:
            raise ValueError("[TheoOp.grouped_matmul]: dtype count mismatch")
        if input_dtypes[0] != input_dtypes[1]:
            raise ValueError("[TheoOp.grouped_matmul]: x and weight dtypes must match")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "group_count": int(input_dict["group_count"]),
                "group_m": int(input_dict["group_m"]),
                "k_size": int(input_dict["k_size"]),
                "n_size": int(input_dict["n_size"]),
                "input_dtype": DType.from_str(input_dict["input_dtype"]),
                "output_dtype": DType.from_str(
                    input_dict.get("output_dtype", input_dict["input_dtype"])
                ),
            }

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        m_size, k = input_shapes[0]
        groups, _, n = input_shapes[1]

        return {
            "group_count": groups,
            "group_m": m_size // groups,
            "k_size": k,
            "n_size": n,
            "input_dtype": self.op_input.input_dtypes[0],
            "output_dtype": self.op_input.output_dtypes[0],
        }
