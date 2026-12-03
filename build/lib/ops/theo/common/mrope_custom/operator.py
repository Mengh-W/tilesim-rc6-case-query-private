# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any
from core.common import BackendType, DType, OpType, op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

from .dsl import matmul_split_mrope, mrope_golden

@op_registry.register(OpType.MropeGolden, BackendType.THEO)
class TheoMropeGolden(TheoreticalOperator):
    operator_dsl = mrope_golden

    def _input_check(self):
        pass

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        return {
            "S": 200,
            "H": 4096,
            "D": 256,
            "Q_N": 32,
            "K_N": 2,
            "dtype": DType.BF16,
        }

@op_registry.register(OpType.MatMulMrope, BackendType.THEO)
class TheoMatMulMrope(TheoreticalOperator):
    operator_dsl = matmul_split_mrope

    def _input_check(self):
        pass

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        return {
            "N": 768,
            "N_3": 768 * 3,
            "D": 128,
            "half_D": 64,
            "Q_N": 16,
            "K_N": 2,
            "dtype": DType.BF16,
        }
