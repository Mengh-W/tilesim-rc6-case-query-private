# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any
from core.common import OpType, BackendType, MemLoc, DType
from core.common import op_registry
from core.common.backend_config import ResolvedBackend, FitParamKey
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

from .dsl import mhc_pre_sinkhorn

@op_registry.register(OpType.HcPreSinkhorn, BackendType.THEO)
class TheoHcPreSinkhorn(TheoreticalOperator):
    operator_dsl = mhc_pre_sinkhorn

    def _input_check(self):
        pass

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        shape_T = self.op_input.input_shapes[4][0]
        shape_HC = self.op_input.input_shapes[4][1]
        shape_D = self.op_input.input_shapes[4][2]
        dynamic_shape = {
            'TOK': shape_T,
            'HC': shape_HC,
            'D': shape_D,
            'MIX_HC': (2 + shape_HC) * shape_HC,
            'HC_D': shape_HC * shape_D,
            'HC_HC': shape_HC * shape_HC,
            'dtype': self.op_input.input_dtypes[4],
        }
        return dynamic_shape

    def _adjust_coeff(self, backend_config: ResolvedBackend):
        fit_param = backend_config.eval_config.fit_param

        if FitParamKey.BW_COEFF not in fit_param:
            fit_param[FitParamKey.BW_COEFF] = 0.12

        if FitParamKey.COMP_COEFF not in fit_param:
            fit_param[FitParamKey.COMP_COEFF] = 1.0

        if FitParamKey.SCALAR_TIME not in fit_param:
            fit_param[FitParamKey.SCALAR_TIME] = 0.0
