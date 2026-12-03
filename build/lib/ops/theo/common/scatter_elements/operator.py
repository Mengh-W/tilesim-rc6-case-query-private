# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.

from typing import Any
from core.common.backend_config import FitParamKey, ResolvedBackend
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType

from .dsl import scatter_elements

@op_registry.register(OpType.ScatterElements, BackendType.THEO)
class TheoScatterElements(TheoreticalOperator):
    operator_dsl = scatter_elements
    operator_dsl = scatter_elements

    def _input_check(self):
        pass

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        pass

    def _adjust_coeff(self, backend_config: ResolvedBackend):
        fit_param = backend_config.eval_config.fit_param

        if FitParamKey.BW_COEFF not in fit_param:
            fit_param[FitParamKey.BW_COEFF] = 0.0

        if FitParamKey.COMP_COEFF not in fit_param:
            fit_param[FitParamKey.COMP_COEFF] = 0.0

        if FitParamKey.SCALAR_TIME not in fit_param:
            fit_param[FitParamKey.SCALAR_TIME] = 59.72
