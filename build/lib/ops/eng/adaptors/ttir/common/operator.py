# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import pathlib
from abc import ABC
from enum import Enum
from typing import Any, final

from core.common import OpType, BackendType, op_registry
from core.common.backend_config import CostModelSelection, FitParamKey, ResolvedBackend
from core.pipeline.basic_operator import BasicOperator
from core.pipeline.triton.ttir_to_eng_sim import ttir_to_eng_sim
from core.frontend.adaptor.ttir.ttir_utils import TTIRExtraParam


class TTIRModelLevel(Enum):
    # 最极限的模型：不考虑同步带来的额外开销
    level1 = 1
    # 工程模型：流水排布考虑张量依赖关系
    level2 = 2

    def __init__(self, level):
        self.level = level

    @staticmethod
    def from_level(level: int):
        for m in TTIRModelLevel:
            if m.level == level:
                return m
        raise ValueError(f"invalid level: {level}")


@op_registry.register(OpType.TritonOp, BackendType.ENG)
class EngTriton(BasicOperator, ABC):
    extra_param_class = TTIRExtraParam

    @property
    def operator_dsl(self):
        return None

    @property
    def extra_param_format(self):
        return TTIRExtraParam

    def _input_check(self):
        pass

    @property
    @final
    def backend_type(self):
        return BackendType.ENG


    def _adjust_coeff(self, backend_config: ResolvedBackend):
        enable_fit = self.op_input.param is not None and self.op_input.param.enable_fit
        if not enable_fit:
            return
        fit_param_input = self.op_input.param.fit_param
        if not fit_param_input:
            return
        fit_param = backend_config.eval_config.fit_param

        if FitParamKey.BW_COEFF not in fit_param:
            fit_param[FitParamKey.BW_COEFF] = fit_param_input.get('bw_coeff', 1)

        if FitParamKey.COMP_COEFF not in fit_param:
            fit_param[FitParamKey.COMP_COEFF] = fit_param_input.get('comp_coeff', 1)

        if FitParamKey.SCALAR_TIME not in fit_param:
            fit_param[FitParamKey.SCALAR_TIME] = fit_param_input.get('scalar_time', 0)

    @classmethod
    def op_input_convert(cls, op_input):
        result = super().op_input_convert(op_input)
        # TTIR SSA identifiers are case-sensitive; the generic operator input
        # converter lowercases parameter names intended for ordinary operators.
        if op_input.get('input_dict') is not None:
            result.input_dict = dict(op_input['input_dict'])
        return result

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        return self.op_input.input_dict

    def run(self):
        param: TTIRExtraParam = self.op_input.param
        path = pathlib.Path(param.ttir_path)
        if not path.exists():
            raise ValueError(f"ttir path {path} is not exist")
        with open(path, "r") as f:
            mlir = f.read()

        # shape\精度等校验
        self._input_check()

        # 动态shape生成
        dynamic_shape_dict = self._dynamic_shape_assign()

        # 获取ttir后端层级
        config = TTIRModelLevel.from_level(param.model_level)

        # 调用后端
        eval_config = self._set_eval_config()
        backend = ResolvedBackend(
            hardware=self.op_input.hardware,
            costmodel=CostModelSelection(),
            eval_config=eval_config,
            layout_format=self.op_input.layout_format,
        )
        enable_fit = self.op_input.param is not None and self.op_input.param.enable_fit
        if enable_fit:
            self._adjust_coeff(backend)
        eval_config.set_default_fit_param()
        res = ttir_to_eng_sim(mlir=mlir, dynamic_shape=dynamic_shape_dict, backend=backend, param=param)
        if enable_fit:
            res = self._post_fit(backend, res)
        return res
