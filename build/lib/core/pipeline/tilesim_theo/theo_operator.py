# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 theo_operator 相关实现。"""
from abc import ABC
from typing import final

from core.common import BackendType
from core.common.backend_config import ResolvedBackend
from core.pipeline.basic_operator import BasicOperator, OperatorResult
from core.pipeline.tilesim_theo.dsl_to_theo_sim import dsl_to_theo_sim


class TheoreticalOperator(BasicOperator, ABC):

    """处理 `TheoreticalOperator` 的职责。"""
    @property
    @final
    def backend_type(self) -> BackendType:
        """所有继承子类不可重写"""
        return BackendType.THEO


    def run(self) -> OperatorResult:
        # shape\精度等校验
        """执行当前对象相关内容。"""
        self._input_check()

        # 动态shape生成
        dynamic_shape = self._dynamic_shape_assign()
        if dynamic_shape is None:
            dynamic_shape = {}

        # 后端配置
        eval_config = self._set_eval_config()
        backend = ResolvedBackend(
            hardware=self.op_input.hardware,
            costmodel=self.costmodel_selection,
            eval_config=eval_config,
            layout_format=self.op_input.layout_format,
        )
        enable_fit = self.op_input.param is not None and self.op_input.param.enable_fit
        if enable_fit:
            self._adjust_coeff(backend)
        eval_config.set_default_fit_param()

        operator_dsl = getattr(self, "operator_dsl", None)
        if operator_dsl is None:
            raise NotImplementedError(
                f"{self.op_name()} does not define operator_dsl. "
                "The old operator_dsl theoretical fallback has been removed from the production path."
            )

        if isinstance(operator_dsl, list):
            op_result = None
            for dsl in operator_dsl:
                dsl_res = dsl_to_theo_sim(operator=dsl, dynamic_shape=dynamic_shape, backend=backend)
                if op_result is None:
                    op_result = dsl_res
                else:
                    op_result.append_result(dsl_res)
        else:
            op_result = dsl_to_theo_sim(
                operator=operator_dsl,
                dynamic_shape=dynamic_shape,
                backend=backend,
            )

        # 后处理拟合
        if enable_fit:
            op_result = self._post_fit(backend, op_result)

        return op_result
