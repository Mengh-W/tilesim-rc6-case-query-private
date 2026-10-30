# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 eng_operator 相关实现。"""
from abc import ABC
import time
from typing import final

from core.common import BackendType
from core.common.backend_config import ResolvedBackend
from core.backend.planning.core_mapping import CoreMappingFn
from core.backend.planning.policies import SchedulingPolicy
from core.common.artifact_export import export_operator_artifacts
from core.pipeline.basic_operator import BasicOperator, OperatorResult, OutputOptions
from core.pipeline.tilesim_eng.dsl_to_mir_eng_sim import dsl_to_mir_eng_sim


class EngineeringOperator(BasicOperator, ABC):

    """处理 `EngineeringOperator` 的职责。"""

    def _check_dense_tensors(self):
        """Validate native dense shape inputs for models that require them."""
        if self.op_input.input_dict:
            return
        inputs, outputs = self.op_input.input_shapes, self.op_input.output_shapes
        if self.op_input.layout_format not in ('', 'ND'):
            raise ValueError('This model requires ND layout')
        if not inputs or not outputs or any(
            not shape or any(type(dim) is not int or dim <= 0 for dim in shape)
            for shape in inputs + outputs
        ):
            raise ValueError('This model requires non-scalar tensors with positive dimensions')
        if (len(self.op_input.input_dtypes) != len(inputs) or
                len(self.op_input.output_dtypes) != len(outputs)):
            raise ValueError('Each input/output shape requires a dtype')

    @property
    @final
    def backend_type(self) -> BackendType:
        """所有继承子类不可重写"""
        return BackendType.ENG

    @property
    def core_mapping(self) -> CoreMappingFn | None:
        """处理 `core_mapping` 的职责。"""
        return None

    @property
    def scheduling_policy(self) -> SchedulingPolicy | None:
        """Optional ready-task ordering policy for channelized DSL pipelines."""
        return None

    @property
    def output_options(self) -> OutputOptions:
        """处理 `output_options` 的职责。"""
        param = self.op_input.param
        return param.output if param is not None else OutputOptions()

    @final
    def run(self) -> OperatorResult:
        """执行当前对象相关内容。"""
        runtime_profile: dict[str, float] = {}
        total_start = time.perf_counter()
        # shape\精度等校验
        phase_start = time.perf_counter()
        self._input_check()
        runtime_profile["input_check_s"] = time.perf_counter() - phase_start

        # 动态shape生成
        phase_start = time.perf_counter()
        dynamic_shape = self._dynamic_shape_assign()
        runtime_profile["dynamic_shape_s"] = time.perf_counter() - phase_start

        # 后端配置
        phase_start = time.perf_counter()
        eval_config = self._set_eval_config()
        backend = ResolvedBackend(
            hardware=self.op_input.hardware,
            costmodel=self.costmodel_selection,
            eval_config=eval_config,
            layout_format=self.op_input.layout_format,
        )
        runtime_profile["backend_config_s"] = time.perf_counter() - phase_start
        enable_fit = self.op_input.param is not None and self.op_input.param.enable_fit
        if enable_fit:
            phase_start = time.perf_counter()
            self._adjust_coeff(backend)
            runtime_profile["fit_adjust_s"] = time.perf_counter() - phase_start
        eval_config.set_default_fit_param()

        operator_dsl = getattr(self, "operator_dsl", None)
        core_mapping = self.core_mapping
        scheduling_policy = self.scheduling_policy
        output_options = self.output_options
        retain_trace = output_options.requires_trace()
        collect_pipe_utilization = output_options.requires_pipe_utilization()
        collect_debug_timeline = output_options.requires_debug_timeline()
        fast_mode = bool(self.op_input.param is not None and self.op_input.param.fast_mode)
        if operator_dsl is not None:
            phase_start = time.perf_counter()
            if isinstance(operator_dsl, list):
                op_result = None
                for dsl in operator_dsl:
                    dsl_res = dsl_to_mir_eng_sim(
                        operator=dsl,
                        dynamic_shape=dynamic_shape,
                        backend=backend,
                        core_mapping=core_mapping,
                        scheduling_policy=scheduling_policy,
                        retain_trace=retain_trace,
                        collect_pipe_utilization=collect_pipe_utilization,
                        collect_debug_timeline=collect_debug_timeline,
                        fast_mode=fast_mode,
                    )
                    if op_result is None:
                        op_result = dsl_res
                    else:
                        op_result.append_result(dsl_res)
            else:
                op_result = dsl_to_mir_eng_sim(
                    operator=operator_dsl,
                    dynamic_shape=dynamic_shape,
                    backend=backend,
                    core_mapping=core_mapping,
                    scheduling_policy=scheduling_policy,
                    retain_trace=retain_trace,
                    collect_pipe_utilization=collect_pipe_utilization,
                    collect_debug_timeline=collect_debug_timeline,
                    fast_mode=fast_mode,
                )
            runtime_profile["dsl_eval_total_s"] = time.perf_counter() - phase_start
        else:
            raise NotImplementedError(
                f"{self.op_name()} does not define operator_dsl. "
                "The old operator_dsl engineering fallback has been removed from the production path."
            )

        # 后处理拟合
        if enable_fit:
            phase_start = time.perf_counter()
            op_result = self._post_fit(backend, op_result)
            runtime_profile["post_fit_s"] = time.perf_counter() - phase_start
        op_result._runtime_profile.update(runtime_profile)
        phase_start = time.perf_counter()
        export_operator_artifacts(
            op_result,
            self.op_name(),
            options=output_options,
            backend=backend,
        )
        op_result._runtime_profile["artifact_export_s"] = time.perf_counter() - phase_start
        op_result._runtime_profile["operator_run_total_s"] = time.perf_counter() - total_start
        return op_result
