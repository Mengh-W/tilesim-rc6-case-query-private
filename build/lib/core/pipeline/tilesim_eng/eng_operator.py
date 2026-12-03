# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 eng_operator 相关实现。"""
from abc import ABC
from dataclasses import fields
import time
from typing import final

from core.common import BackendType
from core.common.backend_config import ResolvedBackend
from core.backend.planning.core_mapping import CoreMappingFn
from core.backend.planning.policies import SchedulingPolicy
from core.common.artifact_export import export_operator_artifacts
from core.pipeline.basic_operator import BasicOperator, OperatorResult, OutputOptions, OperatorExtraParam, StrictOperatorExtraParam
from core.pipeline.tilesim_eng.dsl_to_mir_eng_sim import dsl_to_mir_eng_sim


class EngineeringOperator(BasicOperator, ABC):

    """处理 `EngineeringOperator` 的职责。"""

    @classmethod
    def op_input_convert(cls, op_input):
        # Some existing input_dict models accept semantic parameters alongside
        # shapes. Bind them to the same typed parameters as the tensor interface.
        if issubclass(cls.extra_param_class, StrictOperatorExtraParam):
            op_input = dict(op_input)
            extra = dict(op_input.get('extra_param') or {})
            names = ({f.name for f in fields(cls.extra_param_class)} -
                     {f.name for f in fields(OperatorExtraParam)})
            named = {k.lower(): v for k, v in (op_input.get('input_dict') or {}).items()}
            for name in names & named.keys():
                if name in extra and (type(extra[name]) is not type(named[name]) or extra[name] != named[name]):
                    raise ValueError(f'Conflicting {name} in input_dict and extra_param')
                extra[name] = named[name]
            op_input['extra_param'] = extra
        return super().op_input_convert(op_input)

    def _check_last_axis(self, rank):
        axis = getattr(self.op_input.param, 'axis', None)
        if axis is None:
            return
        if type(axis) is not int or not -rank <= axis < rank:
            raise ValueError('axis must be an integer within the input rank')
        if axis % rank != rank - 1:
            raise ValueError('This model only supports the last axis')

    def _check_normalized_shape(self, gamma_shape):
        shape = getattr(self.op_input.param, 'normalized_shape', None)
        if shape is not None and (
            not isinstance(shape, (list, tuple)) or
            any(type(dim) is not int or dim <= 0 for dim in shape) or
            list(shape) != list(gamma_shape)
        ):
            raise ValueError('normalized_shape must match gamma shape')

    def _check_dense_tensors(self):
        """Validate native dense shape inputs for models that require them."""
        if self.op_input.input_dict:
            return
        inputs, outputs = self.op_input.input_shapes, self.op_input.output_shapes
        if self.op_input.layout_format not in (None, '', 'ND'):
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
                        retain_analysis_inputs=output_options.retain_analysis_inputs,
                        collect_small_packets=output_options.collect_small_packets,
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
                    retain_analysis_inputs=output_options.retain_analysis_inputs,
                    collect_small_packets=output_options.collect_small_packets,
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
