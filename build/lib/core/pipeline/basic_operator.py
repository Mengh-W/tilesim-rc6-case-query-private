# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 basic_operator 相关实现。"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, final

from core.arch import HardwareTarget, ResolvedHardware, resolve_hardware
from core.common.backend_config import CostModelSelection, ResolvedBackend, FitParamKey, EvalConfig, L2CachePolicy
from core.common import BackendType
from core.common.entity import DType
from core.common.l2_cache import L2Statistics


@dataclass
class OutputOptions:
    """处理 `OutputOptions` 的职责。"""

    output_dir: str | Path | None = None
    retain_trace: bool = True
    retain_debug_timeline: bool = False
    collect_pipe_utilization: bool | None = None
    export_chrome_trace: bool = False
    export_event_trace: bool = False
    export_pipe_utilization: bool = False
    export_diagnostics: bool = False
    # Keep lowered modules and execution inputs for in-process static analysis.
    retain_analysis_inputs: bool = False
    collect_small_packets: bool = False

    @classmethod
    def from_dict(cls, data: dict | None) -> "OutputOptions":
        """处理 `from_dict` 的职责。"""
        if not data:
            return cls()
        field_names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in field_names})

    def enabled(self) -> bool:
        """处理 `enabled` 的职责。"""
        return self.export_chrome_trace or self.export_event_trace or self.export_pipe_utilization or self.export_diagnostics

    def requires_trace(self) -> bool:
        """处理 `requires_trace` 的职责。"""
        return self.retain_trace or self.export_chrome_trace or self.export_event_trace

    def requires_pipe_utilization(self) -> bool:
        """处理 `requires_pipe_utilization` 的职责。"""
        if self.collect_pipe_utilization is not None:
            return self.collect_pipe_utilization or self.export_pipe_utilization
        return self.export_pipe_utilization

    def requires_debug_timeline(self) -> bool:
        """处理 `requires_debug_timeline` 的职责。"""
        return self.retain_debug_timeline or self.export_event_trace


@dataclass
class OperatorExtraParam:
    # 是否开启拟合，比如为了覆盖开箱性能，需要按照一定的拟合系数进行时间调整
    """处理 `OperatorExtraParam` 的职责。"""
    enable_fit: bool = False
    # 拟合系数
    fit_param: dict[str, float] = field(default_factory=dict)
    # 工程可达的寻优参数
    tuning_candidates: list[dict[str, Any]] = field(default_factory=list)
    # 允许在缺少 vfsimulator 时使用显式 VF fallback，仅用于结构/本地精度校验
    allow_vf_fallback: bool = False
    # Fast evaluation: estimate latency from the statically heaviest CV group
    # and replay repeated subtask profiles when detailed event trace is disabled.
    fast_mode: bool = False
    l2_cache: L2CachePolicy | dict | None = None
    copy_overlap: bool | None = None
    strict_costmodel_status: bool | None = None
    # Optional output artifacts: trace.json, events.json and msprof-style CSVs.
    output: OutputOptions = field(default_factory=OutputOptions)

    @classmethod
    def from_dict(cls, data: dict):
        """处理 `from_dict` 的职责。"""
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in field_names}
        if isinstance(filtered.get("output"), dict):
            filtered["output"] = OutputOptions.from_dict(filtered["output"])
        return cls(**filtered)


class StrictOperatorExtraParam(OperatorExtraParam):
    """Native model parameters whose unknown fields must never be discarded."""

    @classmethod
    def from_dict(cls, data: dict):
        unknown = set(data) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"{cls.__name__}: unknown extra_param fields: {sorted(unknown)}")
        return super().from_dict(data)


@dataclass
class OperatorInput:
    """处理 `OperatorInput` 的职责。"""
    target: HardwareTarget
    input_dict: dict = None
    input_shapes: list[list[int]] = None
    output_shapes: list[list[int]] = None
    input_dtypes: list[DType] = None
    output_dtypes: list[DType] = None
    # shape表达的格式，比如BNSD
    layout_format: str = None
    param: OperatorExtraParam = None
    hardware: ResolvedHardware = field(init=False, repr=False)
    aic_core_num: int = field(init=False)
    aiv_core_num: int = field(init=False)

    def __post_init__(self):
        """初始化派生状态。"""
        self.hardware = resolve_hardware(self.target)
        self.aic_core_num = self.hardware.aic_core_num
        self.aiv_core_num = self.hardware.aiv_core_num
        if self.param is not None and not issubclass(self.param.__class__, OperatorExtraParam):
            raise ValueError(f'传入额外参数必须是继承至OperatorExtraParam的类')

    @property
    def accelerator(self) -> str:
        """兼容旧代码的 accelerator 配置路径访问。

        CustomHardwareTarget 返回其 config_path；BuiltinHardwareTarget 返回
        内置架构的配置路径（旧代码用该路径 load_arc_config）。
        """
        from core.arch.config_paths import builtin_arch_config_path
        from core.arch.target import CustomHardwareTarget

        if isinstance(self.target, CustomHardwareTarget):
            return str(self.target.config_path)
        return str(builtin_arch_config_path(self.target.arch))


@dataclass
class MirAnalysisInput:
    """One lowered module and its resolved inputs; never part of the JSON protocol.

    References are retained without copying. Analyzers must treat them as read-only.
    Separate entries preserve the bindings of multi-stage DSL operators.
    """
    module: Any
    backend: ResolvedBackend
    symbols: Any
    # Exact original placement/options, used for candidate replay.
    evaluation_request: Any = None
    # Optional lazy source preparation, invoked only by load-balance analysis.
    # Ordinary prediction retains and evaluates its original module unchanged.
    load_balance_factory: Callable[[int], "MirAnalysisInput"] | None = None


@dataclass
class OperatorResult:
    """处理 `OperatorResult` 的职责。"""
    latency: float = 0.0
    aic_time: float = 0.0
    aic_cube_time: float = 0.0
    aic_mte2_time: float = 0.0
    aic_mte1_time: float = 0.0
    aic_fixpipe_time: float = 0.0
    aiv_time: float = 0.0
    aiv_vec_time: float = 0.0
    aiv_mte2_time: float = 0.0
    aiv_mte3_time: float = 0.0
    data_transfer: dict = field(default_factory=dict)
    small_pkt_transfer: dict = field(default_factory=dict)
    trace: list = None
    tuning_result: dict = field(default_factory=dict)
    aic_cycles: int = 0
    aiv_cycles: int = 0
    l2_access_rate: float = 0.0
    l2_statistics: L2Statistics | None = None
    resource_busy_time: dict = field(default_factory=dict)
    pipe_utilization: list = field(default_factory=list)
    _diagnostics: dict = field(default_factory=dict, repr=False)
    _runtime_profile: dict = field(default_factory=dict, repr=False)
    mir_inputs: list[MirAnalysisInput] = field(default_factory=list, repr=False)
    # kernel 启动开销（移植自 master C-4）：body 时延与启动 overhead 分离计账
    kernel_body_latency: float = 0.0
    kernel_launch_overhead: float = 0.0

    # Public, JSON-compatible report; None means analysis was not requested.
    bottleneck_analysis: dict | list[dict] | None = None

    def append_result(self, op_result: 'OperatorResult'):
        """处理 `append_result` 的职责。"""
        trace_time_offset = _trace_end(self.trace)
        trace_id_offset = _trace_max_event_id(self.trace)
        self.latency += op_result.latency
        self.aic_time += op_result.aic_time
        self.aic_cube_time += op_result.aic_cube_time
        self.aic_mte2_time += op_result.aic_mte2_time
        self.aic_mte1_time += op_result.aic_mte1_time
        self.aic_fixpipe_time += op_result.aic_fixpipe_time
        self.aiv_time += op_result.aiv_time
        self.aiv_vec_time += op_result.aiv_vec_time
        self.aiv_mte2_time += op_result.aiv_mte2_time
        self.aiv_mte3_time += op_result.aiv_mte3_time
        if op_result.l2_statistics is not None:
            if self.l2_statistics is None:
                self.l2_statistics = L2Statistics()
            self.l2_statistics.add(op_result.l2_statistics)
            self.l2_access_rate = self.l2_statistics.hit_rate
        for resource, busy in op_result.resource_busy_time.items():
            self.resource_busy_time[resource] = self.resource_busy_time.get(resource, 0.0) + busy
        self.pipe_utilization.extend(op_result.pipe_utilization)
        self.mir_inputs.extend(op_result.mir_inputs)
        self._diagnostics = _merge_tuning_value(self._diagnostics, op_result._diagnostics)
        self._runtime_profile = _merge_tuning_value(self._runtime_profile, op_result._runtime_profile)
        self.kernel_body_latency += op_result.kernel_body_latency
        self.kernel_launch_overhead += op_result.kernel_launch_overhead
        data_path_set = set(self.data_transfer.keys()) | set(op_result.data_transfer.keys())
        for path in data_path_set:
            self.data_transfer[path] = self.data_transfer.get(path, 0) + op_result.data_transfer.get(path, 0)
        for path, size in op_result.small_pkt_transfer.items():
            self.small_pkt_transfer[path] = self.small_pkt_transfer.get(path, 0) + size
        trace = []
        if self.trace is not None:
            trace.extend(self.trace)
        if op_result.trace is not None:
            trace.extend(_offset_trace(op_result.trace, trace_time_offset, trace_id_offset))
        self.trace = trace
        tuning_key_set = set(self.tuning_result.keys()) | set(op_result.tuning_result.keys())
        for key in tuning_key_set:
            if key == "small_packets":
                current = self.tuning_result.get(key)
                incoming = op_result.tuning_result.get(key)
                stages = []
                for report in (current, incoming):
                    if report is not None:
                        stages.extend(report.get("stages", [report]))
                self.tuning_result[key] = {"stages": stages}
                continue
            if key == "l2_cache":
                current = self.tuning_result.get(key, {})
                incoming = op_result.tuning_result.get(key, {})
                runs = list(current.get("runs", [current] if current else []))
                runs.extend(incoming.get("runs", [incoming] if incoming else []))
                self.tuning_result[key] = {"runs": runs, **self.l2_statistics.to_dict()}
                continue
            self.tuning_result[key] = _merge_tuning_value(
                self.tuning_result.get(key),
                op_result.tuning_result.get(key),
            )
        if trace:
            segments = self.tuning_result.setdefault("trace_segments", [])
            if not segments:
                segments.append({"start": 0.0, "end": trace_time_offset})
            segments.append({"start": trace_time_offset, "end": _trace_end(trace)})

    def print_format(self):
        """处理 `print_format` 的职责。"""
        print(f'latency: {self.latency}')
        print(
            f'--aic_time: {self.aic_time}\n'
            f'--aic_cube_time: {self.aic_cube_time}\n'
            f'--aic_mte1_time: {self.aic_mte1_time}\n'
            f'--aic_mte2_time: {self.aic_mte2_time}\n'
            f'--aic_fixpipe_time: {self.aic_fixpipe_time}\n'
            f'--aiv_time: {self.aiv_time}\n'
            f'--aiv_vec_time: {self.aiv_vec_time}\n'
            f'--aiv_mte2_time: {self.aiv_mte2_time}\n'
            f'--aiv_mte3_time: {self.aiv_mte3_time}\n'
        )


def _merge_tuning_value(left, right):
    """合并tuning value相关内容。"""
    if left is None:
        return right
    if right is None:
        return left
    if isinstance(left, list) and isinstance(right, list):
        return left + right
    if isinstance(left, dict) and isinstance(right, dict):
        merged = dict(left)
        for key, value in right.items():
            merged[key] = _merge_tuning_value(merged.get(key), value)
        return merged
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left + right
    return right


def _trace_end(trace: list | None) -> float:
    """处理 `_trace_end` 的职责。"""
    return max((float(event.get("end") or 0.0) for event in trace or []), default=0.0)


def _trace_max_event_id(trace: list | None) -> int:
    """处理 `_trace_max_event_id` 的职责。"""
    return max((int(event.get("event_id") or 0) for event in trace or []), default=0)


def _offset_trace(trace: list, time_offset: float, event_id_offset: int) -> list[dict]:
    """处理 `_offset_trace` 的职责。"""
    if not trace:
        return []
    shifted = []
    for event in trace:
        item = dict(event)
        if "start" in item:
            item["start"] = float(item["start"] or 0.0) + time_offset
        if "end" in item:
            item["end"] = float(item["end"] or 0.0) + time_offset
        if "event_id" in item:
            item["event_id"] = int(item["event_id"] or 0) + event_id_offset
        predecessors = []
        for pred in item.get("predecessors") or []:
            pred_item = dict(pred)
            if "event_id" in pred_item:
                pred_item["event_id"] = int(pred_item["event_id"] or 0) + event_id_offset
            predecessors.append(pred_item)
        if predecessors:
            item["predecessors"] = predecessors
        shifted.append(item)
    return shifted


@dataclass
class BasicOperator(ABC):
    """处理 `BasicOperator` 的职责。"""
    extra_param_class = OperatorExtraParam
    costmodel_selection = CostModelSelection()
    operator_dsl = None

    @final
    def op_name(self):
        """处理 `op_name` 的职责。"""
        return self.__class__.__name__

    @property
    @abstractmethod
    def backend_type(self) -> BackendType:
        """处理 `backend_type` 的职责。"""
        pass

    @final
    def __init__(self, op_input: OperatorInput):
        """初始化实例。"""
        self.op_input = op_input

    @abstractmethod
    def _input_check(self):
        """处理 `_input_check` 的职责。"""
        pass

    @abstractmethod
    def _dynamic_shape_assign(self) -> dict[str, Any]:
        """处理 `_dynamic_shape_assign` 的职责。"""
        pass

    def _set_eval_config(self) -> EvalConfig:
        """设置eval config相关内容。"""
        param = self.op_input.param
        eval_config = EvalConfig(
            fit_param=param.fit_param if param else {},
            allow_vf_fallback=param.allow_vf_fallback if param else False,
            l2_cache=param.l2_cache if param else None,
            copy_overlap=param.copy_overlap if param else None,
            strict_costmodel_status=param.strict_costmodel_status if param else None,
        )
        if self.backend_type != BackendType.ENG:
            from core.common.backend_config import theoretical_eval_config
            eval_config = theoretical_eval_config(eval_config)
        return eval_config

    def _post_fit(self, backend_config: ResolvedBackend, op_result: OperatorResult) -> OperatorResult:
        """拟合的情况下，添加后处理的拟合逻辑"""
        fit_param = backend_config.eval_config.fit_param
        scalar_time = fit_param.get(FitParamKey.SCALAR_TIME, 0)
        latency = max(scalar_time, op_result.latency)
        op_result.latency = latency
        return op_result

    def _adjust_coeff(self, backend_config: ResolvedBackend):
        """通过设定拟合系数，对不同的系数进行拟合"""
        fit_param = backend_config.eval_config.fit_param

        if FitParamKey.BW_COEFF not in fit_param:
            fit_param[FitParamKey.BW_COEFF] = 1

        if FitParamKey.COMP_COEFF not in fit_param:
            fit_param[FitParamKey.COMP_COEFF] = 1

        if FitParamKey.SCALAR_TIME not in fit_param:
            fit_param[FitParamKey.SCALAR_TIME] = 0

    @abstractmethod
    def run(self) -> OperatorResult:
        """执行当前对象相关内容。"""
        pass

    @classmethod
    def op_input_convert(cls, op_input: dict[str, Any]) -> OperatorInput:
        """处理 `op_input_convert` 的职责。"""
        profiling_keys = [
            'input_shapes',
            'output_shapes',
            'input_dtypes',
            'output_dtypes'
        ]
        if 'target' not in op_input:
            raise ValueError('op_input must have info: target')
        for name in ('aic_core_num', 'aiv_core_num'):
            if name in op_input:
                raise TypeError(f'{name} must be set on HardwareTarget')
        if op_input.get('input_dict') is None:
            for key in profiling_keys:
                if key not in op_input:
                    raise ValueError(f'op_input must have info: {key}')

        if op_input.get('extra_param') is None:
            extra_param = cls.extra_param_class()
        else:
            param_format = cls.extra_param_class
            if not isinstance(param_format, type) or not issubclass(param_format, OperatorExtraParam):
                raise ValueError('illegal extra_param format')
            extra_param = param_format.from_dict(op_input.get('extra_param'))
        ret = OperatorInput(
            target=op_input.get('target'),
            layout_format=op_input.get('layout_format', ''),
            param=extra_param,
        )
        if op_input.get('input_dict') is not None:
            input_dict = {k.lower(): v for k, v in op_input['input_dict'].items()}  # key全部转为小写
            ret.input_dict = input_dict
        else:
            ret.input_shapes = op_input.get('input_shapes')
            ret.output_shapes = op_input.get('output_shapes')
            ret.input_dtypes = [DType.from_str(d) for d in op_input.get('input_dtypes')]
            ret.output_dtypes = [DType.from_str(d) for d in op_input.get('output_dtypes')]
        return ret
