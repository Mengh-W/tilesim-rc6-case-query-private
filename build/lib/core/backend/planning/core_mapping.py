# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""定义 subtask 到物理 core/lane 的映射基础类型与工具。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol


@dataclass(frozen=True)
class CoreBinding:
    """表示一个 subtask 的 CV 组、AIV lane 或物理 core 绑定。"""
    cv_group: int | None = None
    lane: int | None = None
    physical_core: int | None = None


@dataclass(frozen=True)
class MappingContext:
    """携带 mapping 策略计算绑定所需的 subtask 上下文。"""
    task_name: str
    core_type: str
    index_names: tuple[str, ...]
    index: tuple[int, ...]
    ordinal: int
    ranges: tuple[int, ...]
    cv_group_num: int
    aiv_lanes_per_group: int


class CoreMappingPolicy(Protocol):
    """约束可调用 mapping 策略的输入和输出。"""
    name: str

    def __call__(self, ctx: MappingContext) -> CoreBinding:
        """实现对应的 Python 协议。"""
        ...


CoreMappingFn = Callable[[MappingContext], CoreBinding]


def normalize_core_mapping(core_mapping: CoreMappingFn | CoreMappingPolicy | None) -> CoreMappingFn:
    """返回指定 mapping，或在缺省时使用 round-robin 策略。"""
    if core_mapping is not None:
        return core_mapping
    from core.backend.planning.mappings.round_robin import RoundRobinMapping
    return RoundRobinMapping()


def mapping_name(core_mapping: CoreMappingFn | CoreMappingPolicy | None) -> str:
    """返回 mapping 的稳定展示名称。"""
    if core_mapping is None:
        return "round_robin"
    return getattr(core_mapping, "name", getattr(core_mapping, "__name__", core_mapping.__class__.__name__))


def by_index(fn: Callable[..., int | CoreBinding], name: str | None = None) -> CoreMappingFn:
    """将按 task index 编写的用户函数适配为 mapping 策略。"""

    def mapper(ctx: MappingContext) -> CoreBinding:
        """以命名 index 调用用户函数并规范化绑定结果。"""
        kwargs = {key: value for key, value in zip(ctx.index_names, ctx.index)}
        mapped = fn(**kwargs)
        if isinstance(mapped, CoreBinding):
            return validate_binding(mapped, ctx)
        return binding_from_core_id(ctx, int(mapped))

    mapper.__name__ = name or getattr(fn, "__name__", "by_index")
    return mapper


def binding_from_core_id(ctx: MappingContext, core_id: int) -> CoreBinding:
    """按 core 类型将线性 core id 转换为具体绑定。"""
    if core_id < 0:
        raise ValueError(f"core_id must be non-negative, got {core_id}")
    if ctx.core_type == "AIV":
        lanes = _safe_lane_num(ctx)
        return CoreBinding(
            cv_group=_positive_mod(core_id // lanes, ctx.cv_group_num),
            lane=_positive_mod(core_id, lanes),
        )
    if ctx.core_type in {"AIC", "MIX"}:
        return CoreBinding(cv_group=_positive_mod(core_id, ctx.cv_group_num))
    return CoreBinding(physical_core=core_id)


def validate_binding(binding: CoreBinding, ctx: MappingContext) -> CoreBinding:
    """校验 binding 不超出当前 backend 的合法范围。"""
    if binding.cv_group is not None and binding.cv_group < 0:
        raise ValueError(f"cv_group must be non-negative, got {binding.cv_group}")
    if binding.lane is not None:
        if binding.lane < 0:
            raise ValueError(f"lane must be non-negative, got {binding.lane}")
        if binding.lane >= _safe_lane_num(ctx):
            raise ValueError(f"lane {binding.lane} exceeds aiv_lanes_per_group={_safe_lane_num(ctx)}")
    if binding.physical_core is not None and binding.physical_core < 0:
        raise ValueError(f"physical_core must be non-negative, got {binding.physical_core}")
    return binding


def _safe_lane_num(ctx: MappingContext) -> int:
    """处理 `_safe_lane_num` 的职责。"""
    return max(1, int(ctx.aiv_lanes_per_group or 1))


def _positive_mod(value: int, modulus: int) -> int:
    """处理 `_positive_mod` 的职责。"""
    return int(value) % max(1, int(modulus or 1))


__all__ = ["CoreBinding", "CoreMappingFn", "CoreMappingPolicy", "MappingContext", "binding_from_core_id", "by_index", "mapping_name", "normalize_core_mapping", "validate_binding"]
