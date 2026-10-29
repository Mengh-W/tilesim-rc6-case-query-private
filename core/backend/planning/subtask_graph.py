# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 subtask_graph 相关实现。"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any

from core.backend.planning.core_mapping import (
    CoreBinding,
    CoreMappingFn,
    MappingContext,
    normalize_core_mapping,
    validate_binding,
)
from core.backend.planning.symbols import SymbolEnv
from core.common.static_expr import static_namespace
from core.frontend.ir.mir.channel import ChannelDef
from core.frontend.ir.mir.core import ForOp, FuncOp, IfOp, MirNode, MirOp, TaskOp


@dataclass(frozen=True)
class ChannelAccess:
    """处理 `ChannelAccess` 的职责。"""
    channel: str
    token: Any
    consumer: Any = None


@dataclass
class SubTask:
    """处理 `SubTask` 的职责。"""
    id: str
    task_name: str
    index: tuple[Any, ...]
    index_env: dict[str, Any]
    core_type: str
    cv_group: int | None
    lane: int | None
    body: list[MirNode]
    physical_core: int | None = None
    task_attrs: dict[str, Any] = field(default_factory=dict)
    pushes: list[ChannelAccess] = field(default_factory=list)
    pops: list[ChannelAccess] = field(default_factory=list)


@dataclass(frozen=True)
class SubTaskEdge:
    """处理 `SubTaskEdge` 的职责。"""
    src: str
    dst: str
    channel: str
    token: Any


@dataclass
class SubTaskGraph:
    """处理 `SubTaskGraph` 的职责。"""
    subtasks: list[SubTask]
    channels: dict[str, ChannelDef]
    dependencies: dict[str, set[str]] = field(default_factory=dict)
    edges: list[SubTaskEdge] = field(default_factory=list)

    @classmethod
    def from_func(
        cls,
        func: FuncOp,
        cv_group_num: int = 1,
        aiv_lanes_per_group: int = 2,
        core_mapping: CoreMappingFn | None = None,
        placement_bindings: dict[str, CoreBinding] | None = None,
        symbols: SymbolEnv | None = None,
    ) -> "SubTaskGraph":
        """处理 `from_func` 的职责。"""
        channels = {channel.name: channel for channel in func.channels}
        subtasks: list[SubTask] = []
        mapping = normalize_core_mapping(core_mapping)
        for task in (node for node in func.body if isinstance(node, TaskOp)):
            subtasks.extend(_expand_task(task, cv_group_num, aiv_lanes_per_group, mapping, placement_bindings, symbols or SymbolEnv()))

        dependencies: dict[str, set[str]] = {subtask.id: set() for subtask in subtasks}
        edges: list[SubTaskEdge] = []
        producers: dict[tuple[str, Any, int | None], list[tuple[SubTask, ChannelAccess]]] = {}
        for subtask in subtasks:
            for push in subtask.pushes:
                channel = channels.get(push.channel)
                bind_group = subtask.cv_group if channel is not None and channel.bind == "same_cv_group" else None
                producers.setdefault((push.channel, push.token, bind_group), []).append((subtask, push))

        for subtask in subtasks:
            for pop in subtask.pops:
                channel = channels.get(pop.channel)
                bind_group = subtask.cv_group if channel is not None and channel.bind == "same_cv_group" else None
                matches = producers.get((pop.channel, pop.token, bind_group), [])
                for producer, push in matches:
                    if producer.id != subtask.id:
                        dependencies[subtask.id].add(producer.id)
                        edges.append(_channel_edge(producer, subtask, pop))

        return cls(subtasks=subtasks, channels=channels, dependencies=dependencies, edges=edges)

    def ready(self, done: set[str]) -> list[SubTask]:
        """处理 `ready` 的职责。"""
        return [
            subtask for subtask in self.subtasks
            if subtask.id not in done and self.dependencies.get(subtask.id, set()).issubset(done)
        ]


def _expand_task(
    task: TaskOp,
    cv_group_num: int,
    aiv_lanes_per_group: int,
    core_mapping: CoreMappingFn,
    placement_bindings: dict[str, CoreBinding] | None = None,
    symbols: SymbolEnv | None = None,
) -> list[SubTask]:
    """处理 `_expand_task` 的职责。"""
    symbols = symbols or SymbolEnv()
    ranges = [_eval_range(rng, symbols) for rng in task.ranges]
    names = [index.name for index in task.indices]
    core_type = str(task.attrs.get("core_type", "AIV")).upper()
    subtasks: list[SubTask] = []
    for ordinal, index in enumerate(product(*(range(rng) for rng in ranges))):
        index_env = {name: value for name, value in zip(names, index)}
        ctx = MappingContext(
            task_name=task.name,
            core_type=core_type,
            index_names=tuple(names),
            index=tuple(int(value) for value in index),
            ordinal=ordinal,
            ranges=tuple(ranges),
            cv_group_num=cv_group_num,
            aiv_lanes_per_group=aiv_lanes_per_group,
        )
        binding = core_mapping(ctx)
        subtask_id = f"{task.name}{index}"
        if placement_bindings is not None and subtask_id in placement_bindings:
            binding = validate_binding(placement_bindings[subtask_id], ctx)
        subtask = SubTask(
            id=subtask_id,
            task_name=task.name,
            index=tuple(index),
            index_env=index_env,
            core_type=core_type,
            cv_group=binding.cv_group,
            lane=binding.lane,
            physical_core=binding.physical_core,
            body=task.body,
            task_attrs=dict(task.attrs),
        )
        subtask.pushes, subtask.pops = _scan_channel_accesses(task.body, index_env, symbols)
        subtasks.append(subtask)
    return subtasks


def _scan_channel_accesses(
    nodes: list[MirNode],
    env: dict[str, Any],
    symbols: SymbolEnv | None = None,
) -> tuple[list[ChannelAccess], list[ChannelAccess]]:
    """处理 `_scan_channel_accesses` 的职责。"""
    symbols = symbols or SymbolEnv()
    pushes: list[ChannelAccess] = []
    pops: list[ChannelAccess] = []
    for node in nodes:
        if isinstance(node, MirOp):
            if node.op == "ts.channel_push":
                value = node.inputs[0] if node.inputs else None
                pushes.append(ChannelAccess(
                    node.attrs["channel"],
                    _eval_expr(node.attrs["token"], env, symbols),
                ))
            elif node.op == "ts.channel_pop":
                value = node.outputs[0] if node.outputs else None
                pops.append(ChannelAccess(
                    node.attrs["channel"],
                    _eval_expr(node.attrs["token"], env, symbols),
                    _eval_expr(node.attrs.get("consumer"), env, symbols),
                ))
        elif isinstance(node, ForOp):
            sub_pushes, sub_pops = _scan_channel_accesses(node.body, env, symbols)
            pushes.extend(sub_pushes)
            pops.extend(sub_pops)
        elif isinstance(node, IfOp):
            # Shape/index predicates are concrete during planning. Scanning both
            # branches invents producers for inactive lanes (and can deadlock a
            # paired L1 reuse channel).
            condition = _eval_expr(node.condition, env, symbols)
            body = (node.then_body if condition else node.else_body) if isinstance(condition, (bool, int)) else node.then_body + node.else_body
            sub_pushes, sub_pops = _scan_channel_accesses(body, env, symbols)
            pushes.extend(sub_pushes)
            pops.extend(sub_pops)
    return pushes, pops


def _channel_edge(
    producer: SubTask,
    consumer: SubTask,
    pop: ChannelAccess,
) -> SubTaskEdge:
    """处理 `_channel_edge` 的职责。"""
    return SubTaskEdge(
        src=producer.id,
        dst=consumer.id,
        channel=pop.channel,
        token=pop.token,
    )


def _eval_range(value: Any, symbols: SymbolEnv) -> int:
    """处理 `_eval_range` 的职责。"""
    evaluated = _eval_expr(value, {}, symbols)
    if not isinstance(evaluated, int):
        raise ValueError(f"Task range must be statically known before scheduling: {value}")
    return evaluated


def _eval_expr(value: Any, env: dict[str, Any], symbols: SymbolEnv | None = None) -> Any:
    """处理 `_eval_expr` 的职责。"""
    symbols = symbols or SymbolEnv()
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if not isinstance(value, str):
        return symbols.resolve(value)
    if value in env:
        return env[value]
    resolved = symbols.resolve(value)
    if resolved != value:
        return resolved
    try:
        return eval(value, {"__builtins__": {}}, static_namespace({**symbols.values, **env}))
    except Exception:
        return value
