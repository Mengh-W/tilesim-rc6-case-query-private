# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 subtask_graph 相关实现。"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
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
from core.frontend.ir.mir.channel import ChannelDef, ChannelMode
from core.frontend.ir.mir.core import FuncOp, IfOp, MirNode, MirOp, TaskOp
from core.frontend.ir.mir.verifier import VerifyContext, verify_task_structure


@dataclass(frozen=True)
class ChannelAccess:
    """处理 `ChannelAccess` 的职责。"""
    channel: str
    token: Any
    consumer: Any = None
    workspace_slot: int | None = None
    stage: int = 0
    fanout: int | None = None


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
    stage: int = 0


@dataclass
class SubTaskGraph:
    """处理 `SubTaskGraph` 的职责。"""
    subtasks: list[SubTask]
    channels: dict[str, ChannelDef]
    dependencies: dict[str, set[str]] = field(default_factory=dict)
    edges: list[SubTaskEdge] = field(default_factory=list)
    # Only multi-stage tokens need an entry. Multiple joined producers publish
    # one stage together on ordinary channels.
    publication_counts: dict[tuple[str, Any, int | None], int] = field(default_factory=dict)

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
        fixed_channels = {name for name, channel in channels.items() if channel.attrs.get("fixed_slots")}
        subtasks: list[SubTask] = []
        conditional_tokens = set()
        mapping = normalize_core_mapping(core_mapping)
        verify_task_structure(func.body, VerifyContext(func=func.name))
        for task in (node for node in func.body if isinstance(node, TaskOp)):
            subtasks.extend(_expand_task(task, cv_group_num, aiv_lanes_per_group, mapping,
                                         placement_bindings, symbols or SymbolEnv(), fixed_channels,
                                         channels, conditional_tokens))

        dependencies: dict[str, set[str]] = {subtask.id: set() for subtask in subtasks}
        edges: list[SubTaskEdge] = []
        producers: dict[tuple[str, Any, int | None, int], list[tuple[SubTask, ChannelAccess]]] = {}
        for subtask in subtasks:
            for push in subtask.pushes:
                channel = channels.get(push.channel)
                bind_group = subtask.cv_group if channel is not None and channel.bind == "same_cv_group" else None
                key = push.channel, push.token, bind_group, push.stage
                if push.stage and key[:3] in conditional_tokens:
                    raise ValueError(f"Staged token {key[:3]} requires statically resolved channel branches")
                if push.fanout is not None and key[:3] in conditional_tokens:
                    raise ValueError(f"Per-publication fanout for {key[:3]} requires statically resolved channel branches")
                producers.setdefault(key, []).append((subtask, push))

        # Ordinary pipes with an unresolved predicate have no exact participant set until execution.
        unchecked_tokens = {key for key in conditional_tokens if key[0] not in fixed_channels}
        publication_counts = {}
        for channel_name, token, bind_group, stage in producers:
            if stage:
                key = channel_name, token, bind_group
                # Include the initial stage 0 and count each subsequent stage once.
                publication_counts[key] = publication_counts.get(key, 1) + 1
        readers: dict[tuple[str, Any, int | None, int], list[int]] = {}
        for subtask in subtasks:
            for pos, pop in enumerate(subtask.pops):
                channel = channels.get(pop.channel)
                if channel is not None and channel.mode == ChannelMode.BROADCAST and type(pop.consumer) is not int:
                    raise ValueError(f"Channel {pop.channel} consumer must resolve to an integer reader ID, "
                                     f"got {pop.consumer!r} in {subtask.id}")
                bind_group = subtask.cv_group if channel is not None and channel.bind == "same_cv_group" else None
                key = (pop.channel, pop.token, bind_group, pop.stage)
                matches = producers.get(key, [])
                if channel is not None and key[:3] not in unchecked_tokens:
                    if not matches:
                        if channel.attrs.get("external") and pop.channel not in fixed_channels:
                            continue
                        raise ValueError(f"Token has no producer: {key}")
                    if pop.channel in fixed_channels:
                        subtask.pops[pos] = replace(pop, workspace_slot=matches[0][1].workspace_slot)
                    readers.setdefault(key, []).append(pop.consumer if channel.mode == ChannelMode.BROADCAST else 0)
                for producer, push in matches:
                    if producer.id != subtask.id:
                        dependencies[subtask.id].add(producer.id)
                        edges.append(_channel_edge(producer, subtask, pop))

        _validate_publications(channels, producers, readers, unchecked_tokens)
        return cls(subtasks=subtasks, channels=channels, dependencies=dependencies, edges=edges,
                   publication_counts=publication_counts)

    def ready(self, done: set[str]) -> list[SubTask]:
        """处理 `ready` 的职责。"""
        return [
            subtask for subtask in self.subtasks
            if subtask.id not in done and self.dependencies.get(subtask.id, set()).issubset(done)
        ]


def _validate_publications(channels, producers, readers, unchecked_tokens):
    """Match each publication to its readers and retain the physical slot across stages."""
    for key, writes in producers.items():
        if key[0] not in channels or key[:3] in unchecked_tokens:
            continue
        channel = channels[key[0]]
        fanout = writes[0][1].fanout or channel.fanout
        if any((push.fanout or channel.fanout) != fanout for _, push in writes):
            raise ValueError(f"Producers disagree on fanout for token {key}")
        if len(writes) != channel.producers or len({task.id for task, _ in writes}) != channel.producers:
            raise ValueError(f"Token {key} requires {channel.producers} distinct producers")
        consumers = readers.get(key, [])
        if len(consumers) != fanout or len(set(consumers)) != fanout:
            raise ValueError(f"Token {key} requires {fanout} distinct consumers")
        if not channel.attrs.get("fixed_slots"):
            continue
        slot = writes[0][1].workspace_slot
        for _, push in writes:
            if type(push.workspace_slot) is not int or push.workspace_slot < 0:
                raise ValueError(f"Invalid workspace_slot {push.workspace_slot!r} for fixed-slot token {key}")
            if push.workspace_slot != slot:
                raise ValueError(f"Producers disagree on workspace_slot for token {key}")
        stage = key[3]
        if stage:
            previous_key = (*key[:3], stage - 1)
            if previous_key not in producers:
                raise ValueError(f"Fixed-slot token {key} has no preceding stage {stage - 1}")
            if producers[previous_key][0][1].workspace_slot != slot:
                raise ValueError(f"All stages of fixed-slot token {key[:3]} must use the same slot")


def _expand_task(
    task: TaskOp,
    cv_group_num: int,
    aiv_lanes_per_group: int,
    core_mapping: CoreMappingFn,
    placement_bindings: dict[str, CoreBinding] | None,
    symbols: SymbolEnv,
    fixed_channels: set[str],
    channels: dict[str, ChannelDef],
    conditional_tokens: set[tuple[str, Any, int | None]],
) -> list[SubTask]:
    """处理 `_expand_task` 的职责。"""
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
        unresolved = set()
        accesses = _scan_channel_accesses(task.body, index_env, symbols, fixed_channels, unresolved)
        for name, token in unresolved:
            channel = channels.get(name)
            if channel is None:
                continue
            if channel.attrs.get("ordered_tokens"):
                raise ValueError(f"Ordered pipe {name} requires statically resolved channel branches")
            group = subtask.cv_group if channel.bind == "same_cv_group" else None
            conditional_tokens.add((name, token, group))
        for method, access in accesses:
            channel = channels.get(access.channel)
            if channel is not None:
                channel.validate_stage(access.stage)
                if access.fanout is not None:
                    fanout = _eval_expr(access.fanout, index_env, symbols)
                    channel.validate_push_fanout(fanout)
                    access = replace(access, fanout=fanout)
            elif access.stage:
                raise ValueError(f"Undefined staged channel {access.channel}")
            if method == "push":
                if access.stage and any(pop.channel == access.channel and pop.token == access.token
                                        and pop.stage + 1 != access.stage for pop in subtask.pops):
                    raise ValueError(f"A task changing the stage must publish the next stage: {subtask.id}")
                subtask.pushes.append(access)
            else:
                if any(pop.channel == access.channel and pop.token == access.token and pop.stage != access.stage
                       for pop in subtask.pops):
                    raise ValueError(f"A task may consume only one stage of a token: {subtask.id}")
                if any(push.channel == access.channel and push.token == access.token and push.stage > 0
                       for push in subtask.pushes):
                    raise ValueError(f"Pop must precede the next stage push in {subtask.id}")
                subtask.pops.append(access)
        if fixed_channels:
            pushed = [a.channel for a in subtask.pushes if a.channel in fixed_channels]
            if len(set(pushed)) != len(pushed):
                raise ValueError(f"Each fixed-slot pipe accepts at most one push per subtask: {subtask.id}")
        subtasks.append(subtask)
    return subtasks


def _scan_channel_accesses(
    nodes: list[MirNode],
    env: dict[str, Any],
    symbols: SymbolEnv,
    fixed_channels: set[str],
    unresolved: set[tuple[str, Any]],
) -> list[tuple[str, ChannelAccess]]:
    """处理 `_scan_channel_accesses` 的职责。"""
    symbols = symbols or SymbolEnv()
    accesses: list[tuple[str, ChannelAccess]] = []
    for node in nodes:
        if isinstance(node, MirOp):
            if node.op in {"ts.channel_push", "ts.channel_pop"}:
                name = node.attrs["channel"]
                token = _eval_expr(node.attrs["token"], env, symbols)
                stage = _eval_expr(node.attrs.get("stage", 0), env, symbols)
                if node.op == "ts.channel_push":
                    slot = (_eval_expr(node.attrs.get("workspace_slot"), env, symbols)
                            if fixed_channels and name in fixed_channels else None)
                    fanout = node.attrs.get("fanout")
                    accesses.append(("push", ChannelAccess(name, token, workspace_slot=slot, stage=stage, fanout=fanout)))
                else:
                    consumer = _eval_expr(node.attrs.get("consumer"), env, symbols)
                    accesses.append(("pop", ChannelAccess(name, token, consumer, stage=stage)))
        elif isinstance(node, IfOp):
            # Shape/index predicates are concrete during planning. Scanning both
            # branches invents producers for inactive lanes (and can deadlock a
            # paired L1 reuse channel).
            condition = _eval_expr(node.condition, env, symbols)
            body = (node.then_body if condition else node.else_body) if isinstance(condition, (bool, int)) else node.then_body + node.else_body
            nested = _scan_channel_accesses(body, env, symbols, fixed_channels, unresolved)
            if not isinstance(condition, (bool, int)):
                unresolved.update((a.channel, a.token) for _, a in nested)
            accesses.extend(nested)
    return accesses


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
        stage=pop.stage,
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
