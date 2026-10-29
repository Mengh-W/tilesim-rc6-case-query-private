# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""按默认 mapping 和 policy 构造静态执行计划。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.backend.planning.execution_plan import ExecutionPlan, OrderingPlan, PlacementPlan
from core.backend.planning.symbols import SymbolEnv
from core.backend.planning.core_mapping import CoreBinding, CoreMappingFn, mapping_name
from core.frontend.ir.mir.core import FuncOp
from core.backend.planning.subtask_graph import SubTask, SubTaskGraph
from core.backend.planning.policies import LexicographicPolicy, SchedulingPolicy


@dataclass
class _RuntimeToken:
    """记录规划阶段一个 channel token 的生产与消费状态。"""
    produced_by: set[str] = field(default_factory=set)
    consumed_by: set[int] = field(default_factory=set)


@dataclass
class _PlanChannelRuntime:
    """在生成静态排序时校验 channel token 的可用性。"""
    graph: SubTaskGraph
    live_tokens: dict[tuple[str, object, int | None], _RuntimeToken] = field(default_factory=dict)
    live_counts: dict[tuple[str, int | None], int] = field(default_factory=dict)

    def can_run(self, subtask: SubTask) -> bool:
        """判断 subtask 是否满足当前 channel token 约束。"""
        released_by_pops: set[tuple[str, object, int | None]] = set()
        for pop in subtask.pops:
            channel = self.graph.channels.get(pop.channel)
            key = self._key(pop.channel, pop.token, subtask.cv_group)
            token = self.live_tokens.get(key)
            if token is None:
                return False
            if channel is not None and len(token.produced_by) < channel.producers:
                return False
            consumer = self._consumer_id(pop.consumer, subtask)
            if consumer in token.consumed_by:
                return False
            fanout = channel.fanout if channel is not None else 1
            if len(token.consumed_by | {consumer}) >= fanout:
                released_by_pops.add(key)
        for push in subtask.pushes:
            channel = self.graph.channels.get(push.channel)
            if channel is None:
                continue
            key = self._key(push.channel, push.token, subtask.cv_group)
            token = self.live_tokens.get(key)
            if token is not None:
                if subtask.id in token.produced_by:
                    return False
                if len(token.produced_by) >= channel.producers:
                    return False
                continue
            live = self.live_counts.get(self._live_key(key), 0)
            live -= sum(1 for released in released_by_pops if self._live_key(released) == self._live_key(key))
            if live >= channel.capacity:
                return False
        return True

    def commit(self, subtask: SubTask):
        """提交 subtask 的 push/pop，并更新 token 状态。"""
        for push in subtask.pushes:
            channel = self.graph.channels.get(push.channel)
            key = self._key(push.channel, push.token, subtask.cv_group)
            token = self.live_tokens.get(key)
            if token is None:
                token = _RuntimeToken()
                self.live_tokens[key] = token
                live_key = self._live_key(key)
                self.live_counts[live_key] = self.live_counts.get(live_key, 0) + 1
            token.produced_by.add(subtask.id)
        for pop in subtask.pops:
            channel = self.graph.channels.get(pop.channel)
            key = self._key(pop.channel, pop.token, subtask.cv_group)
            token = self.live_tokens.get(key)
            if token is None:
                raise RuntimeError(f"Pop without live token: {key}")
            consumer_id = self._consumer_id(pop.consumer, subtask)
            token.consumed_by.add(consumer_id)
            fanout = channel.fanout if channel is not None else 1
            if len(token.consumed_by) >= fanout:
                del self.live_tokens[key]
                live_key = self._live_key(key)
                current = self.live_counts.get(live_key, 0) - 1
                if current > 0:
                    self.live_counts[live_key] = current
                else:
                    self.live_counts.pop(live_key, None)

    def _key(self, channel: str, token: object, cv_group: int | None) -> tuple[str, object, int | None]:
        """构造与 channel bind 语义一致的 token 标识。"""
        channel_def = self.graph.channels.get(channel)
        return channel, token, cv_group if channel_def is None or channel_def.bind == "same_cv_group" else None

    @staticmethod
    def _live_key(key: tuple[str, object, int | None]) -> tuple[str, int | None]:
        """处理 `_live_key` 的职责。"""
        return key[0], key[2]

    def _consumer_id(self, consumer: object, subtask: SubTask) -> int:
        """处理 `_consumer_id` 的职责。"""
        if isinstance(consumer, int):
            return consumer
        return subtask.lane if subtask.lane is not None else 0


@dataclass(frozen=True)
class DefaultExecutionPlanner:
    """以 mapping 和 policy 构造可被 evaluator 重放的静态计划。"""

    cv_group_num: int = 1
    aiv_lanes_per_group: int | None = None
    core_mapping: CoreMappingFn | None = None
    scheduling_policy: SchedulingPolicy | None = None
    task_priority: dict[str, int] = field(default_factory=dict)
    symbols: SymbolEnv = field(default_factory=SymbolEnv)

    def build_func(self, func: FuncOp) -> ExecutionPlan:
        """展开函数的 subtask 图，生成 placement 和静态 ordering。"""
        if self.aiv_lanes_per_group is None:
            raise ValueError("aiv_lanes_per_group must be provided by the resolved backend")
        graph = SubTaskGraph.from_func(
            func,
            cv_group_num=self.cv_group_num,
            aiv_lanes_per_group=self.aiv_lanes_per_group,
            core_mapping=self.core_mapping,
            symbols=self.symbols,
        )
        return ExecutionPlan(
            placement=PlacementPlan(bindings={
                subtask.id: CoreBinding(
                    cv_group=subtask.cv_group,
                    lane=subtask.lane,
                    physical_core=subtask.physical_core,
                )
                for subtask in graph.subtasks
            }),
            ordering=OrderingPlan(subtask_order=tuple(self._build_order(graph))),
            metadata={
                "core_mapping": mapping_name(self.core_mapping),
                "planner": self.__class__.__name__,
                "policy": (self.scheduling_policy or LexicographicPolicy(self.task_priority)).__class__.__name__,
            },
        )

    def _build_order(self, graph: SubTaskGraph) -> list[str]:
        """在 channel 约束下按 policy 选择下一个 ready subtask。"""
        channel_runtime = _PlanChannelRuntime(graph)
        done: set[str] = set()
        order: list[str] = []
        policy = self.scheduling_policy or LexicographicPolicy(self.task_priority)
        subtask_by_id = {subtask.id: subtask for subtask in graph.subtasks}
        remaining_deps = {subtask.id: len(graph.dependencies.get(subtask.id, set())) for subtask in graph.subtasks}
        successors: dict[str, list[str]] = {subtask.id: [] for subtask in graph.subtasks}
        for dst, deps in graph.dependencies.items():
            for src in deps:
                successors.setdefault(src, []).append(dst)
        dep_ready: set[str] = {subtask_id for subtask_id, count in remaining_deps.items() if count == 0}
        while len(done) < len(graph.subtasks):
            ready = [subtask_by_id[subtask_id] for subtask_id in dep_ready if channel_runtime.can_run(subtask_by_id[subtask_id])]
            if not ready:
                pending = sorted(set(st.id for st in graph.subtasks) - done)
                raise RuntimeError(f"SubTaskGraph has no ready task; pending={pending}")
            subtask = policy.choose(ready)
            channel_runtime.commit(subtask)
            done.add(subtask.id)
            dep_ready.remove(subtask.id)
            for succ in successors.get(subtask.id, []):
                remaining_deps[succ] -= 1
                if remaining_deps[succ] == 0:
                    dep_ready.add(succ)
            order.append(subtask.id)
        return order
