# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""按默认 mapping 和 policy 构造静态执行计划。"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from core.backend.planning.channel_runtime import ChannelRuntime as _PlanChannelRuntime
from core.backend.planning.execution_plan import ExecutionPlan, OrderingPlan, PlacementPlan
from core.backend.planning.symbols import SymbolEnv
from core.backend.planning.core_mapping import CoreBinding, CoreMappingFn, mapping_name
from core.frontend.ir.mir.core import FuncOp
from core.backend.planning.subtask_graph import SubTaskGraph
from core.backend.planning.policies import LexicographicPolicy, SchedulingPolicy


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
        channel_runtime = _PlanChannelRuntime(graph, record_actions=False)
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
        channel_ready: dict[str, bool] = {}
        watching: dict[tuple[str, int | None], set[str]] = defaultdict(set)

        while len(done) < len(graph.subtasks):
            ready = []
            for subtask_id in dep_ready:
                task = subtask_by_id[subtask_id]
                if subtask_id not in channel_ready:
                    channel_ready[subtask_id] = channel_runtime.can_run(task)
                    for pool in channel_runtime.touched_pools(task):
                        watching[pool].add(subtask_id)
                if channel_ready[subtask_id]:
                    ready.append(task)
            if not ready:
                pending = sorted(set(st.id for st in graph.subtasks) - done)
                raise RuntimeError(f"SubTaskGraph has no ready task; pending={pending}")
            subtask = policy.choose(ready)
            channel_runtime.commit(subtask)
            done.add(subtask.id)
            dep_ready.remove(subtask.id)
            del channel_ready[subtask.id]
            for pool in channel_runtime.touched_pools(subtask):
                for waiting_id in watching.pop(pool):
                    channel_ready.pop(waiting_id, None)
            for succ in successors.get(subtask.id, []):
                remaining_deps[succ] -= 1
                if remaining_deps[succ] == 0:
                    dep_ready.add(succ)
            order.append(subtask.id)
        return order
