# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供 dependence 相关实现。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.frontend.ir.mir.effects import TensorRegion
    from core.backend.planning.subtask_graph import SubTaskGraph


@dataclass
class SubTaskAccessSummary:
    """处理 `SubTaskAccessSummary` 的职责。"""
    subtask_id: str
    reads: list["TensorRegion"] = field(default_factory=list)
    writes: list["TensorRegion"] = field(default_factory=list)


def build_subtask_dependencies(
    graph: "SubTaskGraph",
    summaries: list[SubTaskAccessSummary],
) -> dict[str, set[str]]:
    """构建subtask dependencies相关内容。"""
    dependencies = {subtask.id: set(graph.dependencies.get(subtask.id, set())) for subtask in graph.subtasks}
    for earlier_index, earlier in enumerate(summaries):
        for later in summaries[earlier_index + 1:]:
            if has_region_hazard(earlier, later):
                dependencies[later.subtask_id].add(earlier.subtask_id)
    verify_subtask_dag(dependencies)
    return dependencies


def has_region_hazard(earlier: SubTaskAccessSummary, later: SubTaskAccessSummary) -> bool:
    """处理 `has_region_hazard` 的职责。"""
    return (
        any(write.may_overlap(read) for write in earlier.writes for read in later.reads)
        or any(read.may_overlap(write) for read in earlier.reads for write in later.writes)
        or any(old_write.may_overlap(new_write) for old_write in earlier.writes for new_write in later.writes)
    )


def verify_subtask_dag(dependencies: dict[str, set[str]]):
    """验证subtask dag相关内容。"""
    pending = {subtask_id: set(deps) for subtask_id, deps in dependencies.items()}
    ready = [subtask_id for subtask_id, deps in pending.items() if not deps]
    visited: set[str] = set()
    while ready:
        subtask_id = ready.pop()
        if subtask_id in visited:
            continue
        visited.add(subtask_id)
        for other_id, deps in pending.items():
            if subtask_id in deps:
                deps.remove(subtask_id)
                if not deps:
                    ready.append(other_id)
    if len(visited) != len(pending):
        cycle_nodes = sorted(subtask_id for subtask_id, deps in pending.items() if deps)
        raise RuntimeError(f"SubTaskGraph dependencies must be a DAG; cycle candidates={cycle_nodes}")
