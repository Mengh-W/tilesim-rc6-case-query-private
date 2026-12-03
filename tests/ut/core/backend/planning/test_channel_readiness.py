# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Channel availability can change while a task is waiting for policy selection."""
from collections import Counter

import pytest

from core.backend.planning.channel_runtime import ChannelRuntime
from core.backend.planning.default_planner import DefaultExecutionPlanner
from core.backend.planning.subtask_graph import ChannelAccess, SubTask, SubTaskGraph
from core.frontend.ir.mir.channel import ChannelDef


def _task(name, group, *, pops=(), pushes=()):
    return SubTask(
        name, name, (), {}, "AIV", group, 0, [],
        pops=[ChannelAccess("pipe", token, consumer) for token, consumer in pops],
        pushes=[ChannelAccess("pipe", token) for token in pushes],
    )


@pytest.mark.parametrize("binding", ["same_cv_group", "global"])
def test_policy_sees_all_channel_ready_tasks_in_the_original_order(binding):
    tasks = [
        _task("first", 0, pushes=(0,)), _task("second", 1, pushes=(1,)),
        _task("read_first", 0, pops=((0, 0),)), _task("read_second", 1, pops=((1, 0),)),
    ]
    graph = SubTaskGraph(tasks, {"pipe": ChannelDef("pipe", capacity=1, bind=binding)},
                         dependencies={"read_second": {"read_first"}})
    dep_ready = {task.id for task in tasks if task.id != "read_second"}
    # On a global channel, the first token holds the second writer's only slot.
    after_first = {"read_first", "second"} if binding == "same_cv_group" else {"read_first"}
    steps = iter([("first", {"first", "second"}), ("read_first", after_first),
                  ("second", {"second"}), ("read_second", {"read_second"})])

    class CheckReady:
        def choose(self, ready):
            chosen, runnable = next(steps)
            assert [task.id for task in ready] == [name for name in dep_ready if name in runnable]
            dep_ready.remove(chosen)
            if chosen == "read_first":
                dep_ready.add("read_second")
            return next(task for task in ready if task.id == chosen)

    assert DefaultExecutionPlanner(scheduling_policy=CheckReady())._build_order(graph) == [
        "first", "read_first", "second", "read_second"]


def test_unchanged_channel_pools_are_checked_once(monkeypatch):
    tasks = [_task(f"write{i}", i, pushes=(0,)) for i in range(10)]
    graph = SubTaskGraph(tasks, {"pipe": ChannelDef("pipe", capacity=1)})
    checked = Counter()
    can_run = ChannelRuntime.can_run

    def count_check(runtime, task):
        checked[task.id] += 1
        return can_run(runtime, task)

    monkeypatch.setattr(ChannelRuntime, "can_run", count_check)
    assert DefaultExecutionPlanner()._build_order(graph) == [task.id for task in tasks]
    assert checked == {task.id: 1 for task in tasks}


def test_blocked_task_on_full_global_channel_reports_pending_id():
    graph = SubTaskGraph(
        [_task("a", 0, pushes=(0,)), _task("b", 1, pushes=(1,))],
        {"pipe": ChannelDef("pipe", capacity=1, bind="global")},
    )
    with pytest.raises(RuntimeError, match=r"SubTaskGraph has no ready task; pending=\['b'\]"):
        DefaultExecutionPlanner()._build_order(graph)
