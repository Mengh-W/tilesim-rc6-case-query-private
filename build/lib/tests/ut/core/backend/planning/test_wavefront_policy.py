# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Wavefront ordering selects only ready tasks, by iteration then stage."""

from core.backend.planning.policies import WavefrontPolicy, build_policy
from core.backend.planning.subtask_graph import SubTask


def _task(name, index):
    return SubTask(name, name, index, {}, "AIV", 0, 0, [])


def test_earlier_wave_precedes_later_high_priority_stage():
    policy = WavefrontPolicy({"load": 0, "store": 1})
    earlier_store = _task("store", (0,))
    later_load = _task("load", (1,))
    assert policy.choose([later_load, earlier_store]) is earlier_store


def test_stage_priority_then_indices_break_ties_within_wave():
    policy = WavefrontPolicy({"z_load": 0, "a_store": 1})
    load0, load1 = _task("z_load", (0, 0)), _task("z_load", (0, 1))
    store = _task("a_store", (0, 0))
    assert policy.choose([store, load1, load0]) is load0
    assert policy.choose([store, load1]) is load1
    assert policy.choose([store]) is store


def test_registered_policy_accepts_scalar_tasks():
    policy = build_policy({"name": "wavefront"})
    task = _task("scalar", ())
    assert policy.choose([task]) is task
