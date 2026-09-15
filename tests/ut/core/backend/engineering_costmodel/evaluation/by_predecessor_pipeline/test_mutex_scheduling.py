# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Real Phase 1/2 scheduling with synthetic independent service times."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from core.backend.backend_entity.backend_logistic import OpEntity
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline import build_predecessors as builder
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline import eval_by_predecessor as timing
from core.common.backend_config import MutexComponents
from core.common.entity import CoreUnit
from core.common.tile_op_enum import TileOpCode

A, B, C = CoreUnit.AIV_MTE2, CoreUnit.VEC, CoreUnit.AIV_MTE3


def _build(monkeypatch, events, pairs):
    mutex = MagicMock(spec=MutexComponents)
    mutex.get_mutex.side_effect = lambda unit: [
        y if unit == x else x for x, y in pairs if unit in (x, y)
    ]
    tasks = []
    for units, core, duration, barrier in events:
        op = MagicMock(spec=OpEntity)
        op.level = None
        op.op_code = TileOpCode.BARRIER if barrier else MagicMock()
        op.inputs = op.outputs = []
        op.config = {"barrier_units": units} if barrier else {}
        op.test_units = units
        op.test_duration = duration
        task = MagicMock()
        task.core_idx = core
        task.indices = {}
        task.task_end_time = 0
        task.expand.return_value = [op]
        tasks.append(task)
    monkeypatch.setattr(builder, '_get_core_units', lambda op: op.test_units)
    sops = builder.build_predecessors(tasks, MagicMock(), mutex)
    seen = set()
    for sop in sops:
        assert sop.start_time == sop.end_time == sop.duration == 0
        assert len({id(p) for p in sop.predecessors}) == len(sop.predecessors)
        assert all(id(p) in seen for p in sop.predecessors)  # no cycle/self edge
        seen.add(id(sop))
    return sops


def _schedule(monkeypatch, sops):
    monkeypatch.setattr(timing, '_get_core_units', lambda op: op.test_units)
    monkeypatch.setattr(timing, 'tile_op_dispatch', lambda tile_op, op_type:
                        SimpleNamespace(latency=tile_op.test_duration, small_pkt_transfer={}))
    engine = timing.EvalByPredecessorImpl.__new__(timing.EvalByPredecessorImpl)
    engine._to_tile_op = lambda op, units: op
    engine._add_trace = lambda *args: None
    engine._get_trace = lambda: []
    engine.data_transfer = {}
    engine.small_pkt_transfer = {}
    engine.l2_hit_stat = {}
    return engine._schedule_and_evaluate(sops)


@pytest.mark.parametrize('units', [[A, C, A], [C, A, C], [A, C] * 4, [C, A] * 4])
def test_mutex_alternation_serial_service_oracle(monkeypatch, units):
    durations = list(range(1, len(units) + 1))
    sops = _build(monkeypatch, [([u], 0, d, False) for u, d in zip(units, durations)], [(A, C)])
    for before, after in zip(sops, sops[1:]):
        assert any(p is before for p in after.predecessors)
    result = _schedule(monkeypatch, sops)
    # Independent oracle: every event conflicts, so intervals are prefix sums.
    cursor = 0
    for sop, duration in zip(sops, durations):
        assert (sop.start_time, sop.end_time) == (cursor, cursor + duration)
        cursor += duration
    assert result.latency == sum(durations)


def test_nontransitive_mutex_and_cores_keep_parallel_intervals(monkeypatch):
    events = [([A], 0, 10, False), ([C], 0, 2, False),
              ([B], 1, 7, False), ([B], 0, 3, False),
              ([A], 0, 4, False), ([C], 0, 6, False)]
    sops = _build(monkeypatch, events, [(A, B), (B, C)])
    assert sops[1].predecessors == sops[2].predecessors == []
    assert {id(p) for p in sops[3].predecessors} == {id(sops[0]), id(sops[1])}
    _schedule(monkeypatch, sops)
    # A/C are independent; B on core 0 joins both, while core 1 is independent.
    assert [(s.start_time, s.end_time) for s in sops] == [
        (0, 10), (0, 2), (0, 7), (10, 13), (13, 17), (13, 19)]


def test_multi_resource_barrier_and_regular_op_have_no_self_edges(monkeypatch):
    events = [([A, C, A], 0, 2, False), ([A, C, A], 0, 0, True),
              ([A, C], 0, 3, False)]
    sops = _build(monkeypatch, events, [(A, C)])
    assert sops[1].predecessors == [sops[0]]
    assert sops[2].predecessors == [sops[1]]
    _schedule(monkeypatch, sops)
    assert [(s.start_time, s.end_time) for s in sops] == [(0, 2), (2, 2), (2, 5)]
