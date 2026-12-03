# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

import json

from core.common.trace_export import (
    TILESIM_TRACE_SCHEMA_VERSION,
    load_tilesim_trace,
    operator_result_to_tilesim_trace,
    write_tilesim_trace,
)
from core.pipeline.basic_operator import OperatorResult


def _make_result() -> OperatorResult:
    result = OperatorResult()
    result.latency = 12.5
    result.aic_cube_time = 3.0
    result.aic_cycles = 1000
    result.aiv_cycles = 2000
    result.trace = [
        {
            "event_id": 0,
            "task_id": "qk",
            "subtask_id": "qk_0",
            "op": "MMAD",
            "resource": "cube",
            "resource_id": "cube:cv0",
            "start": 0.0,
            "end": 2.0,
            "duration": 2.0,
            "data_transfer": {"L1_2_L0A": 2048},
            "predecessors": [],
        }
    ]
    result.tuning_result = {
        "event_summary": {"event_count": 1, "op_counts": {"MMAD": 1}},
        "component_latency": {"aic": 2.0, "aic_cube": 3.0},
    }
    return result


def test_tilesim_trace_has_stable_schema_and_metadata():
    trace = operator_result_to_tilesim_trace(_make_result(), op_name="EngFlashAttention")
    assert trace["schema_version"] == TILESIM_TRACE_SCHEMA_VERSION == 3
    assert trace["op_name"] == "EngFlashAttention"
    assert trace["latency_us"] == 12.5
    meta = trace["metadata"]
    assert meta["op_name"] == "EngFlashAttention"
    assert meta["schema_version"] == 3
    assert meta["latency_us"] == 12.5
    assert meta["event_count"] == 1
    assert meta["component_latency_us"]["CUBE"] == 3.0
    assert meta["aic_cycles"] == 1000
    assert meta["aiv_cycles"] == 2000


def test_tilesim_trace_carries_events_and_summary():
    trace = operator_result_to_tilesim_trace(_make_result())
    assert len(trace["events"]) == 1
    assert trace["events"][0]["op"] == "MMAD"
    # Derived summary is embedded and reusable by other tools.
    assert trace["summary"]["op_counts"] == {"MMAD": 1}
    # Raw tuning_result is preserved for tools that need full detail.
    assert trace["tuning_result"]["component_latency"]["aic_cube"] == 3.0


def test_write_and_load_tilesim_trace_round_trip(tmp_path):
    result = _make_result()
    path = write_tilesim_trace(result, "EngFlashAttention", path=tmp_path / "tilesim_trace.json")
    assert path.exists()

    loaded = load_tilesim_trace(path)
    assert loaded["schema_version"] == 3
    assert loaded["metadata"]["latency_us"] == 12.5
    assert loaded["events"][0]["op"] == "MMAD"
    # The written file must be valid JSON identical to the in-memory build.
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw == loaded


def test_write_tilesim_trace_default_path_under_output():
    result = _make_result()
    path = write_tilesim_trace(result, "EngFlashAttention")
    assert path.name == "tilesim_trace.json"
    assert path.parent.name == "EngFlashAttention"
    assert path.exists()
