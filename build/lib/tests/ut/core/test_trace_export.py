# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.

from core.common.trace_export import operator_result_to_chrome_trace
from core.pipeline.basic_operator import OperatorResult


def test_chrome_trace_resource_order_by_cv_group_core_and_pipe():
    result = OperatorResult(
        latency=1.0,
        trace=[
            _event("aiv_mte3:cv0:lane1", "aiv_mte3", 0, 1),
            _event("cube:cv0", "cube", 0, None),
            _event("aiv_mte2:cv0:lane0", "aiv_mte2", 0, 0),
            _event("aic_fixpipe:cv0", "aic_fixpipe", 0, None),
            _event("aic_mte1:cv0", "aic_mte1", 0, None),
            _event("vec:cv0:lane1", "vec", 0, 1),
            _event("aiv_mte3:cv0:lane0", "aiv_mte3", 0, 0),
            _event("aic_mte2:cv1", "aic_mte2", 1, None),
            _event("aic_mte2:cv0", "aic_mte2", 0, None),
            _event("vec:cv0:lane0", "vec", 0, 0),
            _event("aiv_mte2:cv0:lane1", "aiv_mte2", 0, 1),
        ],
    )

    trace = operator_result_to_chrome_trace(result, "op")
    process_names = [
        (event["pid"], event["args"]["name"])
        for event in trace["traceEvents"]
        if event.get("ph") == "M" and event.get("name") == "process_name"
    ]
    thread_names = [
        (event["pid"], event["args"]["name"])
        for event in trace["traceEvents"]
        if event.get("ph") == "M" and event.get("name") == "thread_name"
    ]

    assert process_names == [(0, "op / CV0"), (1, "op / CV1")]

    assert thread_names == [
        (0, "[AIC] MTE2"),
        (0, "[AIC] MTE1"),
        (0, "[AIC] CUBE"),
        (0, "[AIC] FIXPIPE"),
        (0, "[AIV0] MTE2"),
        (0, "[AIV0] VEC"),
        (0, "[AIV0] MTE3"),
        (0, "[AIV1] MTE2"),
        (0, "[AIV1] VEC"),
        (0, "[AIV1] MTE3"),
        (1, "[AIC] MTE2"),
    ]


def test_chrome_trace_exports_predecessor_flow_events():
    result = OperatorResult(
        latency=2.0,
        trace=[
            _event("aic_mte2:cv0", "aic_mte2", 0, None, event_id=1, start=0.0, end=1.0),
            _event(
                "cube:cv0",
                "cube",
                0,
                None,
                event_id=2,
                start=1.25,
                end=2.0,
                predecessors=[{"event_id": 1, "kind": "raw", "reason": "read after write"}],
            ),
        ],
    )

    trace = operator_result_to_chrome_trace(result, "op")
    flow_events = [event for event in trace["traceEvents"] if event.get("ph") in {"s", "f"}]

    assert len(flow_events) == 2
    assert flow_events[0]["name"] == "dep:raw"
    assert flow_events[0]["ph"] == "s"
    assert flow_events[0]["ts"] == 1.0
    assert flow_events[1]["ph"] == "f"
    assert flow_events[1]["ts"] == 1.25
    assert flow_events[0]["id"] == flow_events[1]["id"]
    assert flow_events[0]["args"]["reason"] == "read after write"


def _event(
    resource_id: str,
    resource: str,
    cv_group: int,
    lane: int | None,
    event_id: int = 0,
    start: float = 0.0,
    end: float = 1.0,
    predecessors: list[dict] | None = None,
) -> dict:
    return {
        "event_id": event_id,
        "task_id": "task",
        "subtask_id": "task(0)",
        "op": "copy",
        "resource": resource,
        "resource_id": resource_id,
        "cv_group": cv_group,
        "lane": lane,
        "start": start,
        "end": end,
        "duration": end - start,
        "predecessors": predecessors or [],
    }
