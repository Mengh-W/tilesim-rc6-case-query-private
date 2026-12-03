# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.common.eval_summary import build_eval_summary, format_eval_summary
from core.pipeline.basic_operator import OperatorResult


def _make_result() -> OperatorResult:
    result = OperatorResult()
    result.latency = 12.5
    result.aic_time = 4.0
    result.aic_cube_time = 3.0
    result.aic_mte1_time = 0.5
    result.aic_mte2_time = 1.0
    result.aic_fixpipe_time = 0.5
    result.aiv_time = 6.0
    result.aiv_vec_time = 4.5
    result.aiv_mte2_time = 1.0
    result.aiv_mte3_time = 0.5
    result.aic_cycles = 1000
    result.aiv_cycles = 2000
    result.data_transfer = {"GM_2_UB": 1024, "UB_2_GM": 512}
    result.small_pkt_transfer = {"GM_2_UB": 64}
    result.tuning_result = {
        "event_summary": {
            "event_count": 6,
            "op_counts": {"MMAD": 2, "VEC_ADD": 3},
            "op_durations": {"MMAD": 2.0, "VEC_ADD": 1.5},
            "predecessor_counts": {"resource": 2, "raw": 1},
            "resource_event_counts": {"AIC_CUBE:cv0": 2},
        },
        "data_transfer_summary": {
            "by_op": {"MMAD": {"L1_2_L0A": 2048, "L1_2_L0B": 1024}},
        },
        "channel_actions": [
            {"action": "push", "channel": "qk", "token": 0, "subtask_id": "qk_0", "time": 1.0},
            {"action": "pop", "channel": "qk", "token": 0, "subtask_id": "pv_0", "time": 2.0},
        ],
        "schedule": {"policy": "LexicographicPolicy", "core_mapping": "by_index"},
    }
    result.resource_busy_time = {"AIC_CUBE:cv0": 3.0, "AIV_VEC:cv0:lane0": 4.5}
    return result


def test_build_eval_summary_reads_component_latency():
    s = build_eval_summary(_make_result())
    assert s["e2e_latency_us"] == 12.5
    assert s["event_count"] == 6
    comp = s["component_latency_us"]
    assert comp["AIC total"] == 4.0
    assert comp["CUBE"] == 3.0
    assert comp["AIV total"] == 6.0
    assert comp["VEC"] == 4.5
    assert s["aic_cycles"] == 1000
    assert s["aiv_cycles"] == 2000


def test_build_eval_summary_reads_transfer_and_counts():
    s = build_eval_summary(_make_result())
    assert s["op_counts"] == {"MMAD": 2, "VEC_ADD": 3}
    assert s["op_durations_us"]["MMAD"] == 2.0
    assert s["data_transfer_by_path_bytes"]["GM_2_UB"] == 1024
    assert s["data_transfer_total_bytes"] == 1536
    assert s["data_transfer_by_op_bytes"]["MMAD"]["L1_2_L0A"] == 2048
    assert s["predecessor_counts_by_kind"]["raw"] == 1
    assert s["resource_utilization"]["AIC_CUBE:cv0"] == 0.24
    head = s["channel_timeline_head"]
    assert head and head[0]["action"] == "push"


def test_build_eval_summary_falls_back_to_direct_fields_when_tuning_missing():
    bare = OperatorResult()
    bare.latency = 5.0
    bare.aic_cube_time = 2.0
    s = build_eval_summary(bare)
    # No tuning_result -> component latency falls back to direct OperatorResult fields.
    assert s["component_latency_us"]["CUBE"] == 2.0
    assert s["component_latency_us"]["AIC total"] == 0.0
    assert s["data_transfer_by_path_bytes"] == {}


def test_format_eval_summary_contains_all_sections():
    text = format_eval_summary(_make_result(), channel_tail=1)
    for marker in (
        "== E2E ==",
        "== Component latency",
        "== Op count",
        "== Data transfer by path",
        "== Data transfer by op",
        "== Small-pkt transfer",
        "== Predecessor count by kind",
        "== Resource busy",
        "== Channel timeline",
        "MMAD",
        "VEC_ADD",
        "GM_2_UB",
        "L1_2_L0A",
        "LexicographicPolicy",
        "by_index",
    ):
        assert marker in text, f"missing section/marker in summary: {marker!r}"


def test_format_eval_summary_handles_empty_result():
    text = format_eval_summary(OperatorResult())
    # Should not raise; every table renders a (none) placeholder.
    assert "== E2E ==" in text
    assert "(none)" in text
