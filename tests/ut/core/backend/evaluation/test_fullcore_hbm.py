"""All-core scheduling, fixed constant paths and zero compute/startup unless stated.

Independent buffers; decimal GB/s; caps165/80/200 and chip1600. Only group
membership, arrival time, payload, hit fraction or quota changes per test.
Engine tests use native950PR curves, FP16, cold128MiB24way, no fitted costs.
"""

from dataclasses import replace
from collections import defaultdict
from unittest.mock import patch
import pytest
from core.backend.evaluation.shared_hbm import FullCoreHBMEvaluator
from core.common.entity import CoreUnit
from core.frontend.ir.mir.event_view import PredecessorKind
from tests.ut.core.backend.evaluation.test_shared_hbm import (
    Provider,
    transfer,
    compute,
    engine_result,
    uneven_groups,
)
from tests.ut.core.backend.evaluation.test_hbm_group_cap import CAPS, cube_write


def placed(event, group):
    event.resource = replace(event.resource, cv_group=group)
    event.attrs["cv_group"] = group
    event.subtask_id = f"group{group}"
    return event


def run(events, provider=None, trace=True):
    s = FullCoreHBMEvaluator(
        duration_provider=provider or Provider(**CAPS),
        retain_events=True,
        retain_trace=trace,
    )
    s._reset_runtime_state()
    for e in events:
        s._add_predecessors(e)
        s._schedule_event(e)
        s._record_event(e)
    s._finish_event_preparation()
    for direction in ["read", "write"]:
        assert s.hbm_summary[f"served_{direction}_bytes"] == pytest.approx(
            s.hbm_summary[f"{direction}_bytes"]
        )
    for interval in s.hbm_summary.get("intervals", []):
        assert (
            interval["read_GBs"] + interval["write_GBs"]
            <= s.hbm_summary["capacity_GBs"] + 1e-8
        )
        for pool in interval["pools"].values():
            if pool["capacity_GBs"] is not None:
                assert pool["group_GBs"] <= pool["capacity_GBs"] + 1e-8
    assert all(
        e.attrs["_shared_hbm"]["replicas"] == 1
        for e in s._events
        if "_shared_hbm" in e.attrs
    )
    return s


@pytest.mark.parametrize("same_group", [False, True])
def test_only_same_group_readers_share_local_cap(same_group):
    a = placed(transfer(0, size=165000, unit=CoreUnit.AIC_MTE2, lane=None, dst="L1"), 0)
    b = placed(transfer(1, size=165000, lane=0), 0 if same_group else 1)
    s = run([a, b])
    assert [s._timings[i].end for i in [0, 1]] == pytest.approx(
        [2 if same_group else 1] * 2
    )


@pytest.mark.parametrize("groups", [1, 3, 4, 10, 28])
def test_all_groups_contribute_once_to_global_cap(groups):
    events = [placed(transfer(i, size=165000, n=groups), i) for i in range(groups)]
    s = run(events)
    assert s.hbm_summary["read_bytes"] == 165000 * groups
    assert [s._timings[i].end for i in range(groups)] == pytest.approx(
        [max(1, 165 * groups / 1600)] * groups
    )
    assert len(s._events) == groups


def test_idle_bandwidth_pools_do_not_increase_flow_lookups():
    # Moving the compute event adds a group of pools with no transfer traffic.
    lookup = FullCoreHBMEvaluator._pool_of
    counts = []
    for compute_group in (0, 1):
        events = [
            placed(transfer(0, size=165000), 0),
            placed(compute(1, 0.5), compute_group),
        ]
        with patch.object(
            FullCoreHBMEvaluator, "_pool_of", autospec=True, side_effect=lookup
        ) as calls:
            run(events)
            counts.append(calls.call_count)
    assert counts[0] == counts[1]


def test_three_readers_and_independent_write_pools_per_group():
    events = []
    for g in range(4):
        i = 6 * g
        es = [
            transfer(i, size=55000, unit=CoreUnit.AIC_MTE2, lane=None, dst="L1"),
            transfer(i + 1, size=55000, lane=0),
            transfer(i + 2, size=55000, lane=1),
            cube_write(i + 3),
            transfer(i + 4, "write", 100000, lane=0),
            transfer(i + 5, "write", 100000, lane=1),
        ]
        events.extend(placed(e, g) for e in es)
    s = run(events)
    assert [s._timings[i].end for i in range(24)] == pytest.approx(
        [445 * 4 / 1600] * 24
    )


def test_staggered_groups_do_not_share_vector_write_local_cap():
    a = placed(transfer(0, "write", 400000), 0)
    delay = placed(compute(1, 0.5), 1)
    b = placed(transfer(2, "write", 100000), 1)
    b.add_predecessor(1, PredecessorKind.SYNC, "arrival")
    s = run([a, delay, b])
    assert s._timings[0].end == pytest.approx(2)
    assert s._timings[2].end == pytest.approx(1)


def test_other_group_completion_restores_global_budget():
    a = placed(transfer(0, size=3200000), 0)
    delay = placed(compute(1, 0.5), 1)
    b = placed(transfer(2, "write", 800000), 1)
    b.add_predecessor(1, PredecessorKind.SYNC, "arrival")
    s = run([a, delay, b], Provider())
    assert s._timings[0].end == pytest.approx(2.5)
    assert s._timings[2].end == pytest.approx(1.5)


def test_cross_group_dependency_waits_for_actual_completion():
    a = placed(transfer(0, size=165000), 0)
    b = placed(transfer(1, size=165000), 1)
    b.add_predecessor(0, PredecessorKind.SYNC, "cross-group producer")
    s = run([a, b])
    assert s._timings[1].start == pytest.approx(1)
    assert s._timings[1].end == pytest.approx(2)


def test_shared_provider_prepares_before_history(monkeypatch):
    provider = Provider()
    calls = []
    monkeypatch.setattr(provider, "prepare_shared", lambda evaluator: calls.append(evaluator), raising=False)
    monkeypatch.setattr(provider, "initialize_history", lambda: calls.append("history"))
    evaluator = run([placed(compute(0, 1), 0)], provider)
    assert calls == [evaluator, "history"]


def test_rejects_compute_start_that_disagrees_with_ready_queue(monkeypatch):
    schedule = FullCoreHBMEvaluator._schedule_event

    def schedule_late(evaluator, event):
        if not evaluator._preparing_events:
            event.attrs["_schedule_not_before"] += 1
        schedule(evaluator, event)

    monkeypatch.setattr(FullCoreHBMEvaluator, "_schedule_event", schedule_late)
    with pytest.raises(ValueError, match="ready queue disagrees with event 4 start"):
        run([placed(compute(4, 1), 0)])


@pytest.mark.parametrize("arrival_us", [10.0, 20_000.0])
def test_copy_completes_after_delayed_arrival(arrival_us):
    delay = placed(compute(0, arrival_us), 0)
    copy = placed(transfer(1, size=160_000), 0)
    copy.add_predecessor(delay.id, PredecessorKind.SYNC, "arrival")
    s = run([delay, copy], Provider())
    # 160,000 bytes at 1,600 GB/s takes 0.1 us at either clock offset.
    assert s._timings[copy.id].end == arrival_us + 0.1
    assert s.hbm_summary["served_read_bytes"] == 160_000


@pytest.mark.parametrize("hit,end", [(0, 2), (0.5, 1), (1, 0.20625)])
def test_per_group_cap_counts_only_hbm_misses(hit, end):
    s = run([placed(transfer(0, size=330000, hit=hit), 0)])
    assert s._timings[0].end == pytest.approx(end)


@pytest.mark.parametrize("sdcm", [False, True])
@pytest.mark.parametrize("cache_mode", ["off", "record", "enforce"])
def test_engine_keeps_every_uneven_group_and_exact_bytes(sdcm, cache_mode):
    result = engine_result(sdcm, cache_mode, dsl=uneven_groups, scope="all_groups")
    assert len({e["cv_group"] for e in result.trace if e["resource"]}) == 14
    assert result._diagnostics["fast_mode"]["enabled"] is False
    assert result.tuning_result["copy_overlap"]["full_core_evaluation"] is True
    assert result.tuning_result["shared_hbm"]["write_bytes"] == 28 * 32
    assert result.tuning_result["shared_hbm"]["read_bytes"] == (
        28 * 32 if sdcm else 31 * 32
    )
    assert result.latency == max(e["end"] for e in result.trace)
    if sdcm:
        assert result.tuning_result["l2_cache"]["full_core_evaluation"] is True
        assert result.tuning_result["l2_cache"]["order_model"] == "online_start_v1"


def test_unbounded_fullcore_matches_original_for_uneven_work():
    original = engine_result(sdcm=True, baseline=True, dsl=uneven_groups)
    result = engine_result(
        sdcm=True, dsl=uneven_groups, scope="all_groups", hbm_capacity=1e30
    )
    assert result.latency == pytest.approx(original.latency)
    assert result.l2_statistics.to_dict() == original.l2_statistics.to_dict()

    def components(r):
        totals = defaultdict(float)
        for e in r.trace:
            for unit, t in (e.get("unit_latency") or {}).items():
                totals[unit, e["cv_group"], e["lane"]] += t
        return dict(totals)

    assert components(result) == pytest.approx(components(original))
    hidden = engine_result(
        sdcm=True, dsl=uneven_groups, scope="all_groups", trace=False, hbm_capacity=1e30
    )
    assert hidden.latency == result.latency
    assert hidden.l2_statistics.to_dict() == result.l2_statistics.to_dict()
