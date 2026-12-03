"""One mapped group unless stated; disjoint cold GM reads, zero startup/compute.

Constant native rate1600 GB/s, group165 and chip1600 GB/s. Only payload,
arrival, placement, hit rate or native demand changes in each named test.
Ratios constrain active HBM read services, not compute or launch occupancy.
"""

import pytest
from core.common.entity import CoreUnit
from core.frontend.ir.mir.event_view import PredecessorKind
from core.arch.bandwidth_config import BandwidthConfig
from tests.ut.core.backend.evaluation.test_shared_hbm import Provider, transfer, compute
from tests.ut.core.backend.evaluation.test_fullcore_hbm import placed, run


def provider(**kwargs):
    return Provider(
        group_read_capacity_GBs=165, group_read_allocation="cube_vector_1_2", **kwargs
    )


def cube(i, size=165000, group=0, **kwargs):
    return placed(
        transfer(i, size=size, unit=CoreUnit.AIC_MTE2, lane=None, dst="L1", **kwargs),
        group,
    )


def vec(i, size=165000, lane=0, group=0, **kwargs):
    return placed(transfer(i, size=size, lane=lane, **kwargs), group)


def test_1c2v_and_completion_changes_to_1c1v_then_solo():
    s = run([cube(0), vec(1, size=55000), vec(2, lane=1)], provider())
    # First1us55/55/55, then1us55/110, finally Cube55KB at165GB/s.
    assert [s._timings[i].end for i in range(3)] == pytest.approx([2 + 1 / 3, 1, 2])
    q = s.hbm_summary["intervals"][0]["read_shares"]
    assert [x["quota_GBs"] for x in q] == pytest.approx([55, 55, 55])


@pytest.mark.parametrize("lane", [0, 1])
def test_one_vector_gets_two_thirds(lane):
    s = run([cube(0, size=55000), vec(1, size=110000, lane=lane)], provider())
    assert [s._timings[i].end for i in [0, 1]] == pytest.approx([1, 1])


def test_other_group_does_not_activate_ratio():
    s = run([cube(0), vec(1, group=1)], provider())
    assert [s._timings[i].end for i in [0, 1]] == pytest.approx([1, 1])
    assert all(not x["read_shares"] for x in s.hbm_summary["intervals"])


def test_later_arrival_recomputes_quota():
    delay = placed(compute(1, 1), 0)
    v = vec(2, size=110000)
    v.add_predecessor(1, PredecessorKind.SYNC, "arrival after1us")
    s = run([cube(0, size=220000), delay, v], provider())
    assert s._timings[0].end == s._timings[2].end == pytest.approx(2)


def test_l2_hit_reader_does_not_reserve_hbm_quota():
    s = run([cube(0, hit=1), vec(1)], provider())
    assert s._timings[1].end == pytest.approx(1)
    assert all(not x["read_shares"] for x in s.hbm_summary["intervals"])


def test_native_demand_below_quota_is_not_accelerated():
    # Both native demands40; no quota binds, no artificial speedup.
    s = run([cube(0, size=40000), vec(1, size=40000)], provider(read=40))
    assert [s._timings[i].end for i in [0, 1]] == pytest.approx([1, 1])


def test_chip_cap_still_applies_to_local_quotas():
    events = [
        e
        for g in range(28)
        for e in [
            cube(2 * g, size=55000, group=g),
            vec(2 * g + 1, size=110000, group=g),
        ]
    ]
    s = run(events, provider())
    assert all(t.end == pytest.approx(28 * 165 / 1600) for t in s._timings.values())
    assert s.hbm_summary["peak_total_GBs"] == pytest.approx(1600)


def test_invalid_policy_rejected():
    with pytest.raises(ValueError, match="group_read_allocation"):
        BandwidthConfig({"shared_hbm": {"capacity_GBs": 1600, "group_read_allocation": "other"}})
