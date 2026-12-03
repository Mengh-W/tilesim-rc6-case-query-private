"""Controlled writes: native1600GB/s, zero startup, disjoint addresses.
Only named payload, placement, arrival, native demand or hit fraction changes.
53/118 Cube,211/211 Vector,1600 chip; model arithmetic, not hardware fitting.
"""

from dataclasses import replace

import pytest
from core.arch.bandwidth_config import BandwidthConfig
from core.frontend.ir.mir.event_view import PredecessorKind
from tests.ut.core.backend.evaluation.test_shared_hbm import Provider, transfer, compute
from tests.ut.core.backend.evaluation.test_hbm_group_cap import cube_write
from tests.ut.core.backend.evaluation.test_fullcore_hbm import run, placed
from tests.ut.core.backend.evaluation.test_write_split import audit


def provider(**kw):
    caps = dict(
        group_read_capacity_GBs=165,
        group_read_allocation="cube_vector_1_2",
        aic_write_capacity_GBs=53,
        aic_l2_write_capacity_GBs=118,
        aiv_write_capacity_GBs=211,
        aiv_l2_write_capacity_GBs=211,
        aiv_write_allocation="equal_active_lanes",
        write_l2_hit_probability=0.5,
    )
    caps.update(kw)
    return Provider(**caps)


def vec(i, size, lane=0, group=0):
    return placed(transfer(i, "write", size, lane=lane), group)


@pytest.mark.parametrize(
    "hit,expected", [(0, 212 / 53), (0.5, 106 / 53), (1, 212 / 118)]
)
def test_cube_limits(hit, expected):
    s = run([placed(cube_write(0, 212000), 0)], provider(write_l2_hit_probability=hit))
    audit(s)
    assert s._timings[0].end == pytest.approx(expected)


@pytest.mark.parametrize("hit", [0, 0.5, 1])
def test_one_and_two_vector_lanes_and_release(hit):
    # 105.5KB and316.5KB per branch at hit0/1; half that at hit.5.
    s = run(
        [vec(0, 105500), vec(1, 316500, lane=1)], provider(write_l2_hit_probability=hit)
    )
    audit(s)
    scale = max(hit, 1 - hit)
    assert [s._timings[i].end for i in [0, 1]] == pytest.approx([scale, 2 * scale])
    first = s.hbm_summary["intervals"][0]["write_shares"]
    assert all(q["quota_GBs"] == 105.5 for q in first)
    assert any(
        q["quota_GBs"] == 211
        for iv in s.hbm_summary["intervals"]
        for q in iv["write_shares"]
    )


def test_different_groups_each_get_full():
    s = run(
        [vec(0, 211000), vec(1, 211000, group=1)], provider(write_l2_hit_probability=0)
    )
    assert [s._timings[i].end for i in [0, 1]] == pytest.approx([1, 1])
    audit(s)


def test_staggered_arrival():
    d = placed(compute(1, 1), 0)
    w = vec(2, 105500, lane=1)
    w.add_predecessor(1, PredecessorKind.SYNC, "arrival")
    s = run([vec(0, 316500), d, w], provider(write_l2_hit_probability=0))
    assert s._timings[0].end == s._timings[2].end == pytest.approx(2)
    audit(s)


def test_low_demand_lane_does_not_lend_active_quota():
    p = provider(write_l2_hit_probability=0)
    original = p.arc_config.performance.predict_bandwidth_many
    def slow_transfer(request, *, include_service):
        prediction = original(request, include_service=include_service)
        return replace(prediction, service_us=1.0) if request.burst_len == 10000 else prediction

    p.arc_config.performance.predict_bandwidth_many = slow_transfer
    # Override prepared duration too: per-event native service is the intended control.
    a = vec(0, 10000)
    a.attrs["duration"] = 1.0
    s = run([a, vec(1, 211000, lane=1)], p)
    assert s._timings[0].end == pytest.approx(1)
    assert s._timings[1].end == pytest.approx(1.5)
    audit(s)


def test_l2_independent_of_global_hbm_limit():
    s = run([vec(0, 211000), vec(1, 211000, lane=1)], provider(capacity=50))
    assert s.hbm_summary["intervals"][0]["l2_write_GBs"] == pytest.approx(211)
    assert s._timings[0].end == pytest.approx(211 / 50)
    audit(s)


@pytest.mark.parametrize("bad", [0, -1, float("nan"), True])
def test_bad_vector_l2_limit(bad):
    with pytest.raises(ValueError, match="aiv_l2_write_capacity_GBs"):
        BandwidthConfig({"shared_hbm": {"capacity_GBs": 1600, "aiv_l2_write_capacity_GBs": bad}})
