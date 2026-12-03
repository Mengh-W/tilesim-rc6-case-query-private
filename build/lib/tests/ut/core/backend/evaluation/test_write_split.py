"""Controlled constant1600 GB/s native paths; zero startup/compute, disjoint buffers.
Read165/CubeHBM40/CubeL2 120/VectorHBM200/chip1600. Vary only named condition.
These verify model arithmetic, not silicon. Cube branches retain native duration; UB branches use fractional path curves.
"""

import pytest
from core.arch.bandwidth_config import BandwidthConfig
from core.frontend.ir.mir.event_view import PredecessorKind
from tests.ut.core.backend.evaluation.test_shared_hbm import Provider, transfer, compute
from tests.ut.core.backend.evaluation.test_hbm_group_cap import cube_write
from tests.ut.core.backend.evaluation.test_fullcore_hbm import run, placed

CAPS = dict(
    group_read_capacity_GBs=165,
    aic_write_capacity_GBs=40,
    aiv_write_capacity_GBs=200,
    aic_l2_write_capacity_GBs=120,
    write_l2_hit_probability=0.5,
)


def provider(**kw):
    args = dict(CAPS)
    args.update(kw)
    return Provider(**args)


def audit(s):
    h = s.hbm_summary
    for d in ["read", "write", "l2_write"]:
        assert h["served_" + d + "_bytes"] == pytest.approx(h[d + "_bytes"])
        if "intervals" in h:
            assert sum(
                (i["end_us"] - i["start_us"]) * i[d + "_GBs"] * 1000
                for i in h["intervals"]
            ) == pytest.approx(h[d + "_bytes"])
    for i in h.get("intervals", []):
        for p in i["pools"].values():
            if p["direction"] == "l2_write":
                assert p["service_scale"] == p["local_scale"]


@pytest.mark.parametrize(
    "hit,expected", [(0, 3.2), (0.5, 1.6), (0.75, 0.8), (1, 128 / 120)]
)
def test_cube_fixed_hit_fraction_parallel_join(hit, expected):
    s = run([placed(cube_write(0, 128000), 0)], provider(write_l2_hit_probability=hit))
    assert s._timings[0].end == pytest.approx(expected)
    assert s.hbm_summary["write_bytes"] == 128000 * (1 - hit)
    assert s.hbm_summary["l2_write_bytes"] == 128000 * hit
    audit(s)


@pytest.mark.parametrize("groups", [1, 4, 28])
def test_group_local_caps_and_global_miss_only(groups):
    s = run(
        [placed(cube_write(g, 128000, n=groups), g) for g in range(groups)], provider()
    )
    assert [s._timings[g].end for g in range(groups)] == pytest.approx([1.6] * groups)
    assert s.hbm_summary["peak_total_GBs"] == pytest.approx(groups * 40)
    audit(s)


def test_join_waits_for_both_branches():
    w = placed(cube_write(0, 128000), 0)
    consumer = placed(compute(1, 1), 1)
    consumer.add_predecessor(0, PredecessorKind.SYNC, "consume store")
    s = run([w, consumer], provider())
    assert s._timings[1].start == pytest.approx(1.6)
    assert s._timings[1].end == pytest.approx(2.6)
    assert s.hbm_summary["intervals"][0]["end_us"] == pytest.approx(64 / 120)
    audit(s)


def test_hbm_finishes_before_l2_and_releases_budget():
    s = run([placed(cube_write(0, 128000), 0)], provider(write_l2_hit_probability=0.9))
    assert s._timings[0].end == pytest.approx(0.96)
    later = [i for i in s.hbm_summary["intervals"] if i["start_us"] >= 0.32 - 1e-10]
    assert later and all(i["write_GBs"] == 0 and i["l2_write_GBs"] > 0 for i in later)
    audit(s)


def test_two_vector_lanes_share_hbm_and_fractional_native_cost():
    s = run(
        [
            placed(transfer(0, "write", 200000, lane=0), 0),
            placed(transfer(1, "write", 200000, lane=1), 0),
        ],
        provider(),
    )
    assert [s._timings[i].end for i in [0, 1]] == pytest.approx([1, 1])
    assert s.hbm_summary["peak_group_pool_GBs"]["0:aiv_write"] == pytest.approx(200)
    slow = run([placed(transfer(0, "write", 200000), 0)], provider(write=20))
    assert slow._timings[0].end == pytest.approx(5)
    audit(s)
    audit(slow)


def test_global_cap_excludes_l2_and_does_not_throttle_it():
    events = []
    for g in range(28):
        events.extend(
            [
                placed(transfer(2 * g, size=330000), g),
                placed(cube_write(2 * g + 1, 128000), g),
            ]
        )
    s = run(events, provider())
    first = s.hbm_summary["intervals"][0]
    assert s.hbm_summary["peak_total_GBs"] == pytest.approx(1600)
    assert first["l2_write_GBs"] == pytest.approx(28 * 120)
    assert first["read_GBs"] + first["write_GBs"] == pytest.approx(1600)
    audit(s)


def test_trace_off_equal():
    a = run([placed(cube_write(0, 128000), 0)], provider())
    b = run([placed(cube_write(0, 128000), 0)], provider(), trace=False)
    assert a._timings == b._timings
    assert {k: v for k, v in a.hbm_summary.items() if k != "intervals"} == b.hbm_summary


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf"), True, "0.5"])
def test_invalid_hit(bad):
    with pytest.raises(ValueError, match="write_l2_hit_probability"):
        BandwidthConfig({"shared_hbm": {"capacity_GBs": 1600, "write_l2_hit_probability": bad}})


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True])
def test_invalid_l2_cap(bad):
    with pytest.raises(ValueError, match="aic_l2_write_capacity_GBs"):
        BandwidthConfig({"shared_hbm": {"capacity_GBs": 1600, "aic_l2_write_capacity_GBs": bad}})


def test_earlier_hbm_finish_restores_another_groups_quota():
    # Same 90% writes, very low chip80; cube's 10KB HBM finishes before
    # its 90KB L2 branch. Long vector write immediately recovers chip quota.
    events = [
        placed(cube_write(0, 100000), 0),
        placed(transfer(1, "write", 1000000), 1),
    ]
    s = run(
        events,
        provider(write_l2_hit_probability=0.9, capacity=80, aiv_write_capacity_GBs=80),
    )
    spans = s.hbm_summary["intervals"]
    assert any(
        i["pools"]["0:aic_write"]["aggregate_GBs"] == 0
        and i["pools"]["1:aiv_write"]["aggregate_GBs"] == pytest.approx(80)
        and i["pools"]["0:aic_l2_write"]["aggregate_GBs"] > 0
        for i in spans
    )
    assert s._timings[1].end == pytest.approx(110 / 80)
    audit(s)


def test_compound_transfer_join_before_next_transfer_and_startup_once():
    # Two ordered stores in one instruction; each internally parallel.
    e = placed(cube_write(0, 128000), 0)
    e.attrs["instructions"] *= 2
    e.attrs["startup"] = 2
    s = run([e], provider())
    assert s._timings[0].end == pytest.approx(2 + 2 * 1.6)
    assert s.hbm_summary["write_bytes"] == pytest.approx(128000)
    assert s.hbm_summary["l2_write_bytes"] == pytest.approx(128000)
    audit(s)


def test_unbounded_split_preserves_native_service():
    # Native20 GB/s; remove only caps while keeping50/50 split.
    s = run(
        [placed(cube_write(0, 128000), 0)],
        provider(
            write=20,
            capacity=1e30,
            aic_write_capacity_GBs=None,
            aic_l2_write_capacity_GBs=None,
        ),
    )
    assert s._timings[0].end == pytest.approx(6.4)
    audit(s)
