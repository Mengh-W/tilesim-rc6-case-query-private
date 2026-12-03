"""Controlled constant paths, cold disjoint reads/GM writes, zero startup/compute.

Only stated demand, occupancy, arrival, or L2 hit fraction varies; no fitting.
Chip1600; per1C2V read165, AIC write80, two AIV lanes write200 (decimal GB/s).
"""

import pytest
from core.arch.bandwidth_config import BandwidthConfig
from core.common.entity import CoreUnit
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.event_view import PredecessorKind
from tests.ut.core.backend.evaluation.test_shared_hbm import (
    Provider,
    transfer,
    compute,
    run,
)

CAPS = dict(
    group_read_capacity_GBs=165, aic_write_capacity_GBs=80, aiv_write_capacity_GBs=200
)


def provider(**kw):
    return Provider(**kw, **CAPS)


def cube_write(i, size=80_000, n=1):
    return transfer(
        i,
        "write",
        size,
        n=n,
        unit=CoreUnit.AIC_FIXPIPE,
        lane=None,
        src="L0C",
        opcode=TileOpCode.FIXPIPE,
    )


@pytest.mark.parametrize(
    "pool,event,expected",
    [
        ("read", transfer(0, size=165_000), 165),
        ("aic_write", cube_write(0), 80),
        ("aiv_write", transfer(0, "write", 200_000), 200),
    ],
)
def test_isolated_pool_limit(pool, event, expected):
    s = run([event], provider())
    assert s._timings[0].end == pytest.approx(1)
    assert s.hbm_summary["peak_group_pool_GBs"][f"0:{pool}"] == pytest.approx(expected)


def test_all_three_readers_share165():
    events = [
        transfer(0, size=165_000, unit=CoreUnit.AIC_MTE2, lane=None, dst="L1"),
        transfer(1, size=165_000, n=2, lane=0),
        transfer(2, size=165_000, n=2, lane=1),
    ]
    s = run(events, provider())
    assert [s._timings[i].end for i in range(3)] == pytest.approx([3, 3, 3])
    assert [e.attrs["_shared_hbm"]["replicas"] for e in s._events] == [1, 1, 1]


def test_two_vector_writers_share200_and_recover():
    s = run(
        [
            transfer(0, "write", 100_000, n=2, lane=0),
            transfer(1, "write", 300_000, n=2, lane=1),
        ],
        provider(write=200),
    )
    assert s._timings[0].end == pytest.approx(1)
    assert s._timings[1].end == pytest.approx(2)


def test_independent_read_cube_write_vector_write_pools():
    s = run(
        [transfer(0, size=165_000), cube_write(1), transfer(2, "write", 200_000)],
        provider(),
    )
    assert [s._timings[i].end for i in range(3)] == pytest.approx([1, 1, 1])
    assert s.hbm_summary["peak_total_GBs"] == pytest.approx(445)




def test_unused_read_budget_is_not_reserved_against_writes():
    s = run(
        [transfer(0, size=40_000), cube_write(1), transfer(2, "write", 200_000)],
        provider(read=40),
    )
    assert [s._timings[i].end for i in range(3)] == pytest.approx([1, 1, 1])
    assert s.hbm_summary["peak_total_GBs"] == pytest.approx(320)


def test_arrival_and_completion_recompute_vector_write_budget():
    later = transfer(2, "write", 100_000, n=2, lane=1)
    later.add_predecessor(1, PredecessorKind.SYNC, "arrival0.5us")
    s = run(
        [transfer(0, "write", 400_000, n=2, lane=0), compute(1, 0.5), later],
        provider(write=200),
    )
    assert s._timings[2].end == pytest.approx(1.5)
    assert s._timings[0].end == pytest.approx(2.5)




@pytest.mark.parametrize("hit,expected", [(0, 2), (0.5, 1), (1, 330_000 / 1_600_000)])
def test_only_miss_bytes_consume_read_cap(hit, expected):
    s = run([transfer(0, size=330_000, hit=hit)], provider())
    assert s._timings[0].end == pytest.approx(expected)
    assert s.hbm_summary["read_bytes"] == pytest.approx(330_000 * (1 - hit))


@pytest.mark.parametrize("key", list(CAPS))
@pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan"), True, "165"])
def test_invalid_pool_limits(key, bad):
    with pytest.raises(ValueError, match=key):
        BandwidthConfig({"shared_hbm": {"capacity_GBs": 1600, key: bad}})
