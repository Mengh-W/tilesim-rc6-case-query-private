"""Controlled model tests, not hardware measurements.

Unless overridden: 1600 decimal GB/s HBM, one core, zero startup/compute,
constant native paths at 1600 GB/s/core, cold reads, explicit GM stores,
disjoint buffers. Each test changes only the named timing/traffic condition.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.arch.performance.bandwidth import ConfiguredBandwidthPredictor
from core.arch.bandwidth_config import BandwidthConfig
from core.backend.evaluation.duration_provider import DurationResult
from core.backend.evaluation.shared_hbm import FullCoreHBMEvaluator
from core.common.entity import CoreUnit, CoreType, MemLoc, DType
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.effects import TensorRegion
from core.frontend.ir.mir.event_view import Event, ResourceId, PredecessorKind


def constant_path(gbps_per_core):
    # One byte at the peak rate sets the floor below every legal transfer time.
    return dict(model="percore_latency_shared_ceiling_v1",
                peak_gbps_per_core=gbps_per_core, latency_floor_ns=1 / gbps_per_core)


class Provider:
    def __init__(self, read=1600, write=1600, capacity=1600, **pool_caps):
        paths = {
            path: constant_path(bw)
            for path, bw in [
                ("GM->UB", read),
                ("GM->L1", read),
                ("L2->UB", read),
                ("L2->L1", read),
                ("UB->GM", write),
                ("UB->L2", write),
                ("L0C->GM", write),
            ]
        }
        bandwidth = BandwidthConfig({"paths": paths, "shared_hbm": {"capacity_GBs": capacity, **pool_caps}})
        predictor = ConfiguredBandwidthPredictor(bandwidth)

        def predict_transfer(request, *, include_service):
            prediction = predictor.predict_many(request, include_service=include_service)
            return replace(prediction, latency=prediction.latency + float(request.instruction or 0))

        self.arc_config = SimpleNamespace(
            performance_models={"bandwidth": bandwidth},
            performance=SimpleNamespace(
                l2_hit_rate=None,
                supports_bandwidth=predictor.supports,
                predict_bandwidth_many=predict_transfer,
            )
        )
        self.prepared = {}
        self.read, self.write = read, write
        self.starts = []

    def prepare(self, event):
        insts = event.attrs.get("instructions", [])
        service = sum(
            i["bytes"]
            / (1000 * (self.read if i["src_mem"] in {"GM", "L2"} else self.write))
            for i in insts
        )
        duration = event.attrs.get("duration", service + event.attrs.get("startup", 0))
        self.prepared[event.id] = DurationResult(
            duration,
            cycles=duration * 1000,
            unit_latency={event.resource.unit: duration} if event.resource else {},
            data_transfer={
                (MemLoc(i["src_mem"]), MemLoc(i["dst_mem"])): i["bytes"] for i in insts
            },
            costmodel={"transfer_instructions": insts},
        )

    def initialize_history(self):
        pass

    def on_start(self, event, start):
        self.starts.append(start)

    def estimate(self, event):
        return self.prepared[event.id]


def transfer(
    i,
    direction="read",
    size=1_600_000,
    *,
    n=1,
    lane=0,
    unit=None,
    hit=0,
    src=None,
    dst=None,
    startup=0,
    opcode=TileOpCode.COPY,
):
    unit = unit or (CoreUnit.AIV_MTE2 if direction == "read" else CoreUnit.AIV_MTE3)
    src = src or ("GM" if direction == "read" else "UB")
    dst = dst or ("UB" if direction == "read" else "GM")
    attrs = dict(
        cv_group=0,
        aiv_lane=lane,
        startup=startup,
        active_aic_core_count=n,
        active_aiv_core_count=n,
        instructions=[
            dict(
                src_mem=src,
                dst_mem=dst,
                bytes=size,
                core_count=n,
                blockCount=1,
                bandwidth_instruction=str(startup),
                l2_hit_probability=hit if src == "GM" else None,
            )
        ],
    )
    return Event(
        i,
        opcode,
        ResourceId(unit, 0, lane),
        reads=[TensorRegion(f"src{i}", (0,), (size,), MemLoc(src), DType.UINT8)],
        writes=[TensorRegion(f"dst{i}", (0,), (size,), MemLoc(dst), DType.UINT8)],
        attrs=attrs,
    )


def compute(i, duration):
    return Event(
        i, TileOpCode.ADD, ResourceId(CoreUnit.VEC, 0, 0), attrs={"duration": duration}
    )


def run(events, provider=None, **kwargs):
    s = FullCoreHBMEvaluator(
        duration_provider=provider or Provider(), retain_events=True, **kwargs
    )
    s._reset_runtime_state()
    for e in events:
        e.subtask_id = "controlled"
        s._add_predecessors(e)
        s._schedule_event(e)
        s._record_event(e)
    s._finish_event_preparation()
    assert s.duration_provider.starts == sorted(s.duration_provider.starts)
    summary = s.hbm_summary
    for d in ("read", "write"):
        assert summary[f"served_{d}_bytes"] == pytest.approx(
            summary[f"{d}_bytes"], rel=1e-10, abs=1e-7
        )
    for row in summary.get("intervals", []):
        assert row["read_GBs"] + row["write_GBs"] <= summary["capacity_GBs"] + 1e-9
        for pool in row["pools"].values():
            cap = pool["capacity_GBs"]
            expected_local = (
                min(1, cap / pool["group_demand_GBs"])
                if cap is not None and pool["group_demand_GBs"]
                else 1
            )
            assert pool["local_scale"] == pytest.approx(expected_local)
            assert pool["service_scale"] == pytest.approx(
                expected_local * row["global_limit_scale"]
            )
            assert pool["aggregate_GBs"] == pytest.approx(
                pool["aggregate_demand_GBs"] * pool["service_scale"]
            )
            if cap is not None:
                assert pool["group_GBs"] <= cap + 1e-9
        capped = sum(
            x["aggregate_demand_GBs"] * x["local_scale"] for x in row["pools"].values()
        )
        assert row["read_GBs"] + row["write_GBs"] == pytest.approx(
            min(summary["capacity_GBs"], capped)
        )
    return s


@pytest.mark.parametrize("direction", ["read", "write"])
def test_single_direction_uses_full_cap(direction):
    s = run([transfer(0, direction)])
    assert s._timings[0].end == pytest.approx(1)


@pytest.mark.parametrize(
    "write_size,read_end,write_end", [(1_600_000, 2, 2), (800_000, 1.5, 1)]
)
def test_equal_demands_split_equally_and_recover(write_size, read_end, write_end):
    s = run([transfer(0), transfer(1, "write", write_size)])
    assert s._timings[0].end == pytest.approx(read_end)
    assert s._timings[1].end == pytest.approx(write_end)
    assert s.hbm_summary["intervals"][0]["read_GBs"] == 800
    assert s.hbm_summary["intervals"][0]["write_GBs"] == 800


def test_staggered_arrival_extends_existing_read_and_delays_consumer():
    read, write = transfer(0, size=3_200_000), transfer(2, "write", 800_000)
    write.add_predecessor(1, PredecessorKind.SYNC, "release after 0.5 us")
    consumer = compute(3, 1)
    consumer.reads = read.writes
    s = run([read, compute(1, 0.5), write, consumer])
    assert s._timings[2].start == 0.5
    assert s._timings[2].end == pytest.approx(1.5)
    assert s._timings[0].end == pytest.approx(2.5)
    assert s._timings[3].start == pytest.approx(2.5)
    assert s._timings[3].end == pytest.approx(3.5)


def test_nonoverlap_and_startup_do_not_consume_shared_bandwidth():
    a, b = transfer(0, startup=2), transfer(1, "write", 800_000)
    s = run([a, b])
    assert s._timings[0].end == pytest.approx(3)
    assert s._timings[1].end == pytest.approx(0.5)
    assert s.hbm_summary["concurrent_us"] == 0


@pytest.mark.parametrize(
    "read,write,read_rate,write_rate",
    [
        (200, 1400, 200, 1400),
        (200, 1000, 200, 1000),
        (200, 1600, 1600 / 9, 12800 / 9),
        (1600, 200, 12800 / 9, 1600 / 9),
    ],
)
def test_asymmetric_native_demand_uses_only_total_limit(
    read, write, read_rate, write_rate
):
    s = run([transfer(0), transfer(1, "write")], Provider(read=read, write=write))
    first = s.hbm_summary["intervals"][0]
    assert first["read_GBs"] == pytest.approx(read_rate)
    assert first["write_GBs"] == pytest.approx(write_rate)
    if (read, write) == (200, 1600):
        assert s._timings[0].end == pytest.approx(8.125)
        assert s._timings[1].end == pytest.approx(1.125)


@pytest.mark.parametrize(
    "hit,read_end,write_end", [(0, 2, 2), (0.5, 1.5, 1.5), (1, 1, 1)]
)
def test_read_miss_bytes_only(hit, read_end, write_end):
    s = run([transfer(0, hit=hit), transfer(1, "write")])
    assert s.hbm_summary["read_bytes"] == 1_600_000 * (1 - hit)
    assert s._timings[0].end == pytest.approx(read_end)
    assert s._timings[1].end == pytest.approx(write_end)


def test_explicit_l2_store_is_not_hbm_write():
    s = run([transfer(0), transfer(1, "write", dst="L2")])
    assert s.hbm_summary["write_bytes"] == 0
    assert s._timings[0].end == s._timings[1].end == 1






def test_cube_vector_reads_and_write_share_total_cap():
    r0 = transfer(0, size=800_000, unit=CoreUnit.AIC_MTE2, lane=None, dst="L1")
    s = run([r0, transfer(1, size=800_000), transfer(2, "write")])
    assert [s._timings[i].end for i in range(3)] == pytest.approx([1.5, 1.5, 2])


def test_fixpipe_mte3_and_read_share_total_cap():
    w0 = transfer(
        1,
        "write",
        800_000,
        unit=CoreUnit.AIC_FIXPIPE,
        lane=None,
        src="L0C",
        opcode=TileOpCode.FIXPIPE,
    )
    s = run([transfer(0), w0, transfer(2, "write", 800_000)])
    assert [s._timings[i].end for i in range(3)] == pytest.approx([2, 1.5, 1.5])


def test_fifo_requests_issue_early_but_barrier_waits_for_completion():
    s = run(
        [
            transfer(0),
            transfer(1, size=800_000),
            transfer(2, "write"),
            Event(3, TileOpCode.BARRIER),
        ]
    )
    assert s._timings[0].start == s._timings[1].start == 0
    assert s._timings[0].end == pytest.approx(2)
    assert s._timings[1].end == pytest.approx(2.5)
    assert s._timings[3].start == pytest.approx(2.5)


def test_raw_war_waw_follow_revised_completion():
    a, b = transfer(0), transfer(3)
    use = compute(2, 0.25)
    use.reads = a.writes
    b.writes = a.writes
    s = run([a, transfer(1, "write"), use, b])
    assert s._timings[2].start == pytest.approx(2)
    assert s._timings[3].start == pytest.approx(2.25)


@pytest.mark.parametrize(
    "opcode",
    [
        TileOpCode.COPY,
        TileOpCode.DATA_COPY,
        TileOpCode.DATA_COPY_PAD,
        TileOpCode.LOAD_DATA,
        TileOpCode.FIXPIPE,
    ],
)
def test_physical_descriptors_from_all_transfer_apis(opcode):
    s = run([transfer(0, opcode=opcode), transfer(1, "write")])
    assert s._timings[0].end == s._timings[1].end == 2


def test_compound_read_then_write_is_not_concurrent_with_itself():
    e = transfer(0)
    e.attrs["instructions"].extend(transfer(1, "write", 800_000).attrs["instructions"])
    s = run([e])
    assert s._timings[0].end == 1.5
    assert s.hbm_summary["concurrent_us"] == 0


def test_zero_payload_and_trace_off():
    s = run([transfer(0, size=0), transfer(1, "write")], retain_trace=False)
    assert s._timings[0].end == 0
    assert s._timings[1].end == 1
    assert "intervals" not in s.hbm_summary


@pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan"), True, "1600"])
def test_invalid_capacity_rejected(bad):
    with pytest.raises(ValueError, match="capacity_GBs"):
        BandwidthConfig({"shared_hbm": {"capacity_GBs": bad}})


def test_invalid_allocation_rejected():
    with pytest.raises(ValueError, match="allocation"):
        BandwidthConfig({"shared_hbm": {"capacity_GBs": 1600, "allocation": "borrow_unused"}})


def test_local_capacity_is_released_at_revised_store_completion():
    from core.backend.evaluation.cache_tracker import CacheMode

    a, store, b = (
        transfer(0, size=128),
        transfer(1, "write", 128),
        transfer(2, size=128),
    )
    store.reads = a.writes
    s = run(
        [a, store, b],
        Provider(capacity=0.128),
        cache_mode=CacheMode.ENFORCE,
        cache_capacities={MemLoc.UB: 128},
    )
    assert s._timings[1].end == pytest.approx(2)
    assert s._timings[2].start == pytest.approx(2)
    assert s._cache_tracker.overflow_count == 0


def test_set_wait_flag_uses_shared_completion():
    signal = Event(2, TileOpCode.SET_FLAG, attrs={"flag_id": 7})
    wait = Event(3, TileOpCode.WAIT_FLAG, attrs={"flag_id": 7})
    s = run([transfer(0), transfer(1, "write"), signal, wait, compute(4, 0.5)])
    assert s._timings[3].start == pytest.approx(2)
    assert s._timings[4].end == pytest.approx(2.5)


def test_random_two_direction_intervals_match_closed_form():
    import random

    rng = random.Random(20261023)
    for _ in range(80):
        read, write = rng.randrange(1, 20) * 160_000, rng.randrange(1, 20) * 160_000
        delay = rng.randrange(0, 20) / 10
        # Closed-form oracle: front at B, common part at B/2, tail at B.
        if read / 1_600_000 <= delay:
            er, ew = read / 1_600_000, delay + write / 1_600_000
        else:
            rest = read - delay * 1_600_000
            common = min(rest, write) / 800_000
            er = delay + common + max(0, rest - write) / 1_600_000
            ew = delay + common + max(0, write - rest) / 1_600_000
        w = transfer(2, "write", write)
        w.add_predecessor(1, PredecessorKind.SYNC, "fixed arrival")
        s = run([transfer(0, size=read), compute(1, delay), w])
        assert s._timings[0].end == pytest.approx(er)
        assert s._timings[2].end == pytest.approx(ew)


# Real engine/DSL integration below uses actual 950PR configuration. Small
# disjoint 32-byte copies isolate selection/accounting, not sustained bandwidth.
from core.frontend.dsl import T


@T.prim_func
def many_groups(A: T.Tensor((896,), "float16"), O: T.Tensor((896,), "float16")):
    with T.task("copy", grid=(28,), core_type="AIV") as core:
        buf = T.alloc.ub((16,), "float16")
        for i in T.serial(2):
            T.copy(A[core * 16 : core * 16 + 16], buf)
        T.copy(buf, O[core * 16 : core * 16 + 16])


@T.prim_func
def many_api_groups(A: T.Tensor((896,), "float16"), O: T.Tensor((896,), "float16")):
    with T.task("copy", grid=(28,), core_type="AIV") as core:
        buf = T.alloc.ub((16,), "float16")
        T.compute.data_copy_pad(
            A[core * 16 : core * 16 + 16], dst=buf, block_count=1, block_len=32
        )
        T.compute.data_copy_pad(
            buf, dst=O[core * 16 : core * 16 + 16], block_count=1, block_len=32
        )


@T.prim_func
def uneven_groups(A: T.Tensor((896,), "float16"), O: T.Tensor((896,), "float16")):
    with T.task("copy", grid=(28,), core_type="AIV") as core:
        buf = T.alloc.ub((16,), "float16")
        T.copy(A[core * 16 : core * 16 + 16], buf)
        if core == 27:
            for i in T.serial(3):
                T.copy(A[core * 16 : core * 16 + 16], buf)
        T.copy(buf, O[core * 16 : core * 16 + 16])


def engine_result(
    sdcm=False,
    cache_mode="off",
    trace=True,
    baseline=False,
    suite="plain",
    dsl=many_groups,
    hbm_capacity=1600,
    l2_bytes=128 * 1024**2,
    scope="all_groups",
    copy_overlap=True,
    write_l2_hit_probability=0.0,
):
    from core.arch import ArchName, BuiltinHardwareTarget
    from core.common.backend_config import (
        BackendConfig,
        EvalConfig,
        CostModelSelection,
        L2CachePolicy,
        resolve_backend,
    )
    from core.backend.evaluation.engine import evaluate
    from core.backend.evaluation.request import EvalOptions, EvaluationRequest
    from core.backend.planning import DefaultExecutionPlanner
    from core.frontend.dsl.ast_to_mir import dsl_to_mir

    b = resolve_backend(
        BackendConfig(
            target=BuiltinHardwareTarget(ArchName.N950PR_9579),
            costmodel=CostModelSelection(suite=suite, fallback_suite=None),
            eval_config=EvalConfig(
                l2_cache=L2CachePolicy("sdcm" if sdcm else "off"),
                copy_overlap=copy_overlap,
            ),
        )
    )
    bandwidth = b.hardware.config.performance_models["bandwidth"]
    assert bandwidth["shared_hbm"]["capacity_GBs"] == 1600
    b.hardware.config.l2_model_sdcm = replace(
        b.hardware.config.l2_model_sdcm, effective_capacity_kb=l2_bytes / 1024
    )
    if baseline:
        bandwidth.pop("shared_hbm")
    else:
        config = BandwidthConfig({"shared_hbm": {
            "capacity_GBs": hbm_capacity,
            "scope": scope,
            "write_l2_hit_probability": write_l2_hit_probability,
        }})
        bandwidth["shared_hbm"] = config["shared_hbm"]
    module = dsl_to_mir(dsl)
    plan = DefaultExecutionPlanner(
        cv_group_num=b.cv_group_num, aiv_lanes_per_group=b.aiv_lanes_per_group
    ).build_func(module.funcs[0])
    return evaluate(
        module,
        EvaluationRequest(
            backend=b,
            execution=plan,
            options=EvalOptions(cache_mode=cache_mode, retain_trace=trace),
        ),
    )


@pytest.mark.parametrize("sdcm", [False, True])
@pytest.mark.parametrize("cache_mode", ["off", "record", "enforce"])
def test_real_engine_keeps_all_groups_and_launch_occupancy(sdcm, cache_mode):
    result = engine_result(sdcm, cache_mode)
    assert len({r["cv_group"] for r in result.trace if r["resource"]}) == 14
    assert result._diagnostics["fast_mode"]["enabled"] is False
    summary = result.tuning_result["shared_hbm"]
    assert summary["active_aiv_cores"] == 28
    assert summary["write_bytes"] == 28 * 32
    assert summary["read_bytes"] == 28 * 32 * (1 if sdcm else 2)
    assert len(result.trace) == 28 * 3
    assert summary["served_read_bytes"] == pytest.approx(summary["read_bytes"])
    assert summary["served_write_bytes"] == pytest.approx(summary["write_bytes"])
    assert result.tuning_result["copy_overlap"]["full_core_evaluation"] is True
    if sdcm:
        assert result.tuning_result["l2_cache"]["full_core_evaluation"] is True
        assert result._runtime_profile["l2_prepare_history_s"] > 0
    if cache_mode != "off":
        assert result._diagnostics["cache"]["summary"]["mode"] == cache_mode


@pytest.mark.parametrize("sdcm", [False, True])
def test_shared_hbm_requires_copy_overlap(sdcm):
    with pytest.raises(ValueError, match="shared_hbm requires copy_overlap=True"):
        engine_result(sdcm=sdcm, copy_overlap=False)


@pytest.mark.parametrize(("write_hit", "write_model"), [
    (0.0, "hbm_only"), (0.5, "parallel_independent_branches_join"), (1.0, "l2_only"),
])
def test_reported_store_policy_matches_served_bytes(write_hit, write_model):
    result = engine_result(write_l2_hit_probability=write_hit)
    policy = result.tuning_result["copy_overlap"]["hit_handling"]
    summary = result.tuning_result["shared_hbm"]
    written_bytes = 28 * 32
    assert summary["write_split_model"] == write_model
    assert summary["served_write_bytes"] == pytest.approx(written_bytes * (1 - write_hit))
    assert summary["served_l2_write_bytes"] == pytest.approx(written_bytes * write_hit)
    if write_hit:
        assert "L2 and HBM curves" in policy
    else:
        assert "stores use the native transfer path" in policy


def test_trace_setting_does_not_change_latency_or_volume():
    a, b = engine_result(True), engine_result(True, trace=False)
    assert a.latency == b.latency
    assert a.data_transfer == b.data_transfer
    assert "intervals" not in b.tuning_result["shared_hbm"]


def test_unconfigured_baseline_still_evaluates_all_groups():
    result = engine_result(baseline=True)
    assert "shared_hbm" not in result.tuning_result
    assert len({r["cv_group"] for r in result.trace if r["resource"]}) > 1


def test_ascend_c_transfer_descriptors_reach_resource():
    result = engine_result(suite="ascend_c_api", dsl=many_api_groups)
    assert result.tuning_result["shared_hbm"]["write_bytes"] == 28 * 32






def test_missing_gm_descriptor_is_explicitly_rejected():
    p = Provider()
    original = p.prepare

    def prepare(event):
        original(event)
        p.prepared[event.id].costmodel = {}

    p.prepare = prepare
    with pytest.raises(ValueError, match=r"event 0 \(copy\).*physical descriptors"):
        run([transfer(0)], p)


def test_gm_to_gm_copy_identifies_the_unsupported_event():
    with pytest.raises(ValueError, match=r"event 7 \(copy\).*GM-to-GM"):
        run([transfer(7, src="GM", dst="GM")])


def test_composite_gm_traffic_cannot_silently_bypass_shared_resource():
    e = transfer(0, opcode=TileOpCode.ADD)
    with pytest.raises(ValueError, match=r"event 0 \(add\).*explicit transfer events"):
        run([e])


def test_native_950pr_matmul_defaults_to_all_core_hbm_resource():
    from core.arch import ArchName, BuiltinHardwareTarget
    from core.common.backend_config import L2CachePolicy
    from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
    from ops.eng.matmul_l0 import EngMatmulL0

    # Native tiling/curves, BF16 source TN contract, no SDCM. This is an
    # integration smoke test, not a model-to-hardware accuracy comparison.
    result = EngMatmulL0(
        OperatorInput(
            target=BuiltinHardwareTarget(ArchName.N950PR_9579),
            input_dict={"shapes": [[513, 128], [128, 128]]},
            param=OperatorExtraParam(l2_cache=L2CachePolicy("off")),
        )
    ).run()
    assert len({r["cv_group"] for r in result.trace if r["resource"]}) == 28
    assert result._diagnostics["costmodel"]["fallbacks"] == []
    assert result._diagnostics["costmodel"]["placeholders"] == []
    summary = result.tuning_result["shared_hbm"]
    assert summary["active_aic_cores"] == 28
    assert summary["read_bytes"] > 0 and summary["write_bytes"] > 0
    assert summary["peak_total_GBs"] <= 1600 + 1e-9
    for direction in ("read", "write"):
        assert summary[f"served_{direction}_bytes"] == pytest.approx(
            summary[f"{direction}_bytes"]
        )


def test_asymmetric_rates_and_staggered_arrivals_match_closed_form():
    """120 fixed-seed controls, one read/write, zero compute/startup, cold.

    Native rates vary independently over100..3200GB/s; total cap1600GB/s.
    Arrival0..1.9us and payloads160KB..3.04MB vary. Analytic front/common/tail
    integration is independent of the scheduler's boundary iteration.
    """
    import random

    rng = random.Random(20261024)
    cap = 1_600_000.0
    for _ in range(120):
        rb, wb = rng.randrange(1, 20) * 160_000, rng.randrange(1, 20) * 160_000
        r, w = rng.randrange(1, 33) * 100_000, rng.randrange(1, 33) * 100_000
        delay = rng.randrange(0, 20) / 10
        front = rb / min(r, cap)
        if front <= delay:
            er, ew = front, delay + wb / min(w, cap)
        else:
            rem = rb - delay * min(r, cap)
            scale = min(1.0, cap / (r + w))
            overlap = min(rem / r, wb / w) / scale
            er = delay + overlap + max(0, rem - r * scale * overlap) / min(r, cap)
            ew = delay + overlap + max(0, wb - w * scale * overlap) / min(w, cap)
        write = transfer(2, "write", wb)
        write.add_predecessor(1, PredecessorKind.SYNC, "fixed arrival")
        s = run(
            [transfer(0, size=rb), compute(1, delay), write],
            Provider(read=r / 1000, write=w / 1000),
        )
        assert s._timings[0].end == pytest.approx(er)
        assert s._timings[2].end == pytest.approx(ew)
