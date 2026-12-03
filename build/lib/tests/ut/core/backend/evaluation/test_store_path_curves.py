"""Model-only controls: disjoint stores, one explicit core group, no compute.
Default curves MISS20/HIT100 GB/s, no startup, chip1600, no local caps.
Only the named fraction, curve, descriptor or dependency is changed. No fitting.
"""

from dataclasses import replace
import pytest
from core.arch import ArchName, BuiltinHardwareTarget
from core.arch.bandwidth_config import BandwidthConfig
from core.arch.performance import BandwidthRequest, ConfiguredBandwidthPredictor
from core.common.backend_config import BackendConfig, EvalConfig, L2CachePolicy, resolve_backend
from core.common.entity import CoreType, MemLoc
from core.frontend.dsl import T
from core.frontend.ir.mir.event_view import PredecessorKind
from core.pipeline.tilesim_eng.dsl_to_mir_eng_sim import dsl_to_mir_eng_sim
from tests.ut.core.backend.evaluation.test_shared_hbm import Provider, transfer, compute, constant_path
from tests.ut.core.backend.evaluation.test_fullcore_hbm import run, placed
from tests.ut.core.backend.evaluation.test_write_split import audit


def provider(hit=0.5, miss=20, hot=100):
    p = Provider(write=miss, write_l2_hit_probability=hit)
    curves = ConfiguredBandwidthPredictor(
        dict(
            paths={
                "UB->GM": constant_path(miss),
                "UB->L2": constant_path(hot),
            }
        )
    )
    p.arc_config.performance.predict_bandwidth_many = curves.predict_many
    return p


@pytest.mark.parametrize("hit,expected", [(0, 10), (0.5, 5), (1, 2)])
def test_path_fraction_endpoints_and_join(hit, expected):
    s = run([placed(transfer(0, "write", 200000), 0)], provider(hit))
    assert s._timings[0].end == pytest.approx(expected)
    assert s.hbm_summary["write_bytes"] == pytest.approx(200000 * (1 - hit))
    assert s.hbm_summary["l2_write_bytes"] == pytest.approx(200000 * hit)
    audit(s)


@T.prim_func
def store_l1_tile(output: T.Tensor((65536,), "float16")):
    with T.task("store", grid=(1,), core_type="AIC") as core:
        buf = T.alloc.l1((65536,), "float16")
        T.copy(buf, output)


@pytest.mark.parametrize("hit", [0.0, 0.5, 1.0])
def test_910b1_l1_store_uses_calibrated_write_paths(hit):
    backend = resolve_backend(BackendConfig(
        target=BuiltinHardwareTarget(ArchName.N910B1, aic_core_num=1),
        eval_config=EvalConfig(l2_cache=L2CachePolicy("off"), copy_overlap=True),
    ))
    arch = backend.hardware.config
    # Keep the chip limit above both single-core curves to isolate path selection.
    arch.performance_models["bandwidth"]["shared_hbm"] = BandwidthConfig({
        "shared_hbm": {"capacity_GBs": 1600, "write_l2_hit_probability": hit}
    })["shared_hbm"]
    result = dsl_to_mir_eng_sim(store_l1_tile, backend)

    size = 65536 * 2
    hbm_bytes, l2_bytes = int(size * (1 - hit)), int(size * hit)
    completions = [
        arch.performance.predict_bandwidth(BandwidthRequest(1, count, MemLoc.L1, dst, CoreType.AIC)).latency
        for dst, count in ((MemLoc.GM, hbm_bytes), (MemLoc.L2, l2_bytes)) if count
    ]
    assert result.latency == pytest.approx(max(completions))
    summary = result.tuning_result["shared_hbm"]
    assert summary["served_write_bytes"] == pytest.approx(hbm_bytes)
    assert summary["served_l2_write_bytes"] == pytest.approx(l2_bytes)


def test_slow_hit_branch_controls_completion_and_consumer():
    w = placed(transfer(0, "write", 200000), 0)
    consumer = placed(compute(1, 1), 0)
    consumer.add_predecessor(0, PredecessorKind.SYNC, "write complete")
    s = run([w, consumer], provider(miss=100, hot=10))
    assert s._timings[0].end == pytest.approx(10)
    assert s._timings[1].start == pytest.approx(10)
    assert any(
        i["write_GBs"] == 0 and i["l2_write_GBs"] > 0
        for i in s.hbm_summary["intervals"]
    )
    audit(s)


def test_descriptor_geometry_is_preserved_and_half_size_is_queried():
    p = provider()
    perf = p.arc_config.performance
    original = perf.predict_bandwidth_many
    seen = []

    def predict(r, *, include_service):
        seen.append(r)
        return original(r, include_service=include_service)

    perf.predict_bandwidth_many = predict
    w = placed(transfer(0, "write", 64000), 0)
    w.attrs["instructions"][0].update(blockCount=4, src_stride=32, dst_stride=64)
    s = run([w], p)
    for dst in (MemLoc.GM, MemLoc.L2):
        assert any(
            r.dst_mem == dst
            and r.burst == 4
            and r.burst_len == 8000
            and r.src_stride == 32
            and r.dst_stride == 64
            for r in seen
        )
    assert s._timings[0].end == pytest.approx(1.6)
    audit(s)


def test_compound_stores_do_not_restore_original_miss_residual():
    w = placed(transfer(0, "write", 200000), 0)
    w.attrs["instructions"] *= 2
    s = run([w], provider())
    assert s._timings[0].end == pytest.approx(10)
    audit(s)


def test_branch_startup_uses_parallel_completion_not_sum():
    p = provider(miss=100, hot=100)
    perf = p.arc_config.performance
    original = perf.predict_bandwidth_many

    def predict(r, *, include_service):
        prediction = original(r, include_service=include_service)
        return replace(prediction, latency=prediction.latency + (4 if r.dst_mem == MemLoc.L2 else 0))

    perf.predict_bandwidth_many = predict
    s = run([placed(transfer(0, "write", 200000), 0)], p)
    # Half MISS1us; half HIT1us+4us startup. Common startup approximation:4+1.
    assert s._timings[0].end == pytest.approx(5)
    audit(s)


def test_tiny_odd_payload_keeps_exact_resource_bytes():
    s = run([placed(transfer(0, "write", 3), 0)], provider())
    assert s.hbm_summary["write_bytes"] == 1.5
    assert s.hbm_summary["l2_write_bytes"] == 1.5
    # Only curve query rounds half1.5B up to2B.
    assert s._timings[0].end == pytest.approx(2 / 20000)
    audit(s)
