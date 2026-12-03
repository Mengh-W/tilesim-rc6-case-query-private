"""Model-only controls: explicit gated transfer plus delay, no hardware fitting.

Vary size/quantum, parameter groups, core count, scale and cache blending while
holding the remaining parameters fixed. Real-config regression covers the
descending HIT completion curve that previously became full service time.
"""

from copy import deepcopy
from dataclasses import replace
from math import ceil

import pytest

from core.arch import load_arch_config
from core.arch.performance.bandwidth import (
    BandwidthRequest,
    ConfiguredBandwidthPredictor,
)
from core.common.entity import CoreType, MemLoc


def gated(peak=100):
    return dict(
        model="percore_gated_quantized_latency_v1",
        peak_gbps_per_core=peak,
        quantum_bytes=128,
        t0_ns=180,
        latency_rise_ns=20,
        latency_scale_bytes=64,
        transition_bytes=512,
        transition_exponent=2,
    )


def request(size=640, count=1):
    return BandwidthRequest(1, size, MemLoc.UB, MemLoc.L2, CoreType.AIV, count)


@pytest.mark.parametrize("size", [1, 127, 128, 129, 320, 640, 1280, 4096, 65536])
@pytest.mark.parametrize("layout", ["direct", "per_core", "core_groups"])
def test_explicit_payload_preserves_completion_and_config(size, layout):
    curve = gated()
    if layout != "direct":
        model = curve.pop("model")
        rows = {"1": curve} if layout == "per_core" else [dict(curve, core_counts=[1, 4])]
        curve = {"model": model, layout: rows}
    config = {"paths": {"UB->L2": curve}}
    original = deepcopy(config)
    p = ConfiguredBandwidthPredictor(config)
    r = request(size)
    completion = p.predict(r)
    expected = ceil(size / 128) * 128 / 100 / 1000
    assert p.predict_many(r, include_service=True).service_us == pytest.approx(expected)
    assert 0 < expected <= completion.latency
    assert p.predict(r) == completion
    assert config == original


def test_saved_gated_group_configuration_still_uses_explicit_payload():
    row = gated()
    model = row.pop("model")
    groups = [dict(row, min_cores=1, max_cores=4)]
    saved = {"curve_model": model, "core_groups": groups}
    actual = {"model": model, "core_groups": groups}
    old = ConfiguredBandwidthPredictor({"model": "percore_curve_table_v1", "paths": {"UB->L2": saved}})
    new = ConfiguredBandwidthPredictor({"paths": {"UB->L2": actual}})
    r = request(640, 3)
    assert old.predict(r) == new.predict(r)
    assert old.predict_many(r, include_service=True).service_us == new.predict_many(r, include_service=True).service_us == pytest.approx(0.0064)


def test_saved_mixed_rows_preserve_interpolation_and_service():
    default = "percore_latency_shared_ceiling_v1"
    common = dict(peak_gbps_per_core=100, latency_floor_ns=1, quantum_bytes=128)
    other = gated(300)
    saved = {"model": "percore_curve_table_v1",
             "per_core": {"1": dict(model=default, **common), "3": other}}
    new = ConfiguredBandwidthPredictor({"paths": {"UB->L2": {
        "model": default, "per_core": {"1": common, "3": other},
    }}})
    old = ConfiguredBandwidthPredictor({"paths": {"UB->L2": saved}})
    for count in (1, 2, 3):
        r = request(640, count)
        assert old.predict(r) == new.predict(r)
        assert old.predict_many(r, include_service=True).service_us == new.predict_many(r, include_service=True).service_us
    # At N=3 the mixed table uses its marginal completion rule even though
    # the measured row happens to be gated. Completion falls from 320 to 640 B.
    r = request(640, 3)
    assert new.predict(request(320, 3)).latency > new.predict(r).latency
    assert new.predict_many(r, include_service=True).service_us == new.predict(r).latency


def test_core_bandwidth_interpolation_scale_and_geometry():
    row = gated(100)
    model = row.pop("model")
    p = ConfiguredBandwidthPredictor({"paths": {"UB->L2": {
        "model": model,
        "per_core": {"1": row, "3": dict(row, peak_gbps_per_core=300)},
    }}})
    p.set_bandwidth_scale(0.5)
    r = replace(request(320, 2), burst=3, src_stride=64, dst_stride=128)
    # 960 B rounded to 1024 B; interpolated per-core rate 200 GB/s, scaled by .5.
    assert p.predict_many(r, include_service=True).service_us == pytest.approx(1024 / (200 * 0.5 * 1000))


@pytest.mark.parametrize("h", [0, 0.25, 0.5, 1])
@pytest.mark.parametrize("global_hit", [False, True])
def test_mixed_read_curves_and_instruction_dispatch(h, global_hit):
    if global_hit and h in (0, 1):
        return  # Global API accepts only interior probabilities.
    p = ConfiguredBandwidthPredictor(
        {
            "paths": {
                "GM->UB": {
                    "instructions": {
                        "special": dict(
                            model="percore_latency_shared_ceiling_v1", peak_gbps_per_core=20, latency_floor_ns=0.05
                        )
                    }
                },
                "L2->UB": {"instructions": {"special": gated(100)}},
            }
        }
    )
    r = replace(
        request(),
        src_mem=MemLoc.GM,
        dst_mem=MemLoc.UB,
        instruction="special",
        l2_hit_probability=None if global_hit else h,
    )
    if global_hit:
        p.set_l2_hit_rate(h)
    assert p.predict_many(r, include_service=True).service_us == pytest.approx(
        (1 - h) * 640 / 20000 + h * 640 / 100000
    )


def test_current_950pr_descending_hit_curve_has_small_monotone_service():
    p = load_arch_config("950PR_9579").performance
    requests = [request(d, 56) for d in (320, 640, 1280)]
    completions = [p.predict_bandwidth(r).latency for r in requests]
    services = [p.predict_bandwidth_many(r, include_service=True).service_us for r in requests]
    assert completions[1] < completions[0]  # Regression trigger; do not refit it.
    assert services == sorted(services)
    assert all(0 < s < 0.02 for s in services)
    assert services[2] == pytest.approx(2 * services[1])


def test_many_requests_keep_completion_and_optional_service_separate():
    curves = ConfiguredBandwidthPredictor({"paths": {
        "UB->L2": gated(100),
        "UB->GM": dict(model="percore_latency_shared_ceiling_v1",
                       peak_gbps_per_core=20, latency_floor_ns=0.05),
    }})
    reqs = [request(255, 2), replace(request(301), dst_mem=MemLoc.GM)]
    first, second = [curves.predict_many(r, include_service=True) for r in reqs]
    assert replace(first, service_us=None) == curves.predict(reqs[0])
    assert first.service_us == pytest.approx(256 / 100000)
    assert second.service_us == pytest.approx(301 / 20000)

    batch = curves.predict_many(reqs, include_service=True)
    assert batch.total_bytes == 2 * 255 + 301
    assert batch.latency == pytest.approx(first.latency + second.latency)
    assert batch.bandwidth == pytest.approx(batch.total_bytes / batch.latency)
    assert batch.service_us == pytest.approx(first.service_us + second.service_us)
    assert replace(batch, service_us=None) == curves.predict_many(reqs)


def test_empty_batch_and_completion_only_skip_service_estimation(monkeypatch):
    curves = ConfiguredBandwidthPredictor({"paths": {"UB->L2": gated()}})
    def unexpected_service(*args):
        pytest.fail("Completion-only prediction queried service time")

    monkeypatch.setattr(curves, "_service_us", unexpected_service)
    assert curves.predict_many(request()).service_us is None
    assert curves.predict_many([request()]).service_us is None
    empty = curves.predict_many([], include_service=True)
    assert (empty.total_bytes, empty.latency, empty.service_us) == (0, 0, 0)
    assert empty.bandwidth == float("inf")


def test_secant_uses_the_same_completion_predictor_for_both_sizes(monkeypatch):
    curves = ConfiguredBandwidthPredictor({"paths": {"UB->L2": {
        "model": "percore_latency_shared_ceiling_v1", "peak_gbps_per_core": 100,
        "latency_floor_ns": 0.05,
    }}})
    predict = curves.predict
    sizes = []

    def calibrated(request):
        sizes.append(request.bytes_per_core)
        return replace(predict(request), latency=9 + request.bytes_per_core / 1000)

    monkeypatch.setattr(curves, "predict", calibrated)
    result = curves.predict_many(request(1000), include_service=True)
    assert sizes == [1000, 500]
    assert result.latency == 10
    assert result.service_us == pytest.approx(1)
