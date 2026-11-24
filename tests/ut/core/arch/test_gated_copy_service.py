"""Model-only controls: explicit gated transfer plus delay, no hardware fitting.

Vary size/quantum, curve wrapper, core count, scale and cache blending while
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
@pytest.mark.parametrize("wrapper", ["direct", "uniform", "table", "groups"])
def test_explicit_payload_preserves_completion_and_config(size, wrapper):
    curve = gated()
    if wrapper == "table":
        curve = dict(model="percore_curve_table_v1", per_core={"1": curve})
    elif wrapper in ("uniform", "groups"):
        fields = {k: v for k, v in curve.items() if k != "model"}
        curve = dict(
            model="percore_uniform_curve_v1",
            curve_model=curve["model"],
            **(
                {"per_core": {"1": fields}}
                if wrapper == "uniform"
                else {"core_groups": [dict(fields, min_cores=1, max_cores=2)]}
            )
        )
    config = {"paths": {"UB->L2": curve}}
    original = deepcopy(config)
    p = ConfiguredBandwidthPredictor(config)
    r = request(size)
    completion = p.predict(r)
    expected = ceil(size / 128) * 128 / 100 / 1000
    assert p.copy_service_us(r) == pytest.approx(expected)
    assert 0 < expected <= completion.latency
    assert p.predict(r) == completion
    assert config == original


def test_core_bandwidth_interpolation_scale_and_geometry():
    p = ConfiguredBandwidthPredictor(
        {
            "paths": {
                "UB->L2": dict(
                    model="percore_curve_table_v1",
                    per_core={"1": gated(100), "3": gated(300)},
                )
            }
        }
    )
    p.set_bandwidth_scale(0.5)
    r = replace(request(320, 2), burst=3, src_stride=64, dst_stride=128)
    # 960 B rounded to 1024 B; interpolated per-core rate 200 GB/s, scaled by .5.
    assert p.copy_service_us(r) == pytest.approx(1024 / (200 * 0.5 * 1000))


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
                            model="constant_per_core_bandwidth_v1", gbps_per_core=20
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
    assert p.copy_service_us(r) == pytest.approx(
        (1 - h) * 640 / 20000 + h * 640 / 100000
    )


def test_current_950pr_descending_hit_curve_has_small_monotone_service():
    p = load_arch_config("950PR_9579").performance
    requests = [request(d, 56) for d in (320, 640, 1280)]
    completions = [p.predict_bandwidth(r).latency for r in requests]
    services = [p.copy_service_us(r) for r in requests]
    assert completions[1] < completions[0]  # Regression trigger; do not refit it.
    assert services == sorted(services)
    assert all(0 < s < 0.02 for s in services)
    assert services[2] == pytest.approx(2 * services[1])
