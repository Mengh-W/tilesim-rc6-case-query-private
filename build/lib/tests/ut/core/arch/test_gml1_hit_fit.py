"""HIT layout fits: physical units, observed anchors and instruction-aware blending."""
from math import exp

import pytest

from core.arch import load_arch_config
from core.arch.performance.bandwidth import BandwidthRequest, ConfiguredBandwidthPredictor
from core.common.entity import CoreType, MemLoc


def request(d=4096, n=1, src=MemLoc.L2, instruction=None, burst=1):
    return BandwidthRequest(burst, d, src, MemLoc.L1, CoreType.AIC,
                            core_count=n, instruction=instruction)


def predictor(**overrides):
    params = dict(model="percore_gated_quantized_latency_v1", peak_gbps_per_core=128,
                  quantum_bytes=1024, t0_ns=32, latency_rise_ns=16,
                  latency_scale_bytes=512, transition_bytes=4096, transition_exponent=4)
    return ConfiguredBandwidthPredictor({"paths": {"L2->L1": {**params, **overrides}}})


@pytest.mark.parametrize("n", [1, 3, 28])
def test_transition_midpoint_and_physical_units(n):
    p = predictor()
    # At the transition, the extra cost has weight 1/2; transfer takes 32 ns.
    expected_ns = 32 + (32 + 16 * (1 - exp(-8))) / 2
    result = p.predict(request(n=n))
    assert result.latency == pytest.approx(expected_ns / 1000)
    assert result.bandwidth == pytest.approx(n * 4096 / expected_ns * 1000)
    assert result.total_bytes == n * 4096
    assert p.predict(request(2048, n, burst=2)) == result


def test_quantization_without_extra_cost_and_stable_sharp_gate():
    p = predictor(t0_ns=0, latency_rise_ns=0)
    assert p.predict(request(1024)).bandwidth == pytest.approx(128000)
    assert p.predict(request(1056)).bandwidth == pytest.approx(66000)
    # Directly raising D/k to this exponent would overflow at this size.
    huge = predictor(transition_exponent=128).predict(request(2**50))
    assert huge.bandwidth == pytest.approx(128000)


@pytest.mark.parametrize("key", ["peak_gbps_per_core", "quantum_bytes",
                                  "latency_scale_bytes", "transition_bytes",
                                  "transition_exponent"])
@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_invalid_positive_parameters(key, value):
    with pytest.raises(ValueError, match="positive finite"):
        predictor(**{key: value}).predict(request())


@pytest.mark.parametrize("key", ["t0_ns", "latency_rise_ns"])
@pytest.mark.parametrize("value", [-1, float("inf"), float("nan")])
def test_invalid_latency_terms(key, value):
    with pytest.raises(ValueError, match="nonnegative finite"):
        predictor(**{key: value}).predict(request())


@pytest.mark.parametrize("instruction,d,n,observed", [
    ("copy_gm_to_cbuf_multi_nd2nz", 512, 1, 12.69),
    ("copy_gm_to_cbuf_multi_nd2nz", 524288, 28, 140.53),
    ("copy_gm_to_cbuf_multi_dn2nz", 512, 28, 13.00),
    ("copy_gm_to_cbuf_multi_dn2nz", 524288, 1, 164.94),
])
def test_configured_hit_curves_against_measured_anchors(instruction, d, n, observed):
    perf = load_arch_config("950PR_9579").performance
    value = perf.predict_bandwidth(request(d, n, instruction=instruction))
    assert value.bandwidth / (1000 * n) == pytest.approx(observed, rel=0.15)


@pytest.mark.parametrize("instruction", ["copy_gm_to_cbuf_align_v2",
                                         "copy_gm_to_cbuf_multi_nd2nz",
                                         "copy_gm_to_cbuf_multi_dn2nz"])
@pytest.mark.parametrize("n", [1, 3, 28])
def test_hit_miss_blend_selects_same_instruction_on_both_paths(instruction, n):
    perf = load_arch_config("950PR_9579").performance
    req = request(65536, n, MemLoc.GM, instruction)
    miss = perf.predict_bandwidth(req).bandwidth
    hit = perf.predict_bandwidth(request(65536, n, instruction=instruction)).bandwidth
    perf.set_l2_hit_rate(0.25)
    assert perf.predict_bandwidth(req).bandwidth == pytest.approx(1 / (.25 / hit + .75 / miss))
    assert perf.predict_bandwidth(request(65536, n, instruction=instruction)).bandwidth == hit


def test_default_align_is_preserved_and_hit_scaling_includes_odd_cores():
    perf = load_arch_config("950PR_9579").performance
    assert perf.predict_bandwidth(request()) == perf.predict_bandwidth(
        request(instruction="copy_gm_to_cbuf_align_v2"))
    for ins in ["copy_gm_to_cbuf_multi_nd2nz", "copy_gm_to_cbuf_multi_dn2nz"]:
        base = perf.predict_bandwidth(request(instruction=ins))
        for n in [2, 3, 28]:
            value = perf.predict_bandwidth(request(n=n, instruction=ins))
            assert value.bandwidth == pytest.approx(n * base.bandwidth)
            assert value.latency == pytest.approx(base.latency)


@pytest.mark.parametrize("explicit_hit_dispatch", [False, True])
def test_blending_preserves_legacy_default_but_rejects_missing_explicit_hit(explicit_hit_dispatch):
    params = dict(model="percore_latency_shared_ceiling_v1", peak_gbps_per_core=100, latency_floor_ns=0.01)
    hit = {**params, "instructions": {}} if explicit_hit_dispatch else params
    p = ConfiguredBandwidthPredictor({"paths": {
        "GM->L1": {**params, "instructions": {"layout": params}}, "L2->L1": hit}})
    p.set_l2_hit_rate(.5)
    req = request(src=MemLoc.GM, instruction="layout")
    if explicit_hit_dispatch:
        with pytest.raises(KeyError, match="layout on L2->L1"):
            p.predict(req)
    else:
        assert p.predict(req).bandwidth == pytest.approx(100000)
