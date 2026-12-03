"""Independent UB/GM fits: aggregate units, interpolation and cache dispatch."""
from dataclasses import replace

import pytest

from core.arch import load_arch_config
from core.arch.performance.bandwidth import BandwidthRequest, ConfiguredBandwidthPredictor
from core.common.entity import CoreType, MemLoc


def request(d=1024, n=1, src=MemLoc.UB, dst=MemLoc.GM, **kwargs):
    return BandwidthRequest(1, d, src, dst, CoreType.AIV, n, **kwargs)


def quantized(peak):
    return dict(peak_gbps_per_core=peak, latency_floor_ns=1, quantum_bytes=128)


def predictor(table):
    return ConfiguredBandwidthPredictor({'paths': {'UB->GM': {
        'model': 'percore_latency_shared_ceiling_v1', 'per_core': table}}})


@pytest.mark.parametrize('n,total', [(1, 100), (2, 400), (3, 900)])
def test_interpolate_per_core_bandwidth_then_scale_once(n, total):
    p = predictor({'1': quantized(100), '3': quantized(300)})
    r = p.predict(request(n=n))
    assert r.bandwidth == pytest.approx(total*1000)
    assert r.total_bytes == 1024*n
    assert r.latency == pytest.approx(1024*n/(total*1000))
    assert p.predict(replace(request(n=n), burst=4, burst_len=256)) == r


def test_inner_ceiling_is_per_core_even_though_named_shared():
    item = dict(local_peak_GBs=1000, latency_floor_ns=1, latency_rise_ns=0,
                latency_scale_bytes=128, shared_peak_GBs=50)
    assert predictor({'56': item}).predict(request(n=56)).bandwidth == pytest.approx(56*50*1000)


def test_mixed_curve_forms_interpolate_predictions():
    gated = dict(model='percore_gated_quantized_latency_v1', peak_gbps_per_core=300,
                 quantum_bytes=128, t0_ns=0, latency_rise_ns=0, latency_scale_bytes=128,
                 transition_bytes=4096, transition_exponent=4)
    p = predictor({'1': quantized(100), '3': gated})
    assert p.predict(request(n=2)).bandwidth == pytest.approx(400000)


@pytest.mark.parametrize('n', [.5, 1.5, float('inf'), float('nan'), 57])
def test_invalid_or_outside_core_counts_rejected(n):
    with pytest.raises(ValueError):
        predictor({'1': quantized(100), '56': quantized(100)}).predict(request(n=n))


@pytest.mark.parametrize('table', [{}, {'0': quantized(1)}, {1: quantized(1), '1': quantized(2)},
                                   {'1': {'model': 'percore_curve_table_v1'}}])
def test_invalid_tables_and_recursive_dispatch_rejected(table):
    with pytest.raises(ValueError):
        predictor(table).predict(request())


@pytest.mark.parametrize(
    "src,dst,n,observed,tolerance",
    [
        (MemLoc.UB, MemLoc.GM, 1, 211.05855472291216, 0.06),
        (MemLoc.UB, MemLoc.GM, 56, 21.6583154979227, 0.1),
        (MemLoc.UB, MemLoc.L2, 1, 211.19, 0.03),
        (MemLoc.UB, MemLoc.L2, 56, 83.09, 0.03),
        (MemLoc.L2, MemLoc.UB, 1, 164.99, 0.03),
        (MemLoc.L2, MemLoc.UB, 56, 82.36, 0.03),
    ],
)
def test_updated_config_measured_large_size_anchors(src, dst, n, observed, tolerance):
    perf = load_arch_config('950PR_9579').performance
    # Streaming UB->GM anchors use the measured 32KiB copy size; other historical anchors retain 208KiB.
    size = 32768 if (src, dst) == (MemLoc.UB, MemLoc.GM) else 212992
    r = perf.predict_bandwidth(request(size, n, src, dst))
    assert r.bandwidth/(1000*n) == pytest.approx(observed, rel=tolerance)


@pytest.mark.parametrize('n', [1, 3, 56])
@pytest.mark.parametrize('per_transfer', [False, True])
def test_gmub_hit_endpoint_and_blending_use_new_curve(n, per_transfer):
    perf = load_arch_config('950PR_9579').performance
    req = request(4096, n, MemLoc.GM, MemLoc.UB)
    miss = perf.predict_bandwidth(req).bandwidth
    hit = perf.predict_bandwidth(replace(req, src_mem=MemLoc.L2)).bandwidth
    if per_transfer:
        req = replace(req, l2_hit_probability=.25)
    else:
        perf.set_l2_hit_rate(.25)
    assert perf.predict_bandwidth(req).bandwidth == pytest.approx(1/(.25/hit+.75/miss))


@pytest.mark.parametrize('src,dst,instruction', [
    (MemLoc.GM, MemLoc.UB, 'copy_gm_to_ubuf_align_v2'),
    (MemLoc.UB, MemLoc.GM, 'copy_ubuf_to_gm_align_v2'),
    (MemLoc.UB, MemLoc.L2, 'copy_ubuf_to_gm_align_v2'),
    (MemLoc.L2, MemLoc.UB, 'copy_gm_to_ubuf_align_v2'),
])
def test_default_and_explicit_instruction_agree(src, dst, instruction):
    perf = load_arch_config('950PR_9579').performance
    req = request(4096, 28, src, dst)
    assert perf.predict_bandwidth(req) == perf.predict_bandwidth(replace(req, instruction=instruction))


def test_read_cache_policy_does_not_silently_replace_store_miss_curve():
    perf = load_arch_config('950PR_9579').performance
    req = request(4096, 28)
    miss = perf.predict_bandwidth(req)
    perf.set_l2_hit_rate(.75)
    assert perf.predict_bandwidth(req) == miss
    assert perf.predict_bandwidth(replace(req, dst_mem=MemLoc.L2)) != miss
