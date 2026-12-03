"""Real-hardware COPY-window GM->L1 curves and preserved same-address L2 proxy."""
import pytest

from core.arch import load_arch_config
from core.arch.performance import BandwidthRequest
from core.common.entity import CoreType, MemLoc


@pytest.fixture
def perf():
    return load_arch_config("950PR_9579").performance


def req(n=1, d=65536, src=MemLoc.GM, instruction=None, burst=1):
    return BandwidthRequest(burst, d, src, MemLoc.L1, CoreType.AIC,
                            core_count=n, instruction=instruction)


@pytest.mark.parametrize("n", [1, 2, 14, 28])
def test_default_align_and_instruction_overrides_use_distinct_curves(perf, n):
    default = perf.predict_bandwidth(req(n))
    align = perf.predict_bandwidth(req(n, instruction="copy_gm_to_cbuf_align_v2"))
    nd = perf.predict_bandwidth(req(n, instruction="copy_gm_to_cbuf_multi_nd2nz"))
    dn = perf.predict_bandwidth(req(n, instruction="copy_gm_to_cbuf_multi_dn2nz"))
    assert default == align
    assert align.bandwidth > nd.bandwidth > dn.bandwidth > 0
    assert align.total_bytes == n * 65536
    assert align.latency == pytest.approx(n * 65536 / align.bandwidth)
    assert perf.predict_bandwidth(req(n, d=16384, burst=4)) == default


@pytest.mark.parametrize("instruction", [None, "copy_gm_to_cbuf_multi_nd2nz",
                                         "copy_gm_to_cbuf_multi_dn2nz"])
def test_odd_core_interpolation_is_percore_not_aggregate(perf, instruction):
    values = {n: perf.predict_bandwidth(req(n, instruction=instruction)).bandwidth
              for n in [2, 3, 4]}
    assert values[3] / 3 == pytest.approx((values[2] / 2 + values[4] / 4) / 2)
    with pytest.raises(ValueError, match="outside"):
        perf.predict_bandwidth(req(29, instruction=instruction))


@pytest.mark.parametrize("n,d", [(1, 32), (3, 416), (28, 65536)])
def test_original_gml1_prediction_is_preserved_on_l2l1(perf, n, d):
    from math import ceil
    old_peak, old_t0, quantum = 164.54914645806898, 31.13427262868938, 128
    old_aggregate_GBs = n * d / max(old_t0, quantum * ceil(d / quantum) / old_peak)
    assert perf.supports_bandwidth(MemLoc.L2, MemLoc.L1)
    assert perf.predict_bandwidth(req(n, d, MemLoc.L2)).bandwidth == pytest.approx(old_aggregate_GBs * 1000)


def test_l2_hit_blending_uses_new_miss_and_preserved_hit(perf):
    miss = perf.predict_bandwidth(req()).bandwidth
    hit = perf.predict_bandwidth(req(src=MemLoc.L2)).bandwidth
    perf.set_l2_hit_rate(0.25)
    mixed = perf.predict_bandwidth(req()).bandwidth
    assert mixed == pytest.approx(1 / (0.25 / hit + 0.75 / miss))
    assert miss < mixed < hit


@pytest.mark.parametrize("n,plateau_GBs", [
    (1, 148.9607706778277), (2, 148.37133808718278),
    (14, 109.7651555636004), (28, 54.30312498709987),
])
def test_align_huge_first_fit_rises_then_plateaus(perf, n, plateau_GBs):
    sizes = [32, 128, 4096, 65536, 131072, 262144, 393216, 524288]
    values = [perf.predict_bandwidth(req(n, d)).bandwidth / (n * 1000) for d in sizes]
    assert values == sorted(values)
    assert values[-1] == pytest.approx(plateau_GBs, rel=1e-12)
