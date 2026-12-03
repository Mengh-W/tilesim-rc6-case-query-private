"""Streaming GM/UB calibration: shared ceiling, units and COPY dispatch."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from core.arch.performance.bandwidth import BandwidthRequest, ConfiguredBandwidthPredictor
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpEntity, TileOpContext
from core.backend.tile_op_costmodel.plain_ops.copy_op import plain_copy
from core.common.entity import CoreType, DType, MemLoc
from core.common.tile_op_enum import TileOpCode


def config(**overrides):
    return {'model': 'percore_latency_shared_ceiling_v1', 'local_peak_GBs': 100,
            'latency_floor_ns': 10, 'latency_rise_ns': 0, 'latency_scale_bytes': 32,
            'shared_peak_GBs': 300, **overrides}


def predictor(**overrides):
    return ConfiguredBandwidthPredictor({'paths': {'GM->UB': config(**overrides)}})


def request(size, cores):
    return BandwidthRequest(1, size, MemLoc.GM, MemLoc.UB, CoreType.AIV, cores)


@pytest.mark.parametrize('size,cores,aggregate_gbps,ns', [
    (1000, 1, 50, 20), (1000, 4, 200, 20),
    (1000, 8, 300, 80 / 3), (3000, 4, 300, 40),
])
def test_local_latency_and_shared_ceiling_use_common_window(size, cores, aggregate_gbps, ns):
    value = predictor().predict(request(size, cores))
    assert value.bandwidth == pytest.approx(aggregate_gbps * 1000)
    assert value.latency == pytest.approx(ns / 1000)
    assert value.total_bytes == size * cores
    assert value.bandwidth * value.latency == pytest.approx(value.total_bytes)


def test_burst_product_and_monotonic_limits():
    p = predictor(latency_rise_ns=5)
    assert p.predict(BandwidthRequest(4, 256, MemLoc.GM, MemLoc.UB, CoreType.AIV, 8)) == p.predict(request(1024, 8))
    for n in [1, 4, 8, 56]:
        small = p.predict(request(1, n)); large = p.predict(request(10**9, n))
        assert small.bandwidth < large.bandwidth <= 300000
        assert large.bandwidth == pytest.approx(min(n * 100, 300) * 1000, rel=2e-6)
    assert predictor(latency_rise_ns=10, latency_scale_bytes=1e30).predict(request(1000, 1)).latency == pytest.approx(.02)


@pytest.mark.parametrize('key', ['local_peak_GBs', 'latency_floor_ns', 'latency_scale_bytes', 'shared_peak_GBs'])
@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf')])
def test_rejects_invalid_positive_parameters(key, value):
    with pytest.raises(ValueError, match='positive finite'):
        predictor(**{key: value}).predict(request(128, 1))


@pytest.mark.parametrize('value', [-1, float('nan'), float('inf')])
def test_rejects_invalid_latency_rise(value):
    with pytest.raises(ValueError, match='nonnegative finite'):
        predictor(latency_rise_ns=value).predict(request(128, 1))


def hardware_predictor():
    path = Path(__file__).resolve().parents[4] / 'core/config/arc_config/950PR_9579/performance_950PR_9579.yaml'
    return ConfiguredBandwidthPredictor(yaml.safe_load(path.read_text())['bandwidth'])


# HUGE_FIRST COPY-window predictions from upstream 3d9fdcfc (2026-09-24).
@pytest.mark.parametrize('size,cores,per_core_gbps', [
    (128, 1, 0.45093150681562927), (4096, 1, 9.83659376165215),
    (32768, 56, 26.691357584054803), (65536, 56, 26.691357584054803),
    (212992, 1, 126.95255970855399), (212992, 48, 31.13161750806237),
    (212992, 2, 125.24760796904125),
])
def test_yaml_matches_huge_first_fit_predictions(size, cores, per_core_gbps):
    value = hardware_predictor().predict(request(size, cores))
    assert value.bandwidth / (cores * 1000) == pytest.approx(per_core_gbps, rel=1e-12)


def test_plain_copy_keeps_shared_path_core_count():
    p = hardware_predictor()
    arc = SimpleNamespace(performance=SimpleNamespace(supports_bandwidth=p.supports,
        predict_bandwidth=p.predict), clock_freq=1650, aiv_clock_freq=1650)
    op = TileOpEntity('gmub_stream', TileOpCode.COPY,
        [TileEntity('src', DType.FP16, MemLoc.GM, [128, 256])],
        [TileEntity('dst', DType.FP16, MemLoc.UB, [128, 256])],
        TileOpContext(arc_config=arc, core_num=56, barrier=False, enable_small_pkt_bw=False))
    value = plain_copy(op)
    assert value.latency == pytest.approx(65536 / 26.691357584054803 / 1000)
    assert value.data_transfer[(MemLoc.GM, MemLoc.UB)] == 65536
    assert value.cycles == pytest.approx(value.latency * 1650)


def test_optional_l2_hit_blend_keeps_model_on_miss_branch():
    p = ConfiguredBandwidthPredictor({'paths': {'GM->UB': config(),
        'L2->UB': {'model': 'percore_latency_shared_ceiling_v1', 'peak_gbps_per_core': 100, 'latency_floor_ns': 0.01}}})
    assert p.predict(request(1000, 8)).bandwidth == pytest.approx(300000)
    p.set_l2_hit_rate(.25)
    assert p.predict(request(1000, 8)).bandwidth == pytest.approx(1000 / (.25 / 800 + .75 / 300))
    p.set_l2_hit_rate(None)
    assert p.predict(request(1000, 8)).bandwidth == pytest.approx(300000)
