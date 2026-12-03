"""L0C/GM alignment branches, shared-window units and real fitted reference values."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from core.arch.performance.bandwidth import BandwidthRequest, ConfiguredBandwidthPredictor
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpEntity, TileOpContext
from core.backend.tile_op_costmodel.plain_ops.copy_op import plain_copy
from core.common.entity import CoreType, DType, MemLoc
from core.common.tile_op_enum import TileOpCode


def predictor(**overrides):
    return ConfiguredBandwidthPredictor({'paths': {'L0C->GM': {
        'model': 'percore_alignment_latency_dual_ceiling_v1',
        'aligned_b0_GBs': 200, 'aligned_core_alpha': 1,
        'unaligned_b0_GBs': 80, 'unaligned_core_alpha': 0,
        't0_ns': 100, 'core_latency_delta_ns': 20,
        'odd_latency_ratio': 1, 'latency_slope_ns_per_KiB': 1, **overrides,
    }}})


def request(size, cores=1):
    return BandwidthRequest(1, size, MemLoc.L0C, MemLoc.GM, CoreType.AIC, cores)


@pytest.mark.parametrize('size,cores,ns', [
    (1024, 1, 101), (3072, 1, 103), (4096, 1, 104),
    (5120, 1, 210), (6144, 1, 106), (5120, 2, 230),
    (65536, 1, 327.68), (66560, 1, 832),
    (65536, 2, 655.36), (66560, 4, 1331.2),
])
def test_alignment_latency_plateaus_and_shared_completion(size, cores, ns):
    value = predictor().predict(request(size, cores))
    assert value.latency == pytest.approx(ns / 1000)
    assert value.bandwidth == pytest.approx(cores * size / ns * 1000)
    assert value.total_bytes == cores * size
    assert value.bandwidth * value.latency == pytest.approx(value.total_bytes)


def test_bytes_are_burst_product_and_zero_overheads_are_valid():
    p = predictor(core_latency_delta_ns=0, odd_latency_ratio=0,
                  latency_slope_ns_per_KiB=0, aligned_core_alpha=0)
    value = p.predict(BandwidthRequest(16, 320, MemLoc.L0C, MemLoc.GM, CoreType.AIC, 3))
    assert value == p.predict(request(5120, 3))
    assert value.latency == pytest.approx(.1)


@pytest.mark.parametrize('key', ['aligned_b0_GBs', 'unaligned_b0_GBs', 't0_ns'])
@pytest.mark.parametrize('value', [0, -1, float('inf'), float('nan')])
def test_invalid_positive_parameters(key, value):
    with pytest.raises(ValueError, match='positive finite'):
        predictor(**{key: value}).predict(request(1024))


@pytest.mark.parametrize('key', ['aligned_core_alpha', 'unaligned_core_alpha',
                               'core_latency_delta_ns', 'odd_latency_ratio',
                               'latency_slope_ns_per_KiB'])
@pytest.mark.parametrize('value', [-1, float('inf'), float('nan')])
def test_invalid_nonnegative_parameters(key, value):
    with pytest.raises(ValueError, match='nonnegative finite'):
        predictor(**{key: value}).predict(request(1024))


def hardware_predictor():
    path = Path(__file__).resolve().parents[4] / 'core/config/arc_config/950PR_9579/performance_950PR_9579.yaml'
    return ConfiguredBandwidthPredictor(yaml.safe_load(path.read_text())['bandwidth'])


@pytest.mark.parametrize('size,cores,per_core_gbps', [
    (1024, 1, 9.041087869060927), (4096, 3, 33.28577785895681),
    (5120, 3, 21.524533340835685), (6144, 3, 49.401798214963506),
    (244736, 27, 122.71702601341084), (245760, 28, 159.63375838026556),
])
def test_yaml_matches_frozen_fit_predictions(size, cores, per_core_gbps):
    value = hardware_predictor().predict(request(size, cores))
    assert value.bandwidth / (1000 * cores) == pytest.approx(per_core_gbps, rel=1e-12)


def test_plain_copy_uses_actual_shared_path_core_count():
    p = hardware_predictor()
    arc = SimpleNamespace(performance=SimpleNamespace(supports_bandwidth=p.supports,
        predict_bandwidth=p.predict), clock_freq=1650, aiv_clock_freq=1650)
    op = TileOpEntity('l0c_gm', TileOpCode.COPY,
        [TileEntity('src', DType.FP32, MemLoc.L0C, [16, 80])],
        [TileEntity('dst', DType.FP32, MemLoc.GM, [16, 80])],
        TileOpContext(arc_config=arc, core_num=3, barrier=False, enable_small_pkt_bw=False))
    value = plain_copy(op)
    assert value.latency == pytest.approx(5120 / 21.524533340835685 / 1000)
    assert value.data_transfer[(MemLoc.L0C, MemLoc.GM)] == 5120
    assert value.cycles == pytest.approx(value.latency * 1650)
