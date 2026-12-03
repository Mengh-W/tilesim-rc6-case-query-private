"""MX calibration must dispatch independently of ordinary L1-to-L0 COPY."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from core.arch.performance.bandwidth import BandwidthRequest, ConfiguredBandwidthPredictor
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpEntity, TileOpContext
from core.backend.tile_op_costmodel.plain_ops.copy_op import plain_copy
from core.common.entity import CoreType, DType, MemLoc
from core.common.tile_op_enum import TileOpCode


@pytest.fixture
def config():
    path = Path(__file__).resolve().parents[4] / 'core/config/arc_config/950PR_9579/performance_950PR_9579.yaml'
    return yaml.safe_load(path.read_text())['bandwidth']


@pytest.mark.parametrize('cores', [1, 28])
@pytest.mark.parametrize('size,measured', [(32, 17.598), (64, 35.2), (96, 52.8), (1024, 52.8)])
def test_shared_calibration_matches_both_measured_routes(config, cores, size, measured):
    predictor = ConfiguredBandwidthPredictor(config)
    a = config['paths']['L1->L0A']['instructions']['load_cbuf_to_ca_mx']
    b = config['paths']['L1->L0B']['instructions']['load_cbuf_to_cb_mx']
    assert a is b
    results = []
    for dst, instruction in [(MemLoc.L0A, 'load_cbuf_to_ca_mx'), (MemLoc.L0B, 'load_cbuf_to_cb_mx')]:
        result = predictor.predict(BandwidthRequest(1, size, MemLoc.L1, dst, CoreType.AIC,
                                                    core_count=cores, instruction=instruction))
        assert result.bandwidth / (cores * 1000) == pytest.approx(measured, rel=0.003)
        assert result.total_bytes == size * cores
        assert result.latency * result.bandwidth == pytest.approx(size * cores)
        results.append(result)
    assert results[0] == results[1]


def test_normal_paths_keep_original_calibration(config):
    predictor = ConfiguredBandwidthPredictor(config)
    for dst in [MemLoc.L0A, MemLoc.L0B]:
        result = predictor.predict(BandwidthRequest(1, 1024, MemLoc.L1, dst, CoreType.AIC))
        assert result.bandwidth / 1000 == pytest.approx(421.96702759269357 / (1 + 785.7494933079947 / 1024))
    with pytest.raises(KeyError, match='instruction load_cbuf_to_ca_mx on L1->L0B'):
        predictor.predict(BandwidthRequest(1, 32, MemLoc.L1, MemLoc.L0B, CoreType.AIC,
                                          instruction='load_cbuf_to_ca_mx'))


@pytest.mark.parametrize('dst,instruction', [(MemLoc.L0A, 'load_cbuf_to_ca_mx'), (MemLoc.L0B, 'load_cbuf_to_cb_mx')])
def test_plain_copy_passes_explicit_instruction(config, dst, instruction):
    predictor = ConfiguredBandwidthPredictor(config)
    seen = []
    def predict(request):
        seen.append(request)
        return predictor.predict(request)
    performance = SimpleNamespace(supports_bandwidth=predictor.supports, predict_bandwidth=predict)
    arc = SimpleNamespace(performance=performance, clock_freq=1650, aiv_clock_freq=1650)
    context = TileOpContext(arc_config=arc, core_num=28, barrier=False, enable_small_pkt_bw=False)
    # The selector, not element dtype, identifies the MX scale-transfer instruction.
    op = TileOpEntity('mx', TileOpCode.COPY,
                      [TileEntity('src', DType.UINT8, MemLoc.L1, [32])],
                      [TileEntity('dst', DType.UINT8, dst, [32])], context,
                      attrs={'bandwidth_instruction': instruction})
    result = plain_copy(op)
    assert seen[0].instruction == instruction
    assert seen[0].bytes_per_core == 32
    assert result.latency == pytest.approx(1.820971915168841 / 1000)
