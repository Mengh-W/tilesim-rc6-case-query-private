"""L0C-to-UB completion teeth, measured points, units and TileOp delegation."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from core.arch.performance.bandwidth import BandwidthRequest, ConfiguredBandwidthPredictor
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpEntity, TileOpContext
from core.backend.tile_op_costmodel.plain_ops.copy_op import plain_copy
from core.common.entity import CoreType, DType, MemLoc
from core.common.tile_op_enum import TileOpCode


def make_predictor(**overrides):
    return ConfiguredBandwidthPredictor({'paths': {'L0C->UB': {
        'model': 'percore_latency_shared_ceiling_v1',
        'local_peak_GBs': 256, 'latency_floor_ns': 2, 'quantum_bytes': 4096,
        'quantize_after_bytes': 2048, **overrides,
    }}})


@pytest.mark.parametrize('cores', [1, 14, 28])
@pytest.mark.parametrize('size,ns', [(1024,6), (2048,10), (2049,16), (3072,16),
                                   (4096,18), (4097,32), (5120,32), (6144,32),
                                   (7168,32), (8192,34), (8193,48)])
def test_small_branch_tooth_edges_and_aggregate_units(cores, size, ns):
    # Off-grid inputs verify formula boundaries, not hardware support for those sizes.
    v=make_predictor().predict(BandwidthRequest(1,size,MemLoc.L0C,MemLoc.UB,CoreType.AIC,cores))
    assert v.latency==pytest.approx(ns/1000)
    assert v.bandwidth==pytest.approx(cores*size/ns*1000)
    assert v.total_bytes==cores*size
    assert v.latency*v.bandwidth==pytest.approx(v.total_bytes)


def test_burst_product_defines_physical_bytes():
    p=make_predictor()
    assert p.predict(BandwidthRequest(4,1024,MemLoc.L0C,MemLoc.UB,CoreType.AIC,28)) == p.predict(
        BandwidthRequest(1,4096,MemLoc.L0C,MemLoc.UB,CoreType.AIC,28))


def test_quantization_can_start_at_a_configured_payload():
    predictor = make_predictor(quantize_after_bytes=1024)
    for size, expected_ns in [(1024, 6), (1025, 16)]:
        request = BandwidthRequest(1, size, MemLoc.L0C, MemLoc.UB, CoreType.AIC)
        assert predictor.predict(request).latency == pytest.approx(expected_ns / 1000)


@pytest.mark.parametrize("threshold", [-1, float("inf"), float("nan")])
def test_invalid_quantization_threshold(threshold):
    predictor = make_predictor(quantize_after_bytes=threshold)
    request = BandwidthRequest(1, 1024, MemLoc.L0C, MemLoc.UB, CoreType.AIC)
    with pytest.raises(ValueError, match="quantize_after_bytes"):
        predictor.predict(request)


@pytest.mark.parametrize('key',['local_peak_GBs','latency_floor_ns','quantum_bytes'])
@pytest.mark.parametrize('value',[0,-1,float('inf'),float('nan')])
def test_invalid_parameters(key,value):
    with pytest.raises(ValueError,match='positive finite'):
        make_predictor(**{key:value}).predict(BandwidthRequest(1,1024,MemLoc.L0C,MemLoc.UB,CoreType.AIC))


def test_yaml_matches_measured_teeth_and_plain_copy():
    path=Path(__file__).resolve().parents[4]/'core/config/arc_config/950PR_9579/performance_950PR_9579.yaml'
    p=ConfiguredBandwidthPredictor(yaml.safe_load(path.read_text())['bandwidth'])
    for size,measured in [(1024,153.46325),(2048,177.79443),(4096,193.04126),
                          (5120,131.91834),(6144,158.31097),(8192,201.70923),(9216,158.34334)]:
        v=p.predict(BandwidthRequest(1,size,MemLoc.L0C,MemLoc.UB,CoreType.AIC))
        assert v.bandwidth/1000==pytest.approx(measured,rel=.012)
    arc=SimpleNamespace(performance=SimpleNamespace(supports_bandwidth=p.supports,predict_bandwidth=p.predict),
                        clock_freq=1650,aiv_clock_freq=1650)
    op=TileOpEntity('sawtooth',TileOpCode.COPY,
        [TileEntity('src',DType.FP32,MemLoc.L0C,[16,80])],
        [TileEntity('dst',DType.FP32,MemLoc.UB,[16,80])],
        TileOpContext(arc_config=arc, core_num=28, barrier=False, enable_small_pkt_bw=False))
    result=plain_copy(op)
    assert result.latency==pytest.approx(8192/210.91354840145584/1000)
    assert result.data_transfer[(MemLoc.L0C,MemLoc.UB)]==5120
