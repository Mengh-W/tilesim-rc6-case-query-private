import pytest
from core.arch.performance.bandwidth import ConfiguredBandwidthPredictor, BandwidthRequest
from core.common.entity import MemLoc, CoreType


def predict(n, **params):
    model = dict(model='percore_uniform_curve_v1',
                 curve_model='percore_quantized_bandwidth_v1', **params)
    p = ConfiguredBandwidthPredictor({'paths': {'GM->UB': model}})
    return p.predict(BandwidthRequest(1, 1024, MemLoc.GM, MemLoc.UB, CoreType.AIV, n)).bandwidth/1000


def item(b):
    return dict(peak_gbps_per_core=b, t0_ns=1, quantum_bytes=128)


@pytest.mark.parametrize('n,b', [(1,100),(2,100),(3,80),(55,80),(56,80)])
def test_groups_share_parameters_and_scale_once(n,b):
    assert predict(n,core_groups=[dict(min_cores=1,max_cores=2,**item(100)),
                                 dict(min_cores=3,max_cores=56,**item(80))]) == n*b


def test_table_interpolates_bandwidth():
    assert predict(3,per_core={'2':item(100),'4':item(80)}) == 270


@pytest.mark.parametrize('groups,n', [
    ([dict(min_cores=1,max_cores=2,**item(100))],3),
    ([dict(min_cores=1,max_cores=3,**item(100)),dict(min_cores=3,max_cores=4,**item(80))],3),
    ([dict(min_cores=2,max_cores=1,**item(100))],1),
    ([dict(min_cores=1,max_cores=56,**item(100))],1.5),
])
def test_invalid_groups_rejected(groups,n):
    with pytest.raises(ValueError):predict(n,core_groups=groups)


def test_linear_plateau_has_exact_corner_and_no_tail():
    p = ConfiguredBandwidthPredictor({'paths': {'UB->GM': {
        'model': 'percore_uniform_curve_v1', 'curve_model': 'percore_linear_plateau_v1',
        'per_core': {'2': dict(peak_gbps_per_core=100, t0_ns=10)}}}})
    for d, per_core in [(1, .1), (500, 50), (999, 99.9), (1000,100), (1001,100), (1000000,100)]:
        r=p.predict(BandwidthRequest(1,d,MemLoc.UB,MemLoc.GM,CoreType.AIV,2))
        assert r.bandwidth/2000 == pytest.approx(per_core)
