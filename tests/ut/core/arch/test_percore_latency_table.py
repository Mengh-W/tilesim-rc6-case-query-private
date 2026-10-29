"""Independent per-N curves: aggregate units, interpolation, boundaries and caps."""
import pytest

from core.arch.performance.bandwidth import BandwidthRequest, ConfiguredBandwidthPredictor
from core.common.entity import CoreType, MemLoc


def entry(peak, **extra):
    return dict(local_peak_GBs=peak, latency_floor_ns=10, latency_rise_ns=0,
                latency_scale_bytes=32, **extra)


def predictor(table):
    return ConfiguredBandwidthPredictor({'paths': {'GM->UB': {
        'model': 'percore_latency_table_v1', 'per_core': table}}})


def request(d, n, burst=1):
    return BandwidthRequest(burst, d, MemLoc.GM, MemLoc.UB, CoreType.AIV, n)


@pytest.mark.parametrize('n,total', [(1, 50), (2, 125), (3, 225)])
def test_exact_and_interpolated_core_counts_use_percore_bandwidth(n, total):
    p = predictor({'1': entry(100), '3': entry(300)})
    v = p.predict(request(1000, n))
    assert v.bandwidth == pytest.approx(total * 1000)
    assert v.total_bytes == n * 1000
    assert v.latency == pytest.approx(n / total)
    assert p.predict(request(250, n, burst=4)) == v


def test_ceiling_applies_before_aggregate_conversion_and_optional_tail():
    p = predictor({'3': entry(300, ceiling_GBs=60, tail_strength=1,
                              tail_start_bytes=1000, tail_scale_bytes=1000)})
    assert p.predict(request(1000, 3)).bandwidth == pytest.approx(180000)
    assert p.predict(request(2000, 3)).bandwidth == pytest.approx(90000)


@pytest.mark.parametrize('n', [1, 5, 56])
def test_outside_table_is_not_silently_copied(n):
    with pytest.raises(ValueError, match='outside'):
        predictor({'2': entry(100), '4': entry(100)}).predict(request(1000, n))


@pytest.mark.parametrize('key,value', [
    ('local_peak_GBs', 0), ('latency_floor_ns', -1), ('latency_scale_bytes', float('inf')),
    ('latency_rise_ns', -1), ('latency_rise_ns', float('nan')), ('ceiling_GBs', 0),
])
def test_bad_entry_parameters_are_rejected(key, value):
    params = entry(100); params[key] = value
    with pytest.raises(ValueError):
        predictor({'1': params}).predict(request(1000, 1))


def test_new_fit_uses_distinct_percore_curves_in_hardware_profile():
    from pathlib import Path
    import yaml
    path = Path(__file__).resolve().parents[4] / 'core/config/arc_config/950PR_9579/performance_950PR_9579.yaml'
    config = yaml.safe_load(path.read_text())['bandwidth']
    assert set(map(int, config['paths']['GM->UB']['per_core'])) == {1, *range(2, 57, 2)}
    p = ConfiguredBandwidthPredictor(config)
    low = p.predict(request(212992, 1)).bandwidth
    medium = p.predict(request(212992, 16)).bandwidth / 16
    assert low > medium  # Low-N systematic bias must not be hidden by identical curves.
