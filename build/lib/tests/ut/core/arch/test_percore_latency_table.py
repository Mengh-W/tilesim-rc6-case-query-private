"""Independent per-N curves: aggregate units, interpolation, boundaries and caps."""
import pytest

from core.arch.performance.bandwidth import BandwidthRequest, ConfiguredBandwidthPredictor
from core.arch.bandwidth_config import BandwidthConfig
from core.arch.performance.registry import PERFORMANCE_FUNCTIONS
from core.common.entity import CoreType, MemLoc


def entry(peak, **extra):
    return dict(local_peak_GBs=peak, latency_floor_ns=10, latency_rise_ns=0,
                latency_scale_bytes=32, **extra)


def predictor(table):
    return ConfiguredBandwidthPredictor({'paths': {'GM->UB': {
        'model': 'percore_latency_shared_ceiling_v1',
        'per_core': table}}})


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


@pytest.mark.parametrize("n,aggregate", [(1, 100), (2, 100), (3, 100), (4, 400), (5, 400)])
def test_nearest_aggregate_preserves_measured_rate_and_requested_bytes(n, aggregate):
    # At 1000 B the two-core row transfers at 50 GB/s per core, the four-core
    # row at 100 GB/s per core. Equidistant counts use the first calibrated row.
    curve = {
        "model": "percore_latency_shared_ceiling_v1",
        "core_count_policy": "nearest_aggregate",
        "per_core": {
            "2": {"local_peak_GBs": 100, "latency_floor_ns": 10},
            "4": {"local_peak_GBs": 200, "latency_floor_ns": 5},
        },
    }
    p = ConfiguredBandwidthPredictor({"paths": {"GM->UB": curve}})
    actual = p.predict(request(1000, n))
    assert actual.bandwidth == pytest.approx(aggregate * 1000)
    assert actual.total_bytes == 1000 * n
    assert actual.latency == pytest.approx(n / aggregate)


def test_ceiling_applies_before_aggregate_conversion_and_optional_tail():
    row = entry(300, shared_peak_GBs=60, tail_strength=1,
                tail_start_bytes=1000, tail_scale_bytes=1000)
    p = predictor({'3': row})
    assert p.predict(request(1000, 3)).bandwidth == pytest.approx(180000)
    assert p.predict(request(2000, 3)).bandwidth == pytest.approx(90000)


@pytest.mark.parametrize('n', [1, 5, 56])
def test_outside_table_is_not_silently_copied(n):
    with pytest.raises(ValueError, match='outside'):
        predictor({'2': entry(100), '4': entry(100)}).predict(request(1000, n))


@pytest.mark.parametrize('key,value', [
    ('local_peak_GBs', 0), ('latency_floor_ns', -1), ('latency_scale_bytes', float('inf')),
    ('peak_gbps_per_core', -1), ('quantum_bytes', 0), ('shared_peak_GBs', float('nan')),
])
def test_import_rejects_invalid_coefficients_in_unused_core_rows(key, value):
    row = dict(entry(100), **{key: value})
    with pytest.raises(ValueError, match=key):
        predictor({'1': entry(100), '4': row})


@pytest.mark.parametrize('value', [-1, float('nan')])
def test_invalid_latency_rise_is_rejected(value):
    with pytest.raises(ValueError, match='latency_rise_ns'):
        predictor({'1': dict(entry(100), latency_rise_ns=value)}).predict(request(1000, 1))


def test_import_converts_shared_coefficients_without_changing_source():
    values = {
        'latency_floor_ns': '10', 'latency_scale_bytes': '32', 'local_peak_GBs': '100',
        'peak_gbps_per_core': '80', 'quantum_bytes': '128', 'shared_peak_GBs': '120',
    }
    group = dict(values, latency_rise_ns=0, core_counts=[1, 2])
    path = {'model': 'percore_latency_shared_ceiling_v1', 'core_groups': [group]}
    config = BandwidthConfig({'paths': {'GM->UB': path}})
    cores = config['paths']['GM->UB']['intrinsic']['default']['cores']
    assert cores[1] is cores[2]
    for key, value in values.items():
        assert type(cores[1][key]) is float
        assert cores[1][key] == float(value)
        assert group[key] == value


def test_default_and_named_instruction_share_the_imported_calibration():
    row = entry("100")
    path = {"model": "percore_latency_shared_ceiling_v1", "per_core": {"2": row}}
    config = BandwidthConfig({"paths": {"GM->L1": {**path, "instructions": {"aligned": path}}}})
    variants = config["paths"]["GM->L1"]["intrinsic"]
    assert variants["default"]["cores"][2] is variants["aligned"]["cores"][2]


def test_import_validates_wildcard_by_its_effective_model():
    row = {'model': 'percore_latency_shared_ceiling_v1', 'latency_floor_ns': 1, 'local_peak_GBs': 0}
    variant = {'model': 'percore_gated_quantized_latency_v1', 'cores': {-1: row}}
    with pytest.raises(ValueError, match='local_peak_GBs'):
        BandwidthConfig({'paths': {'GM->UB': {'intrinsic': {'default': variant}}}})


def test_registry_accepts_raw_coefficients_from_calibration_scripts():
    geometry = {'burst': 1, 'burst_len': 1000, 'core_count': 3}
    params = {'latency_floor_ns': '10', 'local_peak_GBs': '100'}
    rate = PERFORMANCE_FUNCTIONS.evaluate('percore_latency_shared_ceiling_v1', geometry, params)
    assert rate == 150  # 3 * 1000 B / (10 ns + 1000 B / (100 GB/s))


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
