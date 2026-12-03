import pytest
from core.arch import load_arch_config
from core.arch.performance.registry import PERFORMANCE_FUNCTIONS, PerformanceFunctionRegistry
from core.arch.performance.bandwidth import ConfiguredBandwidthPredictor, BandwidthRequest
from core.common.entity import MemLoc, CoreType


def predict(n, **params):
    model = dict(model='percore_latency_shared_ceiling_v1', **params)
    p = ConfiguredBandwidthPredictor({'paths': {'GM->UB': model}})
    return p.predict(BandwidthRequest(1, 1024, MemLoc.GM, MemLoc.UB, CoreType.AIV, n)).bandwidth/1000


def item(b):
    return dict(peak_gbps_per_core=b, latency_floor_ns=1, quantum_bytes=128)


@pytest.mark.parametrize('n,b', [(1,100),(2,100),(3,80),(4,100),(55,80),(56,80)])
def test_groups_share_parameters_and_scale_once(n,b):
    groups = [
        dict(core_counts=[1, 2, 4], **item(100)),
        dict(core_counts=[3], **item(80)),
        dict(min_cores=5, max_cores=56, **item(80)),
    ]
    assert predict(n, core_groups=groups) == n*b


def test_alignment_keeps_actual_core_count_with_shared_coefficients():
    config = load_arch_config("950PR_9579").performance_models["bandwidth"]["paths"]["L0C->GM"]
    default = config["intrinsic"]["default"]
    row = default["cores"][-1]
    path = {"model": default["model"], "core_groups": [dict(row, min_cores=1, max_cores=4)]}
    direct = ConfiguredBandwidthPredictor({"paths": {"L0C->GM": config}})
    grouped = ConfiguredBandwidthPredictor({"paths": {"L0C->GM": path}})
    for n in (2, 4):
        r = BandwidthRequest(1, 65536, MemLoc.L0C, MemLoc.GM, CoreType.AIC, n)
        assert grouped.predict(r) == direct.predict(r)
        assert grouped.predict_many(r, include_service=True).service_us == direct.predict_many(r, include_service=True).service_us


def test_alignment_interpolation_uses_both_calibration_core_counts():
    config = load_arch_config("950PR_9579").performance_models["bandwidth"]["paths"]["L0C->GM"]
    default = config["intrinsic"]["default"]
    row = default["cores"][-1]
    path = {"model": default["model"], "per_core": {"2": row, "4": row}}
    direct = ConfiguredBandwidthPredictor({"paths": {"L0C->GM": config}})
    calibrated = ConfiguredBandwidthPredictor({"paths": {"L0C->GM": path}})

    def bandwidth(predictor, n):
        return predictor.predict(BandwidthRequest(1, 65536, MemLoc.L0C, MemLoc.GM, CoreType.AIC, n)).bandwidth

    expected_per_core = (bandwidth(direct, 2) / 2 + bandwidth(direct, 4) / 4) / 2
    assert bandwidth(calibrated, 3) == pytest.approx(3 * expected_per_core)
    with pytest.raises(ValueError):
        legacy = {"model": "percore_curve_table_v1", "curve_model": default["model"], "per_core": {"2": row}}
        bandwidth(ConfiguredBandwidthPredictor({"paths": {"L0C->GM": legacy}}), 2)


def test_table_interpolates_bandwidth():
    assert predict(3,per_core={'2':item(100),'4':item(80)}) == 270


@pytest.mark.parametrize("rows, expected_gbps", [
    ({-1: dict(item(100), shared_peak_GBs=150)}, 150),  # Three cores share one aggregate ceiling.
    ({4: item(80), 2: item(100)}, 320),  # Equidistant from 2 and 4; use the first declared row.
])
def test_native_core_map_uses_requested_count_or_nearest_calibration(rows, expected_gbps):
    variant = {"model": "percore_latency_shared_ceiling_v1", "cores": rows}
    predictor = ConfiguredBandwidthPredictor({
        "core_count_policy": "nearest_aggregate",
        "paths": {"GM->UB": {"intrinsic": {"default": variant}}},
    })
    request = BandwidthRequest(1, 1024, MemLoc.GM, MemLoc.UB, CoreType.AIV, 3)
    assert predictor.predict(request).bandwidth == expected_gbps * 1000


def test_native_core_map_rejects_mixed_wildcard_and_concrete_counts():
    variant = {"model": "percore_latency_shared_ceiling_v1", "cores": {-1: item(80), 2: item(100)}}
    with pytest.raises(ValueError, match="cores"):
        ConfiguredBandwidthPredictor({"paths": {"GM->UB": {"intrinsic": {"default": variant}}}})


@pytest.mark.parametrize('groups,n', [
    ([dict(min_cores=1,max_cores=2,**item(100))],3),
    ([dict(min_cores=1,max_cores=3,**item(100)),dict(min_cores=3,max_cores=4,**item(80))],3),
    ([dict(min_cores=2,max_cores=1,**item(100))],1),
    ([dict(min_cores=1,max_cores=56,**item(100))],1.5),
    ([dict(core_counts=[1, 4], **item(100))], 2),
    ([dict(core_counts=[1, 4], **item(100)), dict(min_cores=2, max_cores=4, **item(80))], 1),
    ([dict(core_counts=[1, 1], **item(100))], 1),
    ([dict(core_counts=[], **item(100))], 1),
    ([dict(core_counts=[0], **item(100))], 1),
    ([dict(core_counts=[1, 2.5], **item(100))], 1),
    ([dict(core_counts=[True], **item(100))], 1),
    ([dict(core_counts=[1], min_cores=1, max_cores=1, **item(100))], 1),
])
def test_invalid_groups_rejected(groups,n):
    with pytest.raises(ValueError):predict(n,core_groups=groups)


def test_linear_plateau_has_exact_corner_and_no_tail():
    p = ConfiguredBandwidthPredictor({'paths': {'UB->GM': {
        'model': 'percore_latency_shared_ceiling_v1',
        'per_core': {'2': dict(peak_gbps_per_core=100, latency_floor_ns=10)}}}})
    for d, per_core in [(1, .1), (500, 50), (999, 99.9), (1000,100), (1001,100), (1000000,100)]:
        r=p.predict(BandwidthRequest(1,d,MemLoc.UB,MemLoc.GM,CoreType.AIV,2))
        assert r.bandwidth/2000 == pytest.approx(per_core)


@pytest.mark.parametrize("extra, expected_gbps", [({}, 64), ({"quantum_bytes": 128}, 32.25)])
def test_plateau_transfer_granularity_is_a_parameter(extra, expected_gbps):
    curve = dict(model="percore_latency_shared_ceiling_v1", peak_gbps_per_core=64, latency_floor_ns=1, **extra)
    p = ConfiguredBandwidthPredictor({"paths": {"UB->GM": curve}})
    r = BandwidthRequest(1, 129, MemLoc.UB, MemLoc.GM, CoreType.AIV)
    assert p.predict(r).bandwidth == pytest.approx(expected_gbps * 1000)


def test_core_count_lookup_has_no_separate_registered_formula():
    with pytest.raises(KeyError, match="Unknown performance function 'percore_curve_table_v1'"):
        PERFORMANCE_FUNCTIONS.evaluate("percore_curve_table_v1", {}, {})


@pytest.mark.parametrize("field", ["per_core", "core_groups", "intrinsic"])
def test_custom_model_receives_its_private_core_parameters(monkeypatch, field):
    registry = PerformanceFunctionRegistry()
    monkeypatch.setattr("core.arch.performance.bandwidth.PERFORMANCE_FUNCTIONS", registry)

    @registry.register("custom_rate")
    def custom_rate(geometry, params):
        n = geometry["core_count"]
        return n * params[field][str(n)]

    path = {"model": "custom_rate", field: {"1": 50, "2": 60}}
    predictor = ConfiguredBandwidthPredictor({"paths": {"UB->GM": path}})
    request = BandwidthRequest(1, 600, MemLoc.UB, MemLoc.GM, CoreType.AIV, 2)
    assert predictor.predict(request).bandwidth == 120_000  # B/us across both cores
    assert predictor.predict_many(request, include_service=True).service_us == pytest.approx(0.01)


@pytest.mark.parametrize("old_name", [
    "startup_hill_peak_v1",
    "percore_piecewise_hill_peak_v1",
    "percore_three_stage_v1",
    "percore_linear_plateau_v1",
    "percore_quantized_bandwidth_v1",
    "percore_short_linear_quantized_completion_v1",
    "percore_latency_table_v1",
    "percore_uniform_curve_v1",
])
def test_retired_names_do_not_dispatch_through_a_separate_model(old_name):
    p = ConfiguredBandwidthPredictor({"paths": {"UB->GM": {"model": old_name}}})
    request = BandwidthRequest(1, 256, MemLoc.UB, MemLoc.GM, CoreType.AIV)
    with pytest.raises(KeyError, match=f"Unknown performance function '{old_name}'"):
        p.predict(request)
