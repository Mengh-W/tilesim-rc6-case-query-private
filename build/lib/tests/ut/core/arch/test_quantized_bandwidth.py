"""Quantized COPY throughput: boundary dips, aggregate units, and hardware config."""

from pathlib import Path

import pytest
import yaml

from core.arch.performance.bandwidth import BandwidthRequest, ConfiguredBandwidthPredictor
from core.common.entity import CoreType, MemLoc


def predictor(**overrides):
    params = {
        "model": "percore_latency_shared_ceiling_v1",
        "peak_gbps_per_core": 128.0,
        "latency_floor_ns": 3.0,
        "quantum_bytes": 128,
        **overrides,
    }
    return ConfiguredBandwidthPredictor({"paths": {"UB->L1": params}})


@pytest.mark.parametrize("cores", [1, 28])
@pytest.mark.parametrize(
    "size, expected_ns, per_core_gbps",
    [(32, 3, 32 / 3), (384, 3, 128), (416, 4, 104),
     (448, 4, 112), (480, 4, 120), (512, 4, 128), (1024, 8, 128)],
)
def test_quantum_boundary_dip_and_common_window_units(cores, size, expected_ns, per_core_gbps):
    result = predictor().predict(
        BandwidthRequest(1, size, MemLoc.UB, MemLoc.L1, CoreType.AIV, core_count=cores)
    )
    assert result.bandwidth == pytest.approx(per_core_gbps * cores * 1000)
    assert result.latency == pytest.approx(expected_ns / 1000)
    assert result.total_bytes == size * cores
    assert result.bandwidth * result.latency == pytest.approx(result.total_bytes)


def test_quantization_uses_bytes_per_core_including_burst_count():
    request = BandwidthRequest(2, 208, MemLoc.UB, MemLoc.L1, CoreType.AIV, core_count=28)
    result = predictor().predict(request)
    assert result.bandwidth == pytest.approx(104 * 28 * 1000)
    assert result.latency == pytest.approx(0.004)


@pytest.mark.parametrize("key", ["peak_gbps_per_core", "latency_floor_ns", "quantum_bytes"])
@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_invalid_parameters_are_rejected(key, value):
    with pytest.raises(ValueError, match="positive finite"):
        predictor(**{key: value}).predict(
            BandwidthRequest(1, 32, MemLoc.UB, MemLoc.L1, CoreType.AIV)
        )


def test_hardware_yaml_matches_measured_small_size_dip():
    config_file = (
        Path(__file__).resolve().parents[4]
        / "core/config/arc_config/950PR_9579/performance_950PR_9579.yaml"
    )
    with config_file.open() as file:
        config = yaml.safe_load(file)["bandwidth"]
    model = ConfiguredBandwidthPredictor(config)
    # R=262144, five formal repeats: the 416 B drop must not be smoothed away.
    for size, cores, measured_gbps in [
        (32, 1, 17.59979522943325),
        (384, 1, 211.18779489481867),
        (416, 1, 171.59908356202322),
        (416, 28, 171.19097546541),
        (512, 28, 210.77963716769688),
    ]:
        result = model.predict(
            BandwidthRequest(1, size, MemLoc.UB, MemLoc.L1, CoreType.AIV, core_count=cores)
        )
        assert result.bandwidth / (cores * 1000) == pytest.approx(measured_gbps, rel=0.002)
