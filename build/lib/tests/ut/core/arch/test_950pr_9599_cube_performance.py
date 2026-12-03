from copy import deepcopy

import pytest

from core.arch.loader import load_arc_config
from core.arch.performance import CubeRequest
from core.arch.performance.cube import ConfiguredCubePredictor
from core.common.entity import DType
from core.common.vinst import VInst


@pytest.fixture(scope="module", params=["950PR_9579", "950PR_9599", "950DT_9582"])
def arc(request):
    return load_arc_config(request.param)


@pytest.mark.parametrize(
    ("shape", "dtype", "expected_cycles"),
    [
        ((64, 64, 64), DType.FP16, 89),
        ((64, 64, 64), DType.INT8, 57),
        ((128, 128, 128), DType.FP16, 537),
        ((128, 128, 128), DType.INT8, 281),
        # Small M/N work and logical-K tails from the CAModel traces.
        ((16, 16, 16), DType.FP16, 28),
        ((32, 32, 32), DType.FP16, 37),
        ((16, 16, 32), DType.FP16, 28),
        ((31, 31, 31), DType.BF16, 37),
        ((49, 65, 32), DType.INT8, 49),
        ((32, 64, 32), DType.FP8, 37),
        ((32, 15, 32), DType.FP32, 115),
        ((32, 17, 32), DType.FP32, 127),
        ((128, 128, 128), DType.FP32, 8217),
    ],
)
def test_a5_uses_camodel_mmad_cycles(arc, shape, dtype, expected_cycles):
    prediction = arc.performance.predict_cube(CubeRequest(*shape, dtype))
    assert prediction.cycles == pytest.approx(expected_cycles)
    assert prediction.latency == pytest.approx(expected_cycles / arc.clock_freq)


def test_a5_profile_selects_calibrated_mmad_types(arc):
    profile = arc.performance_models["cube"]
    assert profile["min_long_side_fractals"] == 3
    assert profile["model"] == "a5_mmad_v2"
    assert all("model" not in item for item in profile["dtypes"].values())
    assert profile["startup_cycles"] == 25


def test_fp32_physical_work_retains_storage_fractals(arc):
    prediction = arc.performance.predict_cube(CubeRequest(32, 17, 32, DType.FP32))
    assert prediction.work_units == 2 * 3 * 2


def test_hf32_preserves_the_target_approximation(arc):
    expected = 217 if arc.spec_name == "950PR_9599" else 12
    prediction = arc.performance.predict_cube(CubeRequest(32, 17, 32, DType.HF32))
    assert prediction.cycles == expected

@pytest.mark.parametrize(
    ("shape", "dtype", "cycles"),
    [
        ((32, 128, 32), DType.FP8, 49),
        ((32, 65, 32), DType.FP8, 49),
        ((32, 128, 32), DType.FP4, 37),
        ((32, 65, 32), DType.FP4, 37),
        ((16, 1, 16), DType.FP4, 28),
    ],
)
def test_mmad_mx_uses_logical_k_and_dtype(arc, shape, dtype, cycles):
    prediction = arc.performance.predict_cube(
        CubeRequest(*shape, dtype, instruction=VInst.MAD_MX)
    )
    assert prediction.cycles == cycles
    assert prediction.latency == pytest.approx(cycles / arc.clock_freq)


def test_packed_fp4_storage_fractal(arc):
    prediction = arc.performance.predict_cube(
        CubeRequest(32, 64, 32, DType.FP4, instruction=VInst.MAD_MX)
    )
    assert prediction.work_units == 4
    tail = arc.performance.predict_cube(
        CubeRequest(32, 65, 32, DType.FP8, instruction=VInst.MAD_MX)
    )
    assert tail.work_units == 16


@pytest.mark.parametrize(
    ("instruction", "dtype"),
    [(VInst.MAD_MX, DType.FP16), (VInst.MAD, DType.FP4)],
)
def test_a5_rejects_uncalibrated_instruction_dtype(arc, instruction, dtype):
    with pytest.raises(ValueError, match="does not support"):
        arc.performance.predict_cube(CubeRequest(32, 64, 32, dtype, instruction))


def test_fp4_precision_and_packed_storage_size():
    assert DType.from_str("FP4") is DType.FP4
    assert DType.FP4.size * 2 == DType.FP8.size


def test_cube_request_requires_a_cube_instruction_enum():
    with pytest.raises(ValueError, match="Unsupported Cube instruction"):
        CubeRequest(16, 16, 16, DType.FP16, VInst.LOAD_CBUF_TO_CA_MX)


def test_mx_alignment_is_taken_from_configuration():
    arc = load_arc_config("950PR_9579")
    profile = deepcopy(arc.performance_models["cube"])
    profile["instructions"]["MAD_MX"]["k_alignment"] = 128
    profile["dtypes"]["FP4"]["k_elements_per_work"] = 32
    predictor = ConfiguredCubePredictor(profile, arc.clock_freq)
    prediction = predictor.predict(CubeRequest(16, 1, 16, DType.FP4, VInst.MAD_MX))
    assert prediction.cycles == 37
    assert prediction.work_units == 2


def test_legacy_repeat_model_retains_repeat_cost():
    arc = load_arc_config("910B4-1")
    prediction = arc.performance.predict_cube(CubeRequest(32, 64, 32, DType.FP16))
    dtype = arc.performance_models["cube"]["dtypes"]["FP16"]
    assert prediction.cycles == prediction.work_units * dtype["cycles_per_work"]

def test_legacy_repeat_profile_rejects_mx():
    arc = load_arc_config("910B4-1")
    with pytest.raises(ValueError, match="does not support"):
        arc.performance.predict_cube(
            CubeRequest(32, 64, 32, DType.FP8, instruction=VInst.MAD_MX)
        )
