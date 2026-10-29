import pytest

from core.arch.loader import load_arc_config
from core.arch.performance import CubeRequest
from core.common.entity import DType


@pytest.fixture(scope="module")
def arc():
    return load_arc_config("950PR_9599")


@pytest.mark.parametrize(
    ("shape", "dtype", "expected_cycles"),
    [
        ((64, 64, 64), DType.FP16, 89),
        ((64, 64, 64), DType.INT8, 57),
        ((128, 128, 128), DType.FP16, 537),
        ((128, 128, 128), DType.INT8, 281),
        # Small-tile setup correction: Qk + one extra Qk on the diagonal.
        ((16, 16, 16), DType.FP16, 28),
        ((32, 32, 32), DType.FP16, 37),
    ],
)
def test_950pr_9599_uses_camodel_pr_mmad_cycles(arc, shape, dtype, expected_cycles):
    prediction = arc.performance.predict_cube(CubeRequest(*shape, dtype))
    assert prediction.cycles == pytest.approx(expected_cycles)
    assert prediction.latency == pytest.approx(expected_cycles / 1800)


def test_950pr_9599_profile_declares_the_pr_instruction_model(arc):
    profile = arc.performance_models["cube"]
    assert profile["model"] == "a5_pr_mmad_v1"
    assert profile["startup_cycles"] == 25
