from types import SimpleNamespace

import pytest

from core.backend.tile_op_costmodel.plain_ops import cube_op
from core.common.backend_config import EvalConfig
from core.common.entity import MemLoc


FIXED_TILING = [16, 16, 8, 2, 1, 1, 1]


class _FakeMatmulRoofline:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def get_tiling_range(self, step):
        return [(step, step)] * 7

    def tiling_valid(self, tiling):
        return len(tiling) == 7

    def get_roofline(self, tiling):
        return [10.0, 8.0, 7.0, 6.0, 5.0, 4.0]


def _fake_inputs(attrs):
    dtype = SimpleNamespace(size=2)
    matrix = SimpleNamespace(data_type_str=dtype, buffer_type=MemLoc.GM)
    tile_op = SimpleNamespace(
        magic="gemm_0",
        attrs=attrs,
        context=SimpleNamespace(arc_config=object(), core_num=20),
    )
    return tile_op, matrix


def test_eval_config_enables_gemm_ga_by_default():
    config = EvalConfig()
    assert config.enable_gemm_ga is True
    assert config.gemm_default_tiling is None


def test_eval_config_rejects_invalid_fixed_tiling():
    with pytest.raises(ValueError, match="gemm_default_tiling"):
        EvalConfig(gemm_default_tiling=(16, 16, 8))


def test_fixed_tiling_skips_optimizer(monkeypatch):
    class _UnexpectedOptimizer:
        def __init__(self, **kwargs):
            raise AssertionError("GA optimizer must not be constructed")

    monkeypatch.setattr(cube_op, "MatmulRoofline", _FakeMatmulRoofline)
    monkeypatch.setattr(cube_op, "Optimizer", _UnexpectedOptimizer)
    tile_op, matrix = _fake_inputs({
        "_enable_gemm_ga": False,
        "_gemm_default_tiling": tuple(FIXED_TILING),
    })

    result = cube_op._call_matmul_snowcat(
        tile_op, 128, 128, 128, matrix, matrix
    )
    *_, tiling, ga_enabled, warm_start_used, ga_generations = result

    assert tiling == FIXED_TILING
    assert ga_enabled is False
    assert warm_start_used is False
    assert ga_generations == 0


def test_missing_switch_preserves_ga_default(monkeypatch):
    class _FakeOptimizer:
        def __init__(self, **kwargs):
            self.constraint = None
            self.warm_start_used = kwargs.get("initial_solution") is not None
            self.generations_completed = 7

        def set_constraint(self, constraint):
            self.constraint = constraint

        def optimize(self):
            assert self.constraint is not None
            return [32, 16, 8, 2, 1, 0, 1], 10.0

    monkeypatch.setattr(cube_op, "MatmulRoofline", _FakeMatmulRoofline)
    monkeypatch.setattr(cube_op, "Optimizer", _FakeOptimizer)
    tile_op, matrix = _fake_inputs({})

    cube_op.reset_gemm_ga_warm_start()
    result = cube_op._call_matmul_snowcat(
        tile_op, 128, 128, 128, matrix, matrix
    )
    *_, tiling, ga_enabled, warm_start_used, ga_generations = result

    assert tiling == [32, 16, 8, 2, 1, 0, 1]
    assert ga_enabled is True
    assert warm_start_used is False
    assert ga_generations == 7

    cube_op.begin_gemm_ga_case()
    result = cube_op._call_matmul_snowcat(
        tile_op, 256, 128, 128, matrix, matrix
    )
    *_, tiling, ga_enabled, warm_start_used, ga_generations = result
    assert warm_start_used is True
    assert ga_generations == 7
