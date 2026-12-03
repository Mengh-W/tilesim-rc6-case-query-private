"""Non-search GEMM defaults must not manufacture sub-fractal padding."""
from types import SimpleNamespace

import pytest

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.plain_ops import cube_op
from core.common.backend_config import EvalConfig
from core.common.entity import DType, MemLoc


@pytest.fixture
def arc():
    return load_arc_config('910B1')


def evaluate(arc, dtype, m, k, n, tiling=None):
    config = EvalConfig(enable_gemm_ga=False, gemm_default_tiling=tiling)
    operand = SimpleNamespace(data_type_str=dtype, buffer_type=MemLoc.GM)
    op = SimpleNamespace(attrs={
        '_enable_gemm_ga': config.enable_gemm_ga,
        '_gemm_default_tiling': config.gemm_default_tiling,
    }, context=SimpleNamespace(arc_config=arc, core_num=arc.core_config.cube_core_num))
    return cube_op._call_matmul_snowcat(op, m, k, n, operand, operand)


@pytest.mark.parametrize('dtype,tk', [
    (DType.INT8,32), (DType.INT32,32), (DType.FP16,16),
    (DType.BF16,16), (DType.FP32,8), (DType.HF32,8),
])
def test_default_reads_dtype_granularity(arc,dtype,tk):
    assert cube_op._dtype_default_tiling(arc,dtype) == [16,16,tk,2,1,1,1]


@pytest.mark.parametrize('dtype', [DType.INT8,DType.FP16,DType.BF16,DType.FP32])
@pytest.mark.parametrize('m,k,n', [(4096,2048,4096),(17,65,33),(1,7,1),(16,31,16),(16,33,16)])
def test_default_counts_only_required_fractals_including_tails(arc,dtype,m,k,n):
    result = evaluate(arc,dtype,m,k,n)
    fm,fk,fn = arc.performance_models['cube']['dtypes'][dtype.desc]['fractal']
    default_tiling = [fm,fn,fk,2,1,1,1]
    explicit = evaluate(arc,dtype,m,k,n,default_tiling)
    assert result[1] == pytest.approx(explicit[1])
    assert result[4] == default_tiling
    assert result[5] is False


def test_quantmatmul_case4_default_matches_ga_cube_lower_bound(arc,monkeypatch):
    class ForbiddenGA:
        def __init__(self,**kwargs):
            raise AssertionError('dtype default must not run GA')
    monkeypatch.setattr(cube_op,'Optimizer',ForbiddenGA)
    result = evaluate(arc,DType.INT8,4096,2048,4096)
    default_tiling = cube_op._dtype_default_tiling(arc,DType.INT8)
    assert result[1] == pytest.approx(evaluate(arc,DType.INT8,4096,2048,4096,default_tiling)[1])
    assert result[4] == default_tiling


def test_explicit_subfractal_tiling_keeps_its_real_padding_cost(arc):
    requested = [16,16,8,2,1,1,1]
    explicit = evaluate(arc,DType.INT8,4096,2048,4096,requested)
    automatic = evaluate(arc,DType.INT8,4096,2048,4096)
    assert explicit[4] == requested
    assert explicit[1] > automatic[1]
    assert requested == [16,16,8,2,1,1,1]  # no input mutation


def test_fp32_default_preserves_previous_result(arc):
    previous = evaluate(arc,DType.FP32,4096,2048,4096,(16,16,8,2,1,1,1))
    automatic = evaluate(arc,DType.FP32,4096,2048,4096)
    assert automatic == previous


def test_other_explicit_tiling_is_not_rewritten(arc):
    requested = (32,64,64,2,1,1,0)
    result = evaluate(arc,DType.INT8,256,256,256,requested)
    assert result[4] == list(requested)


def test_default_uses_performance_profile_not_legacy_width_formula(arc):
    # Exercise a custom profile; no literal 16/32 belongs in dtype selection.
    arc.performance_models['cube']['dtypes']['INT8']['fractal'] = [8,64,16]
    assert cube_op._dtype_default_tiling(arc,DType.INT8) == [8,16,64,2,1,1,1]


def test_explicit_tiling_still_checks_capacity(arc):
    with pytest.raises(ValueError,match='L1 capacity'):
        evaluate(arc,DType.INT8,4096,2048,4096,(4096,4096,2048,2,1,1,1))
