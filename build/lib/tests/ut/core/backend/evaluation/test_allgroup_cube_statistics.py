"""Fixed950PR native Cube costs, FP16 tiles,128MiB24way coldL2.

Four explicit groups; only three perform1/2/3 identical Cube operations.
Compare original full-group statistics against the shared scheduler;
quota and trace retention are the only varied parameters. No hardware fitting.
"""

from collections import defaultdict
import pytest
from core.frontend.dsl import T
from tests.ut.core.backend.evaluation.test_shared_hbm import engine_result


@T.prim_func
def uneven_cube(A: T.Tensor((64, 16), "float16")):
    with T.task("cube_work", grid=(4,), core_type="AIC") as core:
        l1 = T.alloc.l1((16, 16), "float16")
        a = T.alloc.l0a((16, 16), "float16")
        b = T.alloc.l0b((16, 16), "float16")
        c = T.alloc.l0c((16, 16), "float32")
        T.copy(A[core * 16 : core * 16 + 16, 0:16], l1)
        T.copy(l1, a)
        T.copy(l1, b)
        if core < 3:
            for i in T.serial(core + 1):
                T.compute.gemm(a, b, c)


@pytest.mark.parametrize("capacity", [1600, 1e30])
@pytest.mark.parametrize("trace", [True, False])
def test_fullcore_cube_statistics_match_baseline(capacity, trace):
    original = engine_result(sdcm=True, baseline=True, dsl=uneven_cube)
    result = engine_result(
        sdcm=True, dsl=uneven_cube, hbm_capacity=capacity, trace=trace
    )
    by_core = defaultdict(float)
    for e in original.trace:
        if "cube" in (e.get("unit_latency") or {}):
            by_core[(e.get("physical_core"), e["cv_group"], None)] += e["unit_latency"][
                "cube"
            ]
    assert result.aic_cube_time == pytest.approx(original.aic_cube_time)
    assert len(by_core) == 3
    assert result.l2_statistics == original.l2_statistics
    if trace:
        assert len({e["cv_group"] for e in result.trace if e["resource"]}) == 4
        assert sum("cube" in (e.get("unit_latency") or {}) for e in result.trace) == 6
