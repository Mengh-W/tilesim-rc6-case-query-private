import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.evaluation import (
    EvalInputs,
    EvaluationRequest,
    EvalOptions,
    evaluate,
)
from core.backend.planning import DefaultExecutionPlanner, SymbolEnv
from core.common.entity import MemLoc
from core.frontend.dsl import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.backend.evaluation.cache_tracker import CacheMode
from core.common.backend_config import BackendConfig, ResolvedBackend, resolve_backend


@T.prim_func
def two_lane_vec(A: T.Tensor((1024,), "float16"), B: T.Tensor((1024,), "float16")):
    with T.task("vwork", grid=(1, 2), core_type="AIV") as (bid, lane):
        A_UB = T.alloc.ub((128,), "float16")
        T.copy(A[lane], A_UB)
        T.copy(A_UB, B[lane])


def _backend() -> ResolvedBackend:
    return resolve_backend(
        BackendConfig(target=BuiltinHardwareTarget(ArchName.N910B1))
    )


def test_symbol_env_resolves_expressions_and_tilesim_enums():
    symbols = SymbolEnv({
        "S": 128,
        "block": 64,
        "tiles": "T.ceildiv(S, block)",
        "shape": ("tiles", "block"),
        "mem": MemLoc.UB,
    })

    assert symbols.resolve("tiles") == 2
    assert symbols.require_int("S // block", context="tile count") == 2
    assert symbols.resolve("shape") == (2, 64)
    assert symbols.resolve("mem") is MemLoc.UB


def test_default_execution_planner_outputs_concrete_bindings_and_order():
    func = dsl_to_mir(two_lane_vec).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)

    assert plan.ordering.subtask_order == ("vwork(0, 0)", "vwork(0, 1)")
    assert set(plan.placement.bindings) == set(plan.ordering.subtask_order)
    assert {binding.lane for binding in plan.placement.bindings.values()} == {0, 1}


def test_evaluate_requires_concrete_execution_plan():
    module = dsl_to_mir(two_lane_vec)

    with pytest.raises(ValueError, match="execution.placement.bindings"):
        evaluate(module, EvaluationRequest(inputs=EvalInputs(), backend=_backend()))


def test_evaluate_runs_with_default_planner_output():
    module = dsl_to_mir(two_lane_vec)
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(module.funcs[0])
    result = evaluate(
        module,
        EvaluationRequest(
            inputs=EvalInputs(),
            backend=_backend(),
            execution=plan,
        ),
    )

    assert result.latency > 0
    assert result.tuning_result["schedule"]["subtask_order"] == list(plan.ordering.subtask_order)


def test_eval_options_normalizes_string_cache_mode():
    assert EvalOptions().cache_mode is CacheMode.OFF
    assert EvalOptions(cache_mode="record").cache_mode is CacheMode.RECORD
    assert EvalOptions(cache_mode="enforce").cache_mode is CacheMode.ENFORCE
    assert EvalOptions(cache_mode=CacheMode.RECORD).cache_mode is CacheMode.RECORD


def test_backend_config_resolves_to_one_runtime_backend():
    config = BackendConfig(target=BuiltinHardwareTarget(ArchName.N910B1))
    backend = resolve_backend(config)

    assert not hasattr(config, "hardware")
    assert backend.hardware.arch is ArchName.N910B1
    assert backend.target is config.target


def test_evaluation_request_rejects_unresolved_backend_config():
    config = BackendConfig(target=BuiltinHardwareTarget(ArchName.N910B1))

    with pytest.raises(TypeError, match="must be a ResolvedBackend"):
        EvaluationRequest(backend=config)


def test_evaluate_accepts_string_cache_mode_without_error():
    # Regression: a str cache_mode used to reach CacheTracker.summary as a bare
    # str (no .value). EvalOptions.__post_init__ normalizes it to CacheMode.
    module = dsl_to_mir(two_lane_vec)
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(module.funcs[0])
    result = evaluate(
        module,
        EvaluationRequest(
            inputs=EvalInputs(),
            backend=_backend(),
            execution=plan,
            options=EvalOptions(cache_mode="record"),
        ),
    )
    assert result.latency > 0
    assert result._diagnostics["cache"]["summary"]["mode"] == "record"
