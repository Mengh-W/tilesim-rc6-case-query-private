from __future__ import annotations

from pathlib import Path
import json

import pytest

from tilesim.bottleneck_analysis import BottleneckAnalyzerRegistry
from unittest.mock import patch

import tilesim as ts
from core.backend.planning import DefaultExecutionPlanner, ExecutionPlan, OrderingPlan
from core.common.backend_config import resolve_backend
from core.common.entity import DType
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from ops.theo.common.add.operator import TheoAdd


@ts.T.prim_func
def vec_add_public_api(
    A: ts.T.Tensor((1024,), "float16"),
    B: ts.T.Tensor((1024,), "float16"),
    C: ts.T.Tensor((1024,), "float16"),
):
    with ts.T.task("vadd", grid=(1, 2), core_type="AIV") as (bid, lane):
        A_UB = ts.T.alloc.ub((128,), "float16")
        B_UB = ts.T.alloc.ub((128,), "float16")
        ts.T.copy(A[lane * 128:(lane + 1) * 128], A_UB)
        ts.T.copy(B[lane * 128:(lane + 1) * 128], B_UB)
        C_UB = ts.T.compute.add(A_UB, B_UB)
        ts.T.copy(C_UB, C[lane * 128:(lane + 1) * 128])


@ts.T.prim_func
def cast_public_api(
    A: ts.T.Tensor((128,), "float16"),
    C: ts.T.Tensor((128,), "float32"),
):
    with ts.T.task("cast", grid=(1,), core_type="AIV"):
        A_UB = ts.T.alloc.ub((128,), "float16")
        ts.T.copy(A[0:128], A_UB)
        C_UB = ts.T.compute.cast(A_UB, dtype="float32")
        ts.T.copy(C_UB, C[0:128])


class VecAddPublicOperator(ts.EngineeringOperator):
    operator_dsl = vec_add_public_api

    def _input_check(self):
        return None

    def _dynamic_shape_assign(self):
        return {}


@ts.register_operator("VecAddPublic")
class RegisteredVecAddPublicOperator(VecAddPublicOperator):
    pass


def _target() -> ts.BuiltinHardwareTarget:
    return ts.BuiltinHardwareTarget(
        ts.ArchName.N910B1,
        aic_core_num=1,
        aiv_core_num=2,
    )


def test_public_top_level_exports_are_available():
    import tilesim.api as public_api
    import tilesim.arch as public_arch

    from tilesim.arch import ArchName
    from tilesim.operator import EngineeringOperator, OutputOptions
    from tilesim.tileop import TileOpRequest

    assert ts.T is not None
    assert ArchName.N910B1.value == "910B1"
    assert ts.ArchFamily.A5.value == "a5"
    assert ts.BuiltinHardwareTarget is not None
    assert ts.CustomHardwareTarget is not None
    assert ts.BackendConfig is not None
    assert ts.EvalConfig is not None
    assert not hasattr(ts, "ResolvedHardware")
    assert not hasattr(ts, "ResolvedBackend")
    assert not hasattr(public_arch, "ResolvedHardware")
    assert EngineeringOperator is ts.EngineeringOperator
    assert OutputOptions is ts.OutputOptions
    assert TileOpRequest is ts.TileOpRequest
    assert ts.TileOpModelSelection is not None
    assert ts.TileOpModelStatus is not None
    assert ts.TileOpDispatchResult is not None
    assert ts.predict_tileop_with_selection is not None
    assert ts.predict_ttir is public_api.predict_ttir
    assert "predict_ttir" in ts.__all__
    assert "predict_ttir" in public_api.__all__
    assert ts.OperatorResult is not None
    assert ts.OutputOptions is not None
    assert ts.by_index is not None
    assert ts.RoundRobinMapping is not None
    assert not hasattr(ts, "MappingConfig")


def test_public_api_does_not_expose_internal_or_forbidden_symbols():
    # evaluate is an internal backend entry, not a user-facing function.
    assert not hasattr(ts, "evaluate_with_backend_config")
    # Forbidden legacy config/entity types must not leak into the public surface.
    for forbidden in ("MappingConfig", "TaskIndexConfig", "BackendEntity"):
        assert not hasattr(ts, forbidden), f"{forbidden} must not be public"


def test_public_simulate_operator_runs_dsl():
    result = ts.simulate_operator(
        vec_add_public_api,
        target=_target(),
    )

    assert result.latency > 0
    assert result.aiv_vec_time > 0
    assert any(event["op"] == "add" for event in result.trace)
    assert result.tuning_result["schedule"]["subtask_order"]
    assert result.tuning_result["schedule"]["policy"]


def test_public_simulate_operator_accepts_typed_hardware_target():
    result = ts.simulate_operator(
        vec_add_public_api,
        target=_target(),
    )

    assert result.latency > 0


def test_public_simulate_operator_can_export_artifacts(tmp_path):
    result = ts.simulate_operator(
        vec_add_public_api,
        target=_target(),
        output_options=ts.OutputOptions(
            output_dir=tmp_path,
            export_chrome_trace=True,
            export_event_trace=True,
            export_pipe_utilization=True,
        ),
    )

    assert result.latency > 0
    assert (tmp_path / "trace.json").exists()
    assert (tmp_path / "events.json").exists()
    assert (tmp_path / "OpBasicInfo.csv").exists()
    assert (tmp_path / "PipeUtilization.csv").exists()


def test_public_simulate_operator_can_disable_optional_output_work():
    result = ts.simulate_operator(
        vec_add_public_api,
        target=_target(),
        output_options=ts.OutputOptions(retain_trace=False),
    )

    assert result.latency > 0
    assert result.trace == []
    assert "pipe_utilization" not in result.tuning_result
    assert "timeline" not in result.tuning_result


@pytest.mark.parametrize("copy_overlap", [False, True])
@pytest.mark.parametrize("l2_model", ["off", "sdcm"])
def test_public_simulate_operator_accepts_fast_mode(copy_overlap, l2_model):
    result = ts.simulate_operator(
        vec_add_public_api,
        backend_config=ts.BackendConfig(
            target=_target(), eval_config=ts.EvalConfig(copy_overlap=copy_overlap, l2_cache={"model": l2_model})),
        output_options=ts.OutputOptions(retain_trace=False),
        fast_mode=True,
    )

    assert result.latency > 0
    assert result._diagnostics["fast_mode"]["enabled"] is (not copy_overlap and l2_model == "off")
    if copy_overlap:
        assert result.tuning_result["copy_overlap"]["issue_interval_us"] == 0
    elif l2_model == "off":
        assert result._diagnostics["fast_mode"]["critical_core_only"] is True


def test_public_simulate_operator_accepts_core_mapping():
    result = ts.simulate_operator(
        vec_add_public_api,
        target=_target(),
        core_mapping=ts.by_index(lambda bid, lane: 0, name="same_lane"),
    )

    assert result.tuning_result["schedule"]["core_mapping"] == "same_lane"
    assert {event["lane"] for event in result.trace if event["lane"] is not None} == {0}


def test_public_simulate_operator_accepts_concrete_execution_plan():
    module = dsl_to_mir(vec_add_public_api)
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(module.funcs[0])
    provided_plan = ExecutionPlan(
        placement=plan.placement,
        ordering=OrderingPlan(subtask_order=plan.ordering.subtask_order),
        metadata={"core_mapping": "provided_plan"},
    )

    result = ts.simulate_operator(
        vec_add_public_api,
        target=_target(),
        execution_plan=provided_plan,
    )

    assert result.latency > 0
    assert result.tuning_result["schedule"]["core_mapping"] == "provided_plan"
    assert result.tuning_result["schedule"]["subtask_order"] == list(provided_plan.ordering.subtask_order)


def test_public_simulate_operator_records_costmodel_fallbacks():
    result = ts.simulate_operator(
        vec_add_public_api,
        target=_target(),
        costmodel_selection=ts.CostModelSelection(
            suite="missing_suite",
            fallback_suite=ts.CostModelSuite.PLAIN,
        ),
    )

    fallbacks = result._diagnostics["costmodel"]["fallbacks"]
    assert result.latency > 0
    assert fallbacks
    assert any(fallback["tileop"] == "copy" for fallback in fallbacks)
    assert all(fallback["requested_suite"] == "missing_suite" for fallback in fallbacks)
    assert any(event["costmodel"].get("fallback") for event in result.trace)


def test_public_simulate_operator_summarizes_non_real_costmodel_status():
    result = ts.simulate_operator(cast_public_api, target=_target())

    statuses = result._diagnostics["costmodel"]["status"]
    assert any(item["tileop"] == "cast" and item["status"] == "approximation" for item in statuses)
    diagnostics = result._diagnostics["costmodel"]
    assert diagnostics["status"] == statuses
    assert result.tuning_result["diagnostics"]["costmodel"]["non_real_status_count"] == len(statuses)


def test_public_simulate_operator_can_strictly_reject_non_real_costmodel_status():
    config = ts.BackendConfig(
        target=_target(),
        eval_config=ts.EvalConfig(strict_costmodel_status=True),
    )

    with pytest.raises(RuntimeError, match="strict_costmodel_status=True"):
        ts.simulate_operator(cast_public_api, backend_config=config)


@pytest.mark.parametrize("l2_model", ["off", "sdcm"])
def test_public_simulate_operator_errors_when_costmodel_and_fallback_missing(l2_model):
    from core.backend.evaluation.l2_access import UnsupportedL2Access
    error = KeyError if l2_model == "off" else UnsupportedL2Access
    with pytest.raises(error, match="No TileOp costmodel"):
        ts.simulate_operator(
            vec_add_public_api,
            backend_config=ts.BackendConfig(
                target=_target(),
                eval_config=ts.EvalConfig(l2_cache={"model": l2_model}),
                costmodel=ts.CostModelSelection(suite="missing_suite", fallback_suite="also_missing"),
            ),
        )


def test_public_predict_operator_runs_engineering_operator_class():
    direct = VecAddPublicOperator(ts.OperatorInput(target=_target())).run()
    result = ts.predict_operator(
        VecAddPublicOperator,
        target=_target(),
    )

    assert result.latency == pytest.approx(direct.latency)
    assert result.kernel_body_latency == pytest.approx(direct.latency)
    assert result.kernel_launch_overhead == pytest.approx(direct.kernel_launch_overhead)
    assert result.kernel_launch_overhead > 0
    assert result.aiv_mte2_time > 0


def test_public_predict_operator_preserves_theoretical_launch_overhead():
    inputs = ts.OperatorInput(
        target=_target(),
        input_shapes=[[1000], [1000]],
        output_shapes=[[1000]],
        input_dtypes=[DType.FP16, DType.FP16],
        output_dtypes=[DType.FP16],
        param=ts.OperatorExtraParam(),
    )
    direct = TheoAdd(inputs).run()
    result = ts.predict_operator(TheoAdd, inputs)

    assert direct.kernel_launch_overhead > 0
    assert result.kernel_body_latency == pytest.approx(direct.latency)
    assert result.kernel_launch_overhead == pytest.approx(direct.kernel_launch_overhead)
    assert result.latency == pytest.approx(direct.latency + direct.kernel_launch_overhead)


def test_public_predict_operator_runs_registered_operator_name():
    result = ts.predict_operator(
        op_name="VecAddPublic",
        target=_target(),
    )

    assert result.latency > 0
    assert result.aiv_vec_time > 0


def test_public_predict_operator_accepts_request_dict_for_registered_operator():
    result = ts.predict_operator(
        {
            "op_name": "VecAddPublic",
            "target": _target(),
            "input_dict": {},
        }
    )

    assert result.latency > 0


def test_public_build_backend_config_is_an_unresolved_input_spec():
    target = _target()
    config = ts.build_backend_config(
        target=target,
    )

    assert config.target is target
    # accelerator 兼容字段保留（dev_zzh 旧调用格式），但构造时未提供即为 None。
    assert config.accelerator is None
    assert not hasattr(config, "hardware")
    assert config.eval_config is not None
    assert config.eval_config.fit_param == {}
    assert not hasattr(config, "mapping_config")

    backend = resolve_backend(config)
    assert backend.eval_config is not config.eval_config
    assert backend.eval_config.fit_param
    assert backend.hardware.config_path == Path("core/config/arc_config/910B1/910B1.yaml").resolve()
    assert backend.hardware.arch is ts.ArchName.N910B1
    assert backend.hardware.family is ts.ArchFamily.A2_A3


def test_public_operator_input_uses_target_field():
    target = _target()
    op_input = ts.OperatorInput(target=target, input_dict={})

    assert op_input.target is target
    # accelerator 兼容属性保留（dev_zzh 旧调用格式），由 target 派生配置路径。
    assert op_input.accelerator == str(
        Path("core/config/arc_config/910B1/910B1.yaml").resolve()
    )


def test_public_build_backend_config_uses_yaml_core_defaults():
    config = ts.build_backend_config(
        target=ts.BuiltinHardwareTarget(ts.ArchName.N950PR_9599)
    )

    backend = resolve_backend(config)
    assert backend.aic_core_num == 36
    assert backend.aiv_core_num == 72


def test_public_operator_apis_no_longer_accept_arch():
    with pytest.raises(TypeError):
        ts.build_backend_config(arch=ts.ArchName.N910B1)

    with pytest.raises(TypeError):
        ts.simulate_operator(vec_add_public_api, arch=ts.ArchName.N910B1)

    with pytest.raises(TypeError, match="arch is no longer supported"):
        ts.predict_operator(VecAddPublicOperator, arch=ts.ArchName.N910B1)


def test_public_operator_apis_require_hardware_target_objects():
    with pytest.raises(TypeError, match="target must be"):
        ts.build_backend_config(target="910B1")

    with pytest.raises(TypeError, match="target must be"):
        ts.simulate_operator(vec_add_public_api, target=ts.ArchName.N910B1)

    with pytest.raises(TypeError, match="target must be"):
        ts.OperatorInput(target="910B1")

    with pytest.raises(TypeError, match="accelerator is no longer supported"):
        ts.predict_operator(
            {
                "op_name": "VecAddPublic",
                "accelerator": "910B1",
                "input_dict": {},
            }
        )


def test_public_operator_apis_only_accept_core_counts_on_target():
    with pytest.raises(TypeError):
        ts.build_backend_config(target=_target(), aic_core_num=1)

    with pytest.raises(TypeError):
        ts.simulate_operator(vec_add_public_api, target=_target(), aiv_core_num=2)

    with pytest.raises(TypeError):
        ts.OperatorInput(target=_target(), aic_core_num=1)

    with pytest.raises(TypeError, match="aic_core_num must be set on HardwareTarget"):
        ts.predict_operator(VecAddPublicOperator, target=_target(), aic_core_num=1)

    with pytest.raises(TypeError, match="aiv_core_num must be set on HardwareTarget"):
        ts.predict_operator(
            {
                "op_name": "VecAddPublic",
                "target": _target(),
                "aiv_core_num": 2,
                "input_dict": {},
            }
        )


def test_public_build_backend_config_no_longer_accepts_mapping_config():
    with pytest.raises(TypeError):
        ts.build_backend_config(mapping_config=object())


def test_public_explore_arch_is_explicitly_reserved():
    with pytest.raises(NotImplementedError):
        ts.explore_arch()


@pytest.mark.parametrize("entry", ["instance", "class", "dsl", "simulate"])
def test_prediction_owns_bottleneck_context_and_retention(entry):
    param = ts.OperatorExtraParam(output=ts.OutputOptions(retain_trace=False))
    inputs = ts.OperatorInput(target=_target(), input_dict={}, param=param)
    instance = VecAddPublicOperator(inputs)
    registry = BottleneckAnalyzerRegistry()
    seen = []
    def analyzer(context, options):
        assert context.prediction is not None
        assert context.input_type == "builtin_dsl"
        assert context.mir_inputs[0].module.funcs
        assert context.mir_inputs[0].backend.hardware is not None
        assert options == {"test": 1}
        seen.append(context)
        return [{"bottleneck_type": "test_only", "suggestion": "test"}]
    registry.register("test_only", analyzer)
    def invoke(request):
        if entry == "instance":
            return ts.predict_operator(instance, bottleneck_analysis=request)
        if entry == "class":
            return ts.predict_operator(VecAddPublicOperator, inputs, bottleneck_analysis=request)
        call = ts.simulate_operator if entry == "simulate" else ts.predict_operator
        return call(vec_add_public_api, target=_target(), bottleneck_analysis=request,
                    output_options=param.output)
    with patch("tilesim.bottleneck_analysis.bottleneck_analyzers", registry):
        query = invoke(None)
        assert query.bottleneck_analysis is None
        assert not query.mir_inputs
        result = invoke({"options": {"test": 1}})
        assert result.bottleneck_analysis["findings"][0]["bottleneck_type"] == "test_only"
        assert result.latency == query.latency
        assert len(seen) == 1
        assert not param.output.retain_analysis_inputs
        assert instance.op_input is inputs
        again = invoke(None)
        assert not again.mir_inputs
        assert len(seen) == 1
        with pytest.raises(ValueError):
            invoke({"bottleneck_types": "invalid"})


def test_public_simulation_can_export_bottleneck_details(tmp_path):
    result = ts.simulate_operator(vec_add_public_api, target=_target(),
        bottleneck_analysis={}, bottleneck_output_dir=tmp_path)
    summary = result.bottleneck_analysis
    assert isinstance(summary, list) and {entry['type'] for entry in summary} == {'load_balance', 'small_packets'}
    assert set(summary[0]) == {'type', 'status', 'has_better_strategy', 'optimization_description', 'details_file'}
    details = json.loads(Path(summary[0]['details_file']).read_text())
    assert details['type'] == 'load_balance'
    assert 'mir_module_index' in details
    assert 'max_to_mean_load' in summary[0]['optimization_description']
