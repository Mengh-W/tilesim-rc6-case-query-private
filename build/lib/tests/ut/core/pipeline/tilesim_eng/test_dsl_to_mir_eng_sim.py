from core.frontend.dsl import T
from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.planning import by_index
from core.backend.planning.policies import WavefrontPolicy
from core.common.backend_config import BackendConfig, EvalConfig, resolve_backend
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.channel import ChannelDef
from core.frontend.ir.mir.core import FuncOp, IndexVar, MirOp, Module, TaskOp, Value
from core.frontend.ir.mir.verifier import VerificationError
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from core.pipeline.mir_to_eng import mir_module_to_eng_sim


@T.prim_func
def vec_add(
    A: T.Tensor((1024,), "float16"),
    B: T.Tensor((1024,), "float16"),
    C: T.Tensor((1024,), "float16"),
):
    with T.task("vadd", grid=(1, 2), core_type="AIV") as (bid, lane):
        A_UB = T.alloc.ub((128,), "float16")
        B_UB = T.alloc.ub((128,), "float16")
        T.copy(A[lane], A_UB)
        T.copy(B[lane], B_UB)
        C_UB = T.compute.add(A_UB, B_UB)
        T.copy(C_UB, C[lane])


@T.prim_func
def matmul_l0(
    A: T.Tensor((16, 16), "float16"),
    B: T.Tensor((16, 16), "float16"),
    C: T.Tensor((16, 16), "float16"),
):
    with T.task("mmad", grid=(1,), core_type="AIC") as bid:
        A_L1 = T.alloc.l1((16, 16), "float16")
        B_L1 = T.alloc.l1((16, 16), "float16")
        A_L0 = T.alloc.l0a((16, 16), "float16")
        B_L0 = T.alloc.l0b((16, 16), "float16")
        C_L0 = T.alloc.l0c((16, 16), "float32")
        T.copy(A[0, 0], A_L1)
        T.copy(B[0, 0], B_L1)
        T.copy(A_L1, A_L0)
        T.copy(B_L1, B_L0)
        T.compute.gemm(A_L0, B_L0, C_L0, init=True)
        T.copy(C_L0, C[0, 0])


@T.prim_func
def bare_cross_task_gm_share(
    A: T.Tensor((1024,), "float16"),
    B: T.Tensor((1024,), "float16"),
    C: T.Tensor((1024,), "float16"),
):
    with T.task("producer", grid=(1,), core_type="AIV") as bid:
        A_UB = T.alloc.ub((128,), "float16")
        T.copy(A[0], A_UB)
        T.copy(A_UB, C[0])

    with T.task("consumer", grid=(1,), core_type="AIV") as bid:
        C_UB = T.alloc.ub((128,), "float16")
        T.copy(C[0], C_UB)
        T.copy(C_UB, B[0])


class MatmulL0V2Operator(EngineeringOperator):
    operator_dsl = matmul_l0

    def _input_check(self):
        return None

    def _dynamic_shape_assign(self):
        return {}


class VecAddV2Operator(EngineeringOperator):
    operator_dsl = vec_add

    def _input_check(self):
        return None

    def _dynamic_shape_assign(self):
        return {}


class VecAddSameLaneV2Operator(VecAddV2Operator):
    @property
    def core_mapping(self):
        return by_index(lambda bid, lane: 0, name="same_lane")


def _op_input():
    return OperatorInput(
        target=BuiltinHardwareTarget(
            ArchName.N910B1, aic_core_num=1, aiv_core_num=2
        ),
        input_dict={},
        param=OperatorExtraParam(),
    )


def test_vec_add_engineering_operator_can_run_dsl_to_operator_result():
    result = VecAddV2Operator(_op_input()).run()

    assert result.latency > 0
    assert result.aiv_vec_time > 0
    assert result.aiv_mte2_time > 0
    assert result.aiv_mte3_time > 0
    assert result.data_transfer["GM_2_UB"] > 0
    assert result.data_transfer["UB_2_GM"] > 0
    assert any(event["op"] == "add" and event["resource"] == "vec" for event in result.trace)


def test_engineering_operator_passes_core_mapping_to_event_evaluator():
    result = VecAddSameLaneV2Operator(_op_input()).run()

    assert result.tuning_result["schedule"]["core_mapping"] == "same_lane"
    assert {event["lane"] for event in result.trace if event["lane"] is not None} == {0}


def test_engineering_operator_passes_scheduling_policy_to_planner():
    class WavefrontVecAdd(VecAddV2Operator):
        scheduling_policy = WavefrontPolicy()

    result = WavefrontVecAdd(_op_input()).run()
    assert result.tuning_result["schedule"]["policy"] == "WavefrontPolicy"
    assert VecAddV2Operator(_op_input()).scheduling_policy is None


def test_scheduling_policy_does_not_shift_existing_positional_arguments():
    from inspect import Parameter, signature
    from core.pipeline.tilesim_eng.dsl_to_mir_eng_sim import dsl_to_mir_eng_sim

    for entry in (mir_module_to_eng_sim, dsl_to_mir_eng_sim):
        params = list(signature(entry).parameters.values())
        mapping_index = next(i for i, param in enumerate(params) if param.name == "core_mapping")
        assert params[mapping_index + 1].name == "execution_plan"
        assert signature(entry).parameters["scheduling_policy"].kind is Parameter.KEYWORD_ONLY


def test_engineering_operator_can_run_dsl_to_operator_result():
    result = MatmulL0V2Operator(_op_input()).run()

    assert result.latency > 0
    assert result.aic_cube_time > 0
    assert result.aic_mte1_time > 0
    assert result.aic_mte2_time > 0
    assert result.data_transfer["GM_2_L1"] > 0
    assert result.data_transfer["L1_2_L0A"] > 0
    assert result.data_transfer["L1_2_L0B"] > 0
    assert any(event["op"] == "mmad" and event["resource"] == "cube" for event in result.trace)


def test_cross_task_gm_share_requires_explicit_pipe():
    backend = resolve_backend(BackendConfig(
        target=BuiltinHardwareTarget(
            ArchName.N910B1, aic_core_num=1, aiv_core_num=2
        ),
        eval_config=EvalConfig(),
    ))
    module = dsl_to_mir(bare_cross_task_gm_share)

    try:
        mir_module_to_eng_sim(module, backend)
    except RuntimeError as err:
        assert "CrossTaskMemoryDependencyError" in str(err)
        assert "requires an explicit pipe" in str(err)
    else:
        raise AssertionError("expected bare cross-task GM sharing to require an explicit pipe")


def test_mir_eng_sim_runs_verifier_before_eval():
    module = Module([
        FuncOp(
            "bad_kernel",
            channels=[ChannelDef("pipe")],
            body=[
                TaskOp(
                    "consumer",
                    [IndexVar("i")],
                    [1],
                    [
                        MirOp(
                            op="ts.channel_pop",
                            outputs=[Value("data")],
                            attrs={"channel": "pipe", "token": 0, "consumer": 0},
                        )
                    ],
                    attrs={"core_type": "AIV"},
                )
            ],
        )
    ])
    backend = resolve_backend(BackendConfig(
        target=BuiltinHardwareTarget(
            ArchName.N910B1, aic_core_num=1, aiv_core_num=2
        ),
        eval_config=EvalConfig(),
    ))

    try:
        mir_module_to_eng_sim(module, backend)
    except VerificationError as err:
        assert "pop has no producer" in str(err)
    else:
        raise AssertionError("expected MIR verifier to reject invalid channel flow before eval")


def test_engineering_operator_retains_multistage_mir_only_when_requested():
    for enabled in (False, True):
        inputs = _op_input()
        inputs.param.output.retain_analysis_inputs = enabled
        operator = VecAddV2Operator(inputs)
        operator.operator_dsl = [vec_add, vec_add]
        result = operator.run()
        assert len(result.mir_inputs) == (2 if enabled else 0)
        if enabled:
            assert result.mir_inputs[0].module is not result.mir_inputs[1].module
            assert all(item.module.funcs for item in result.mir_inputs)
