# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from __future__ import annotations

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, EvalConfig, resolve_backend
from core.frontend.dsl import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.backend.evaluation.duration_provider import MirCostModelDurationProvider
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning import DefaultExecutionPlanner
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput, OperatorResult
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator


TARGET = BuiltinHardwareTarget(
    ArchName.N910B1,
    aic_core_num=1,
    aiv_core_num=2,
)


@T.prim_func
def vec_add(
    A: T.Tensor((1024,), "float16"),
    B: T.Tensor((1024,), "float16"),
    C: T.Tensor((1024,), "float16"),
):
    with T.task("vadd", grid=(4, 2), core_type="AIV") as (bid, lane):
        A_UB = T.alloc.ub((128,), "float16")
        B_UB = T.alloc.ub((128,), "float16")
        T.copy(A[(bid * 2 + lane) * 128:(bid * 2 + lane + 1) * 128], A_UB)
        T.copy(B[(bid * 2 + lane) * 128:(bid * 2 + lane + 1) * 128], B_UB)
        C_UB = T.compute.add(A_UB, B_UB)
        T.copy(C_UB, C[(bid * 2 + lane) * 128:(bid * 2 + lane + 1) * 128])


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
def fa_mini(
    Q: T.Tensor((3, 16, 16), "float16"),
    K: T.Tensor((3, 16, 16), "float16"),
    V: T.Tensor((3, 16, 16), "float16"),
    O: T.Tensor((3, 16, 16), "float16"),
):
    qk_pipe = T.BroadcastPipe(capacity=3, fanout=2, bind="same_cv_group")
    sf_pipe = T.QueuePipe(capacity=3, bind="same_cv_group")
    pv_pipe = T.QueuePipe(capacity=3, bind="same_cv_group")

    with T.task("qk", grid=(3,), core_type="AIC") as bid:
        Q_L1 = T.alloc.l1((16, 16), "float16")
        K_L1 = T.alloc.l1((16, 16), "float16")
        S_L0 = T.alloc.l0c((16, 16), "float32")
        T.copy(Q[bid, 0, 0], Q_L1)
        T.copy(K[bid, 0, 0], K_L1)
        T.compute.gemm(Q_L1, K_L1, S_L0, init=True)
        T.copy(S_L0, qk_pipe)
        qk_pipe.push(token=bid)

    with T.task("sfmx", grid=(3, 2), core_type="AIV") as (bid, lane):
        qk_token = qk_pipe.pop(token=bid, consumer=lane)
        S_UB = T.alloc.ub((128,), "float16")
        T.copy(qk_token, S_UB)
        E_UB = T.compute.exp(S_UB)
        Sum_UB = T.compute.reduce_sum(E_UB, axis=0)
        P_UB = T.compute.div(E_UB, Sum_UB)
        T.copy(P_UB, sf_pipe)
        sf_pipe.push(token=bid * 2 + lane)

    with T.task("pv", grid=(3, 2), core_type="AIC") as (bid, lane):
        p_token = sf_pipe.pop(token=bid * 2 + lane)
        P_L1 = T.alloc.l1((16, 16), "float16")
        V_L1 = T.alloc.l1((16, 16), "float16")
        O_L0 = T.alloc.l0c((16, 16), "float32")
        T.copy(p_token, P_L1)
        T.copy(V[bid, 0, 0], V_L1)
        T.compute.gemm(P_L1, V_L1, O_L0, init=True)
        T.copy(O_L0, pv_pipe)
        pv_pipe.push(token=bid * 2 + lane)

    with T.task("update", grid=(3, 2), core_type="AIV") as (bid, lane):
        o_token = pv_pipe.pop(token=bid * 2 + lane)
        O_UB = T.alloc.ub((128,), "float16")
        Acc_UB = T.alloc.ub((128,), "float16")
        T.copy(o_token, O_UB)
        Out_UB = T.compute.add(Acc_UB, O_UB)
        T.copy(Out_UB, O[bid, lane, 0])


class _DslV2Operator(EngineeringOperator):
    operator_dsl = None

    def _input_check(self):
        return None

    def _dynamic_shape_assign(self):
        return {}


class VecAddV2Operator(_DslV2Operator):
    operator_dsl = vec_add


class MatmulL0V2Operator(_DslV2Operator):
    operator_dsl = matmul_l0


def _op_input() -> OperatorInput:
    return OperatorInput(
        target=TARGET,
        input_dict={},
        param=OperatorExtraParam(),
    )


def _backend_config() -> BackendConfig:
    return BackendConfig(
        target=TARGET,
        eval_config=EvalConfig(),
    )


def _run_fa_mini(policy=None) -> OperatorResult:
    backend = resolve_backend(_backend_config())
    func = dsl_to_mir(fa_mini).funcs[0]
    plan = DefaultExecutionPlanner(
        cv_group_num=1,
        aiv_lanes_per_group=2,
        scheduling_policy=policy,
    ).build_func(func)
    return EventEvaluator(
        cv_group_num=1,
        aiv_lanes_per_group=2,
        duration_provider=MirCostModelDurationProvider(backend),
        execution_plan=plan,
    ).run_func(func).operator_result


def _print_result(name: str, result: OperatorResult):
    print(f"== {name} ==")
    print(f"latency: {result.latency:.6f} us")
    print(f"aic: total={result.aic_time:.6f}, cube={result.aic_cube_time:.6f}, "
          f"mte1={result.aic_mte1_time:.6f}, mte2={result.aic_mte2_time:.6f}, "
          f"fixpipe={result.aic_fixpipe_time:.6f}")
    print(f"aiv: total={result.aiv_time:.6f}, vec={result.aiv_vec_time:.6f}, "
          f"mte2={result.aiv_mte2_time:.6f}, mte3={result.aiv_mte3_time:.6f}")
    print(f"data_transfer: {result.data_transfer}")
    schedule = result.tuning_result.get("schedule", {})
    if schedule.get("subtask_order"):
        print(f"subtask_order: {schedule['subtask_order'][:12]}")
    if result.tuning_result.get("channel_actions"):
        print(f"channel_actions: {result.tuning_result['channel_actions'][:8]}")
    print("trace:")
    for event in result.trace or []:
        print(
            f"  #{event['event_id']} {event['task_id']}/{event['subtask_id']} "
            f"{event['op']} {event['resource']} cv={event['cv_group']} lane={event['lane']} "
            f"{event['start']:.6f}->{event['end']:.6f}"
        )
    print()


def main():
    vec_result = VecAddV2Operator(_op_input()).run()
    matmul_result = MatmulL0V2Operator(_op_input()).run()
    fa_default = _run_fa_mini()
    _print_result("vec_add", vec_result)
    _print_result("matmul_l0", matmul_result)
    _print_result("fa_mini default", fa_default)


if __name__ == "__main__":
    main()
