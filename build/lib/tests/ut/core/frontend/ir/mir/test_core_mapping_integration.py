from core.backend.planning import DefaultExecutionPlanner, by_index
from core.frontend.dsl import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning.subtask_graph import SubTaskGraph


@T.prim_func
def aiv_grid(A: T.Tensor((1024,), "float16"), B: T.Tensor((1024,), "float16")):
    with T.task("vwork", grid=(2, 2), core_type="AIV") as (i, lane):
        A_UB = T.alloc.ub((128,), "float16")
        T.copy(A[i * 2 + lane], A_UB)
        B_UB = T.compute.add(A_UB, A_UB)
        T.copy(B_UB, B[i * 2 + lane])


@T.prim_func
def aic_grid(A: T.Tensor((1024,), "float16")):
    with T.task("cwork", grid=(2, 2), core_type="AIC") as (i, j):
        A_L1 = T.alloc.l1((128,), "float16")
        T.copy(A[i + j], A_L1)


def test_subtask_graph_accepts_custom_core_mapping():
    func = dsl_to_mir(aic_grid).funcs[0]
    graph = SubTaskGraph.from_func(
        func,
        cv_group_num=4,
        aiv_lanes_per_group=2,
        core_mapping=by_index(lambda i, j: i + 2 * j, name="ij_core"),
    )

    binding_by_index = {subtask.index: subtask.cv_group for subtask in graph.subtasks}

    assert binding_by_index[(0, 0)] == 0
    assert binding_by_index[(1, 0)] == 1
    assert binding_by_index[(0, 1)] == 2
    assert binding_by_index[(1, 1)] == 3


def test_event_evaluator_core_mapping_changes_resource_serialization():
    func = dsl_to_mir(aiv_grid).funcs[0]
    default_plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
    same_lane_mapping = by_index(lambda i, lane: 0, name="same_lane")
    same_lane_plan = DefaultExecutionPlanner(
        cv_group_num=1,
        aiv_lanes_per_group=2,
        core_mapping=same_lane_mapping,
    ).build_func(func)

    default_result = EventEvaluator(
        cv_group_num=1,
        aiv_lanes_per_group=2,
        execution_plan=default_plan,
    ).run_func(func).operator_result
    same_lane_result = EventEvaluator(
        cv_group_num=1,
        aiv_lanes_per_group=2,
        execution_plan=same_lane_plan,
    ).run_func(func).operator_result

    default_lanes = {event["lane"] for event in default_result.trace if event["lane"] is not None}
    same_lanes = {event["lane"] for event in same_lane_result.trace if event["lane"] is not None}

    assert default_lanes == {0, 1}
    assert same_lanes == {0}
    assert same_lane_result.latency > default_result.latency
    assert same_lane_result.tuning_result["schedule"]["core_mapping"] == "same_lane"
