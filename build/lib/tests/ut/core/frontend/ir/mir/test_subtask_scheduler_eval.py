from core.frontend.dsl import T
from core.backend.planning import CoreBinding, DefaultExecutionPlanner, ExecutionPlan, OrderingPlan, PlacementPlan
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.core import FuncOp, IndexVar, MirOp, TaskOp
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning.subtask_graph import SubTaskGraph


def _plan(func: FuncOp):
    return DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)


def _eval(func: FuncOp, **kwargs):
    return EventEvaluator(
        cv_group_num=1,
        aiv_lanes_per_group=2,
        execution_plan=kwargs.pop("execution_plan", _plan(func)),
        **kwargs,
    ).run_func(func)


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
def symmetric_aic_tiles(A: T.Tensor((1024,), "float16"), B: T.Tensor((1024,), "float16")):
    with T.task("symmetric", grid=(4,), core_type="AIC") as bid:
        tile = T.alloc.l1((128,), "float16")
        T.copy(A[bid], tile)
        T.copy(tile, B[bid])


@T.prim_func
def broadcast_pipe(A: T.Tensor((1024,), "float16")):
    qk_pipe = T.BroadcastPipe(shape=(128,), capacity=2, fanout=2, bind="same_cv_group")
    with T.task("qk", grid=(1,), core_type="AIC") as bid:
        A_L1 = T.alloc.l1((128,), "float16")
        T.copy(A[bid], A_L1)
        T.copy(A_L1, qk_pipe[0:128])
        qk_pipe.push(token=bid)
    with T.task("sfmx", grid=(1, 2), core_type="AIV") as (bid, lane):
        qk_pipe.pop(token=bid, consumer=lane)
        T.compute.broadcast(qk_pipe[0:128], axis=0)


@T.prim_func
def broadcast_pipe_capacity(A: T.Tensor((1024,), "float16")):
    qk_pipe = T.BroadcastPipe(shape=(128,), capacity=1, fanout=2, bind="same_cv_group")
    with T.task("qk", grid=(2,), core_type="AIC") as bid:
        A_L1 = T.alloc.l1((128,), "float16")
        T.copy(A[bid], A_L1)
        T.copy(A_L1, qk_pipe[0:128])
        qk_pipe.push(token=bid)
    with T.task("sfmx", grid=(2, 2), core_type="AIV") as (bid, lane):
        qk_pipe.pop(token=bid, consumer=lane)


@T.prim_func
def join_pipe(A: T.Tensor((1024,), "float16")):
    p_pipe = T.QueuePipe(shape=(128,), capacity=1, producers=2, bind="same_cv_group")
    with T.task("produce", grid=(1, 2), core_type="AIV") as (bid, lane):
        A_UB = T.alloc.ub((128,), "float16")
        T.copy(A[bid], A_UB)
        T.copy(A_UB, p_pipe[0:128])
        p_pipe.push(token=bid)
    with T.task("consume", grid=(1,), core_type="AIC") as bid:
        p_pipe.pop(token=bid)
        A_L1 = T.alloc.l1((128,), "float16")
        T.copy(p_pipe[0:128], A_L1)


@T.prim_func
def dynamic_if_eval(A: T.Tensor((1024,), "float16"), B: T.Tensor((1024,), "float16")):
    with T.task("branch", grid=(2,), core_type="AIV") as bid:
        A_UB = T.alloc.ub((128,), "float16")
        B_UB = T.alloc.ub((128,), "float16")
        if bid == 0:
            T.copy(A[bid], A_UB)
        else:
            T.copy(B[bid], B_UB)


@T.prim_func
def mix_task_explicit_aiv_lane(A: T.Tensor((1024,), "float16"), B: T.Tensor((1024,), "float16")):
    with T.task("mix", grid=(1,), core_type="MIX") as bid:
        A_L1 = T.alloc.l1((128,), "float16")
        T.copy(A[bid], A_L1)
        for lane in T.serial(2):
            A_UB = T.alloc.ub((64,), "float16")
            B_UB = T.alloc.ub((64,), "float16")
            T.copy(B[lane], A_UB, aiv_lane=lane)
            C_UB = T.compute.add(A_UB, B_UB, aiv_lane=lane)
            T.copy(C_UB, B[lane], aiv_lane=lane)


@T.prim_func
def write_read_write(A: T.Tensor((1024,), "float16")):
    pipe = T.QueuePipe(capacity=1, bind="same_cv_group")
    read_done = T.QueuePipe(capacity=1, bind="same_cv_group")
    with T.task("c1", grid=(1,), core_type="AIC") as bid:
        A_L1 = T.alloc.l1((128,), "float16")
        T.copy(A[bid], A_L1)
        pipe.push(token=bid)
    with T.task("v1", grid=(1, 1), core_type="AIV") as (bid, lane):
        pipe.pop(token=bid)
        A_UB = T.alloc.ub((128,), "float16")
        T.copy(A[bid], A_UB)
        read_done.push(token=bid)
    with T.task("c2", grid=(1,), core_type="AIC") as bid:
        read_done.pop(token=bid)
        A_L1 = T.alloc.l1((128,), "float16")
        T.copy(A_L1, A[bid])


@T.prim_func
def barrier_between_copies(A: T.Tensor((1024,), "float16"), B: T.Tensor((1024,), "float16")):
    with T.task("sync_task", grid=(1,), core_type="AIV") as bid:
        A_UB = T.alloc.ub((128,), "float16")
        T.copy(A[bid], A_UB)
        T.sync.barrier_all()
        T.copy(A_UB, B[bid])


def test_broadcast_pipe_push_once_unblocks_two_aiv_pops_in_same_cv_group():
    func = dsl_to_mir(broadcast_pipe).funcs[0]
    graph = SubTaskGraph.from_func(func, cv_group_num=1, aiv_lanes_per_group=2)

    qk = [subtask for subtask in graph.subtasks if subtask.task_name == "qk"]
    sfmx = [subtask for subtask in graph.subtasks if subtask.task_name == "sfmx"]

    assert len(qk) == 1
    assert len(sfmx) == 2
    assert {subtask.lane for subtask in sfmx} == {0, 1}
    assert graph.dependencies[sfmx[0].id] == {qk[0].id}
    assert graph.dependencies[sfmx[1].id] == {qk[0].id}


def test_event_evaluator_returns_operator_result_and_aiv_trace():
    func = dsl_to_mir(vec_add).funcs[0]
    result = _eval(func).operator_result

    assert result.latency > 0
    assert result.aiv_time > 0
    assert any(event["resource"] == "vec" for event in result.trace)
    assert {event["lane"] for event in result.trace if event["lane"] is not None} == {0, 1}
    assert all("resource_id" in event for event in result.trace)
    assert all("duration_model_key" in event for event in result.trace)
    assert any(event["unit_latency"] for event in result.trace)
    assert all("data_transfer" in event for event in result.trace)
    assert all("small_pkt_transfer" in event for event in result.trace)
    assert result.tuning_result["event_summary"]["event_count"] == len(result.trace)
    assert result.tuning_result["event_summary"]["op_counts"]["copy"] == 6
    assert result.tuning_result["event_summary"]["op_durations"]["copy"] > 0
    assert result.tuning_result["event_summary"]["resource_event_counts"]
    assert result.resource_busy_time
    assert result.pipe_utilization
    assert result.aiv_time > 0
    assert "by_op" in result.tuning_result["data_transfer_summary"]


def test_event_evaluator_resets_runtime_state_between_runs():
    func = dsl_to_mir(vec_add).funcs[0]
    evaluator = EventEvaluator(cv_group_num=1, aiv_lanes_per_group=2, execution_plan=_plan(func))

    first = evaluator.run_func(func)
    second = evaluator.run_func(func)

    assert first.subtask_order == second.subtask_order
    assert [event.id for event in first.events] == [event.id for event in second.events]
    assert len(first.events) == len(second.events)
    assert first.operator_result.latency == second.operator_result.latency


def test_fast_mode_shares_profile_by_invariant_task():
    func = dsl_to_mir(symmetric_aic_tiles).funcs[0]
    plan = _plan(func)
    result = EventEvaluator(
        cv_group_num=1,
        aiv_lanes_per_group=2,
        execution_plan=plan,
        fast_mode=True,
        retain_trace=False,
        collect_debug_timeline=False,
    ).run_func(func)

    fast_mode = result.operator_result._diagnostics["fast_mode"]
    assert fast_mode["subtask_profile_cache_size"] == 1
    assert fast_mode["subtask_profile_replay_count"] == 3


def test_exact_mode_shares_invariant_subtask_topology():
    func = dsl_to_mir(symmetric_aic_tiles).funcs[0]
    plan = _plan(func)
    evaluator = EventEvaluator(
        cv_group_num=1,
        aiv_lanes_per_group=2,
        execution_plan=plan,
        retain_events=True,
    )
    result = evaluator.run_func(func)

    assert result.operator_result.latency > 0
    assert len(evaluator._subtask_topologies) == 1
    topology = next(iter(evaluator._subtask_topologies.values()))
    assert any(topology.predecessors)


def test_broadcast_capacity_blocks_next_producer_until_fanout_consumed():
    func = dsl_to_mir(broadcast_pipe_capacity).funcs[0]
    result = _eval(func)

    assert result.subtask_order[:4] == [
        "qk(0,)",
        "sfmx(0, 0)",
        "sfmx(0, 1)",
        "qk(1,)",
    ]


def test_join_pipe_waits_for_two_producers_before_consumer_runs():
    func = dsl_to_mir(join_pipe).funcs[0]
    result = _eval(func)

    assert result.subtask_order[:3] == ["produce(0, 0)", "produce(0, 1)", "consume(0,)"]
    p_pushes = [
        action for action in result.operator_result.tuning_result["channel_actions"]
        if action["action"] == "push" and action["channel"] == "p_pipe"
    ]
    assert [action["producer_count"] for action in p_pushes] == [1, 2]


def test_event_evaluator_evaluates_dynamic_if_per_subtask_index():
    func = dsl_to_mir(dynamic_if_eval).funcs[0]
    # retain_events=True: the assertions below inspect full Event objects
    # (result.events is empty by default — F4 incremental aggregation).
    result = _eval(func, retain_events=True)

    reads_by_subtask = {
        event.subtask_id: event.reads[0].base
        for event in result.events
        if event.op_code.value == "copy"
    }
    assert reads_by_subtask["branch(0,)"] == "A"
    assert reads_by_subtask["branch(1,)"] == "B"


def test_mix_task_explicit_aiv_lane_splits_aiv_resources_and_ub_aliases():
    func = dsl_to_mir(mix_task_explicit_aiv_lane).funcs[0]
    result = _eval(func).operator_result

    aiv_events = [event for event in result.trace if event["resource"] in {"aiv_mte2", "aiv_mte3", "vec"}]

    assert {event["resource_id"] for event in aiv_events} == {
        "aiv_mte2:cv0:lane0",
        "aiv_mte2:cv0:lane1",
        "aiv_mte3:cv0:lane0",
        "aiv_mte3:cv0:lane1",
        "vec:cv0:lane0",
        "vec:cv0:lane1",
    }
    assert all(event["lane"] in {0, 1} for event in aiv_events)


def test_event_evaluator_replays_concrete_execution_plan():
    func = dsl_to_mir(vec_add).funcs[0]
    execution_plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)

    result = EventEvaluator(
        cv_group_num=1,
        aiv_lanes_per_group=2,
        execution_plan=execution_plan,
    ).run_func(func)

    assert result.subtask_order == list(execution_plan.ordering.subtask_order)
    assert result.operator_result.latency > 0
    assert result.operator_result.tuning_result["schedule"]["policy"] == "LexicographicPolicy"
    assert result.operator_result.tuning_result["schedule"]["core_mapping"] == "round_robin"


def test_event_evaluator_rejects_execution_plan_violating_region_hazard():
    func = dsl_to_mir(write_read_write).funcs[0]
    valid_plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
    invalid_plan = ExecutionPlan(
        placement=PlacementPlan(bindings={
            subtask_id: CoreBinding(cv_group=0, lane=0 if subtask_id.startswith("v1") else None)
            for subtask_id in valid_plan.placement.bindings
        }),
        ordering=OrderingPlan(subtask_order=("c1(0,)", "c2(0,)", "v1(0, 0)")),
    )

    try:
        EventEvaluator(cv_group_num=1, aiv_lanes_per_group=2, execution_plan=invalid_plan).run_func(func)
    except RuntimeError as err:
        assert "InvalidExecutionPlan" in str(err)
        assert "v1(0, 0)" in str(err)
    else:
        raise AssertionError("expected invalid execution plan to be rejected")


def test_barrier_all_creates_sync_predecessor_for_following_ops():
    func = dsl_to_mir(barrier_between_copies).funcs[0]
    result = _eval(func).operator_result

    barrier = next(event for event in result.trace if event["op"] == "barrier")
    after_barrier = [event for event in result.trace if event["event_id"] > barrier["event_id"] and event["op"] == "copy"]

    assert barrier["duration"] == 0
    assert after_barrier
    assert any(
        pred["event_id"] == barrier["event_id"] and pred["kind"] == "sync"
        for pred in after_barrier[0]["predecessors"]
    )


def test_set_wait_flag_creates_sync_predecessor():
    func = FuncOp(
        name="flag_func",
        body=[
            TaskOp(
                name="flag_task",
                indices=[IndexVar("i")],
                ranges=[1],
                attrs={"core_type": "AIV"},
                body=[
                    MirOp("ts.set_flag", attrs={"flag_id": "flag0"}),
                    MirOp("ts.wait_flag", attrs={"flag_id": "flag0"}),
                ],
            )
        ],
    )
    result = _eval(func).operator_result
    set_event = next(event for event in result.trace if event["op"] == "set_flag")
    wait_event = next(event for event in result.trace if event["op"] == "wait_flag")

    assert wait_event["duration"] == 0
    assert any(
        pred["event_id"] == set_event["event_id"] and pred["kind"] == "sync"
        for pred in wait_event["predecessors"]
    )


def test_events_record_active_cores_from_concrete_placement():
    func = dsl_to_mir(vec_add).funcs[0]
    result = EventEvaluator(
        cv_group_num=1,
        aiv_lanes_per_group=2,
        retain_events=True,
        execution_plan=_plan(func),
    ).run_func(func)

    assert result.events
    assert all(event.attrs["active_aiv_core_count"] == 2 for event in result.events)
    assert all(event.attrs["active_aic_core_count"] == 1 for event in result.events)
