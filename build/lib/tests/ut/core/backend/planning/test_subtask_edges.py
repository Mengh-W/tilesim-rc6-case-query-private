from textwrap import indent

import pytest

from core.frontend.dsl import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.core import IfOp
from core.frontend.ir.mir.verifier import verify_module
from core.backend.planning.subtask_graph import SubTaskGraph
from core.backend.planning.default_planner import DefaultExecutionPlanner, _PlanChannelRuntime
from core.backend.evaluation.channel_runtime import ChannelRuntime
from core.backend.evaluation.evaluator import EventEvaluator


@T.prim_func
def edge_pipe(A: T.Tensor((128,), "float16")):
    pipe = T.BroadcastPipe(shape=(16,), capacity=2, fanout=2, bind="same_cv_group")
    with T.task("producer", grid=(1,), core_type="AIC") as i:
        a_l1 = T.alloc.l1((16,), "float16")
        T.copy(A[i], a_l1)
        for k in T.serial(2):
            T.copy(a_l1[k * 8:k * 8 + 8], pipe[k * 8:k * 8 + 8])
        pipe.push(token=i)
    with T.task("consumer", grid=(1, 2), core_type="AIV") as (i, lane):
        pipe.pop(token=i, consumer=lane)
        out = T.alloc.ub((16,), "float16")
        for k in T.serial(2):
            T.copy(pipe[k * 8:k * 8 + 8], out[k * 8:k * 8 + 8], aiv_lane=lane)


def test_subtask_graph_records_channel_edges():
    func = dsl_to_mir(edge_pipe).funcs[0]
    graph = SubTaskGraph.from_func(func, cv_group_num=1, aiv_lanes_per_group=2)

    assert len(graph.edges) == 2
    assert {edge.dst for edge in graph.edges} == {"consumer(0, 0)", "consumer(0, 1)"}
    assert all(edge.src == "producer(0,)" for edge in graph.edges)
    assert all(edge.channel == "pipe" for edge in graph.edges)
    assert {edge.token for edge in graph.edges} == {0}


@pytest.mark.parametrize("pipe, peer, extent, body", [
    ("BroadcastPipe()", "push(0, fanout=1)", 0, "handoff.pop(0, consumer=0)"),
    ("QueuePipe()", "pop(0)", 2, "handoff.push(0)"),
    ("QueuePipe(fixed_slots=True)", "push(0, slot=0)", 2, "if tile != 0:\n    handoff.pop(0)"),
    ("BroadcastPipe(fixed_slots=True)", "pop(0, consumer=0)", 2,
     "for j in T.serial(2):\n    handoff.push(0, slot=0, fanout=1)"),
], ids=["empty-loop-pop", "two-iteration-push", "inactive-if-pop", "nested-for-push"])
def test_pipe_rejects_channel_access_inside_a_loop(monkeypatch, pipe, peer, extent, body):
    source = f"""
def kernel():
    handoff = T.{pipe}
    with T.task("peer", grid=(1,), core_type="AIV") as tile:
        handoff.{peer}
    with T.task("transfer", grid=(1,), core_type="AIV") as tile:
        for k in T.serial({extent}):
{indent(body, "            ")}
"""
    monkeypatch.setattr("core.frontend.dsl.ast_to_mir.inspect.getsource", lambda _: source)
    module = dsl_to_mir(edge_pipe)
    message = r"task 'transfer'.*op 'ts\.channel_(push|pop)'.*channel 'handoff'.*outside loops"
    with pytest.raises(ValueError, match=message):
        verify_module(module)
    with pytest.raises(ValueError, match=message):
        SubTaskGraph.from_func(module.funcs[0])


def test_chunked_copies_have_one_push_and_one_pop_per_reader():
    func = dsl_to_mir(edge_pipe).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
    evaluator = EventEvaluator(cv_group_num=1, aiv_lanes_per_group=2, execution_plan=plan)
    result = evaluator.run_func(func).operator_result
    assert [a["action"] for a in result.tuning_result["channel_actions"]] == ["push", "pop", "pop"]
    assert [e["task_id"] for e in result.trace if e["op"] == "copy"] == ["producer"] * 3 + ["consumer"] * 4


@pytest.mark.parametrize("reader, error", [
    ("lane", None), ("lane * 0", "distinct consumers"),
    ("lane * 0.0", "integer reader ID"), ("unknown_reader", "integer reader ID"),
])
def test_broadcast_uses_logical_readers_after_task_expansion(monkeypatch, reader, error):
    source = f"""
def kernel():
    p = T.BroadcastPipe(capacity=1, fanout=2, fixed_slots=True)
    with T.task("writer", grid=(2,), core_type="AIC") as tile:
        p.push(token=tile, slot=0)
    with T.task("reader", grid=(2, 2), core_type="AIV") as (tile, lane):
        p.pop(token=tile, consumer={reader})
"""
    monkeypatch.setattr("core.frontend.dsl.ast_to_mir.inspect.getsource", lambda _: source)
    func = dsl_to_mir(edge_pipe).funcs[0]
    if error:
        with pytest.raises(ValueError, match=error):
            SubTaskGraph.from_func(func)
    else:
        graph = SubTaskGraph.from_func(func)
        assert [pop.consumer for t in graph.subtasks for pop in t.pops] == [0, 1, 0, 1]


@T.prim_func
def conditional_pair(A: T.Tensor((16,), "float16")):
    pipe = T.QueuePipe(capacity=2, bind="same_cv_group")
    with T.task("producer", grid=(2,), core_type="AIC") as i:
        if i % 2 == 0:
            value = T.alloc.l1((16,), "float16")
            T.copy(A, value)
            pipe.push(token=i)
            if i + 1 < 2:
                pipe.push(token=i + 1)
        else:
            # Inactive producer branch must not create a duplicate token.
            if i > 2:
                pipe.push(token=i)
    with T.task("consumer", grid=(2,), core_type="AIC") as i:
        pipe.pop(token=i)


def test_shape_condition_selects_only_live_channel_producers():
    func = dsl_to_mir(conditional_pair).funcs[0]
    graph = SubTaskGraph.from_func(func, cv_group_num=1)
    assert len(graph.edges) == 2
    assert {edge.src for edge in graph.edges} == {"producer(0,)"}
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
    assert len(plan.ordering.subtask_order) == 4


FIRST = T.define_symbol(1)


@T.prim_func
def fixed_slot_pipe(A: T.Tensor((16,), "float16")):
    pipe = T.BroadcastPipe("tiles", shape=(16,), dtype="float16", mem_loc="GM",
                           capacity=2, fanout=2, producers=2, fixed_slots=True)
    gate = T.BroadcastPipe(fanout=2)
    with T.task("writer", grid=(2, 2), core_type="AIV") as (tile, lane):
        if tile != FIRST:
            gate.pop(consumer=lane)
        pipe.push(token=tile, slot=0)
    with T.task("gate", grid=(1,), core_type="AIC") as i:
        gate.push()
    with T.task("reader", grid=(2, 2), core_type="AIV") as (tile, lane):
        pipe.pop(token=tile, consumer=lane)


@pytest.mark.parametrize("first, ordered", [(0, False), (1, False), (0, True)])
def test_fixed_slot_accepts_both_producers_and_waits_for_both_readers(first, ordered):
    func = dsl_to_mir(fixed_slot_pipe, {"FIRST": first}).funcs[0]
    func.channels[0].attrs["ordered_tokens"] = ordered
    graph = SubTaskGraph.from_func(func, cv_group_num=1)
    tasks = {task.id: task for task in graph.subtasks}
    first_writers = [tasks[f"writer({first}, {lane})"] for lane in range(2)]
    readers = [tasks[f"reader({first}, {lane})"] for lane in range(2)]
    next_writer = tasks[f"writer({1 - first}, 0)"]
    for runtime in (_PlanChannelRuntime(graph), ChannelRuntime(graph)):
        assert not runtime.can_run(next_writer)
        runtime.commit(first_writers[0])
        runtime.commit(tasks["gate(0,)"])
        assert not runtime.can_run(next_writer)
        assert not runtime.can_run(readers[0])
        assert runtime.can_run(first_writers[1])
        runtime.commit(first_writers[1])
        assert runtime.can_run(readers[0])
        runtime.commit(readers[0])
        assert not runtime.can_run(next_writer)
        runtime.commit(readers[1])
        assert runtime.can_run(next_writer)

    planner = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2,
                                      task_priority={"writer": 0, "gate": 1, "reader": 2})
    plan = planner.build_func(func)
    order = plan.ordering.subtask_order
    assert list(order[:2]) == [task.id for task in first_writers]
    assert all(order.index(task.id) < order.index(next_writer.id) for task in readers)
    evaluated = EventEvaluator(cv_group_num=1, aiv_lanes_per_group=2, execution_plan=plan).run_func(func)
    assert evaluated.subtask_order == list(order)


@T.prim_func
def ordered_slot_pipe():
    p = T.QueuePipe(capacity=2, fixed_slots=True, ordered_tokens=True)
    gate = T.QueuePipe()
    with T.task("writer", grid=(4,), core_type="AIC") as t:
        if t != 1:
            if t == 0:
                gate.pop()
            p.push(token=t * 4 + 1, slot=t % 2)
    with T.task("gate", grid=(1,), core_type="AIC") as i:
        gate.push()
    with T.task("reader", grid=(4,), core_type="AIC") as t:
        if t != 1:
            p.pop(token=t * 4 + 1)


def test_ordered_slot_waits_for_smaller_token_but_other_slot_can_run():
    func = dsl_to_mir(ordered_slot_pipe).funcs[0]
    planner = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2,
                                      task_priority={"writer": 0, "gate": 1, "reader": 2})
    plan = planner.build_func(func)
    order = plan.ordering.subtask_order
    # Slot 0 reserves token 1 before the already-ready token 9. Slot 1 admits
    # token 13 immediately: the branch that would publish token 5 is inactive.
    assert order.index("writer(3,)") < order.index("gate(0,)") < order.index("writer(0,)")
    assert order.index("reader(0,)") < order.index("writer(2,)")
    evaluated = EventEvaluator(cv_group_num=1, aiv_lanes_per_group=2, execution_plan=plan).run_func(func)
    assert evaluated.subtask_order == list(order)


@pytest.mark.parametrize("expr", ["lane", "missing", -1, True])
def test_fixed_slots_reject_ambiguous_or_invalid_slot(expr):
    func = dsl_to_mir(fixed_slot_pipe, {"FIRST": 0}).funcs[0]
    push = next(op for op in func.body[0].body if getattr(op, "op", None) == "ts.channel_push")
    push.attrs["workspace_slot"] = expr
    with pytest.raises(ValueError, match="slot"):
        SubTaskGraph.from_func(func, cv_group_num=1)


@T.prim_func
def three_stage_pipe():
    p = T.QueuePipe(shape=(32,), dtype="float32", capacity=1, fixed_slots=True)
    # Consumers can appear before their producers in the DSL.
    with T.task("finish", grid=(2,), core_type="AIV") as t:
        p.pop(token=t, stage=2)
    with T.task("seed", grid=(2,), core_type="AIV") as t:
        p.push(token=t, slot=0)
    with T.task("read_qk", grid=(2,), core_type="AIV") as t:
        p.pop(token=t)
    with T.task("write_p", grid=(2,), core_type="AIV") as t:
        p.push(token=t, slot=0, stage=1)
    with T.task("transform_p", grid=(2,), core_type="AIV") as t:
        p.pop(token=t, stage=1)
        p.push(token=t, slot=0, stage=2)


@pytest.mark.parametrize("ordered", [False, True])
def test_same_token_reserves_slot_between_three_publications(ordered):
    func = dsl_to_mir(three_stage_pipe).funcs[0]
    func.channels[0].attrs["ordered_tokens"] = ordered
    graph = SubTaskGraph.from_func(func)
    tasks = {task.id: task for task in graph.subtasks}
    assert {(e.src, e.dst, e.stage) for e in graph.edges if e.token == 0} == {
        ("seed(0,)", "read_qk(0,)", 0),
        ("write_p(0,)", "transform_p(0,)", 1),
        ("transform_p(0,)", "finish(0,)", 2),
    }
    runtime = ChannelRuntime(graph)
    for task, remaining in (("seed", 2), ("read_qk", 2), ("write_p", 1), ("transform_p", 0), ("finish", None)):
        assert runtime.can_run(tasks[f"{task}(0,)"])
        runtime.commit(tasks[f"{task}(0,)"])
        assert runtime.can_run(tasks["write_p(0,)"]) == (task == "read_qk")
        assert runtime.can_run(tasks["seed(1,)"]) == (task == "finish")
        token = runtime.live_tokens.get(("p", 0, 0))
        assert (token.remaining_publications if token is not None else None) == remaining
    assert [(a["stage"], a["released"]) for a in runtime.actions if a["action"] == "pop"] == [
        (0, False), (1, False), (2, True),
    ]


@pytest.mark.parametrize("change, error", [
    ("skip", "next stage"), ("different_slot", "same slot"), ("push_first", "Pop must precede"),
])
def test_invalid_fixed_slot_stage_sequence(change, error):
    func = dsl_to_mir(three_stage_pipe).funcs[0]
    finish, _, _, _, transform = func.body
    if change == "skip":
        finish.body[0].attrs["stage"] = transform.body[-1].attrs["stage"] = 3
    elif change == "different_slot":
        transform.body[-1].attrs["workspace_slot"] = 1
    else:
        transform.body.reverse()
    with pytest.raises(ValueError, match=error):
        SubTaskGraph.from_func(func)


def test_stage_count_uses_only_resolved_active_channel_branches():
    func = dsl_to_mir(three_stage_pipe).funcs[0]
    seed = func.body[1]
    push, = seed.body
    condition = IfOp(condition="t < 2", then_body=[push], else_body=[push])
    seed.body = [condition]
    SubTaskGraph.from_func(func)
    condition.else_body = []
    condition.condition = "unknown_predicate"
    with pytest.raises(ValueError, match="statically resolved channel branches"):
        SubTaskGraph.from_func(func)


@pytest.mark.parametrize("second_writer_tiles,reader_tiles,error", [
    (1, 1, "requires 2 distinct producers"),
    (2, 1, "requires 1 distinct consumers"),
    (2, 3, "requires 1 distinct consumers"),
    (2, 2, None),
])
def test_queue_validates_participants_per_token(monkeypatch, second_writer_tiles, reader_tiles, error):
    source = f"""
def kernel():
    p = T.QueuePipe(capacity=2, producers=2)
    with T.task("first", grid=(1,), core_type="AIC") as i:
        p.push(0)
        p.push(1)
    with T.task("second", grid=({second_writer_tiles},), core_type="AIC") as tile:
        p.push(tile)
    with T.task("reader", grid=({reader_tiles},), core_type="AIV") as tile:
        p.pop(T.min(tile, 1))
"""
    monkeypatch.setattr("core.frontend.dsl.ast_to_mir.inspect.getsource", lambda _: source)
    func = dsl_to_mir(edge_pipe).funcs[0]
    if error:
        with pytest.raises(ValueError, match=rf"Token \('p', 1, 0, 0\) {error}"):
            SubTaskGraph.from_func(func)
    else:
        plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
        result = EventEvaluator(cv_group_num=1, aiv_lanes_per_group=2, execution_plan=plan).run_func(func)
        actions = result.operator_result.tuning_result["channel_actions"]
        assert sorted(a["token"] for a in actions if a["action"] == "pop" and a["released"]) == [0, 1]


@pytest.mark.parametrize("fixed", [False, True])
def test_publication_fanout_releases_tail_after_its_only_reader(monkeypatch, fixed):
    slot = ", slot=0" if fixed else ""
    source = f"""
def kernel():
    p = T.BroadcastPipe(capacity=1, fanout=2, producers=2, fixed_slots={fixed})
    with T.task("writer", grid=(2, 2), core_type="AIV") as (tile, producer):
        if tile == 0 and producer == 0:
            p.push(tile{slot}, fanout=2)
        elif tile == 0:
            p.push(tile{slot})
        else:
            p.push(tile{slot}, fanout=2 - tile)
    with T.task("reader", grid=(2, 2), core_type="AIV") as (tile, lane):
        if tile == 0 or lane == 1:
            p.pop(tile, consumer=lane)
"""
    monkeypatch.setattr("core.frontend.dsl.ast_to_mir.inspect.getsource", lambda _: source)
    module = dsl_to_mir(edge_pipe)
    verify_module(module)
    func = module.funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
    result = EventEvaluator(cv_group_num=1, aiv_lanes_per_group=2, execution_plan=plan).run_func(func)
    actions = result.operator_result.tuning_result["channel_actions"]
    assert [(a["token"], a["fanout"]) for a in actions if a["action"] == "push"] == [
        (0, 2), (0, 2), (1, 1), (1, 1),
    ]
    assert [(a["token"], a["released"]) for a in actions if a["action"] == "pop"] == [
        (0, False), (0, True), (1, True),
    ]


@pytest.mark.parametrize("producers, first, second, readers, reader_id, error", [
    (2, 1, "", 1, "lane", "disagree on fanout"),
    (1, 1, ", fanout=1", 1, "lane", "distinct producers"),
    (2, 1, ", fanout=1", 0, "lane", "distinct consumers"),
    (2, 1, ", fanout=1", 2, "lane", "distinct consumers"),
    (2, 2, ", fanout=2", 2, "0", "distinct consumers"),
])
def test_broadcast_validates_each_publication(monkeypatch, producers, first, second, readers, reader_id, error):
    source = f"""
def kernel():
    p = T.BroadcastPipe(fanout=2, producers={producers})
    with T.task("first", grid=(1,), core_type="AIC") as tile:
        p.push(tile, fanout={first})
    with T.task("second", grid=(1,), core_type="AIC") as tile:
        p.push(tile{second})
    with T.task("reader", grid=({readers},), core_type="AIV") as lane:
        p.pop(0, consumer={reader_id})
"""
    monkeypatch.setattr("core.frontend.dsl.ast_to_mir.inspect.getsource", lambda _: source)
    func = dsl_to_mir(edge_pipe).funcs[0]
    with pytest.raises(ValueError, match=error):
        SubTaskGraph.from_func(func)


@pytest.mark.parametrize("conditional_tile", [0, 1])
def test_fanout_override_requires_only_its_own_readers_to_be_resolved(monkeypatch, conditional_tile):
    source = f"""
def kernel():
    p = T.BroadcastPipe(fanout=2)
    with T.task("writer", grid=(1,), core_type="AIC") as tile:
        p.push(0, fanout=1)
        p.push(1)
    with T.task("reader", grid=(1,), core_type="AIV") as lane:
        p.pop(0, consumer=0)
        if unknown_predicate:
            p.pop({conditional_tile}, consumer=1)
"""
    monkeypatch.setattr("core.frontend.dsl.ast_to_mir.inspect.getsource", lambda _: source)
    func = dsl_to_mir(edge_pipe).funcs[0]
    if conditional_tile == 0:
        with pytest.raises(ValueError, match="fanout.*statically resolved"):
            SubTaskGraph.from_func(func)
    else:
        SubTaskGraph.from_func(func)


def test_broadcast_readers_can_have_different_ids_for_each_token(monkeypatch):
    source = """
def kernel():
    p = T.BroadcastPipe(fanout=2)
    with T.task("writer", grid=(2,), core_type="AIC") as tile:
        p.push(tile)
    with T.task("reader", grid=(2, 2), core_type="AIV") as (tile, lane):
        p.pop(tile, consumer=tile * 2 + lane)
"""
    monkeypatch.setattr("core.frontend.dsl.ast_to_mir.inspect.getsource", lambda _: source)
    module = dsl_to_mir(edge_pipe)
    verify_module(module)
    SubTaskGraph.from_func(module.funcs[0])


@pytest.mark.parametrize("capacity", [1, 2])
def test_subtask_pushes_must_fit_channel_capacity(monkeypatch, capacity):
    source = f"""
def kernel():
    p = T.BroadcastPipe(capacity={capacity}, fanout=2)
    with T.task("writer", grid=(1,), core_type="AIC") as i:
        p.push(0, fanout=1)
        p.push(1, fanout=1)
    with T.task("reader", grid=(2,), core_type="AIV") as i:
        p.pop(i, consumer=0)
"""
    monkeypatch.setattr("core.frontend.dsl.ast_to_mir.inspect.getsource", lambda _: source)
    func = dsl_to_mir(edge_pipe).funcs[0]
    planner = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2)
    if capacity == 1:
        with pytest.raises(ValueError, match=r"writer\(0,\).*2 distinct tokens.*channel 'p'.*capacity 1"):
            planner.build_func(func)
    else:
        plan = planner.build_func(func)
        result = EventEvaluator(cv_group_num=1, aiv_lanes_per_group=2, execution_plan=plan).run_func(func)
        actions = result.operator_result.tuning_result["channel_actions"]
        assert [(a["action"], a["token"]) for a in actions] == [
            ("push", 0), ("push", 1), ("pop", 0), ("pop", 1),
        ]


def test_subtask_can_reuse_capacity_only_after_last_reader(monkeypatch):
    source = """
def kernel():
    p = T.BroadcastPipe(capacity=2, fanout=2)
    with T.task("seed", grid=(1,), core_type="AIC") as i:
        p.push(0)
    with T.task("rotate", grid=(1,), core_type="AIC") as i:
        p.pop(0, consumer=1)
        p.push(1, fanout=1)
        p.push(2, fanout=1)
    with T.task("reader", grid=(1,), core_type="AIV") as i:
        p.pop(0, consumer=0)
    with T.task("drain", grid=(2,), core_type="AIV") as i:
        p.pop(i + 1, consumer=0)
"""
    monkeypatch.setattr("core.frontend.dsl.ast_to_mir.inspect.getsource", lambda _: source)
    func = dsl_to_mir(edge_pipe).funcs[0]
    graph = SubTaskGraph.from_func(func)
    runtime = ChannelRuntime(graph)
    tasks = {task.id: task for task in graph.subtasks}
    runtime.commit(tasks["seed(0,)"])
    rotate = tasks["rotate(0,)"]
    assert runtime.block_reasons(rotate) == [{
        "reason": "channel_capacity_full", "subtask_id": rotate.id, "channel": "p",
        "token": 2, "live": 2, "capacity": 2, "cv_group": 0,
    }]
    runtime.commit(tasks["reader(0,)"])
    assert runtime.can_run(rotate)
    runtime.commit(rotate)
    assert runtime.live_counts[("p", 0)] == 2
