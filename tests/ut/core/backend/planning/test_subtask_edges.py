from core.frontend.dsl import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.backend.planning.subtask_graph import SubTaskGraph
from core.backend.planning.default_planner import DefaultExecutionPlanner


@T.prim_func
def edge_pipe(A: T.Tensor((128,), "float16")):
    pipe = T.BroadcastPipe(capacity=2, fanout=2, bind="same_cv_group")
    with T.task("producer", grid=(1,), core_type="AIC") as i:
        a_l1 = T.alloc.l1((16,), "float16")
        T.copy(A[i], a_l1)
        T.copy(a_l1, pipe)
        pipe.push(token=i)
    with T.task("consumer", grid=(1, 2), core_type="AIV") as (i, lane):
        token = pipe.pop(token=i, consumer=lane, shape=(16,), dtype="float16", mem_loc="GM")
        out = T.alloc.ub((16,), "float16")
        T.copy(token, out, aiv_lane=lane)


def test_subtask_graph_records_channel_edges():
    func = dsl_to_mir(edge_pipe).funcs[0]
    graph = SubTaskGraph.from_func(func, cv_group_num=1, aiv_lanes_per_group=2)

    assert len(graph.edges) == 2
    assert {edge.dst for edge in graph.edges} == {"consumer(0, 0)", "consumer(0, 1)"}
    assert all(edge.src == "producer(0,)" for edge in graph.edges)
    assert all(edge.channel == "pipe" for edge in graph.edges)
    assert {edge.token for edge in graph.edges} == {0}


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
        pipe.pop(token=i, shape=(16,), dtype="float16", mem_loc="L1")


def test_shape_condition_selects_only_live_channel_producers():
    func = dsl_to_mir(conditional_pair).funcs[0]
    graph = SubTaskGraph.from_func(func, cv_group_num=1)
    assert len(graph.edges) == 2
    assert {edge.src for edge in graph.edges} == {"producer(0,)"}
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
    assert len(plan.ordering.subtask_order) == 4
