"""Workspace capacity and slot lifetime through the operator's normal lowering."""
from dataclasses import replace

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.evaluation.channel_runtime import ChannelRuntime
from core.backend.planning.default_planner import _PlanChannelRuntime
from core.backend.planning.subtask_graph import SubTaskGraph
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from ops.eng.kv_quant_sparse_attn_sharedkv.a5 import EngKvQuantSparseAttnSharedkv
from tests.ut.ops.engineering_model.test_kv_quant_sparse_attn_sharedkv_functional import _input


def workspace_graph(n1, *, compressed, queries=16):
    parts = n1 // 64
    # An odd Split-G target has four complete pairs and one spare core.
    aic_count = 4 * parts + int(parts == 2)
    target = BuiltinHardwareTarget(ArchName.N950PR_9579, aic_core_num=aic_count, aiv_core_num=2 * aic_count)
    overrides = ({"has_cmp": True, "cmp_ratio": 4, "cmp_selected_tokens": 384}
                 if compressed else {})
    op = EngKvQuantSparseAttnSharedkv(_input(target=target, s1=queries, n1=n1, **overrides))
    assert op.tiling.active_cv_groups == 4 * parts
    assert op.tiling.workspace_payload_bytes == 4 * 3 * 128 * 512 * 2
    func = dsl_to_mir(op.operator_dsl, op._dynamic_shape_assign()).funcs[0]
    graph = SubTaskGraph.from_func(func, cv_group_num=aic_count,
                                   aiv_lanes_per_group=2, core_mapping=op.core_mapping)
    # Isolate GM and L1 handoffs from softmax, using the accesses from real tasks.
    load_tasks = [t for t in graph.subtasks if t.task_name == "kvqsa_load_qk"]
    assert load_tasks
    for load in load_tasks:
        assert [access.channel for access in load.pops] == ["kv_workspace"]
        assert [access.channel for access in load.pushes] == ["kv_l1_pipe"]
    channels = {"kv_workspace", "kv_l1_pipe"}
    tasks = {}
    for task in graph.subtasks:
        if task.task_name not in {"kvqsa_dequant_ori", "kvqsa_dequant_cmp", "kvqsa_load_qk", "kvqsa_bmm1", "kvqsa_bmm2"}:
            continue
        q, gp, kb = task.index[:3]
        if task.task_name == "kvqsa_dequant_cmp":
            kb += op.tiling.ori_tiles
        ordinal = (q // 4) * op.tiling.total_tiles + kb
        assert task.cv_group == (q % 4) * parts + gp
        stage = "dequant" if task.core_type == "AIV" else task.task_name
        tasks.setdefault((q % 4, ordinal, stage), []).append(replace(
            task,
            pushes=[a for a in task.pushes if a.channel in channels],
            pops=[a for a in task.pops if a.channel in channels],
        ))
    return graph, tasks


@pytest.mark.parametrize("n1", [64, 128])
def test_one_query_per_workspace_group_reserves_the_slot_for_the_first_kv_tile(n1):
    graph, tasks = workspace_graph(n1, compressed=True, queries=4)
    runtime = ChannelRuntime(graph)
    assert all(runtime.can_run(t) for t in tasks[0, 0, "dequant"] + tasks[0, 1, "dequant"])
    assert all(not runtime.can_run(t) for t in tasks[0, 3, "dequant"])


@pytest.mark.parametrize("runtime_cls", [_PlanChannelRuntime, ChannelRuntime])
@pytest.mark.parametrize("n1", [64, 128])
@pytest.mark.parametrize("compressed", [False, True], ids=["query_reuse", "multi_tile"])
def test_workspace_groups_have_independent_three_stage_capacity(runtime_cls, n1, compressed):
    graph, tasks = workspace_graph(n1, compressed=compressed)
    runtime = runtime_cls(graph)

    def run(batch):
        for task in batch:
            assert runtime.can_run(task), task.id
            runtime.commit(task)

    # Token order does not reserve slot 0. Reversing the arrival order gives
    # ordinal 3 the slot until every LoadQK reader of that token finishes.
    run(tasks[0, 3, "dequant"])
    assert all(not runtime.can_run(t) for t in tasks[0, 0, "dequant"])
    loaders = tasks[0, 3, "kvqsa_load_qk"]
    run(loaders[:-1])
    assert all(not runtime.can_run(t) for t in tasks[0, 0, "dequant"])
    run(loaders[-1:])
    assert all(runtime.can_run(t) for t in tasks[0, 0, "dequant"])

    runtime = runtime_cls(graph)
    # Group 0 cannot borrow capacity even when the other groups are empty.
    for group in range(4):
        for ordinal in range(3):
            run(tasks[group, ordinal, "dequant"])
        assert all(not runtime.can_run(t) for t in tasks[group, 3, "dequant"])

    # Loading stage 1 frees only that GM slot. Loading stage 0 on every
    # participating AIC frees it without running either BMM.
    run(tasks[0, 1, "kvqsa_load_qk"])
    writers = tasks[0, 3, "dequant"]
    assert all(not runtime.can_run(t) for t in writers)
    loaders = tasks[0, 0, "kvqsa_load_qk"]
    assert len(loaders) == n1 // 64
    run(loaders[:-1])
    assert all(not runtime.can_run(t) for t in writers)
    run(loaders[-1:])
    run(writers)
    assert all(not runtime.can_run(t) for t in tasks[1, 3, "dequant"])

    # L1 stage 0 is still occupied even after both BMMs release stage 1.
    run(tasks[0, 1, "kvqsa_bmm1"])
    run(tasks[0, 1, "kvqsa_bmm2"])
    next_loads = {t.cv_group: t for t in tasks[0, 3, "kvqsa_load_qk"]}
    run(tasks[0, 0, "kvqsa_bmm1"])
    assert all(not runtime.can_run(t) for t in next_loads.values())
    for reader in tasks[0, 0, "kvqsa_bmm2"]:
        run([reader])
        run([next_loads.pop(reader.cv_group)])
        assert all(not runtime.can_run(t) for t in next_loads.values())
    assert not next_loads
