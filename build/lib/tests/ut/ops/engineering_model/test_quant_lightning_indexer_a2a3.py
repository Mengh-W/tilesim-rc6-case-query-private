from __future__ import annotations

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.evaluation import l2_evaluation
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.core import ForOp, IfOp, MirOp, TaskOp
from core.frontend.ir.mir.verifier import verify_module
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.eng.quant_lightning_indexer.a2a3_ascend_c import EngQuantLightningIndexer


def _operator(**overrides):
    data = {
        "b": 1,
        "s1": 4,
        "s2": 512,
        "n1": 64,
        "sparse_count": 32,
        "block_size": 128,
        **overrides,
    }
    return EngQuantLightningIndexer(OperatorInput(
        target=BuiltinHardwareTarget(ArchName.N910B3, aic_core_num=1, aiv_core_num=2),
        input_dict=data,
        param=OperatorExtraParam(),
    ))


def _ops(nodes):
    result = []
    for node in nodes:
        if isinstance(node, MirOp):
            result.append(node)
        elif isinstance(node, TaskOp | ForOp):
            result.extend(_ops(node.body))
        elif isinstance(node, IfOp):
            result.extend(_ops(node.then_body))
            result.extend(_ops(node.else_body))
    return result


def test_arch22_tiling_and_branch_summary():
    op = _operator()
    op._input_check()
    shape = op._shape_values()
    assert shape["layout_query"] == "BSND"
    assert shape["layout_key"] == "BSND"
    assert shape["sparse_mode"] == 3
    assert op.tiling.s1_base == 4
    assert op.tiling.s2_base == 2048
    assert op.tiling.key_tiles == 1
    assert op.branch_summary()["launch_topology"] == "1AIC+2AIV per CV group"
    assert op.branch_summary()["branch_id"] == "arch22_bsnd_bsnd_int8_sparse3_no_ld"
    assert op._dynamic_shape_assign()["CAUSAL"] == 1
    assert all("GatherMask" not in item for item in op.branch_summary()["substitutions"])


def test_dsl_contains_source_stages_and_ascend_c_apis():
    op = _operator()
    module = dsl_to_mir(op.operator_dsl, op._dynamic_shape_assign())
    verify_module(module)
    tasks = module.funcs[0].body
    assert [task.name for task in tasks] == [
        "qli_vec0_weight", "qli_cube_load_inputs", "qli_cube_mm1", "qli_vec1_topk", "qli_vec1_ld",
    ]
    assert [task.attrs["core_type"] for task in tasks] == ["AIV", "AIC", "AIC", "AIV", "AIV"]

    names = {node.op for node in _ops(tasks)}
    assert {
        "ts.data_copy",
        "ts.data_copy_pad",
        "ts.load_data",
        "ts.mmad",
        "ts.fixpipe",
        "ts.mul",
        "ts.cast",
        "ts.brcb",
        "ts.duplicate",
        "ts.adds_scalar",
        "ts.sort32",
        "ts.mrg_sort",
        "ts.gather_mask",
        "ts.sync_all",
        "ts.data_copy_ub2ub",
        "ts.copy",
    } <= names


def test_end_to_end_uses_only_declared_plain_fallbacks():
    result = _operator().run()
    assert result.latency > 0
    assert result.aic_cycles > 0
    assert result.aiv_cycles > 0
    fallbacks = result._diagnostics["costmodel"]["fallbacks"]
    assert {item["tileop"] for item in fallbacks} == {"copy"}
    assert all(item["used_suite"] == "default" for item in fallbacks)


def test_multi_group_multi_tile_workspace_is_pipe_scoped():
    result = EngQuantLightningIndexer(OperatorInput(
        target=BuiltinHardwareTarget(ArchName.N910B3, aic_core_num=2, aiv_core_num=4),
        input_dict={
            "b": 1,
            "s1": 8,
            "s2": 4096,
            "n1": 64,
            "sparse_count": 32,
            "block_size": 128,
        },
        param=OperatorExtraParam(),
    )).run()
    assert result.latency > 0
    assert {item["tileop"] for item in result._diagnostics["costmodel"]["fallbacks"]} == {"copy"}


def test_score_tile_waits_for_both_aiv_readers_before_reusing_its_slot(monkeypatch):
    score_writes = {}
    extract = l2_evaluation.extract_l2_transfers

    def capture(event, *args, **kwargs):
        transfers = extract(event, *args, **kwargs)
        for transfer in transfers:
            if transfer.storage[0] == "qli_mm1_workspace" and transfer.kind == "write":
                score_writes[event.id] = transfer.spans
        return transfers

    monkeypatch.setattr(l2_evaluation, "extract_l2_transfers", capture)
    # Tile 2 is ready to publish alongside tile 0. Give it priority to exercise
    # the score pipe's slot order independently of the default scheduling policy.
    class PreferLaterTile:
        def choose(self, ready):
            return max(ready, key=lambda task: (task.task_name, task.index))

    monkeypatch.setattr(EngQuantLightningIndexer, "scheduling_policy", property(lambda self: PreferLaterTile()))
    op = _operator(s2=6144)
    op.op_input.param.output.retain_debug_timeline = True
    result = op.run()
    actions = [a for a in result.tuning_result["channel_actions"] if a["channel"] == "score_pipe"]
    assert sorted(a["token"] for a in actions if a["action"] == "push") == [0, 1, 2]
    assert [a["token"] for a in actions if a["action"] == "push" and a["token"] % 2 == 0] == [0, 2]
    for tile in range(3):
        assert sorted(a["consumer"] for a in actions if a["token"] == tile and a["action"] == "pop") == [0, 1]

    writes = [e for e in result.trace if e["pipeline_role"] == "cube_mm1_fixpipe_to_workspace"]
    reads = [e for e in result.trace if e["pipeline_role"] == "vec1_score_workspace_to_ub"]
    assert {e["workspace"] for e in writes + reads} == {"qli_mm1_workspace"}
    for tile, slot in enumerate([0, 1, 0]):
        writer = [e for e in writes if e["subtask_id"] == f"qli_cube_mm1(0, 0, 0, {tile})"]
        assert all(e["workspace_slot"] == slot for e in writer)
        # Fixpipe writes each row in 128-element blocks, filling a whole 4 x 2048 FP32 slot.
        block_bytes = 128 * 4
        assert sorted(span for e in writer for span in score_writes[e["event_id"]]) == [
            (start, start + block_bytes) for start in range(0, 4 * 2048 * 4, block_bytes)
        ]

    first_readers = {f"qli_vec1_topk(0, 0, {lane}, 0, 0)" for lane in (0, 1)}
    readers0 = [e for e in reads if e["subtask_id"] in first_readers]
    assert len(readers0) == 4 and {e["lane"] for e in readers0} == {0, 1}
    assert all(e["workspace_slot"] == 0 for e in readers0)
    read_ids = {e["event_id"] for e in readers0}
    for tile in (1, 2):
        writer = (e for e in writes if e["subtask_id"] == f"qli_cube_mm1(0, 0, 0, {tile})")
        first_write = min(writer, key=lambda e: e["start"])
        predecessors = {p["event_id"] for p in first_write["predecessors"] if p["kind"] == "sync"}
        if tile == 1:
            assert read_ids.isdisjoint(predecessors)
        else:
            assert read_ids <= predecessors
            assert max(e["end"] for e in readers0) <= first_write["start"]
    assert result.tuning_result["l2_cache"]["status"] == "modeled"


def test_measured_bsnd_causal_case_enables_cross_core_ld():
    op = EngQuantLightningIndexer(OperatorInput(
        target=BuiltinHardwareTarget(ArchName.N910B3, aic_core_num=20, aiv_core_num=40),
        input_dict={
            "b": 1,
            "s1": 16,
            "s2": 4096,
            "n1": 64,
            "sparse_count": 2048,
            "layout_query": "BSND",
            "layout_key": "BSND",
            "sparse_mode": 3,
        },
        param=OperatorExtraParam(),
    ))
    op._input_check()
    assert op.tiling.active_cv_groups == 8
    assert op.tiling.fragments_per_query_group == 2
    assert op.tiling.key_tiles_per_fragment == 1
    assert op.tiling.needs_ld
    tasks = dsl_to_mir(op.operator_dsl, op._dynamic_shape_assign()).funcs[0].body
    ld_ops = _ops(next(task.body for task in tasks if task.name == "qli_vec1_ld"))
    first, second = [node.attrs["token"] for node in ld_ops if node.op == "ts.channel_pop"]
    merge = next(node for node in ld_ops if node.attrs.get("pipeline_role") == "vec1_ld_merge")
    assert first != second
    assert [value.attrs["token"] for value in merge.inputs[:2]] == [first, second]
    result = op.run()
    assert result.latency > 0


def test_unsupported_sparse_and_metadata_branches_fail_explicitly():
    with pytest.raises(ValueError, match="sparse_mode 0 or 3"):
        _operator(sparse_mode=2)._input_check()
    with pytest.raises(NotImplementedError, match="cross-core LD"):
        _operator(metadata_splits_s2=True)._input_check()
