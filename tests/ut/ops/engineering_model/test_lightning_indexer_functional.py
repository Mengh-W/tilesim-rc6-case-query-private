# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

import copy
import importlib.util
import json

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.tile_op_costmodel.entity import TileOpLatency
from core.common.entity import BackendType, CoreUnit, DType, OpType
from core.common.op_registry import op_registry
from core.common.trace_export import write_chrome_trace
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.backend.planning.subtask_graph import SubTaskGraph
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.eng.lightning_indexer.a5 import (
    EngLightningIndexer,
    LightningIndexerExtraParam,
    lightning_indexer,
    lightning_indexer_empty,
)
from ops.eng.lightning_indexer.a5.tiling import replay_a5_tiling


TARGET = BuiltinHardwareTarget(ArchName.N950PR_9599)


def _base_dict() -> dict:
    return {
        "query_shape": [1, 4, 8, 128],
        "key_shape": [1, 128, 1, 128],
        "weights_shape": [1, 4, 8],
        "indices_shape": [1, 4, 1, 16],
        "dtype": "FP16",
        "sparse_count": 16,
    }


def _operator(data: dict | None = None, *, aic_cores: int = 32, aiv_cores: int = 64) -> EngLightningIndexer:
    return EngLightningIndexer(
        OperatorInput(
            target=BuiltinHardwareTarget(
                TARGET.arch,
                aic_core_num=aic_cores,
                aiv_core_num=aiv_cores,
            ),
            input_dict=data or _base_dict(),
            param=OperatorExtraParam(),
        )
    )


@pytest.fixture
def vf_cost_stub(monkeypatch):
    """Deterministic adapter stub; the real package has a separate smoke test."""
    import core.backend.evaluation.duration_provider as cost_model

    def predict(segment, arc_config, **_kwargs):
        cycles = 7
        latency = cycles / arc_config.clock_freq
        return TileOpLatency(
            latency=latency,
            cycles=cycles,
            unit_latency={CoreUnit.VEC: latency},
        )

    monkeypatch.setattr(cost_model, "predict_vf_latency_from_ir", predict)


def _walk_nodes(nodes):
    for node in nodes:
        yield node
        for attr in ("body", "then_body", "else_body"):
            child = getattr(node, attr, None)
            if child:
                yield from _walk_nodes(child)


def _vf_ops(module):
    return [
        node for node in _walk_nodes(module.funcs[0].body)
        if getattr(node, "op", None) == "ts.vf"
    ]


def _vf_nodes(nodes):
    for node in nodes:
        yield node
        if isinstance(node, VfLoopOp):
            yield from _vf_nodes(node.body)


def test_a5_tiling_replays_s1_split_m_trunks_and_workspace():
    small = replay_a5_tiling(batch=1, q_seq=4, key_seq=128, heads=64, sparse_count=16, cube_core_num=32, vec_core_num=64)
    mid = replay_a5_tiling(batch=1, q_seq=4, key_seq=8192, heads=8, sparse_count=6144, cube_core_num=32, vec_core_num=64)
    large = replay_a5_tiling(batch=1, q_seq=4, key_seq=8192, heads=8, sparse_count=8192, cube_core_num=32, vec_core_num=64)

    assert (small.s1_base, small.m_base, small.split_m, small.trunk_len) == (4, 256, True, 8192)
    assert (mid.s1_base, mid.trunk_len, mid.sparse_count_align) == (2, 4096, 6144)
    assert (large.s1_base, large.trunk_len, large.sparse_count_align) == (2, 2048, 8192)
    assert small.launch_cv_groups == 32 and small.launch_aiv_lanes == 64
    assert small.workspace_payload_bytes == 4 * 128 * 4 * 32


def test_explicit_core_counts_drive_lightning_tiling_and_topology():
    op = _operator(aic_cores=40, aiv_cores=96)
    op._input_check()

    tiling = op.tiling
    summary = op.branch_summary()

    assert tiling.launch_cv_groups == 40
    assert tiling.launch_aiv_lanes == 96
    assert tiling.workspace_payload_bytes == 4 * 128 * 4 * 40
    assert summary["launch_topology"] == "40C96V (96/40 V/C)"


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        (_base_dict(), {"B": 1, "Q_SEQ": 4, "K_SEQ": 128, "IS_PAGE": 0, "CAUSAL": 0, "RETURN_VALUES": 0}),
        ({
            "query_shape": [8, 8, 128], "key_shape": [256, 1, 128], "weights_shape": [8, 8],
            "indices_shape": [8, 1, 16], "values_shape": [8, 1, 16], "dtype": "BF16",
            "layout_query": "TND", "layout_key": "TND", "actual_seq_lengths_query": [4, 8],
            "actual_seq_lengths_key": [128, 256], "sparse_count": 16, "sparse_mode": 3,
            "return_values": True,
        }, {"B": 2, "Q_SEQ": 4, "K_SEQ": 128, "IS_PAGE": 0, "CAUSAL": 1, "RETURN_VALUES": 1}),
        ({
            "query_shape": [2, 4, 8, 128], "key_shape": [16, 16, 1, 128],
            "weights_shape": [2, 4, 8], "indices_shape": [2, 4, 1, 16], "dtype": "FP16",
            "layout_key": "PA_BSND", "actual_seq_lengths_key": [128, 64],
            "block_table_shape": [2, 8], "sparse_count": 16,
        }, {"B": 2, "Q_SEQ": 4, "K_SEQ": 128, "IS_PAGE": 1, "BLOCK_SIZE": 16}),
        ({
            "query_shape": [8, 8, 128], "key_shape": [16, 16, 1, 128], "weights_shape": [8, 8],
            "indices_shape": [8, 1, 16], "dtype": "BF16", "layout_query": "TND",
            "layout_key": "PA_BSND", "actual_seq_lengths_query": [4, 8],
            "actual_seq_lengths_key": [64, 128], "block_table_shape": [2, 8],
            "sparse_count": 16, "sparse_mode": 3,
        }, {"B": 2, "Q_SEQ": 4, "K_SEQ": 128, "IS_PAGE": 1, "CAUSAL": 1}),
    ],
)
def test_reachable_layout_dtype_mode_matrix_assigns_expected_symbols(case, expected):
    op = _operator(case)
    op._input_check()
    symbols = op._dynamic_shape_assign()
    for key, value in expected.items():
        assert symbols[key] == value


def test_formal_tnd_api_uses_metadata_prefix_lengths():
    param = LightningIndexerExtraParam(
        layout_query="TND",
        layout_key="TND",
        sparse_count=16,
        return_values=True,
        actual_seq_lengths_query=[4, 8],
        actual_seq_lengths_key=[128, 256],
    )
    op = EngLightningIndexer(
        OperatorInput(
            target=BuiltinHardwareTarget(
                TARGET.arch, aic_core_num=32, aiv_core_num=64
            ),
            input_shapes=[[8, 8, 128], [256, 1, 128], [8, 8], [2], [2], []],
            output_shapes=[[8, 1, 16], [8, 1, 16]],
            input_dtypes=[DType.BF16, DType.BF16, DType.BF16, DType.INT32, DType.INT32, DType.UNDEFINED],
            output_dtypes=[DType.INT32, DType.BF16],
            param=param,
        )
    )

    op._input_check()
    symbols = op._dynamic_shape_assign()
    assert (symbols["B"], symbols["Q_SEQ"], symbols["K_SEQ"]) == (2, 4, 128)
    assert symbols["Q_TYPE"] is DType.BF16
    assert op.branch_summary()["runtime_length_model"].startswith("exact for uniform")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"layout_query": "BNSD"}, "layout_query"),
        ({"layout_key": "TND"}, "layouts must match"),
        ({"query_dtype": "FP32", "key_dtype": "FP32", "weights_dtype": "FP32"}, "FP16 or BF16"),
        ({"weights_dtype": "FP32"}, "same dtype"),
        ({"query_shape": [1, 4, 7, 128], "weights_shape": [1, 4, 7]}, "head count"),
        ({"key_shape": [1, 128, 2, 128]}, "key head count 1"),
        ({"query_shape": [1, 4, 8, 64], "key_shape": [1, 128, 1, 64]}, "dimension 128"),
        ({"sparse_count": 2049}, "sparse_count"),
        ({"sparse_mode": 2}, "sparse_mode"),
        ({"pre_tokens": 0}, "INT64_MAX"),
        ({"block_table_shape": [1, 8]}, "only reachable for PA_BSND"),
    ],
)
def test_rejected_a5_contract(change, message):
    case = copy.deepcopy(_base_dict())
    case.update(change)
    with pytest.raises(ValueError, match=message):
        _operator(case)._input_check()


def test_page_attention_rejects_values_and_invalid_block_size():
    page = {
        "query_shape": [1, 4, 8, 128], "key_shape": [8, 16, 1, 128],
        "weights_shape": [1, 4, 8], "indices_shape": [1, 4, 1, 16],
        "dtype": "FP16", "layout_key": "PA_BSND", "actual_seq_lengths_key": [128],
        "block_table_shape": [1, 8], "sparse_count": 16, "return_values": True,
    }
    with pytest.raises(ValueError, match="return_values"):
        _operator(page)._input_check()
    page["return_values"] = False
    page["key_shape"] = [8, 15, 1, 128]
    with pytest.raises(ValueError, match="block_size"):
        _operator(page)._input_check()


def test_mir_preserves_pipeline_vf_ids_and_placeholder_provenance():
    op = _operator()
    module = dsl_to_mir(lightning_indexer, op._dynamic_shape_assign())
    vf_ops = _vf_ops(module)
    vf_ids = {node.attrs["_vf_config"]["vf_id"] for node in vf_ops}
    assert {
        "MulWeightAndReduceSum", "HistogramsFirstVFImpl", "FindFirstTargetBinVFImpl",
        "HistogramsSecondVFImpl", "FindSecondTargetBinVFImpl", "HistogramsThirdVFImpl",
        "FindThirdTargetBinVFImpl", "HistogramsLastVFImpl", "FindKthVFImpl",
        "FindIdxGTOutputVFImpl", "FindIdxEQOutputVFImpl", "NoRadixSequentialIndices",
        "FindRealIndexVFImpl", "FindValueOutputVFImpl", "UIntToFloatReturnValue",
    } <= vf_ids
    placeholders = []
    for op_node in vf_ops:
        placeholders.extend(
            node for node in _vf_nodes(op_node.attrs["_vf_root"].body)
            if isinstance(node, VfInstOp) and node.inst.is_placeholder
        )
    assert placeholders
    assert all({"source_op", "source_api", "reason"} <= set(node.config or {}) for node in placeholders)


@pytest.mark.parametrize('dtype,cast_in,cast_out,invalid', [
    ('FP16', 'VCVT_F16_TO_F32', 'VCVT_F32_TO_F16', 0xfc00),
    ('BF16', 'VCVT_BF16_TO_F32', 'VCVT_F32_TO_BF16', 0xff80),
])
def test_public_dtype_selects_weight_cast_return_cast_and_invalid_bits(dtype, cast_in, cast_out, invalid):
    # Exercise public inputs through the real DType-valued shape assignments.
    # A numerical AST harness using strings cannot catch enum/string branches.
    op = _operator({**_base_dict(), 'dtype': dtype, 'return_values': True})
    params = op._dynamic_shape_assign()
    assert isinstance(params['W_TYPE'], DType)
    module = dsl_to_mir(lightning_indexer, params)
    vfs = {n.attrs['_vf_config']['vf_id']: list(_vf_nodes(n.attrs['_vf_root'].body))
           for n in _vf_ops(module)}
    def casts(name):
        return [n.inst.name for n in vfs[name]
                if isinstance(n, VfInstOp) and n.inst.name.startswith('VCVT')]
    assert casts('MulWeightAndReduceSum') == [cast_in]
    assert casts('UIntToFloatReturnValue') == [cast_out, cast_out]
    for name in ('PadInvalidValuesHead', 'PadInvalidValuesRest'):
        dup = next(n for n in vfs[name] if isinstance(n, VfInstOp) and n.inst.name == 'VDUP')
        assert dup.config['scalar'] == invalid
    empty = dsl_to_mir(lightning_indexer_empty, params)
    vf = next(n for n in _vf_ops(empty) if n.attrs['_vf_config']['vf_id'] == 'InitInvalidValues')
    dup = next(n for n in _vf_nodes(vf.attrs['_vf_root'].body)
               if isinstance(n, VfInstOp) and n.inst.name == 'VDUP')
    assert dup.config['scalar'] == invalid


def test_subtask_graph_splits_process_vec1_from_per_row_process_topk():
    op = _operator()
    module = dsl_to_mir(lightning_indexer, op._dynamic_shape_assign())
    tasks = {node.name: node for node in module.funcs[0].body}
    cube_score_accesses = [
        node
        for node in tasks["li_cube"].body
        if getattr(node, "attrs", {}).get("channel") == "score_pipe"
    ]
    reduce_score_accesses = [
        node
        for node in tasks["li_vector_reduce"].body
        if getattr(node, "attrs", {}).get("channel") == "score_pipe"
    ]
    assert [node.op for node in cube_score_accesses] == ["ts.channel_push"]
    assert [node.op for node in reduce_score_accesses] == ["ts.channel_pop"]
    assert sum(
        getattr(node, "attrs", {}).get("channel") == "score_pipe"
        for node in _walk_nodes(tasks["li_cube"].body)
    ) == 1
    assert sum(
        getattr(node, "attrs", {}).get("channel") == "score_pipe"
        for node in _walk_nodes(tasks["li_vector_reduce"].body)
    ) == 1
    channel_pushes = [
        node for node in _walk_nodes(module.funcs[0].body)
        if getattr(node, "op", None) == "ts.channel_push"
    ]
    assert channel_pushes
    assert all(not node.inputs for node in channel_pushes)
    graph = SubTaskGraph.from_func(
        module.funcs[0],
        cv_group_num=32,
        aiv_lanes_per_group=2,
        core_mapping=op.core_mapping,
    )
    assert len(graph.subtasks) == 7
    assert graph.channels["score_pipe"].fanout == 2
    assert graph.channels["score_pipe"].bind == "same_cv_group"
    assert graph.channels["workspace_ready_pipe"].producers == 2
    assert graph.channels["workspace_ready_pipe"].fanout == 4
    assert graph.dependencies["li_vector_reduce(0, 0, 0)"] == {"li_cube(0, 0)"}
    assert graph.dependencies["li_vector_reduce(0, 0, 1)"] == {"li_cube(0, 0)"}
    assert graph.dependencies["li_vector_topk(0, 0)"] == {
        "li_vector_reduce(0, 0, 0)",
        "li_vector_reduce(0, 0, 1)",
    }
    reduce_lanes = sorted(
        subtask.lane for subtask in graph.subtasks if subtask.task_name == "li_vector_reduce"
    )
    topk_lanes = sorted(
        subtask.lane for subtask in graph.subtasks if subtask.task_name == "li_vector_topk"
    )
    assert reduce_lanes == [0, 1]
    assert topk_lanes == [0, 0, 1, 1]


@pytest.mark.parametrize("q_seq,fanouts", [(3, [3]), (4, [4]), (5, [4, 1]), (6, [4, 2]), (7, [4, 3])])
def test_topk_full_and_tail_groups_release_every_token(vf_cost_stub, q_seq, fanouts):
    data = _base_dict()
    data.update(query_shape=[1, q_seq, 8, 128], weights_shape=[1, q_seq, 8], indices_shape=[1, q_seq, 1, 16])
    op = _operator(data)
    op.op_input.param.output.retain_debug_timeline = True
    actions = [action for action in op.run().tuning_result["channel_actions"]
               if action["channel"] in {"workspace_ready_pipe", "tail_ready_pipe"}]
    assert {action["token"] for action in actions} == set(range(len(fanouts)))
    for token, fanout in enumerate(fanouts):
        pushes = [a for a in actions if a["token"] == token and a["action"] == "push"]
        reads = [a for a in actions if a["token"] == token and a["action"] == "pop"]
        assert len(pushes) == 2
        assert all(a["fanout"] == fanout for a in pushes)
        assert sorted(a["consumer"] for a in reads) == list(range(fanout))
        assert [a["released"] for a in reads] == [False] * (fanout - 1) + [True]


def test_split_core_mapping_is_contiguous_across_28_cv_groups():
    case = {**_base_dict(), "query_shape": [1, 120, 8, 128], "weights_shape": [1, 120, 8], "indices_shape": [1, 120, 1, 16]}
    op = _operator(case)
    module = dsl_to_mir(lightning_indexer, op._dynamic_shape_assign())
    graph = SubTaskGraph.from_func(
        module.funcs[0],
        cv_group_num=32,
        aiv_lanes_per_group=2,
        core_mapping=op.core_mapping,
    )
    cube = [subtask for subtask in graph.subtasks if subtask.task_name == "li_cube"]
    vector = [subtask for subtask in graph.subtasks if subtask.task_name == "li_vector_topk"]

    assert [subtask.cv_group for subtask in cube[:6]] == [0, 1, 2, 3, 4, 5]
    assert {subtask.cv_group for subtask in cube} == set(range(30))
    assert {subtask.lane for subtask in vector} == {0, 1}
    assert all(
        subtask.cv_group == cube[subtask.index[1] // op.tiling.s1_base].cv_group
        for subtask in vector
    )


@pytest.mark.parametrize(
    ("branch_id", "case", "task_names"),
    [
        ("bsnd_dense", _base_dict(), {"li_cube", "li_vector_reduce", "li_vector_topk"}),
        ("bsnd_causal", {**_base_dict(), "query_shape": [1, 8, 8, 128], "weights_shape": [1, 8, 8], "key_shape": [1, 256, 1, 128], "indices_shape": [1, 8, 1, 16], "sparse_mode": 3}, {"li_cube", "li_vector_reduce", "li_vector_topk"}),
        ("bsnd_page", {**_base_dict(), "key_shape": [8, 16, 1, 128], "layout_key": "PA_BSND", "actual_seq_lengths_key": [128], "block_table_shape": [1, 8]}, {"li_cube", "li_vector_reduce", "li_vector_topk"}),
        ("split_m", {**_base_dict(), "query_shape": [1, 4, 64, 128], "weights_shape": [1, 4, 64]}, {"li_cube", "li_vector_reduce", "li_vector_topk"}),
        ("large_no_radix", {**_base_dict(), "query_shape": [1, 2, 8, 128], "weights_shape": [1, 2, 8], "indices_shape": [1, 2, 1, 3072], "sparse_count": 3072}, {"li_cube", "li_vector_reduce", "li_vector_topk"}),
        ("multi_trunk", {**_base_dict(), "query_shape": [1, 2, 8, 128], "weights_shape": [1, 2, 8], "key_shape": [1, 8192, 1, 128], "indices_shape": [1, 2, 1, 6144], "sparse_count": 6144}, {"li_cube", "li_vector_reduce", "li_vector_topk"}),
        ("single_pass_large_k", {**_base_dict(), "query_shape": [1, 2, 8, 128], "weights_shape": [1, 2, 8], "key_shape": [1, 8192, 1, 128], "indices_shape": [1, 2, 1, 8192], "sparse_count": 8192}, {"li_cube", "li_vector_reduce", "li_vector_topk"}),
        ("empty_actual_key", {**_base_dict(), "actual_seq_lengths_key": [0]}, {"li_init_invalid"}),
    ],
)
def test_reachable_performance_branches_run_end_to_end_with_adapter_stub(vf_cost_stub, branch_id, case, task_names):
    op = _operator(case)
    result = op.run()
    assert result.latency > 0, branch_id
    assert {event["task_id"] for event in result.trace} == task_names
    assert not result._diagnostics["costmodel"]["fallbacks"]
    assert bool(result._diagnostics["costmodel"]["placeholders"]) == (branch_id not in {"large_no_radix", "empty_actual_key"})
    if branch_id == "split_m":
        assert result.tuning_result["event_summary"]["op_counts"]["mmad"] == 2
    if branch_id == "empty_actual_key":
        assert "mmad" not in result.tuning_result["event_summary"]["op_counts"]
        assert op.operator_dsl is lightning_indexer_empty


def test_process_vec1_writes_aligned_128_score_blocks_per_query_row(vf_cost_stub):
    result = _operator().run()
    score_workspace_bytes = 4 * 128 * 4
    sparse_indices_bytes = 4 * 16 * 4

    assert result.data_transfer["UB_2_GM"] == score_workspace_bytes + sparse_indices_bytes


def test_registry_points_to_a5_operator():
    assert op_registry.get_handler(OpType.LightningIndexer, BackendType.ENG) is EngLightningIndexer


def test_typical_branch_writes_valid_chrome_trace(vf_cost_stub, tmp_path):
    result = _operator({
        **_base_dict(),
        "query_shape": [1, 8, 8, 128],
        "weights_shape": [1, 8, 8],
        "key_shape": [1, 256, 1, 128],
        "indices_shape": [1, 8, 1, 16],
        "sparse_mode": 3,
    }).run()
    path = write_chrome_trace(result, "LightningIndexer", path=tmp_path / "trace.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["traceEvents"]
    assert payload["displayTimeUnit"] == "us"
    assert any(event.get("name") == "process_name" for event in payload["traceEvents"])


@pytest.mark.skipif(importlib.util.find_spec("vfsimulator") is None, reason="real vfsimulator is not installed")
def test_real_vfsimulator_mainline_smoke_has_no_fallback():
    result = _operator().run()
    assert result.latency > 0
    assert result._diagnostics["costmodel"]["fallbacks"] == []
    assert result._diagnostics["costmodel"]["placeholders"]
