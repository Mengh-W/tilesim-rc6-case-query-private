# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

import ast
import copy
import importlib.util
import json
from collections import Counter, defaultdict
from math import prod

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.evaluation.duration_provider import DurationResult
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning import DefaultExecutionPlanner
from core.backend.planning.subtask_graph import SubTaskGraph
from core.backend.planning.symbols import SymbolEnv
from core.backend.tile_op_costmodel.entity import TileOpLatency
from core.common.backend_config import L2CachePolicy
from core.common.entity import BackendType, CoreUnit, DType, MemLoc, OpType
from core.common.op_registry import op_registry
from core.common.trace_export import write_chrome_trace
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.verifier import VerifyOptions, verify_module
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
            param=OperatorExtraParam(l2_cache=L2CachePolicy("off")),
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
    symbols = SymbolEnv(op._dynamic_shape_assign())
    module = dsl_to_mir(lightning_indexer, symbols.values)
    graph = SubTaskGraph.from_func(
        module.funcs[0],
        cv_group_num=32,
        aiv_lanes_per_group=2,
        core_mapping=op.core_mapping,
        symbols=symbols,
    )
    assert graph.channels["score_pipe"].fanout == 2
    assert graph.channels["score_pipe"].capacity == 2
    assert graph.channels["workspace_ready_pipe"].producers == 2
    assert graph.dependencies["li_vector_reduce(0, 0, 0, 0)"] == {
        "li_fixpipe(0, 0, 0, 0)",
        "li_load_weights(0, 0, 0, 0)",
    }
    assert graph.dependencies["li_vector_topk(0, 0)"] == {
        "li_write_scores(0, 0, 0, 0)",
        "li_write_scores(0, 0, 0, 1)",
    }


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
    symbols = SymbolEnv(op._dynamic_shape_assign())
    module = dsl_to_mir(lightning_indexer, symbols.values)
    graph = SubTaskGraph.from_func(
        module.funcs[0],
        cv_group_num=32,
        aiv_lanes_per_group=2,
        core_mapping=op.core_mapping,
        symbols=symbols,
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
        (
            "bsnd_dense",
            _base_dict(),
            {
                "li_load_query",
                "li_load_key",
                "li_load_operands",
                "li_cube",
                "li_fixpipe",
                "li_load_weights",
                "li_vector_reduce",
                "li_write_scores",
                "li_vector_topk",
            },
        ),
        (
            "bsnd_causal",
            {
                **_base_dict(),
                "query_shape": [1, 8, 8, 128],
                "weights_shape": [1, 8, 8],
                "key_shape": [1, 256, 1, 128],
                "indices_shape": [1, 8, 1, 16],
                "sparse_mode": 3,
            },
            {
                "li_load_query",
                "li_load_key",
                "li_load_operands",
                "li_cube",
                "li_fixpipe",
                "li_load_weights",
                "li_vector_reduce",
                "li_write_scores",
                "li_vector_topk",
            },
        ),
        (
            "bsnd_page",
            {
                **_base_dict(),
                "key_shape": [8, 16, 1, 128],
                "layout_key": "PA_BSND",
                "actual_seq_lengths_key": [128],
                "block_table_shape": [1, 8],
            },
            {
                "li_load_query",
                "li_load_key",
                "li_load_operands",
                "li_cube",
                "li_fixpipe",
                "li_load_weights",
                "li_vector_reduce",
                "li_write_scores",
                "li_vector_topk",
            },
        ),
        (
            "split_m",
            {
                **_base_dict(),
                "query_shape": [1, 4, 64, 128],
                "weights_shape": [1, 4, 64],
            },
            {
                "li_load_query",
                "li_load_key",
                "li_load_operands",
                "li_cube",
                "li_fixpipe",
                "li_load_weights",
                "li_vector_reduce",
                "li_write_scores",
                "li_vector_topk",
            },
        ),
        (
            "large_no_radix",
            {
                **_base_dict(),
                "query_shape": [1, 2, 8, 128],
                "weights_shape": [1, 2, 8],
                "indices_shape": [1, 2, 1, 3072],
                "sparse_count": 3072,
            },
            {
                "li_load_query",
                "li_load_key",
                "li_load_operands",
                "li_cube",
                "li_fixpipe",
                "li_load_weights",
                "li_vector_reduce",
                "li_write_scores",
                "li_vector_topk",
            },
        ),
        (
            "multi_trunk",
            {
                **_base_dict(),
                "query_shape": [1, 2, 8, 128],
                "weights_shape": [1, 2, 8],
                "key_shape": [1, 8192, 1, 128],
                "indices_shape": [1, 2, 1, 6144],
                "sparse_count": 6144,
            },
            {
                "li_load_query",
                "li_load_key",
                "li_load_operands",
                "li_cube",
                "li_fixpipe",
                "li_load_weights",
                "li_vector_reduce",
                "li_write_scores",
                "li_vector_topk",
            },
        ),
        (
            "single_pass_large_k",
            {
                **_base_dict(),
                "query_shape": [1, 2, 8, 128],
                "weights_shape": [1, 2, 8],
                "key_shape": [1, 8192, 1, 128],
                "indices_shape": [1, 2, 1, 8192],
                "sparse_count": 8192,
            },
            {
                "li_load_query",
                "li_load_key",
                "li_load_operands",
                "li_cube",
                "li_fixpipe",
                "li_load_weights",
                "li_vector_reduce",
                "li_write_scores",
                "li_vector_topk",
            },
        ),
        (
            "empty_actual_key",
            {**_base_dict(), "actual_seq_lengths_key": [0]},
            {"li_init_invalid"},
        ),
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


def _run_pipeline(query_seq, key_seq, heads, *, causal=0, cores=1, batch=1, durations=None):
    # Synthetic durations expose physical slot reuse independently of cost calibration.
    costs = {CoreUnit.CUBE: 8.0, CoreUnit.AIC_FIXPIPE: 6.0, CoreUnit.VEC: 3.0}
    costs.update(durations or {})

    class FixedCosts:
        def estimate(self, event):
            if not event.resource:
                return DurationResult(0.0)
            unit = event.resource.unit
            duration = costs.get(unit, 1.0)
            return DurationResult(duration, unit_latency={unit: duration})

    case = {
        **_base_dict(),
        "query_shape": [batch, query_seq, heads, 128],
        "weights_shape": [batch, query_seq, heads],
        "key_shape": [batch, key_seq, 1, 128],
        "indices_shape": [batch, query_seq, 1, 16],
        "sparse_mode": causal,
    }
    op = _operator(case, aic_cores=cores, aiv_cores=2 * cores)
    symbols = SymbolEnv(op._dynamic_shape_assign())
    module = dsl_to_mir(lightning_indexer, symbols.values)
    verify_module(module, options=VerifyOptions(aiv_lanes_per_group=2))
    func = module.funcs[0]
    plan = DefaultExecutionPlanner(
        cv_group_num=cores, aiv_lanes_per_group=2, core_mapping=op.core_mapping, symbols=symbols
    ).build_func(func)
    return EventEvaluator(
        cv_group_num=cores, aiv_lanes_per_group=2, execution_plan=plan,
        duration_provider=FixedCosts(), retain_events=True, symbols=symbols,
    ).run_func(func)


@pytest.mark.parametrize(
    "heads,key_seq,causal",
    [(8, 128, 0), (8, 256, 0), (64, 256, 0), (64, 641, 0), (8, 641, 3)],
)
def test_tile_handoffs_and_finite_buffer_lifetimes(heads, key_seq, causal):
    """Structural test: 1C2V, two query groups, fixed per-op durations, no cache/cost fitting.

    Exercise S2 and split-M tails, two-slot wraparound and both vector consumers.
    These artificial durations test dependency ordering, not hardware accuracy.
    """
    result = _run_pipeline(8, key_seq, heads, causal=causal).operator_result
    by_task = {}
    for event in result.trace:
        by_task.setdefault(event["subtask_id"], []).append(event)

    def bounds(name, *idx):
        ev = by_task[f"{name}{tuple(idx)}"]
        return min(e["start"] for e in ev), max(e["end"] for e in ev)

    parts = 2 if heads == 64 else 1
    overlaps = []
    for qg in range(2):
        key_end = max(0, key_seq - bool(causal) * (8 - (qg + 1) * 4))
        tiles = (key_end + 127) // 128
        for kt in range(tiles):
            fix_end = max(
                bounds("li_fixpipe", 0, qg, kt, part)[1] for part in range(parts)
            )
            for lane in range(2):
                vs, ve = bounds("li_vector_reduce", 0, qg, kt, lane)
                assert (
                    vs >= fix_end
                )  # both M pieces ready, both lanes observe same tile
                if kt + 1 < tiles:
                    cs, ce = bounds("li_cube", 0, qg, kt + 1, 0)
                    overlaps.append(max(0, min(ve, ce) - max(vs, cs)))
                if kt + 2 < tiles:
                    for part in range(parts):
                        assert bounds("li_fixpipe", 0, qg, kt + 2, part)[0] >= ve
                    assert bounds("li_load_weights", 0, qg, kt + 2, lane)[0] >= ve
                    assert (
                        bounds("li_vector_reduce", 0, qg, kt + 2, lane)[0]
                        >= bounds("li_write_scores", 0, qg, kt, lane)[1]
                    )
            for part in range(parts):
                linear = kt * parts + part
                if linear >= 2:
                    prev_kt, prev_part = divmod(linear - 2, parts)
                    assert (
                        bounds("li_cube", 0, qg, kt, part)[0]
                        >= bounds("li_fixpipe", 0, qg, prev_kt, prev_part)[1]
                    )
            if parts == 2:
                assert (
                    bounds("li_cube", 0, qg, kt, 1)[0]
                    < bounds("li_fixpipe", 0, qg, kt, 0)[1]
                )
        for row in range(qg * 4, (qg + 1) * 4):
            assert bounds("li_vector_topk", 0, row)[0] >= max(
                bounds("li_write_scores", 0, qg, tiles - 1, lane)[1]
                for lane in range(2)
            )
    if key_seq > 128:
        assert sum(overlaps) > 0


def _workspace_accesses(result, workspace, stage, *, write=False):
    """Group real data accesses by the task's grid coordinates."""
    accesses = defaultdict(list)
    for event in result.events:
        if event.task_id != stage:
            continue
        index = ast.literal_eval(event.subtask_id[len(stage):])
        for region in event.writes if write else event.reads:
            if region.attrs.get("workspace") == workspace:
                accesses[index].append((result.timings[event.id], region))
    return accesses


@pytest.mark.parametrize("rows", [2, 3, 4])
def test_split_m_loads_query_rows_for_each_fixpipe_destination(rows):
    result = _run_pipeline(rows, 128, 64)
    loads = _workspace_accesses(result, "li_query_l0", "li_load_operands", write=True)
    scores = _workspace_accesses(result, "li_score_ub", "li_fixpipe", write=True)
    events = {event.id: event for event in result.events}
    # (L1 row, L0A row, row count). For three queries the last 64 rows are padding.
    expected = [[(0, 0, 128)]] if rows == 2 else [
        [(0, 0, 64), (128, 64, 64)], [(64, 0, 64), (192, 64, 64)],
    ]
    assert loads.keys() == scores.keys() == {(0, 0, 0, part) for part in range(len(expected))}
    for part, fragments in enumerate(expected):
        idx = (0, 0, 0, part)
        for (timing, dst), (src_row, dst_row, count) in zip(loads[idx], fragments, strict=True):
            src, = events[timing.event_id].reads
            assert src.offsets == (src_row, 0) and dst.offsets == (dst_row, 0)
            assert src.sizes == dst.sizes == (count, 128)
            assert dst.attrs["workspace_slot"] == part
        # One FIXPIPE sends the first/second 64 rows to lane 0/1 at the same local offset.
        (_, dst), = scores[idx]
        assert dst.offsets == (0, 0, part * 64, 0)
        assert dst.sizes == (2, 1, 64, 128)
    reads = _workspace_accesses(result, "li_score_ub", "li_vector_reduce")
    for lane in range(2):
        local_rows = []
        for timing, src in reads[0, 0, 0, lane]:
            if src.offsets[-1] == 0:
                row = events[timing.event_id].attrs["_eval_env"]["row"]
                local_rows.append((src.offsets[0], SymbolEnv(dict(row=row, head=0)).resolve(src.offsets[2])))
        assert local_rows == [(lane, row * 64) for row in range((rows + 1 - lane) // 2)]


@pytest.mark.parametrize("rows,keys,heads,gm_q,l0_q,gm_k,l0_k,mmad,fix_bytes", [
    (4, 129, 8, 8192, 8192, 256, 4096, (32, 1), 1024),
    (3, 128, 32, 24576, 32768, 32768, 32768, (128, 128), 65536),
    (4, 128, 8, 8192, 8192, 32768, 32768, (32, 128), 16384),
])
def test_cube_transfer_sizes_on_last_key_tile(rows, keys, heads, gm_q, l0_q, gm_k, l0_k, mmad, fix_bytes):
    result = _run_pipeline(rows, keys, heads)
    events = {event.id: event for event in result.events}
    kt = (keys - 1) // 128
    part = (0, 0, kt, 0)
    for workspace, task, idx, elem_bytes, num_bytes in [
        ("li_query_l1", "li_load_query", (0, 0), 2, gm_q),
        ("li_query_l0", "li_load_operands", part, 2, l0_q),
        ("li_key_l1", "li_load_key", (0, 0, kt), 2, gm_k),
        ("li_key_l0", "li_load_operands", part, 2, l0_k),
        ("li_score_ub", "li_fixpipe", part, 4, fix_bytes),
    ]:
        (timing, dst), = _workspace_accesses(result, workspace, task, write=True)[idx]
        src, = events[timing.event_id].reads
        assert prod(src.sizes) * elem_bytes == prod(dst.sizes) * elem_bytes == num_bytes
    (_, cube), = _workspace_accesses(result, "li_score_l0c", "li_cube", write=True)[part]
    assert cube.sizes == mmad


@pytest.mark.parametrize("rows,keys,heads,cores,causal", [(16, 128, 8, 1, 0), (21, 130, 64, 2, 3)])
def test_l0c_reuse_waits_for_fixpipe_on_each_aic(rows, keys, heads, cores, causal):
    result = _run_pipeline(rows, keys, heads, cores=cores, causal=causal,
                           durations={CoreUnit.AIC_FIXPIPE: 32.0})
    cubes = _workspace_accesses(result, "li_score_l0c", "li_cube", write=True)
    fixes = _workspace_accesses(result, "li_score_l0c", "li_fixpipe")
    expected = {}
    for group, start in enumerate(range(0, rows, 4)):
        stop = min(start + 4, rows)
        visible_keys = max(0, keys - (rows - stop) * bool(causal))
        for kt in range((visible_keys + 127) // 128):
            for part, m in enumerate(range(0, (stop - start) * heads, 128)):
                # Arch35 issues a full 128-row GEMM for each active Split-M part.
                m_size = 128 if heads == 64 else min(128, (stop - start) * heads - m)
                expected[0, group, kt, part] = (m_size, min(128, visible_keys - kt * 128))
    assert cubes.keys() == fixes.keys() == expected.keys()
    local_count = Counter()
    slot_reads = {}
    for idx in sorted(expected):
        (cube, dst), = cubes[idx]
        (fix, src), = fixes[idx]
        cv = dst.attrs["cache_cv_group"]
        slot = local_count[cv] % 2
        local_count[cv] += 1
        m, n = expected[idx]
        assert dst.sizes[-2:] == (m, n)
        assert src.sizes[-2:] == (m, (n + 7) // 8 * 8)
        assert dst.attrs["workspace_slot"] == src.attrs["workspace_slot"] == slot
        assert dst.storage_key == src.storage_key
        assert fix.start >= cube.end
        if (cv, slot) in slot_reads:
            previous_key, last_read = slot_reads[cv, slot]
            assert dst.storage_key == previous_key
            assert cube.start >= last_read
        slot_reads[cv, slot] = dst.storage_key, fix.end
    assert set(local_count) == set(range(cores))
    assert len({key for key, _ in slot_reads.values()}) == 2 * cores
    if cores == 1:
        # The middle group uses the other slot while group 0 is draining.
        assert cubes[0, 1, 0, 0][0][0].start < fixes[0, 0, 0, 0][0][0].end


def _assert_broadcast_actions(result, channel, expected):
    """One publication owns its slot until the last distinct reader has popped."""
    actions = defaultdict(list)
    for action in result.operator_result.tuning_result["channel_actions"]:
        if action["channel"] == channel:
            actions[action["cv_group"], action["token"]].append(action)
    assert actions.keys() == expected.keys()
    for token, (producer, readers) in expected.items():
        push, *pops = actions[token]
        assert push["action"] == "push" and push["subtask_id"] == producer
        assert push["fanout"] == len(readers)
        assert all(pop["action"] == "pop" for pop in pops)
        assert {pop["subtask_id"] for pop in pops} == readers
        assert len({pop["consumer"] for pop in pops}) == len(readers)
        assert [pop["released"] for pop in pops] == [False] * (len(readers) - 1) + [True]


@pytest.mark.parametrize("rows,keys,heads,expected_readers", [
    (8, 4, 8, [(1, 0, 0)]),
    (8, 129, 8, [(0, 0, 0), (1, 0, 0), (1, 1, 0)]),
    (5, 129, 64, [(0, 0, 0), (0, 0, 1), (1, 0, 0), (1, 1, 0)]),
])
def test_causal_query_tokens_are_released_by_real_readers(rows, keys, heads, expected_readers):
    result = _run_pipeline(rows, keys, heads, causal=3)
    loads = _workspace_accesses(result, "li_query_l1", "li_load_query", write=True)
    reads = _workspace_accesses(result, "li_query_l1", "li_load_operands")
    assert set(reads) == {(0, *reader) for reader in expected_readers}
    assert set(loads) == {(0, group) for group, _, _ in expected_readers}
    events = {event.id: event for event in result.events}
    expected = {}
    for group, writes in loads.items():
        (load_time, dst), = writes
        assert events[load_time.event_id].reads[0].mem_loc == MemLoc.GM
        token = dst.attrs["cache_cv_group"], dst.attrs["token"]
        assert token not in expected
        readers = set()
        for idx in reads:
            if idx[:2] == group:
                for read_time, src in reads[idx]:
                    assert dst.mem_loc == src.mem_loc == MemLoc.L1
                    assert load_time.end <= read_time.start and src.storage_key == dst.storage_key
                    assert (src.attrs["cache_cv_group"], src.attrs["token"]) == token
                readers.add(f"li_load_operands{idx}")
        expected[token] = (f"li_load_query{group}", readers)
    _assert_broadcast_actions(result, "query_pipe", expected)


def test_query_l1_wrap_waits_for_both_split_m_readers_on_each_core():
    result = _run_pipeline(24, 129, 64, causal=3, cores=2, durations={CoreUnit.AIC_MTE1: 32.0})
    loads = _workspace_accesses(result, "li_query_l1", "li_load_query", write=True)
    reads = _workspace_accesses(result, "li_query_l1", "li_load_operands")
    for cv, first_group in enumerate((0, 3)):
        # Three groups per AIC write the two private L1 slots in turn.
        first, prefetch, reuse = (loads[0, first_group + i][0] for i in range(3))
        assert [(region.attrs["cache_cv_group"], region.attrs["workspace_slot"])
                for _, region in (first, prefetch, reuse)] == [(cv, 0), (cv, 1), (cv, 0)]
        assert first[1].storage_key == reuse[1].storage_key
        assert first[1].storage_key != prefetch[1].storage_key
        readers = [access for part in range(2) for access in reads[0, first_group, 0, part]]
        assert all(region.storage_key == first[1].storage_key for _, region in readers)
        last_read_end = max(timing.end for timing, _ in readers)
        assert prefetch[0].end < last_read_end <= reuse[0].start


@pytest.mark.parametrize("rows,active_lanes", [(5, [0]), (6, [0, 1])])
def test_split_m_tail_reads_only_real_rows_and_releases_all_tokens(rows, active_lanes):
    result = _run_pipeline(rows, 129, 64, causal=3)
    reads = _workspace_accesses(result, "li_score_ub", "li_vector_reduce")
    for kt in range(2):
        assert sorted(idx[-1] for idx in reads if idx[:3] == (0, 1, kt)) == active_lanes
        for lane in active_lanes:
            # Each active lane owns just one of the tail rows, with 64 heads.
            regions = [region for _, region in reads[0, 1, kt, lane]]
            assert {region.offsets[3] for region in regions} == {0, 64}
            for region in regions:
                assert region.offsets[0] == lane
                assert region.sizes == (1, 1, 1, 64)
                for head in (0, 63):
                    symbols = SymbolEnv(dict(qg=1, lane=lane, row=0, head=head))
                    assert symbols.resolve(region.offsets[2]) == head
    live = set()
    for action in result.operator_result.tuning_result["channel_actions"]:
        key = action["channel"], action["cv_group"], action["token"]
        if action["action"] == "push":
            live.add(key)
        elif action["released"]:
            live.remove(key)
    assert not live


@pytest.mark.parametrize("heads", [8, 64])
def test_l0_operands_prefetch_and_reuse_physical_slots(heads):
    result = _run_pipeline(4, 384, heads, durations={CoreUnit.CUBE: 32.0})
    parts = 2 if heads == 64 else 1
    for workspace in ("li_query_l0", "li_key_l0"):
        loads = _workspace_accesses(result, workspace, "li_load_operands", write=True)
        reads = _workspace_accesses(result, workspace, "li_cube")
        # A K tile serves both M parts. Each part consumes its own Q slot.
        read_per_tile = parts if workspace == "li_key_l0" else 1
        expected_slots = [(i // read_per_tile) % 2 for i in range(3 * parts)]
        assert len(loads) == len(expected_slots) // read_per_tile
        assert len(reads) == len(expected_slots)
        previous_read = {}
        publications = {}
        for i, idx in enumerate(sorted(reads)):
            kt, part = idx[2:]
            load_idx = (0, 0, kt, 0 if workspace == "li_key_l0" else part)
            (cube, src), = reads[idx]
            slot = expected_slots[i]
            for load, dst in loads[load_idx]:
                assert dst.attrs["workspace_slot"] == src.attrs["workspace_slot"] == slot
                assert dst.storage_key == src.storage_key
                assert cube.start >= load.end
                if i % read_per_tile == 0 and slot in previous_read:
                    assert load.start >= previous_read[slot]
            if workspace == "li_key_l0":
                (_, dst), = loads[load_idx]
                token = dst.attrs["cache_cv_group"], dst.attrs["token"]
                assert (src.attrs["cache_cv_group"], src.attrs["token"]) == token
                if part == 0:
                    assert token not in publications
                    publications[token] = (f"li_load_operands{load_idx}", set())
                publications[token][1].add(f"li_cube{idx}")
            previous_read[slot] = max(previous_read.get(slot, 0), cube.end)
        if workspace == "li_key_l0":
            _assert_broadcast_actions(result, "key_l0", publications)
        if heads == 8 or workspace == "li_key_l0":
            # K1 can prefetch while K0 is in use. K2 must wait for all parts reading K0.
            last_read_k0 = max(reads[0, 0, 0, part][0][0].end for part in range(parts))
            assert loads[0, 0, 1, 0][0][0].start < last_read_k0 <= loads[0, 0, 2, 0][0][0].start


def _aiv_payload_bytes(accesses, slot, lane_slot, expected_stride):
    """Expand the two-row test tile in the byte address space of one AIV's UB."""
    addresses = set()
    for _, region in accesses:
        assert region.attrs["workspace_slot"] == lane_slot
        stage, first_row, col = region.offsets
        assert stage == slot
        _, row_count, width = region.sizes
        _, rows, pitch = region.attrs["raw_shape"]
        dtype = region.dtype if isinstance(region.dtype, DType) else DType.from_str(region.dtype.upper())
        assert rows * pitch * dtype.size == expected_stride
        for row in range(first_row, first_row + row_count):
            start = slot * expected_stride + (row * pitch + col) * dtype.size
            addresses.update(range(start, start + width * dtype.size))
    return addresses


def test_aiv_weight_and_reduced_slots_match_dma_and_vf_addresses():
    result = _run_pipeline(4, 384, 8, durations={CoreUnit.AIV_MTE3: 32.0, CoreUnit.VEC: 8.0})
    for workspace, producer, consumer, slot_bytes in (
        ("li_weight_ub", "li_load_weights", "li_vector_reduce", 64),
        ("li_reduced_ub", "li_vector_reduce", "li_write_scores", 1024),
    ):
        writes = _workspace_accesses(result, workspace, producer, write=True)
        reads = _workspace_accesses(result, workspace, consumer)
        for lane in range(2):
            first_reads = reads[0, 0, 0, lane]
            next_writes = writes[0, 0, 1, lane]
            assert min(t.start for t, _ in next_writes) < max(t.end for t, _ in first_reads)
            last_read = {}
            for kt in range(3):
                idx = (0, 0, kt, lane)
                stores, loads = writes[idx], reads[idx]
                assert stores and loads
                slot = kt % 2
                start = slot * slot_bytes
                # Eight FP16 weights occupy the first 16 B in each 32 B row.
                expected = (set(range(start, start + 16)) | set(range(start + 32, start + 48))
                            if workspace == "li_weight_ub" else set(range(start, start + 1024)))
                for accesses in (stores, loads):
                    assert _aiv_payload_bytes(accesses, slot, lane * 2 + slot, slot_bytes) == expected
                key, = {region.storage_key for _, region in stores + loads}
                assert min(t.start for t, _ in loads) >= max(t.end for t, _ in stores)
                if key in last_read:
                    assert min(t.start for t, _ in stores) >= last_read[key]
                last_read[key] = max(t.end for t, _ in loads)
            assert len(last_read) == 2


def test_empty_aiv_lane_keeps_tile_phase_across_batches():
    result = _run_pipeline(5, 384, 8, batch=2)
    for workspace, producer, consumer in (
        ("li_weight_ub", "li_load_weights", "li_vector_reduce"),
        ("li_reduced_ub", "li_vector_reduce", "li_write_scores"),
    ):
        for stage, write in ((producer, True), (consumer, False)):
            access = _workspace_accesses(result, workspace, stage, write=write)
            for kt in range(3):
                assert (0, 1, kt, 1) not in access  # Last group has only lane 0's row.
                for lane in range(2):
                    # Two groups of three S2 tiles completed on this core before batch 1.
                    slot = (6 + kt) % 2
                    regions = [region for _, region in access[1, 0, kt, lane]]
                    assert regions
                    assert all(region.offsets[0] == slot and region.attrs["workspace_slot"] == 2 * lane + slot
                               for region in regions)


def test_causal_empty_query_group_has_no_missing_workspace_token(vf_cost_stub):
    # Q=8, K=4: first four queries have no visible keys; second group is nonempty.
    case = {
        **_base_dict(),
        "query_shape": [1, 8, 8, 128],
        "weights_shape": [1, 8, 8],
        "key_shape": [1, 4, 1, 128],
        "indices_shape": [1, 8, 1, 16],
        "sparse_mode": 3,
    }
    result = _operator(case, aic_cores=1, aiv_cores=2).run()
    assert result.latency > 0
    cube = [e for e in result.trace if e["resource"] == "cube"]
    assert len(cube) == 1 and cube[0]["subtask_id"] == "li_cube(0, 1, 0, 0)"
    assert (
        len({e["subtask_id"] for e in result.trace if e["task_id"] == "li_vector_topk"})
        == 8
    )
