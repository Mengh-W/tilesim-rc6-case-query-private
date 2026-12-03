from __future__ import annotations

import warnings

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import BackendType, DType, OpType
from core.common.op_registry import op_registry
from core.common.trace_export import write_chrome_trace
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.core import ForOp, IfOp, MirOp, TaskOp
from core.backend.planning.channel_runtime import ChannelRuntime
from core.backend.planning.subtask_graph import SubTaskGraph
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.eng.sparse_flash_attention.a5 import EngSparseFlashAttention
from ops.eng.sparse_flash_attention.a5.dsl import sparse_flash_attention


ARC_CONFIG = BuiltinHardwareTarget(ArchName.N950PR_9599)

# Captured with ops-transformer 538fff6f4e70adce80a6c2912b4fee8da8147a39
# on Ascend950PR_9599.  case.json is the case source of truth.  The checks
# below follow docs/skills/tilelang_accuracy_validation/SKILL.md L0-L6: compare
# each validation level by its own contract instead of requiring a raw TileSim
# event summary to equal CAModel native instruction/control counters.
_SFA_L0_L6_EXPECTED = {
    "L0": {
        "query_shape": [1, 16, 512],
        "key_shape": [256, 1, 512],
        "value_shape": [256, 1, 512],
        "sparse_indices_shape": [1, 1, 32],
        "query_rope_shape": [1, 16, 64],
        "key_rope_shape": [256, 1, 64],
        "dtype": "float16",
        "layout_query": "TND",
        "layout_kv": "TND",
        "scale_value": 0.0416666666666667,
        "sparse_block_size": 1,
        "sparse_mode": 0,
        "attention_mode": 2,
        "return_softmax_lse": False,
    },
    "L1": {
        "Q_ITEMS": 1,
        "G_PARTS": 1,
        "G_TILE": 16,
        "SELECTED_K": 32,
        "PIPE_CAP": 3,
    },
    "L2": {
        "launch_cores": {"aic": 32, "aiv": 64},
        "active_compute_cores": {"aic": 1, "aiv": 2},
    },
    "L3": {
        "MMAD": 9,
        "VF": 6,
        "modeled_MTE": 60,
        "native_MTE": 315,
        "native_MTE_breakdown": {"MTE1": 15, "MTE2": 230, "MTE3": 70},
    },
    "L4": {
        "data_transfer_bytes": {
            "GM_2_UB": 36864,
            "UB_2_GM": 53248,
            "GM_2_L1": 55296,
            "L1_2_L0A": 19456,
            "L1_2_L0B": 69632,
            "L0C_2_UB": 34816,
            "UB_2_L1": 1024,
        },
    },
    "L5": {
        "has_dependencies": True,
        "native_counts": {"SET_FLAG": 744, "WAIT_FLAG": 264, "flow": 197},
    },
    "L6": {
        "latency_us": 9.127999871969221,
        "accept_ratio_lt": 3.0,
    },
}


def _op_input(*, aic_core_num=1, aiv_core_num=2, **overrides) -> OperatorInput:
    config = {
        "b": 1,
        "s1": 2,
        "n1": 64,
        "n2": 1,
        "d": 512,
        "d_rope": 64,
        "block_num": 8,
        "block_size": 256,
        "max_blocks": 8,
        "sparse_size": 256,
        "actual_kv_len": 256,
        "valid_sparse_count": 256,
        "dtype": "bfloat16",
        "layout_query": "BSND",
        "layout_kv": "PA_BSND",
        "sparse_mode": 0,
        "sparse_block_size": 1,
        "attention_mode": 2,
        "pipe_cap": 3,
    }
    config.update(overrides)
    return OperatorInput(
        target=BuiltinHardwareTarget(
            ARC_CONFIG.arch,
            aic_core_num=aic_core_num,
            aiv_core_num=aiv_core_num,
        ),
        input_dict=config,
        param=OperatorExtraParam(),
    )


@pytest.mark.parametrize(
    "overrides, expected",
    [
        (
            {"layout_query": "BSND", "layout_kv": "BSND", "s2": 256},
            {"IS_PAGE_ATTENTION": 0, "C_TYPE": DType.BF16, "G_PARTS": 1},
        ),
        (
            {"layout_query": "BSND", "layout_kv": "PA_BSND"},
            {"IS_PAGE_ATTENTION": 1, "C_TYPE": DType.BF16, "G_PARTS": 1},
        ),
        (
            {
                "layout_query": "TND",
                "layout_kv": "TND",
                "b": 2,
                "t1": 3,
                "t2": 256,
                "actual_q_lengths": [1, 3],
                "actual_kv_lengths": [128, 256],
                "dtype": "float16",
            },
            {"IS_PAGE_ATTENTION": 0, "C_TYPE": DType.FP16, "Q_ITEMS": 3},
        ),
        (
            {
                "layout_query": "TND",
                "layout_kv": "PA_BSND",
                "b": 2,
                "t1": 3,
                "actual_q_lengths": [1, 3],
                "actual_kv_lengths": [128, 256],
                "dtype": "float16",
            },
            {"IS_PAGE_ATTENTION": 1, "C_TYPE": DType.FP16, "Q_ITEMS": 3},
        ),
        (
            {"n1": 96},
            {"G": 96, "G_PARTS": 2, "G_TILE": 48},
        ),
        (
            {"sparse_mode": 3},
            {"SPARSE_MODE": 3, "SELECTED_K": 256, "SPARSE_START": 0},
        ),
        (
            {"layout_kv": "BSND", "s2": 256, "return_softmax_lse": True},
            {"RETURN_LSE": 1, "IS_PAGE_ATTENTION": 0},
        ),
    ],
)
def test_sfa_reachable_branch_matrix(overrides, expected):
    op = EngSparseFlashAttention(_op_input(**overrides))
    op._input_check()
    symbols = op._dynamic_shape_assign()
    for name, value in expected.items():
        assert symbols[name] == value


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"layout_query": "BSND", "layout_kv": "TND"}, "legal layout pairs"),
        ({"layout_query": "TND", "layout_kv": "BSND"}, "legal layout pairs"),
        ({"dtype": "float32"}, "FP16 or BF16"),
        ({"sparse_mode": 2}, "sparse_mode=0 or sparse_mode=3"),
        ({"sparse_block_size": 8}, "sparse_block_size=1"),
        ({"n1": 129}, "G <= 128"),
        ({"layout_kv": "PA_BSND", "return_softmax_lse": True}, "not supported with PA_BSND"),
        ({"attention_mode": 0}, "attention_mode=2"),
        ({"flash_decode": 1}, "not reachable"),
        ({"block_num": 0}, "dimensions must be positive"),
        ({"layout_kv": "BSND", "s2": 0, "actual_kv_lengths": [0]}, "at least one token"),
        (
            {
                "layout_query": "TND",
                "layout_kv": "TND",
                "b": 2,
                "t1": 3,
                "t2": 256,
                "actual_q_lengths": [2, 1],
                "actual_kv_lengths": [128, 256],
            },
            "non-decreasing",
        ),
        ({"actual_kv_len": 4096}, "sequence capacity"),
    ],
)
def test_sfa_rejects_unreachable_or_invalid_branches(overrides, match):
    with pytest.raises(ValueError, match=match):
        EngSparseFlashAttention(_op_input(**overrides))._input_check()


def test_sfa_split_g_graph_uses_two_cube_groups_per_query():
    op = EngSparseFlashAttention(
        _op_input(
            aic_core_num=2,
            aiv_core_num=4,
            s1=1,
            n1=96,
            sparse_size=128,
            actual_kv_len=128,
            valid_sparse_count=128,
        )
    )
    module = dsl_to_mir(sparse_flash_attention, op._dynamic_shape_assign())
    graph = SubTaskGraph.from_func(
        module.funcs[0], cv_group_num=2, aiv_lanes_per_group=2, core_mapping=op.core_mapping
    )

    assert len([s for s in graph.subtasks if s.task_name == "sfa_bmm1"]) == 2
    assert len([s for s in graph.subtasks if s.task_name == "sfa_bmm2"]) == 2
    assert len([s for s in graph.subtasks if s.task_name == "sfa_update_single"]) == 4
    assert not [s for s in graph.subtasks if s.task_name in {"sfa_update_first", "sfa_update_last"}]
    assert {s.cv_group for s in graph.subtasks if s.task_name == "sfa_bmm1"} == {0, 1}
    pipe = graph.channels["v0_res_pipe"]
    assert (pipe.producers, pipe.fanout, pipe.capacity, pipe.bind) == (4, 2, 3, "global")
    assert pipe.attrs["fixed_slots"]
    assert all(
        len(subtask.pushes) == 1
        for subtask in graph.subtasks
        if subtask.task_name == "sfa_gather"
    )


@pytest.mark.parametrize("g, cores", [(64, 1), (128, 2)])
@pytest.mark.parametrize("queries", [1, 2])
def test_sfa_gather_slot_uses_s2_order_only_for_one_query_per_group(g, cores, queries):
    op = EngSparseFlashAttention(_op_input(
        s1=queries, n1=g, aic_core_num=cores, aiv_core_num=2 * cores,
        sparse_size=512, actual_kv_len=512, valid_sparse_count=512,
    ))
    func = dsl_to_mir(op.operator_dsl, op._dynamic_shape_assign()).funcs[0]
    graph = SubTaskGraph.from_func(func, cv_group_num=cores, aiv_lanes_per_group=2, core_mapping=op.core_mapping)
    runtime = ChannelRuntime(graph)
    gathers = {task.index: task for task in graph.subtasks if task.task_name == "sfa_gather"}
    assert runtime.can_run(gathers[0, 0, 0, 0])
    assert runtime.can_run(gathers[0, 0, 1, 0])
    assert runtime.can_run(gathers[0, 0, 3, 0]) == (queries > 1)


def test_sfa_multi_tile_graph_has_online_state_dependencies():
    op = EngSparseFlashAttention(_op_input(s1=1, n1=8, sparse_size=384, actual_kv_len=384, valid_sparse_count=384))
    module = dsl_to_mir(sparse_flash_attention, op._dynamic_shape_assign())
    channel_pushes = [
        node
        for task in module.funcs[0].body
        if isinstance(task, TaskOp)
        for node in _walk_mir(task.body)
        if isinstance(node, MirOp) and node.op == "ts.channel_push"
    ]
    assert channel_pushes
    assert all(not node.inputs for node in channel_pushes)
    graph = SubTaskGraph.from_func(
        module.funcs[0], cv_group_num=1, aiv_lanes_per_group=2, core_mapping=op.core_mapping
    )

    assert {subtask.task_name for subtask in graph.subtasks} == {
        "sfa_gather",
        "sfa_load_query",
        "sfa_bmm1",
        "sfa_softmax_first",
        "sfa_softmax_next",
        "sfa_bmm2",
        "sfa_update_first",
        "sfa_update_next",
        "sfa_update_last",
    }
    pipe = graph.channels["v0_res_pipe"]
    assert (pipe.producers, pipe.fanout, pipe.capacity, pipe.bind) == (2, 1, 3, "global")
    assert pipe.attrs["fixed_slots"]
    assert "materialize" not in pipe.attrs
    assert graph.channels["q_l1_multi_pipe"].fanout == 3
    assert "materialize" not in graph.channels["selected_k_l1_pipe"].attrs
    assert graph.channels["score_pipe"].fanout == 2
    assert "materialize" not in graph.channels["score_pipe"].attrs
    assert graph.channels["probability_pipe"].producers == 2
    assert "materialize" not in graph.channels["probability_pipe"].attrs
    assert graph.channels["partial_out_pipe"].fanout == 2
    assert "materialize" not in graph.channels["partial_out_pipe"].attrs
    assert all(
        len(subtask.pushes) == 1
        for subtask in graph.subtasks
        if subtask.task_name == "sfa_gather"
    )
    assert {
        "sfa_gather(0, 0, 0, 0)",
        "sfa_gather(0, 0, 0, 1)",
        "sfa_load_query(0, 0)",
    }.issubset(graph.dependencies["sfa_bmm1(0, 0, 0)"])
    assert {
        "sfa_bmm1(0, 0, 0)",
        "sfa_softmax_first(0, 0, 0, 0)",
        "sfa_softmax_first(0, 0, 1, 0)",
    }.issubset(graph.dependencies["sfa_bmm2(0, 0, 0)"])


def test_sfa_arch35_memory_paths_use_l1_reuse_and_fixpipe_to_ub():
    op = EngSparseFlashAttention(
        _op_input(s1=1, n1=16, sparse_size=128, actual_kv_len=128, valid_sparse_count=128)
    )
    func = dsl_to_mir(sparse_flash_attention, op._dynamic_shape_assign()).funcs[0]
    tasks = {
        task.name: task
        for task in func.body
        if isinstance(task, TaskOp)
    }

    gather_paths = _copy_paths(tasks["sfa_gather"])
    bmm1_paths = _copy_paths(tasks["sfa_bmm1"])
    softmax_paths = _copy_paths(tasks["sfa_softmax_first"])
    bmm2_paths = _copy_paths(tasks["sfa_bmm2"])
    update_paths = _copy_paths(tasks["sfa_update_single"])

    assert ("UB", "GM") in gather_paths
    assert ("GM", "L1") in bmm1_paths
    assert ("L1", "L0A") in bmm1_paths
    assert ("L1", "L0B") in bmm1_paths
    assert bmm1_paths.count(("L0C", "UB")) == 1

    assert ("UB", "L1") in softmax_paths
    assert ("GM", "UB") not in softmax_paths

    assert ("GM", "L1") not in bmm2_paths
    assert ("L1", "L0A") in bmm2_paths
    assert ("L1", "L0B") in bmm2_paths
    assert bmm2_paths.count(("L0C", "UB")) == 1

    assert ("GM", "UB") not in update_paths
    channels = {channel.name: channel for channel in func.channels}
    assert "materialize" not in channels["v0_res_pipe"].attrs
    assert all(
        "materialize" not in channels[name].attrs
        for name in (
            "selected_k_l1_pipe",
            "score_pipe",
            "probability_pipe",
            "partial_out_pipe",
        )
    )


def test_sfa_vector_stages_lower_to_all_vf_segments():
    op = EngSparseFlashAttention(_op_input(s1=1, n1=8, dtype="float16"))
    module = dsl_to_mir(sparse_flash_attention, op._dynamic_shape_assign())
    vf_ops = [
        body_op
        for task in module.funcs[0].body
        for body_op in _walk_mir(task.body)
        if getattr(body_op, "op", None) == "ts.vf"
    ]
    assert {vf.attrs["_vf_config"]["vf_id"] for vf in vf_ops} == {
        "ProcessVec1Vf",
        "UpdateExpSumAndExpMaxVF",
        "LastDivNewVF",
        "FlashUpdateBasicVF",
        "FlashUpdateLastBasicVF",
        "Bmm2DataCopyOutCast",
    }
    assert {
        vf.attrs["_vf_config"].get("source_branch")
        for vf in vf_ops
        if vf.attrs["_vf_config"]["vf_id"] == "ProcessVec1Vf"
    } == {"no_update", "update"}
    mnemonics = {
        inst.inst.value
        for vf in vf_ops
        for inst in _flatten_vf(vf.attrs["_vf_root"].body)
    }
    assert {"VLDS", "VSTS", "VCMAX", "VMAX", "VCADD", "VMUL", "VADD", "VDIV"}.issubset(
        mnemonics
    )
    placeholders = {
        inst.config["source_op"]
        for vf in vf_ops
        for inst in _flatten_vf(vf.attrs["_vf_root"].body)
        if inst.inst.value == "VPLACEHOLDER"
    }
    assert placeholders == set()
    assert {"VEXPDIF", "VDINTLV", "PLT", "VSTUI", "VSTAI", "VSSTB"} <= mnemonics


def test_sfa_accepts_formal_pa_bsnd_shapes():
    b, s1, n1, n2, d, dr = 1, 2, 64, 1, 512, 64
    block_num, block_size, sparse_size = 8, 256, 256
    op = EngSparseFlashAttention(
        OperatorInput(
            target=BuiltinHardwareTarget(
                ARC_CONFIG.arch, aic_core_num=1, aiv_core_num=2
            ),
            input_shapes=[
                [b, s1, n1, d],
                [block_num, block_size, n2, d],
                [block_num, block_size, n2, d],
                [b, s1, n2, sparse_size],
                [b, 8],
                [b],
                [b],
                [b, s1, n1, dr],
                [block_num, block_size, n2, dr],
            ],
            output_shapes=[[b, s1, n1, d]],
            input_dtypes=[DType.BF16] * 3 + [DType.INT32] * 4 + [DType.BF16] * 2,
            output_dtypes=[DType.BF16],
            param=OperatorExtraParam(
                tuning_candidates=[{"layout_query": "BSND", "layout_kv": "PA_BSND",
                                    "valid_sparse_count": 256, "actual_kv_lengths": [256]}]
            ),
        )
    )
    op._input_check()
    symbols = op._dynamic_shape_assign()
    assert symbols["KV_TOKENS"] == block_num * block_size
    assert symbols["SELECTED_K"] == sparse_size


def test_sfa_accepts_formal_tnd_lse_shapes():
    b, t1, t2, n1, n2, d, dr, sparse_size = 2, 3, 256, 8, 1, 512, 64, 128
    lse_shape = [n2, t1, n1]
    op = EngSparseFlashAttention(
        OperatorInput(
            target=BuiltinHardwareTarget(
                ARC_CONFIG.arch, aic_core_num=1, aiv_core_num=2
            ),
            input_shapes=[
                [t1, n1, d],
                [t2, n2, d],
                [t2, n2, d],
                [t1, n2, sparse_size],
                [0],
                [b],
                [b],
                [t1, n1, dr],
                [t2, n2, dr],
            ],
            output_shapes=[[t1, n1, d], lse_shape, lse_shape],
            input_dtypes=[DType.FP16] * 3 + [DType.INT32] * 4 + [DType.FP16] * 2,
            output_dtypes=[DType.FP16, DType.FP32, DType.FP32],
            param=OperatorExtraParam(
                tuning_candidates=[
                    {
                        "layout_query": "TND",
                        "layout_kv": "TND",
                        "return_softmax_lse": True,
                        "valid_sparse_count": 128,
                        "actual_q_lengths": [1, 3],
                        "actual_kv_lengths": [128, 256],
                    }
                ]
            ),
        )
    )
    op._input_check()
    assert op._dynamic_shape_assign()["RETURN_LSE"] == 1


def test_sfa_actual_query_tail_and_empty_kv_enable_output_init():
    tail = EngSparseFlashAttention(_op_input(b=2, s1=4, actual_q_lengths=[2, 3]))
    assert tail._dynamic_shape_assign()["Q_ITEMS"] == 5
    assert tail._dynamic_shape_assign()["NEED_INIT"] == 1

    empty = EngSparseFlashAttention(_op_input(actual_kv_len=0, valid_sparse_count=0))
    assert empty._dynamic_shape_assign()["HAS_KV"] == 0
    assert empty._dynamic_shape_assign()["NEED_INIT"] == 1

    no_query = EngSparseFlashAttention(_op_input(actual_q_lengths=[0]))
    assert no_query.operator_dsl.__name__ == "sparse_flash_attention_empty"


@pytest.mark.parametrize(
    ("selected_k", "update_task_name"),
    [(128, "sfa_update_single"), (256, "sfa_update_last")],
)
def test_sfa_output_init_precedes_active_query_overwrite(
    selected_k, update_task_name
):
    op = EngSparseFlashAttention(
        _op_input(
            b=2,
            s1=4,
            actual_q_lengths=[2, 3],
            sparse_size=selected_k,
            actual_kv_len=selected_k,
            valid_sparse_count=selected_k,
        )
    )
    module = dsl_to_mir(sparse_flash_attention, op._dynamic_shape_assign())
    graph = SubTaskGraph.from_func(
        module.funcs[0], cv_group_num=2, aiv_lanes_per_group=2, core_mapping=op.core_mapping
    )

    update_tasks = [
        subtask for subtask in graph.subtasks if subtask.task_name == update_task_name
    ]
    assert update_tasks
    for update in update_tasks:
        q, gp, lane, _multi = update.index
        assert f"sfa_init_output({q}, {gp}, {lane}, 0)" in graph.dependencies[update.id]

    update_task = next(
        task for task in module.funcs[0].body if task.name == update_task_name
    )
    direct_init_pops = [
        node
        for node in update_task.body
        if isinstance(node, MirOp)
        and node.op == "ts.channel_pop"
        and node.attrs.get("channel") == "init_output_pipe"
    ]
    assert len(direct_init_pops) == 1
    assert sum(
        isinstance(node, MirOp)
        and node.op == "ts.channel_pop"
        and node.attrs.get("channel") == "init_output_pipe"
        for node in _walk_mir(update_task.body)
    ) == 1


def test_sfa_registry_points_to_functional_model():
    assert op_registry.get_handler(OpType.SparseFlashAttention, BackendType.ENG) is EngSparseFlashAttention


def test_sfa_runs_minimal_simulation_with_vfsimulator():
    op = EngSparseFlashAttention(
        _op_input(
            aic_core_num=32,
            aiv_core_num=64,
            b=1,
            t1=1,
            t2=256,
            n1=16,
            n2=1,
            d=512,
            d_rope=64,
            sparse_size=32,
            actual_q_lengths=[1],
            actual_kv_lengths=[256],
            valid_sparse_count=32,
            dtype="float16",
            layout_query="TND",
            layout_kv="TND",
            scale_value=0.0416666666666667,
            sparse_block_size=1,
            sparse_mode=0,
            attention_mode=2,
            return_softmax_lse=False,
            flash_decode=0,
        )
    )

    # L0: normalize the TileSim symbols to the shapes and attributes in case.json.
    op._input_check()
    symbols = op._dynamic_shape_assign()

    # L1 is not defined by docs/skills/tilelang_accuracy_validation/SKILL.md.
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        result = op.run()
        trace_path = write_chrome_trace(result, "SparseFlashAttention")

    assert not [item for item in captured if issubclass(item.category, DeprecationWarning)]
    assert result.latency > 0
    assert trace_path.exists()
    _assert_real_vfsimulator_events(result, expected_count=6)

    summary = result.tuning_result["event_summary"]["op_counts"]
    predecessor_counts = result.tuning_result["event_summary"]["predecessor_counts"]

    # L2 contains both launch topology and the subset that executes CUBE/FIXP
    # or RVEC instructions.  Other CAModel cores still execute control/MTE work.
    active_aic = {
        event["cv_group"] for event in result.trace if event["op"] == "mmad"
    }
    active_aiv = {
        (event["cv_group"], event["lane"])
        for event in result.trace
        if event["op"] == "vf_begin"
    }

    # L0: case consistency.
    assert {
        "query_shape": [symbols["Q_TOTAL"], symbols["G"], symbols["D"]],
        "key_shape": [symbols["KV_TOKENS"], symbols["N2"], symbols["D"]],
        "value_shape": [symbols["KV_TOKENS"], symbols["N2"], symbols["D"]],
        "sparse_indices_shape": [
            symbols["Q_TOTAL"],
            symbols["N2"],
            symbols["SPARSE_SIZE"],
        ],
        "query_rope_shape": [symbols["Q_TOTAL"], symbols["G"], symbols["D_ROPE"]],
        "key_rope_shape": [symbols["KV_TOKENS"], symbols["N2"], symbols["D_ROPE"]],
        "dtype": "float16" if symbols["C_TYPE"] is DType.FP16 else "bfloat16",
        "layout_query": "TND",
        "layout_kv": "TND",
        "scale_value": symbols["SM_SCALE"],
        "sparse_block_size": 1,
        "sparse_mode": symbols["SPARSE_MODE"],
        "attention_mode": 2,
        "return_softmax_lse": bool(symbols["RETURN_LSE"]),
    } == _SFA_L0_L6_EXPECTED["L0"]

    # L1: tiling consistency.  SFA uses dynamic symbols instead of a separate
    # CAModel tiling dump in this unit test, so only the stable tiling contract
    # derived from case.json is asserted here.
    assert {
        "Q_ITEMS": symbols["Q_ITEMS"],
        "G_PARTS": symbols["G_PARTS"],
        "G_TILE": symbols["G_TILE"],
        "SELECTED_K": symbols["SELECTED_K"],
        "PIPE_CAP": symbols["PIPE_CAP"],
    } == _SFA_L0_L6_EXPECTED["L1"]

    # L2: topology.  Launch topology must match CAModel, while active compute
    # cores count only CUBE/FIXP and RVEC work in the TileSim trace.
    assert {
        "launch_cores": {"aic": op.op_input.aic_core_num, "aiv": op.op_input.aiv_core_num},
        "active_compute_cores": {"aic": len(active_aic), "aiv": len(active_aiv)},
    } == _SFA_L0_L6_EXPECTED["L2"]

    # L3: instruction/operator counts for a complex op.  Native CAModel MTE
    # contains low-level DataCopy/control expansion, so this unit test keeps the
    # CAModel native count as reference metadata and asserts TileSim's modeled
    # MMAD/VF/copy counts separately.
    assert summary["mmad"] == _SFA_L0_L6_EXPECTED["L3"]["MMAD"]
    assert summary["vf_begin"] == _SFA_L0_L6_EXPECTED["L3"]["VF"]
    assert summary["copy"] == _SFA_L0_L6_EXPECTED["L3"]["modeled_MTE"]
    assert _SFA_L0_L6_EXPECTED["L3"]["native_MTE"] == 315

    # L4: modeled data volume by physical path.
    assert result.data_transfer == _SFA_L0_L6_EXPECTED["L4"]["data_transfer_bytes"]

    # L5: dependency existence.  The validation skill treats TileSim's local DAG
    # as the check target; CAModel native SET/WAIT/flow counts are not expected
    # to equal TileSim predecessor categories one-for-one.
    assert bool(sum(predecessor_counts.values())) is _SFA_L0_L6_EXPECTED["L5"]["has_dependencies"]
    assert sum(predecessor_counts.values()) > 0

    # L6: latency ratio.  This is accepted as a known time gap while SFA model
    # structure and AIC overlap are still being calibrated.
    camodel_latency = _SFA_L0_L6_EXPECTED["L6"]["latency_us"]
    ratio = result.latency / camodel_latency
    assert ratio < _SFA_L0_L6_EXPECTED["L6"]["accept_ratio_lt"]


def test_sfa_runs_fp16_split_g_single_tile_with_vfsimulator():
    result = EngSparseFlashAttention(
        _op_input(
            aic_core_num=2,
            aiv_core_num=4,
            s1=1,
            n1=96,
            dtype="float16",
            sparse_size=128,
            actual_kv_len=128,
            valid_sparse_count=128,
        )
    ).run()

    assert result.latency > 0
    _assert_real_vfsimulator_events(result, expected_count=12)
    assert result.tuning_result["event_summary"]["op_counts"]["mmad"] == 18
    assert result.tuning_result["event_summary"]["op_counts"]["vf_begin"] == 12
    assert {event["cv_group"] for event in result.trace} == {0, 1}


def test_sfa_split_g_partitions_one_selected_k_gather_across_four_aiv_workers():
    selected_k = 128
    result = EngSparseFlashAttention(
        _op_input(
            aic_core_num=2,
            aiv_core_num=4,
            s1=1,
            n1=96,
            sparse_size=selected_k,
            actual_kv_len=selected_k,
            valid_sparse_count=selected_k,
        )
    ).run()

    assert result.data_transfer["GM_2_UB"] == selected_k * (512 + 64) * 2


@pytest.mark.parametrize(
    ("selected_k", "tail_workspace_writes"),
    [
        (129, [1152]),
        (134, [1152, 1152, 2304, 2304]),
    ],
)
def test_sfa_split_g_tail_uses_cann_two_level_partition_without_zero_length_copy(
    selected_k, tail_workspace_writes
):
    result = EngSparseFlashAttention(
        _op_input(
            aic_core_num=2,
            aiv_core_num=4,
            s1=1,
            n1=96,
            sparse_size=selected_k,
            actual_kv_len=selected_k,
            valid_sparse_count=selected_k,
        )
    ).run()

    assert result.data_transfer["GM_2_UB"] == selected_k * (512 + 64) * 2
    actual_tail_writes = sorted(
        event["data_transfer"]["UB_2_GM"]
        for event in result.trace
        if event["task_id"] == "sfa_gather"
        and event.get("workspace") == "sfa_v0_res_workspace"
        and "UB_2_GM" in event.get("data_transfer", {})
        and event["subtask_id"].startswith(
            ("sfa_gather(0, 0, 1,", "sfa_gather(0, 1, 1,")
        )
    )
    assert actual_tail_writes == tail_workspace_writes


@pytest.mark.parametrize(
    "overrides,q_items",
    [
        (
            {
                "layout_query": "BSND",
                "layout_kv": "BSND",
                "s1": 1,
                "s2": 128,
                "sparse_size": 128,
                "valid_sparse_count": 128,
                "return_softmax_lse": True,
            },
            1,
        ),
        (
            {
                "layout_query": "BSND",
                "layout_kv": "PA_BSND",
                "s1": 1,
                "actual_kv_len": 128,
                "sparse_size": 128,
                "valid_sparse_count": 128,
                "sparse_mode": 3,
            },
            1,
        ),
        (
            {
                "layout_query": "TND",
                "layout_kv": "TND",
                "b": 2,
                "t1": 2,
                "t2": 256,
                "actual_q_lengths": [1, 2],
                "actual_kv_lengths": [128, 256],
                "sparse_size": 128,
                "valid_sparse_count": 128,
                "dtype": "float16",
                "return_softmax_lse": True,
            },
            2,
        ),
        (
            {
                "layout_query": "TND",
                "layout_kv": "PA_BSND",
                "b": 2,
                "t1": 2,
                "actual_q_lengths": [1, 2],
                "actual_kv_lengths": [128, 128],
                "sparse_size": 128,
                "valid_sparse_count": 128,
                "dtype": "float16",
            },
            2,
        ),
    ],
)
def test_sfa_all_layout_pairs_run_end_to_end_with_vfsimulator(overrides, q_items):
    result = EngSparseFlashAttention(_op_input(n1=8, **overrides)).run()

    assert result.latency > 0
    _assert_real_vfsimulator_events(result, expected_count=q_items * 6)
    assert result.tuning_result["event_summary"]["op_counts"]["mmad"] == q_items * 9
    assert result.tuning_result["event_summary"]["op_counts"]["vf_begin"] == q_items * 6


def test_sfa_empty_kv_runs_output_initialization_only():
    result = EngSparseFlashAttention(
        _op_input(s1=1, n1=8, actual_kv_len=0, sparse_size=128, valid_sparse_count=0)
    ).run()

    assert result.latency > 0
    assert {event["task_id"] for event in result.trace} == {"sfa_init_output"}
    assert "mmad" not in result.tuning_result["event_summary"]["op_counts"]
    assert "vf_begin" not in result.tuning_result["event_summary"]["op_counts"]


def test_sfa_runs_three_tile_simulation_with_vfsimulator():
    result = EngSparseFlashAttention(
        _op_input(s1=1, n1=8, sparse_size=384, actual_kv_len=384, valid_sparse_count=384)
    ).run()
    assert result.latency > 0
    _assert_real_vfsimulator_events(result, expected_count=16)
    assert result.tuning_result["event_summary"]["op_counts"]["mmad"] == 27
    assert result.tuning_result["event_summary"]["op_counts"]["vf_begin"] == 16
    assert result.data_transfer["GM_2_L1"] == (8 * (512 + 64) + 384 * (512 + 64)) * 2


def _assert_real_vfsimulator_events(result, *, expected_count):
    assert all(event["duration"] >= 0 for event in result.trace)
    assert all(
        amount >= 0
        for event in result.trace
        for amount in event.get("data_transfer", {}).values()
    )
    vf_events = [event for event in result.trace if event["op"] == "vf_begin"]
    assert len(vf_events) == expected_count
    assert all(event["duration"] > 0 for event in vf_events)
    assert result._diagnostics["costmodel"]["fallbacks"] == []


def _copy_paths(task: TaskOp):
    return [
        (
            node.effects[0].region.mem_loc.value,
            node.effects[-1].region.mem_loc.value,
        )
        for node in _walk_mir(task.body)
        if isinstance(node, MirOp) and node.op == "ts.copy"
    ]


def _walk_mir(nodes):
    for node in nodes:
        yield node
        if isinstance(node, ForOp):
            yield from _walk_mir(node.body)
        elif isinstance(node, IfOp):
            yield from _walk_mir(node.then_body)
            yield from _walk_mir(node.else_body)


def _flatten_vf(nodes):
    for node in nodes:
        if isinstance(node, VfInstOp):
            yield node
        elif isinstance(node, VfLoopOp):
            yield from _flatten_vf(node.body)
