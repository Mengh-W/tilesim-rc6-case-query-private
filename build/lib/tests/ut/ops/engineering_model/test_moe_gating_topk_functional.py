from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.tile_op_costmodel.entity import TileOpLatency
from core.common.entity import BackendType, CoreUnit, DType, MemLoc, OpType
from core.common.op_registry import op_registry
from core.common.trace_export import write_chrome_trace
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.core import MirOp
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp
from ops.eng.moe_gating_topk.a2a3 import EngMoeGatingTopK as EngMoeGatingTopKA2A3
from ops.eng.moe_gating_topk.a5 import EngMoeGatingTopKA5
from ops.eng.moe_gating_topk.a5.tiling import (
    replay_moe_gating_topk_a5_tiling,
)
from ops.eng.moe_gating_topk import EngMoeGatingTopK


REPO_ROOT = Path(__file__).resolve().parents[4]
A5_CONFIG = BuiltinHardwareTarget(ArchName.N950PR_9599)
A2A3_CONFIG = BuiltinHardwareTarget(ArchName.N910B1)


def _dict_op(
    rows=1,
    experts=64,
    *,
    k=8,
    dtype="FP32",
    bias=False,
    k_group=1,
    group_count=1,
    group_select_mode=0,
    renorm=0,
    norm_type=0,
    out_flag=False,
    input_ids_dtype=None,
    tid2eid_dtype=None,
    target=A5_CONFIG,
    aiv_cores=64,
    **overrides,
):
    data = {
        "input_shape": [rows, experts],
        "input_dtype": dtype,
        "k": k,
        "k_group": k_group,
        "group_count": group_count,
        "group_select_mode": group_select_mode,
        "renorm": renorm,
        "norm_type": norm_type,
        "out_flag": out_flag,
    }
    if bias:
        data["bias_shape"] = [experts]
    if input_ids_dtype is not None or tid2eid_dtype is not None:
        data["input_ids_shape"] = [rows]
        data["tid2eid_shape"] = [17, k]
        if input_ids_dtype is not None:
            data["input_ids_dtype"] = input_ids_dtype
        if tid2eid_dtype is not None:
            data["tid2eid_dtype"] = tid2eid_dtype
    data.update(overrides)
    return EngMoeGatingTopKA5(
        EngMoeGatingTopKA5.op_input_convert(
            {
                "target": BuiltinHardwareTarget(
                    target.arch, aiv_core_num=aiv_cores
                ),
                "input_dict": data,
            }
        )
    )


def _formal_op():
    return EngMoeGatingTopKA5(
        EngMoeGatingTopKA5.op_input_convert(
            {
                "target": BuiltinHardwareTarget(A5_CONFIG.arch, aiv_core_num=64),
                "input_shapes": [[2, 64], [64]],
                "output_shapes": [[2, 8], [2, 8], [2, 64]],
                "input_dtypes": ["FP16", "FP16"],
                "output_dtypes": ["FP16", "INT32", "FP32"],
                "extra_param": {"k": 8, "norm_type": 1, "out_flag": True},
            }
        )
    )


def _walk(nodes):
    for node in nodes:
        yield node
        for attr in ("body", "then_body", "else_body"):
            child = getattr(node, attr, None)
            if child:
                yield from _walk(child)


def _vf_ops(op):
    op._input_check()
    dynamic = op._dynamic_shape_assign()
    module = dsl_to_mir(op.operator_dsl, dynamic)
    return [node for node in _walk(module.funcs[0].body) if isinstance(node, MirOp) and node.op == "ts.vf"]


def _flatten_vinst(nodes):
    result = []
    for node in nodes:
        if isinstance(node, VfInstOp):
            result.append(node)
        elif isinstance(node, VfLoopOp):
            result.extend(_flatten_vinst(node.body))
    return result


def _install_vf_stub(monkeypatch):
    import core.backend.evaluation.duration_provider as cost_model

    def predict_stub(*args, **kwargs):
        return TileOpLatency(latency=0.01, cycles=16, unit_latency={CoreUnit.VEC: 0.01})

    monkeypatch.setattr(cost_model, "predict_vf_latency", predict_stub)


@pytest.mark.parametrize(
    "kwargs,primary,key",
    [
        ({"expert_count": 64, "k": 8}, "TOPK_SMALL", 10000),
        ({"expert_count": 128, "k": 80}, "TOPK_LARGE", 10000),
        ({"expert_count": 72, "k": 8, "k_group": 3, "group_count": 9}, "GROUP_SINGLE_SMALL", 10000),
        ({"expert_count": 256, "k": 80, "k_group": 2, "group_count": 4}, "GROUP_SINGLE_LARGE", 10000),
        ({"expert_count": 72, "k": 8, "k_group": 5, "group_count": 9}, "GROUP_MULTI_SMALL", 10000),
        ({"expert_count": 256, "k": 80, "k_group": 5, "group_count": 8}, "GROUP_MULTI_LARGE", 10000),
        ({"expert_count": 64, "k": 8, "input_ids_dtype": "INT32", "tid2eid_dtype": "INT64"}, "HASH_I32_I64", 10001),
        ({"expert_count": 64, "k": 8, "input_ids_dtype": "INT32", "tid2eid_dtype": "INT32"}, "HASH_I32_I32", 10002),
        ({"expert_count": 64, "k": 8, "input_ids_dtype": "INT64", "tid2eid_dtype": "INT64"}, "HASH_I64_I64", 10003),
        ({"expert_count": 64, "k": 8, "input_ids_dtype": "INT64", "tid2eid_dtype": "INT32"}, "HASH_I64_I32", 10004),
    ],
)
def test_independent_host_replay_covers_every_primary_path(kwargs, primary, key):
    tiling = replay_moe_gating_topk_a5_tiling(row_count=113, total_core_num=64, **kwargs)
    assert tiling.primary_branch == primary
    assert tiling.tiling_key == key
    assert tiling.perCoreRowCount == 2
    assert tiling.needCoreNum == 57
    assert tiling.lastCoreRowCount == 1


def test_group_merge_depth_and_simplified_normalization_match_host():
    grouped = replay_moe_gating_topk_a5_tiling(
        row_count=1,
        expert_count=512,
        k=8,
        k_group=17,
        group_count=32,
        total_core_num=64,
    )
    assert grouped.vmsCount == 2
    assert grouped.mergeRemainder == 1
    assert grouped.groupCount == 32
    simplified = replay_moe_gating_topk_a5_tiling(
        row_count=1,
        expert_count=64,
        k=8,
        k_group=8,
        group_count=8,
        total_core_num=64,
    )
    assert (simplified.kGroup, simplified.groupCount) == (1, 1)
    assert simplified.primary_branch == "TOPK_SMALL"


@pytest.mark.parametrize(
    "kwargs,alignment,norm",
    [
        ({"expert_count": 64, "k": 8}, "EA", "SOFTMAX_RAW"),
        ({"expert_count": 65, "k": 8, "renorm": 1}, "EP", "SOFTMAX_RENORM"),
        (
            {"expert_count": 64, "k": 8, "k_group": 2, "group_count": 4},
            "SORT32",
            "SOFTMAX_RAW",
        ),
        (
            {"expert_count": 256, "k": 8, "k_group": 2, "group_count": 4},
            "SORT_GENERAL_A",
            "SOFTMAX_RAW",
        ),
        (
            {
                "expert_count": 200,
                "k": 8,
                "k_group": 2,
                "group_count": 5,
                "group_select_mode": 1,
                "norm_type": 2,
            },
            "SORT_GENERAL_P",
            "SOFTPLUS_RENORM",
        ),
    ],
)
def test_alignment_norm_and_group_score_axes_are_explicit(kwargs, alignment, norm):
    tiling = replay_moe_gating_topk_a5_tiling(row_count=1, total_core_num=64, **kwargs)
    assert tiling.alignment_branch == alignment
    assert tiling.norm_branch == norm


def test_formal_public_contract_and_source_attributes_are_preserved():
    op = _formal_op()
    op._input_check()
    dynamic = op._dynamic_shape_assign()
    assert op._tiling_result.branch_id == "TOPK_SMALL_FP16_SIGMOID_RENORM_BIAS_OUT_EA"
    assert dynamic["ROW"] == 2
    assert dynamic["EXPERT"] == 64
    assert dynamic["K"] == 8
    assert dynamic["NEED_NORM"] == 1


@pytest.mark.parametrize(
    "op,match",
    [
        (_dict_op(rows=0), "row count"),
        (_dict_op(experts=2049), "expert count"),
        (_dict_op(k=0), "k must"),
        (_dict_op(k=65, experts=64), "k must"),
        (_dict_op(group_count=3, experts=64), "divisible"),
        (_dict_op(k_group=3, group_count=2), "k_group"),
        (_dict_op(group_select_mode=2), "group_select_mode"),
        (_dict_op(renorm=2), "renorm"),
        (_dict_op(norm_type=3), "norm_type"),
        (_dict_op(dtype="INT32"), "x dtype"),
        (_dict_op(output_shape=[1, 7]), "y shape"),
        (_dict_op(expert_idx_dtype="INT64"), "expert_idx dtype"),
        (_dict_op(out_dtype="FP16"), "out dtype"),
        (_dict_op(k=65, experts=128, input_ids_dtype="INT32", tid2eid_dtype="INT32"), "k <= 64"),
        (
            _dict_op(k_group=1, group_count=2, input_ids_dtype="INT32", tid2eid_dtype="INT32"),
            "simplified",
        ),
    ],
)
def test_rejected_public_and_host_cases_raise_explicit_errors(op, match):
    with pytest.raises(ValueError, match=match):
        op._input_check()


def test_explicit_aiv_core_count_drives_moe_tiling():
    op = _dict_op(rows=97, experts=64, aiv_cores=48)
    op._input_check()
    op._dynamic_shape_assign()

    assert op._tiling_result.perCoreRowCount == 3
    assert op._tiling_result.needCoreNum == 33


def test_single_hash_optional_input_is_ignored_and_uses_topk_like_source_host():
    op = _dict_op(input_ids_shape=[999])
    op._input_check()
    op._dynamic_shape_assign()
    assert op._tiling_result.hashFlag == 0
    assert op._tiling_result.primary_branch == "TOPK_SMALL"


@pytest.mark.parametrize(
    "op,expected_ids",
    [
        (
            _dict_op(),
            ["SoftMaxGenericND", "SoftMaxScore", "GatherOutComputeSmallK"],
        ),
        (
            _dict_op(experts=128, k=80),
            [
                "SoftMaxGenericND", "SoftMaxScore",
                "GatherOutComputeLargeK",
            ],
        ),
        (
            _dict_op(experts=128, k=80, norm_type=1),
            [
                "ComputeWithSigmoid",
                "GatherOutComputeLargeK",
            ],
        ),
        (
            _dict_op(experts=72, k=8, k_group=5, group_count=9),
            [
                "PadSoftMaxInput", "SoftMaxGenericND", "SoftMaxScore",
                "SelectTopKGroupIndex",
                "SelectTopKAfterSort",
                "GatherOutComputeSmallK",
            ],
        ),
        (
            _dict_op(input_ids_dtype="INT32", tid2eid_dtype="INT64"),
            ["SoftMaxGenericND", "SoftMaxScore", "HashIndexCast", "HashGatherOutCompute"],
        ),
    ],
)
def test_vf_lowering_preserves_primary_source_stage_ids_and_ub_effects(op, expected_ids):
    vf_ops = _vf_ops(op)
    assert [vf.attrs["_vf_config"]["vf_id"] for vf in vf_ops] == expected_ids
    placeholders = []
    for vf in vf_ops:
        external_values = [*vf.inputs, *vf.outputs]
        assert external_values
        assert all(value.attrs.get("mem_loc") is MemLoc.UB for value in external_values)
        placeholders.extend(
            inst
            for inst in _flatten_vinst(vf.attrs["_vf_root"].body)
            if inst.inst.value == "VPLACEHOLDER"
        )
    assert all(inst.config.get("reason") != "vf_external_instruction" for inst in placeholders)
    assert all({"source_op", "source_api", "reason"} <= set(inst.config or {}) for inst in placeholders)


def test_sigmoid_bias_and_selected_score_normalization_share_source_vf_stages():
    vf_ops = _vf_ops(_dict_op(norm_type=1, bias=True))
    vf_ids = [vf.attrs["_vf_config"]["vf_id"] for vf in vf_ops]
    assert vf_ids == ["ComputeWithSigmoid", "GatherOutComputeSmallK"]
    assert "AddBiasToSelectionScore" not in vf_ids
    assert "FinalizeSelectedScores" not in vf_ids


def test_softmax_stage_models_max_exp_sum_and_divide():
    softmax = _vf_ops(_dict_op())[0]
    mnemonics = {
        inst.inst.value
        for inst in _flatten_vinst(softmax.attrs["_vf_root"].body)
    }
    assert {"VCMAX", "VEXPDIF", "VCADD", "VDIV"} <= mnemonics


PRIMARY_CASES = [
    {},
    {"experts": 128, "k": 80},
    {"experts": 72, "k": 8, "k_group": 3, "group_count": 9},
    {"experts": 256, "k": 80, "k_group": 2, "group_count": 4},
    {"experts": 72, "k": 8, "k_group": 5, "group_count": 9},
    {"experts": 256, "k": 80, "k_group": 5, "group_count": 8},
    {"input_ids_dtype": "INT32", "tid2eid_dtype": "INT64"},
    {"input_ids_dtype": "INT32", "tid2eid_dtype": "INT32"},
    {"input_ids_dtype": "INT64", "tid2eid_dtype": "INT64"},
    {"input_ids_dtype": "INT64", "tid2eid_dtype": "INT32"},
]


@pytest.mark.parametrize("case", PRIMARY_CASES)
def test_every_primary_path_runs_e2e_with_exact_external_bytes(monkeypatch, case):
    _install_vf_stub(monkeypatch)
    op = _dict_op(rows=3, **case)
    result = op.run()
    tiling = op._tiling_result
    parsed = op._parse_case()
    x_bytes = int(parsed.x_dtype.size)
    expected_in = 3 * tiling.expertCount * x_bytes
    if tiling.addBias:
        expected_in += tiling.needCoreNum * tiling.expertCount * x_bytes
    if tiling.hashFlag:
        expected_in += 3 * int(parsed.input_ids_dtype.size)
        expected_in += 3 * tiling.k * int(parsed.tid2eid_dtype.size)
    expected_out = 3 * tiling.k * (x_bytes + 4)
    if tiling.outFlag:
        expected_out += 3 * tiling.expertCount * 4
    assert result.latency > 0
    assert result.data_transfer["GM_2_UB"] == expected_in
    assert result.data_transfer["UB_2_GM"] == expected_out
    assert len(result.tuning_result["schedule"]["subtask_order"]) == tiling.needCoreNum
    assert result.tuning_result["schedule"]["core_mapping"] == "linear_index"
    assert result._diagnostics["costmodel"]["fallbacks"] == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"experts": 8, "k": 2, "dtype": "FP16", "norm_type": 1, "bias": True, "out_flag": True},
        {"experts": 8, "k": 2, "dtype": "BF16", "norm_type": 2, "renorm": 1},
        {"experts": 8, "k": 2, "dtype": "FP32", "norm_type": 0, "renorm": 0},
        {"experts": 128, "k": 80},
        {"experts": 72, "k": 8, "k_group": 5, "group_count": 9},
        {"input_ids_dtype": "INT32", "tid2eid_dtype": "INT64"},
    ],
)
def test_real_vfsimulator_prices_external_sort_and_retains_other_gaps(kwargs):
    op = _dict_op(**kwargs)
    result = op.run()
    vf_events = [event for event in result.trace if event["op"] == "vf_begin"]
    assert vf_events
    assert result._diagnostics["costmodel"]["fallbacks"] == []
    assert not any("VBS32" in str(item) or "VMS4V2" in str(item)
                   for item in result._diagnostics["costmodel"]["placeholders"])
    sort_events = [event for event in result.trace if event["op"] in {"sort", "mrgsort"}]
    assert bool(sort_events) == ("tid2eid_dtype" not in kwargs)
    if sort_events:
        # Independent arithmetic: 128 keys -> Sort32 repeat=4 + one merge;
        # nine padded groups selecting five -> 9*51 + 51 + 51 + 105 + 105.
        expected_cycles = {8: 51, 128: 204, 72: 771}[kwargs["experts"]]
        assert sum(event["cycles"] for event in sort_events) == expected_cycles
        by_id = {event["event_id"]: event for event in result.trace}
        for event in sort_events:
            metadata = event["costmodel"]
            assert metadata["execution_domain"] == "outside_vf"
            assert metadata["timing_scope"] == "sort_instructions_only"
            details = metadata.get("external_sort_instructions", [])
            assert sum(item["cycles"] for item in details) == event["cycles"]
            assert event["duration"] == pytest.approx(event["cycles"] / 1800)
            assert event["predecessors"]
            for pred in event["predecessors"]:
                assert by_id[pred["event_id"]]["end"] <= event["start"] + 1e-12


def test_bias_out_and_hash_external_traffic_axes(monkeypatch):
    _install_vf_stub(monkeypatch)
    op = _dict_op(
        rows=2,
        experts=64,
        k=8,
        dtype="FP16",
        bias=True,
        out_flag=True,
        input_ids_dtype="INT64",
        tid2eid_dtype="INT32",
    )
    result = op.run()
    assert result.data_transfer["GM_2_UB"] == 2 * 64 * 2 + 2 * 64 * 2 + 2 * 8 + 2 * 8 * 4
    assert result.data_transfer["UB_2_GM"] == 2 * 8 * 2 + 2 * 8 * 4 + 2 * 64 * 4


def test_registry_dispatches_to_architecture_specific_moe_gating_topk():
    assert op_registry.get_handler(OpType.MoeGatingTopK, BackendType.ENG) is EngMoeGatingTopK

    a5_op = _dict_op()
    assert isinstance(EngMoeGatingTopK(a5_op.op_input), EngMoeGatingTopKA5)

    a2a3_input = EngMoeGatingTopK.op_input_convert(
        {
            "target": BuiltinHardwareTarget(A2A3_CONFIG.arch, aiv_core_num=48),
            "input_shapes": [[8, 16]],
            "output_shapes": [[8, 16]],
            "input_dtypes": ["FP16"],
            "output_dtypes": ["FP16"],
        }
    )
    assert isinstance(EngMoeGatingTopK(a2a3_input), EngMoeGatingTopKA2A3)


def test_moe_gating_topk_dispatcher_accepts_arch_enum_without_stringifying_it():
    op_input = EngMoeGatingTopK.op_input_convert(
        {
            "target": BuiltinHardwareTarget(ArchName.N950PR_9599, aiv_core_num=64),
            "input_dict": {
                "input_shape": [1, 64],
                "input_dtype": "FP32",
                "k": 8,
                "k_group": 1,
                "group_count": 1,
                "group_select_mode": 0,
                "renorm": 0,
                "norm_type": 0,
                "out_flag": False,
            },
        }
    )

    assert isinstance(EngMoeGatingTopK(op_input), EngMoeGatingTopKA5)


def test_representative_case_writes_valid_chrome_trace(monkeypatch, tmp_path):
    _install_vf_stub(monkeypatch)
    result = _dict_op(rows=2, experts=72, k=8, k_group=5, group_count=9).run()
    trace_path = write_chrome_trace(result, "MoeGatingTopK", path=tmp_path / "group_multi_trace.json")
    payload = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    assert payload["displayTimeUnit"] == "us"
    assert payload["traceEvents"]
    assert payload["metadata"]["event_count"] == len(result.trace)
