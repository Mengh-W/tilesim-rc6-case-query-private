from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.tile_op_costmodel.entity import TileOpLatency
from core.common.backend_config import CostModelSuite
from core.common.entity import BackendType, CoreUnit, DType, MemLoc, OpType
from core.common.op_registry import op_registry
from core.common.trace_export import write_chrome_trace
from core.common.vinst import VInst
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.core import MirOp
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp
from ops.eng.rms_norm.a2a3 import EngRmsNorm as EngRmsNormA2A3
from ops.eng.rms_norm.a5 import EngRmsNormA5
from ops.eng.rms_norm.a5.tiling import (
    replay_rms_norm_a5_tiling,
)
from ops.eng.rms_norm import EngRmsNorm


REPO_ROOT = Path(__file__).resolve().parents[4]
A5_CONFIG = BuiltinHardwareTarget(ArchName.N950PR_9599, aic_core_num=32, aiv_core_num=64)
A2A3_CONFIG = BuiltinHardwareTarget(ArchName.N910B1)
LEGAL_DTYPE_PAIRS = [
    ("FP16", "FP16"),
    ("FP16", "FP32"),
    ("BF16", "BF16"),
    ("BF16", "FP32"),
    ("FP32", "FP32"),
]
ALGORITHM_CASES = [
    (64, "NORMAL_R1"),
    (128, "NORMAL_R2"),
    (1024, "NORMAL_R3"),
    (12288, "NORMAL_R4"),
    (20000, "SPLIT_SMALL"),
    (25000, "SPLIT_LARGE"),
    (32768, "SPLIT_EXACT"),
]


def _dict_op(
    shape,
    *,
    x_dtype="FP32",
    gamma_dtype="FP32",
    gamma_shape=None,
    y_shape=None,
    rstd_shape=None,
    y_dtype=None,
    rstd_dtype="FP32",
    epsilon=1e-6,
    target=A5_CONFIG,
    aiv_cores=64,
):
    gamma_shape = list(gamma_shape) if gamma_shape is not None else [shape[-1]]
    gamma_rank = len(gamma_shape)
    inferred_rstd = list(shape[:-gamma_rank]) + [1] * gamma_rank
    input_dict = {
        "input_shape": list(shape),
        "gamma_shape": gamma_shape,
        "input_dtype": x_dtype,
        "gamma_dtype": gamma_dtype,
        "output_shape": list(shape if y_shape is None else y_shape),
        "rstd_shape": inferred_rstd if rstd_shape is None else list(rstd_shape),
        "output_dtype": y_dtype or x_dtype,
        "rstd_dtype": rstd_dtype,
        "epsilon": epsilon,
    }
    op_input = EngRmsNormA5.op_input_convert(
        {
            "target": BuiltinHardwareTarget(
                target.arch, aiv_core_num=aiv_cores
            ),
            "input_dict": input_dict,
        }
    )
    return EngRmsNormA5(op_input)


def _formal_op(x_shape, gamma_shape, y_shape, rstd_shape, *, epsilon=1e-6):
    op_input = EngRmsNormA5.op_input_convert(
        {
            "target": BuiltinHardwareTarget(A5_CONFIG.arch, aiv_core_num=64),
            "input_shapes": [list(x_shape), list(gamma_shape)],
            "output_shapes": [list(y_shape), list(rstd_shape)],
            "input_dtypes": ["FP16", "FP32"],
            "output_dtypes": ["FP16", "FP32"],
            "extra_param": {"epsilon": epsilon},
        }
    )
    return EngRmsNormA5(op_input)


def _walk_mir(nodes):
    for node in nodes:
        yield node
        for attr in ("body", "then_body", "else_body"):
            child = getattr(node, attr, None)
            if child:
                yield from _walk_mir(child)


def _vf_ops(op):
    op._input_check()
    dynamic_shape = op._dynamic_shape_assign()
    module = dsl_to_mir(op.operator_dsl, dynamic_shape)
    return [
        node
        for node in _walk_mir(module.funcs[0].body)
        if isinstance(node, MirOp) and node.op == "ts.vf"
    ]


def _flatten_vinst(nodes):
    insts = []
    for node in nodes:
        if isinstance(node, VfInstOp):
            insts.append(node)
        elif isinstance(node, VfLoopOp):
            insts.extend(_flatten_vinst(node.body))
    return insts


def _install_vf_stub(monkeypatch):
    import core.backend.evaluation.duration_provider as cost_model

    def predict_stub(*args, **kwargs):
        return TileOpLatency(
            latency=0.01,
            cycles=16,
            unit_latency={CoreUnit.VEC: 0.01},
        )

    monkeypatch.setattr(cost_model, "predict_vf_latency", predict_stub)


@pytest.mark.parametrize("x_dtype,gamma_dtype", LEGAL_DTYPE_PAIRS)
@pytest.mark.parametrize("col,algorithm", ALGORITHM_CASES)
def test_host_tiling_replay_covers_all_35_reachable_branches(
    x_dtype, gamma_dtype, col, algorithm
):
    tiling = replay_rms_norm_a5_tiling(
        num_row=1,
        num_col=col,
        x_dtype=x_dtype,
        gamma_dtype=gamma_dtype,
        epsilon=1e-6,
        total_core_num=64,
        total_ub_size=512 * 1024,
    )
    assert tiling.branch_id == f"{algorithm}_{x_dtype}_{gamma_dtype}"
    assert tiling.tiling_key == (5000 if algorithm.startswith("NORMAL") else 2001)
    assert tiling.blockFactor == 1
    assert tiling.useCoreNum == 1
    assert tiling.avgFactor == pytest.approx(1.0 / col)
    if algorithm.startswith("SPLIT"):
        assert tiling.ubFactor == 16384


def test_host_tiling_replays_two_source_unit_test_key_cases():
    normal = replay_rms_norm_a5_tiling(
        num_row=512 * 24,
        num_col=128,
        x_dtype="FP16",
        gamma_dtype="FP16",
        epsilon=1e-6,
        total_core_num=64,
        total_ub_size=245760,
    )
    split = replay_rms_norm_a5_tiling(
        num_row=24,
        num_col=20000,
        x_dtype="FP32",
        gamma_dtype="FP32",
        epsilon=1e-6,
        total_core_num=64,
        total_ub_size=245760,
    )
    assert normal.tiling_key == 5000
    assert normal.mode == "NORMAL"
    assert split.tiling_key == 2001
    assert split.mode == "SPLIT_D"
    assert split.ubFactor == 8192


def test_formal_api_flattens_gamma_suffix_and_preserves_public_shapes():
    op = _formal_op([2, 3, 4], [3, 4], [2, 3, 4], [2, 1, 1], epsilon=2e-5)
    op._input_check()
    dynamic = op._dynamic_shape_assign()
    assert dynamic["ROW"] == 2
    assert dynamic["COL"] == 12
    assert dynamic["EPSILON"] == pytest.approx(2e-5)
    assert dynamic["AVG_FACTOR"] == pytest.approx(1 / 12)
    assert op._normalized_input_shape == [2, 12]
    assert op._public_y_shape == [2, 3, 4]
    assert op._public_rstd_shape == [2, 1, 1]


@pytest.mark.parametrize(
    ("shapes", "row", "col", "ub_factor"),
    [
        ([[2048, 1024], [1024]], 2048, 1024, 29),
        ([[2048, 4096], [4096]], 2048, 4096, 7),
        ([[2048, 512], [512]], 2048, 512, 32),
        ([[2048, 64, 512], [512]], 131072, 512, 60),
    ],
)
def test_supplied_shapes_select_bf16_normal_micro_api(shapes, row, col, ub_factor):
    op_input = EngRmsNormA5.op_input_convert(
        {"target": A5_CONFIG, "input_dict": {"shapes": shapes}}
    )
    op = EngRmsNormA5(op_input)
    op._input_check()
    dynamic = op._dynamic_shape_assign()

    assert (dynamic["ROW"], dynamic["COL"]) == (row, col)
    assert op._tiling_result.mode == "NORMAL"
    assert op._tiling_result.tiling_key == 5000
    assert op._tiling_result.useCoreNum == 64
    assert op._tiling_result.ubFactor == ub_factor
    assert op.costmodel_selection.suite is CostModelSuite.ASCEND_C_API
    assert op.costmodel_selection.fallback_suite is CostModelSuite.ASCEND_C_API
    assert op.branch_summary()["dtype_branch"] == {
        "x": "BF16", "gamma": "FP32", "y": "BF16", "rstd": "FP32"
    }


@pytest.mark.parametrize(
    "op,match",
    [
        (_dict_op([], gamma_shape=[]), "rank"),
        (_dict_op([1] * 9), "rank"),
        (_dict_op([2, 4], gamma_shape=[1, 2, 4]), "gamma rank"),
        (_dict_op([2, 0]), "positive"),
        (_dict_op([2, -4]), "positive"),
        (_dict_op([2, 4], gamma_shape=[2]), "trailing"),
        (_dict_op([2, 4], y_shape=[2, 3]), "y shape"),
        (_dict_op([2, 4], rstd_shape=[2, 2]), "rstd shape"),
        (_dict_op([2, 4], x_dtype="FP32", gamma_dtype="FP16"), "dtype pair"),
        (_dict_op([2, 4], y_dtype="BF16"), "y dtype"),
        (_dict_op([2, 4], rstd_dtype="FP16"), "rstd dtype"),
        (_dict_op([2, 4], epsilon=-1.0), "epsilon"),
    ],
)
def test_rejected_a5_public_cases_raise_explicit_errors(op, match):
    with pytest.raises(ValueError, match=match):
        op._input_check()


def test_normal_ub_allocations_fit_119_row_tile():
    op = _dict_op([16384, 256], x_dtype="BF16", gamma_dtype="FP32", aiv_cores=72)
    op._input_check()
    symbols = op._dynamic_shape_assign()
    assert symbols["UB_FACTOR"] == 119
    func = dsl_to_mir(op.operator_dsl, symbols).funcs[0]
    allocation_bytes = {}
    for node in _walk_mir(func.body):
        if not isinstance(node, MirOp) or node.op != "ts.alloc":
            continue
        buffer = node.outputs[0]
        if buffer.attrs["mem_loc"] != MemLoc.UB:
            continue
        dtype = buffer.attrs["dtype"]
        if not isinstance(dtype, DType):
            dtype = DType.from_str(dtype.upper())
        allocation_bytes[buffer.name] = math.prod(buffer.attrs["shape"]) * dtype.size
    assert allocation_bytes == dict(
        xa=121856, yo=121856, gl=1024, partial=3808, sums=512, rs=1024
    )
    assert sum(allocation_bytes.values()) <= 248 * 1024


def test_explicit_aiv_core_count_drives_rms_tiling():
    op = _dict_op([128, 64], aiv_cores=48)
    op._input_check()
    op._dynamic_shape_assign()

    assert op._tiling_result.blockFactor == math.ceil(128 / 48)
    assert op._tiling_result.useCoreNum <= 48


def test_nonuniform_core_tail_uses_disjoint_workspace_slots(monkeypatch):
    _install_vf_stub(monkeypatch)
    op = _dict_op([2048, 1024], x_dtype="BF16", gamma_dtype="FP32", aiv_cores=56)
    op.op_input.param.fast_mode = True

    result = op.run()

    assert op._tiling_result.useCoreNum == 56
    assert op._tiling_result.lastBlockFactor < op._tiling_result.blockFactor
    assert result.latency > 0


@pytest.mark.parametrize(
    "op,expected_ids",
    [
        (
            _dict_op([1, 64]),
            ["CalculateSquareReduceSum", "ComputeRstdNewtonRaphson", "ComputeY"],
        ),
        (
            _dict_op([1, 20000]),
            [
                "Clear_rstdLocal",
                "Clear_levels",
                "PadFormerInputs",
                "ComputeFormerImplV2",
                "ComputeSum",
                "MergeLevel1",
                "MergeLevel2",
                "LevelMerge",
                "ComputeRstd",
                "ComputeLatterY",
            ],
        ),
    ],
)
def test_vf_lowering_preserves_source_stage_ids_and_ub_only_effects(op, expected_ids):
    vf_ops = _vf_ops(op)
    assert [vf.attrs["_vf_config"]["vf_id"] for vf in vf_ops] == expected_ids
    for vf in vf_ops:
        external_values = [*vf.inputs, *vf.outputs]
        assert external_values
        assert all(value.attrs.get("mem_loc") in (MemLoc.UB, "UB") for value in external_values)
        placeholders = [
            inst
            for inst in _flatten_vinst(vf.attrs["_vf_root"].body)
            if inst.inst is VInst.VPLACEHOLDER
        ]
        assert all(
            {"source_op", "source_api", "reason"} <= set(inst.config or {})
            for inst in placeholders
        )


@pytest.mark.parametrize("dtype", ["FP16", "BF16", "FP32"])
def test_normal_dtype_paths_lower_to_vinst_only(dtype):
    gamma_dtype = "FP32" if dtype != "FP32" else "FP32"
    vf_ops = _vf_ops(_dict_op([1, 64], x_dtype=dtype, gamma_dtype=gamma_dtype))
    assert vf_ops
    assert all(_flatten_vinst(vf.attrs["_vf_root"].body) for vf in vf_ops)


@pytest.mark.parametrize("x_dtype,gamma_dtype", LEGAL_DTYPE_PAIRS)
@pytest.mark.parametrize("col,algorithm", ALGORITHM_CASES)
def test_all_35_reachable_branches_run_e2e_on_asc_micro_api(
    monkeypatch, x_dtype, gamma_dtype, col, algorithm
):
    _install_vf_stub(monkeypatch)
    op = _dict_op([1, col], x_dtype=x_dtype, gamma_dtype=gamma_dtype)
    result = op.run()
    col_repeats = math.ceil(col / op._tiling_result.ubFactor)
    if algorithm.startswith("SPLIT"):
        expected_copies = 4 * col_repeats + 1
        # Source ClearRstd/ClearLevels, Former calls, partial-tail padding,
        # pair sums, LevelMerge/Rstd, and per-chunk Y. The old expectation
        # omitted ClearLevels, pair sums and padded tail initialization.
        expected_vfs = {20000: 12, 25000: 15, 32768: 12}[col]
    else:
        expected_copies = 4
        expected_vfs = 3
    assert result.latency > 0
    # Transfer APIs retain their byte counters on the consolidated backend.
    assert result.data_transfer["GM_2_UB"] > 0
    assert result.data_transfer["UB_2_GM"] > 0
    op_counts = result.tuning_result["event_summary"]["op_counts"]
    assert op_counts["data_copy_pad"] == expected_copies
    assert "copy" not in op_counts
    assert op_counts["vf_begin"] == expected_vfs
    assert result.tuning_result["schedule"]["core_mapping"] == "linear_index"
    assert result._diagnostics["costmodel"]["fallbacks"] == []
    assert op.costmodel_selection.suite is CostModelSuite.ASCEND_C_API
    assert op.costmodel_selection.fallback_suite is CostModelSuite.ASCEND_C_API


@pytest.mark.parametrize("x_dtype,gamma_dtype", LEGAL_DTYPE_PAIRS)
def test_real_vfsimulator_normal_smoke_runs_without_fallback(x_dtype, gamma_dtype):
    op = _dict_op([1, 64], x_dtype=x_dtype, gamma_dtype=gamma_dtype)
    result = op.run()
    vf_events = [event for event in result.trace if event["op"] == "vf_begin"]
    assert vf_events
    assert result._diagnostics["costmodel"]["fallbacks"] == []


def test_bf16_normal_micro_api_resolves_tail_copy_counts():
    op = _dict_op([32, 4096], x_dtype="BF16", gamma_dtype="FP32", aiv_cores=1)
    result = op.run()
    assert op._tiling_result.ubFactor == 7
    assert result.tuning_result["event_summary"]["op_counts"]["data_copy_pad"] == 16
    assert result._diagnostics["costmodel"]["fallbacks"] == []


@pytest.mark.parametrize("x_dtype,gamma_dtype", LEGAL_DTYPE_PAIRS)
def test_real_vfsimulator_split_smoke_runs_without_fallback(x_dtype, gamma_dtype):
    op = _dict_op([1, 16385], x_dtype=x_dtype, gamma_dtype=gamma_dtype)
    result = op.run()
    vf_events = [event for event in result.trace if event["op"] == "vf_begin"]
    assert op._tiling_result.mode == "SPLIT_D"
    assert vf_events
    assert result._diagnostics["costmodel"]["fallbacks"] == []


def test_l6_proxy_latency_and_traffic_are_monotonic(monkeypatch):
    _install_vf_stub(monkeypatch)
    small = _dict_op([1, 64]).run()
    large = _dict_op([112, 64]).run()
    assert 0 < small.latency < large.latency
    assert (
        small.aiv_mte2_time
        < large.aiv_mte2_time
    )
    assert (
        small.aiv_mte3_time
        < large.aiv_mte3_time
    )


def test_registry_dispatches_to_architecture_specific_rms_norm():
    assert op_registry.get_handler(OpType.RmsNorm, BackendType.ENG) is EngRmsNorm

    a5_op = _dict_op([1, 64])
    assert isinstance(EngRmsNorm(a5_op.op_input), EngRmsNormA5)

    a2a3_input = EngRmsNormA2A3.op_input_convert(
        {
            "target": BuiltinHardwareTarget(A2A3_CONFIG.arch, aiv_core_num=48),
            "input_shapes": [[1, 128], [128], [1], [1], [1]],
            "output_shapes": [[1, 128], [1, 1]],
            "input_dtypes": ["FP16"] * 5,
            "output_dtypes": ["FP16", "FP32"],
        }
    )
    assert isinstance(EngRmsNorm(a2a3_input), EngRmsNormA2A3)


def test_rms_norm_dispatcher_accepts_arch_enum_without_stringifying_it():
    op_input = EngRmsNorm.op_input_convert(
        {
            "target": BuiltinHardwareTarget(ArchName.N950PR_9599, aiv_core_num=64),
            "input_dict": {
                "input_shape": [1, 64],
                "gamma_shape": [64],
                "input_dtype": "FP16",
                "gamma_dtype": "FP16",
                "output_shape": [1, 64],
                "rstd_shape": [1, 1],
                "output_dtype": "FP16",
                "rstd_dtype": "FP32",
                "epsilon": 1e-6,
            },
        }
    )

    assert isinstance(EngRmsNorm(op_input), EngRmsNormA5)


def test_typical_branch_writes_valid_chrome_trace(monkeypatch, tmp_path):
    _install_vf_stub(monkeypatch)
    op = _dict_op([1, 20000], x_dtype="BF16", gamma_dtype="FP32")
    result = op.run()
    trace_path = write_chrome_trace(
        result,
        "RmsNorm",
        path=tmp_path / "SPLIT_SMALL_BF16_FP32_trace.json",
    )
    payload = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    assert payload["displayTimeUnit"] == "us"
    assert payload["traceEvents"]
    assert payload["metadata"]["latency_us"] == result.latency
    assert payload["metadata"]["event_count"] == len(result.trace)
