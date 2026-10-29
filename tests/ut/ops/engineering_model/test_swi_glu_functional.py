from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.tile_op_costmodel.entity import TileOpLatency
from core.common.entity import BackendType, CoreUnit, DType, MemLoc, OpType
from core.common.op_registry import op_registry
from core.common.trace_export import write_chrome_trace
from core.common.vinst import VInst
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.core import MirOp
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp
from ops.eng.swi_glu.a5 import EngSwiGlu
from ops.eng.swi_glu.a5.tiling import (
    replay_swi_glu_a5_tiling,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
A5_CONFIG = BuiltinHardwareTarget(ArchName.N950PR_9599)


def _dict_op(shape, dtype="FP16", *, dim=-1, output_shape=None, target=A5_CONFIG, aiv_cores=64):
    input_dict = {"input_shape": list(shape), "input_dtype": dtype, "dim": dim}
    if output_shape is not None:
        input_dict["output_shape"] = list(output_shape)
    op_input = EngSwiGlu.op_input_convert(
        {
            "target": BuiltinHardwareTarget(
                target.arch, aiv_core_num=aiv_cores
            ),
            "input_dict": input_dict,
        }
    )
    return EngSwiGlu(op_input)


def _formal_op(shape, output_shape, dtype="FP16", *, output_dtype=None, dim=-1):
    output_dtype = output_dtype or dtype
    op_input = EngSwiGlu.op_input_convert(
        {
            "target": BuiltinHardwareTarget(A5_CONFIG.arch, aiv_core_num=64),
            "input_shapes": [list(shape)],
            "output_shapes": [list(output_shape)],
            "input_dtypes": [dtype],
            "output_dtypes": [output_dtype],
            "extra_param": {"dim": dim},
        }
    )
    return EngSwiGlu(op_input)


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


@pytest.mark.parametrize(
    "dtype,last_dim,rows,branch_id,tiling_key",
    [
        ("FP16", 2048, 128, "FP16_A_DB2", 1),
        ("FP16", 2050, 128, "FP16_P_DB2", 1),
        ("FP16", 2048, 1920, "FP16_A_DB2", 1),
        ("FP16", 2050, 1344, "FP16_P_DB2", 1),
        ("BF16", 2048, 128, "BF16_A_DB2", 27),
        ("BF16", 2050, 128, "BF16_P_DB2", 27),
        ("BF16", 2048, 1920, "BF16_A_DB2", 27),
        ("BF16", 2050, 1344, "BF16_P_DB2", 27),
        ("FP32", 2048, 128, "FP32_A_DB2", 0),
        ("FP32", 2050, 128, "FP32_P_DB2", 0),
        ("FP32", 2048, 1152, "FP32_A_DB2", 0),
        ("FP32", 2050, 896, "FP32_P_DB2", 0),
    ],
)
def test_host_tiling_replay_covers_dtype_alignment_and_buffer_branches(
    dtype, last_dim, rows, branch_id, tiling_key
):
    tiling = replay_swi_glu_a5_tiling(
        row_len=rows,
        col_len=last_dim // 2,
        dtype=dtype,
        total_core_num=64,
        total_ub_size=512 * 1024,
    )
    assert tiling.branch_id == branch_id
    assert tiling.tiling_key == tiling_key
    assert tiling.usedCoreNum == min(tiling.totalTileNum, 64)
    assert tiling.tileNumPerCore == math.ceil(tiling.totalTileNum / tiling.usedCoreNum)


def test_formal_api_preserves_non_last_split_axis_semantics():
    op = _formal_op([2, 4, 8], [2, 2, 8], dim=1)
    op._input_check()
    dynamic = op._dynamic_shape_assign()
    assert op._normalized_dim == 1
    assert op._normalized_input_shape == [2, 32]
    assert op._normalized_output_shape == [2, 16]
    assert op._public_output_shape == [2, 2, 8]
    assert dynamic["ROW"] == 2
    assert dynamic["COL"] == 16


@pytest.mark.parametrize(
    "op,match",
    [
        (_dict_op([], output_shape=[]), "rank"),
        (_dict_op([2, 4], dim=2), "dim"),
        (_dict_op([2, 5]), "divisible by 2"),
        (_dict_op([2, -2]), "negative"),
        (_dict_op([2, 4], output_shape=[2, 4]), "output shape"),
        (_dict_op([2, 4], dtype="INT32"), "dtype"),
        (_formal_op([2, 4], [2, 2], output_dtype="FP32"), "output dtype"),
    ],
)
def test_rejected_public_cases_raise_explicit_errors(op, match):
    with pytest.raises(ValueError, match=match):
        op._input_check()


def test_explicit_aiv_core_count_drives_swi_glu_tiling():
    op = _dict_op([128, 2048], aiv_cores=48)
    op._input_check()
    op._dynamic_shape_assign()

    assert op._tiling_result.usedCoreNum <= 48
    assert op._tiling_result.usedCoreNum == min(op._tiling_result.totalTileNum, 48)


@pytest.mark.parametrize(
    "dtype,expected_ids,expected_compute",
    [
        (
            "FP16",
            ["SwigluVectorComputeFp16"],
            [
                VInst.VLDS,
                VInst.VCVT_F16_TO_F32,
                VInst.VMULS,
                VInst.VEXP,
                VInst.VADDS,
                VInst.VDIV,
                VInst.VLDS,
                VInst.VCVT_F16_TO_F32,
                VInst.VMUL,
                VInst.VCVT_F32_TO_F16,
                VInst.VSTS,
            ],
        ),
        (
            "BF16",
            ["SwigluVectorComputeBf16"],
            [
                VInst.VLDS,
                VInst.VPLACEHOLDER,
                VInst.VMULS,
                VInst.VEXP,
                VInst.VADDS,
                VInst.VDIV,
                VInst.VLDS,
                VInst.VPLACEHOLDER,
                VInst.VMUL,
                VInst.VPLACEHOLDER,
                VInst.VSTS,
            ],
        ),
        (
            "FP32",
            ["SwigluInitConstantFp32", "SwigluVectorComputeFp32"],
            [
                VInst.VLDS,
                VInst.VMULS,
                VInst.VEXP,
                VInst.VADDS,
                VInst.VLDS,
                VInst.VDIV,
                VInst.VMUL,
                VInst.VLDS,
                VInst.VMUL,
                VInst.VSTS,
            ],
        ),
    ],
)
def test_vf_lowering_preserves_source_sequences_and_ub_only_effects(
    dtype, expected_ids, expected_compute
):
    vf_ops = _vf_ops(_dict_op([1, 2], dtype=dtype))
    assert [vf.attrs["_vf_config"]["vf_id"] for vf in vf_ops] == expected_ids
    for vf in vf_ops:
        external_values = [*vf.inputs, *vf.outputs]
        assert external_values
        assert all(value.attrs.get("mem_loc") is MemLoc.UB for value in external_values)

    compute = vf_ops[-1].attrs["_vf_root"]
    assert [inst.inst for inst in _flatten_vinst(compute.body)] == expected_compute
    if dtype == "BF16":
        placeholders = [
            inst for inst in _flatten_vinst(compute.body) if inst.inst is VInst.VPLACEHOLDER
        ]
        assert len(placeholders) == 3
        assert all(
            {"source_op", "source_api", "reason"} <= set(inst.config or {})
            for inst in placeholders
        )


@pytest.mark.parametrize(
    "dtype,last_dim,rows",
    [
        ("FP16", 2048, 128),
        ("FP16", 2050, 128),
        ("FP16", 2048, 1920),
        ("FP16", 2050, 1344),
        ("BF16", 2048, 128),
        ("BF16", 2050, 128),
        ("BF16", 2048, 1920),
        ("BF16", 2050, 1344),
        ("FP32", 2048, 128),
        ("FP32", 2050, 128),
        ("FP32", 2048, 1152),
        ("FP32", 2050, 896),
    ],
)
def test_all_reachable_non_empty_branches_run_e2e_with_exact_external_bytes(
    monkeypatch, dtype, last_dim, rows
):
    _install_vf_stub(monkeypatch)
    op = _dict_op([rows, last_dim], dtype=dtype)
    result = op.run()
    tiling = op._tiling_result
    dtype_bytes = DType.from_str(dtype).size
    assert result.latency > 0
    assert result.data_transfer["GM_2_UB"] == rows * last_dim * dtype_bytes
    assert result.data_transfer["UB_2_GM"] == rows * (last_dim // 2) * dtype_bytes
    op_counts = result.tuning_result["event_summary"]["op_counts"]
    assert op_counts["copy"] == tiling.totalTileNum * 3
    expected_vf = tiling.totalTileNum + (tiling.usedCoreNum if dtype == "FP32" else 0)
    assert op_counts["vf_begin"] == expected_vf
    assert len(result.tuning_result["schedule"]["subtask_order"]) == tiling.usedCoreNum
    assert result.tuning_result["schedule"]["core_mapping"] == "linear_index"
    assert result._diagnostics["costmodel"]["fallbacks"] == []


@pytest.mark.parametrize("dtype", ["FP16", "BF16", "FP32"])
def test_real_vfsimulator_smoke_runs_without_fallback(dtype):
    op = _dict_op([1, 2], dtype=dtype)
    result = op.run()
    vf_events = [event for event in result.trace if event["op"] == "vf_begin"]
    assert vf_events
    assert result._diagnostics["costmodel"]["fallbacks"] == []
    if dtype == "BF16":
        assert op._vf_placeholder_metrics == {
            "static_nodes": 3,
            "source_op_count": 2,
            "dynamic_executions": 3,
        }
        assert result._diagnostics["costmodel"]["placeholders"]


@pytest.mark.parametrize("dtype", ["FP16", "BF16", "FP32"])
def test_empty_a5_branch_runs_without_main_pipeline(dtype):
    op = _dict_op([0, 2], dtype=dtype)
    result = op.run()
    assert op._tiling_result.branch_id == "EMPTY"
    assert result.latency == 0
    assert result.trace == []
    assert len(result.tuning_result["schedule"]["subtask_order"]) == 64
    assert result.data_transfer == {}


@pytest.mark.parametrize("linear_bandwidth", [False, True])
def test_l6_proxy_latency_and_traffic_contract(monkeypatch, linear_bandwidth):
    _install_vf_stub(monkeypatch)
    if linear_bandwidth:
        from core.arch.performance import BandwidthPrediction, ConfiguredBandwidthPredictor
        # Isolate scheduling monotonicity from the calibrated inverse-power fit.
        # Its beta > 1 permits decreasing small-payload completion times, and
        # changing launch occupancy is not a latency monotonicity contract.
        def predict(self, request):
            total = request.bytes_per_core * request.core_count
            bandwidth = 1000.0 * request.core_count
            return BandwidthPrediction(bandwidth, total / bandwidth, total)
        monkeypatch.setattr(ConfiguredBandwidthPredictor, "predict", predict)
    cores = 1 if linear_bandwidth else 64
    small = _dict_op([1, 2], dtype="FP32", aiv_cores=cores).run()
    large = _dict_op([4096, 2], dtype="FP32", aiv_cores=cores).run()
    assert all(math.isfinite(result.latency) and result.latency > 0 for result in (small, large))
    if linear_bandwidth:
        assert small.latency < large.latency
    assert small.data_transfer == {"GM_2_UB": 8, "UB_2_GM": 4}
    assert large.data_transfer == {"GM_2_UB": 32768, "UB_2_GM": 16384}


def test_registry_points_to_engineering_swi_glu():
    assert op_registry.get_handler(OpType.Swiglu, BackendType.ENG) is EngSwiGlu


def test_typical_branch_writes_valid_chrome_trace(monkeypatch, tmp_path):
    _install_vf_stub(monkeypatch)
    op = _dict_op([2, 2050], dtype="BF16")
    result = op.run()
    trace_path = write_chrome_trace(
        result,
        "SwiGlu",
        path=tmp_path / "BF16_P_DB2_trace.json",
    )
    payload = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    assert payload["displayTimeUnit"] == "us"
    assert payload["traceEvents"]
    metadata = payload["metadata"]
    assert metadata["latency_us"] == result.latency
    assert metadata["event_count"] == len(result.trace)
