"""Real VF timing, 9579 SDCM config, one/exact/tail chunks; no calibration."""

import json
from pathlib import Path

import pytest
from core.arch import ArchName, BuiltinHardwareTarget, CustomHardwareTarget
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning import DefaultExecutionPlanner
from core.backend.planning.symbols import SymbolEnv
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.core import MirOp
from core.pipeline.basic_operator import (
    OperatorInput,
    OperatorExtraParam,
    OutputOptions,
)
from ops.eng.dynamic_mx_quant.a5 import EngDynamicMxQuant


def test_native_queue_allocations_and_dma_slot_offsets():
    op = EngDynamicMxQuant(OperatorInput(
        target=BuiltinHardwareTarget(ArchName.N950PR_9599, aiv_core_num=1),
        input_dict={"shape": [185, 512]},
        param=OperatorExtraParam(),
    ))
    op._input_check()
    dynamic_shape = op._dynamic_shape_assign()
    func = dsl_to_mir(op.operator_dsl, dynamic_shape).funcs[0]
    (task,) = func.body
    allocations = {
        node.outputs[0].name: node.outputs[0].attrs["shape"]
        for node in task.body if isinstance(node, MirOp) and node.op == "ts.alloc"
    }
    symbols = SymbolEnv(dynamic_shape)
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2, symbols=symbols).build_func(func)
    events = EventEvaluator(execution_plan=plan, symbols=symbols, retain_events=True).run_func(func).events
    # CANN reserves 1480 blocks of 32 inputs per slot. FP4 packs two
    # outputs per byte, and the scale queue rounds its byte capacity to 128.
    for buffer, role, per_slot in (
        ("x_ub", "tail_axis_copy_in_bf16", 47_360),
        ("y_ub", "tail_axis_copy_out_fp4_packed", 23_680),
        ("scale_ub", "tail_axis_copy_out_e8m0", 1_536),
    ):
        assert tuple(allocations[buffer]) == (2 * per_slot,)
        copies = [e for e in events if e.attrs.get("pipeline_role") == role]
        regions = [e.writes[0] if buffer == "x_ub" else e.reads[0] for e in copies]
        assert [r.offsets for r in regions] == [(0,), (per_slot,), (0,)]


@pytest.mark.parametrize(
    "shape,cores",
    [
        ([1, 512], 1),
        ([185, 512], 1),
        ([189, 512], 1),
        ([15, 8192], 1),
        ([16, 8192], 1),
        ([66, 4096], 2),
        ([2, 17, 4096], 2),
    ],
)
def test_native_queue_slot_dependencies(shape, cores, tmp_path):
    root = Path(__file__).resolve().parents[4]
    inp = OperatorInput(
        target=CustomHardwareTarget(
            root / "core/config/arc_config/950PR_9579/950PR_9579.yaml"
        ),
        input_dict={"shape": shape},
        param=OperatorExtraParam(
            enable_fit=False,
            allow_vf_fallback=False,
            output=OutputOptions(output_dir=tmp_path, export_event_trace=True),
        ),
    )
    inp.aiv_core_num = cores
    op = EngDynamicMxQuant(inp)
    result = op.run()
    assert result.latency > 0
    assert result._diagnostics["costmodel"]["fallbacks"] == []
    events = json.loads((tmp_path / "events.json").read_text())["events"]
    by_id = {e["event_id"]: e for e in events}
    groups = {(e["cv_group"], e["lane"]) for e in events}
    assert len(groups) == cores

    def edge(event, pred, kind):
        return any(
            p["event_id"] == pred["event_id"] and p["kind"] == kind
            for p in event["predecessors"]
        )

    for key in groups:
        es = sorted(
            (e for e in events if (e["cv_group"], e["lane"]) == key),
            key=lambda e: e["event_id"],
        )
        loads = [e for e in es if e["resource"] == "aiv_mte2"]
        vec = [e for e in es if e["resource"] == "vec"]
        y = [e for e in es if e.get("pipeline_role") == "tail_axis_copy_out_fp4_packed"]
        scale = [e for e in es if e.get("pipeline_role") == "tail_axis_copy_out_e8m0"]
        assert len(loads) == len(y) == len(scale) == op.tiling.ub_row_loop_num
        assert len(vec) == 3 * len(loads)
        # Logical traffic must equal exact native rows, including the final chunk.
        col = shape[-1]
        n = op.tiling.row_normal_block_num
        for items, bytes_per_row in [
            (loads, col * 2),
            (y, col // 2),
            (scale, col // 32),
        ]:
            assert (
                sum(sum(e["data_transfer"].values()) for e in items)
                == n * bytes_per_row
            )
            for i, e in enumerate(items):
                rows = min(
                    op.tiling.ub_row_normal_block_num,
                    n - i * op.tiling.ub_row_normal_block_num,
                )
                assert sum(e["data_transfer"].values()) == rows * bytes_per_row
        for i, load in enumerate(loads):
            assert edge(vec[3 * i], load, "raw")
            assert edge(vec[3 * i + 2], load, "raw")
            assert edge(y[i], vec[3 * i + 2], "raw")
            assert edge(scale[i], vec[3 * i + 1], "raw")
            if i:
                assert not edge(scale[i], vec[3 * (i - 1) + 1], "raw")
                assert not edge(load, vec[3 * (i - 1) + 2], "war")
                assert not edge(vec[3 * i + 2], y[i - 1], "war")
                assert not edge(vec[3 * i + 1], scale[i - 1], "war")
            if i >= 2:
                assert edge(load, vec[3 * (i - 2) + 2], "war")
                assert edge(vec[3 * i + 2], y[i - 2], "war")
                assert edge(vec[3 * i + 1], scale[i - 2], "war")
        for e in es:
            for p in e["predecessors"]:
                if p["kind"] in {"raw", "war", "waw"}:
                    assert e["start"] >= by_id[p["event_id"]]["end"] - 1e-8
