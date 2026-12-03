"""Small-packet detection, safety rules and original-IR attribution."""
from pathlib import Path
from types import SimpleNamespace
import json
import re

import pytest

from core.arch.performance.bandwidth import BandwidthRequest, ConfiguredBandwidthPredictor
from core.arch.performance.registry import PERFORMANCE_FUNCTIONS
from core.common.entity import CoreType, DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.effects import TensorRegion
from core.frontend.ir.mir.event_view import Event, EventTiming, Predecessor, PredecessorKind
from core.backend.evaluation.evaluator import EventEvaluator
from core.performance_analysis.small_packet_collection import record, build_report
from core.performance_analysis.small_packets import annotate_source, optimization_hints
from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, resolve_backend
from core.pipeline.basic_operator import OutputOptions
from core.pipeline.triton.ttir_to_eng_sim import ttir_to_eng_sim
from core.frontend.adaptor.ttir.ttir_utils import TTIRExtraParam
from tilesim.bottleneck_analysis import BottleneckContext, analyze_bottlenecks
from core.pipeline.basic_operator import OperatorResult
from core.frontend.adaptor.hivm.hivm_to_ir import HIVMToIrBuilder
from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch
from core.common.tile_op_enum import TileOpType
from examples.api.bottleneck_analysis.small_packets import run_example
from tests.ut.core.pipeline.test_ir_output_options import IR
from core.pipeline.basic_operator import OperatorInput
from tilesim import predict_operator
from ops.eng.adaptors.ttir.common.operator import EngTriton
from ops.eng.adaptors.hivm.common.operator import EngHivm
from core.frontend.adaptor.hivm.hivm_utils import HIVMExtraParam

ROOT = Path(__file__).resolve().parents[2]
TTIR = ROOT / "examples/api/operator_api/ttir_examples/ttir_code/small_packets.ttir"
# Only bandwidth models (the shared registry also contains cube/vector functions).
MODELS = re.findall(r'@PERFORMANCE_FUNCTIONS.register\("([^"]+)"\)',
                   (ROOT / "core/arch/performance/bandwidth.py").read_text(encoding="utf-8"))


@pytest.mark.parametrize("model", MODELS)
def test_every_registered_bandwidth_model_uses_the_common_rule(monkeypatch, model):
    calls = []
    def fitted(request, params):
        calls.append(request.copy())
        return (10 if request["burst_len"] >= 1048576 else 8) * request["core_count"]
    monkeypatch.setitem(PERFORMANCE_FUNCTIONS._functions, model, fitted)
    predictor = ConfiguredBandwidthPredictor({"paths": {"GM->UB": {"model": model}}})
    request = BandwidthRequest(2, 16, MemLoc.GM, MemLoc.UB, CoreType.AIV, 4)
    result = predictor.predict(request)
    assert result.is_small_packet and result.bandwidth_ratio == pytest.approx(.8)
    assert result.latency == pytest.approx(128 / 32000)
    assert calls[-1]["core_count"] == 4 and calls[-1]["burst_len"] == 1048576
    assert calls[-1]["burst"] == 1
    predictor.predict(request)
    assert len(calls) == 3  # Reference reused; actual request still evaluated.


@pytest.mark.parametrize("ratio,expected", [(.899, True), (.9, False), (1., False)])
def test_threshold_is_strict_and_reference_configurable(monkeypatch, ratio, expected):
    name = "test_small_packet_threshold"
    monkeypatch.setitem(PERFORMANCE_FUNCTIONS._functions, name,
                        lambda r, p: 100 if r["burst_len"] == 4096 else 100 * ratio)
    predictor = ConfiguredBandwidthPredictor({"model": name, "small_packet_reference_bytes": 4096,
                                              "paths": {"GM->UB": {}}})
    result = predictor.predict(BandwidthRequest(1, 32, MemLoc.GM, MemLoc.UB, CoreType.AIV))
    assert result.is_small_packet is expected
    assert result.reference_bytes == 4096


@pytest.mark.parametrize("arch", ["950PR_9579", "950DT_9582"])
@pytest.mark.parametrize("src,dst,core,last_small_bytes", [
    (MemLoc.UB, MemLoc.UB, CoreType.AIV, 65138),
    (MemLoc.L1, MemLoc.L0A, CoreType.AIC, 7019),
    (MemLoc.L1, MemLoc.L0B, CoreType.AIC, 7019),
    (MemLoc.L0C, MemLoc.L1, CoreType.AIC, 2447),
])
def test_950_fixed_latency_paths_preserve_small_packet_boundary(arch, src, dst, core, last_small_bytes):
    # Last byte below 90% of the 1 MiB reference on each default path.
    performance = load_arc_config(arch).performance
    for size, expected in [(last_small_bytes, True), (last_small_bytes + 1, False)]:
        request = BandwidthRequest(1, size, src, dst, core, core_count=4)
        assert performance.predict_bandwidth(request).is_small_packet is expected


def region(base, mem, offset=0, size=8):
    return TensorRegion(base, (offset,), (size,), mem, DType.FP32)


def copy(ident, src="input", dst="ub", offset=0, predecessors=()):
    return Event(ident, TileOpCode.COPY, subtask_id="task",
                 reads=[region(src, MemLoc.GM)],
                 writes=[region(dst, MemLoc.UB, offset)],
                 predecessors=list(predecessors), attrs={
                     "source": {"file": "test.ttir", "line": ident + 1},
                     "_costmodel": {"small_packet_transfers": [{
                         "src_mem": "GM", "dst_mem": "UB", "bytes": 32,
                         "bandwidth_ratio": .1, "is_small_packet": True}]}})


def report(events):
    evaluator = EventEvaluator()
    evaluator._reset_runtime_state()
    for e in events:
        record(evaluator, e, EventTiming(e.id, 0, 1, 1))
    return build_report(evaluator)


@pytest.mark.parametrize("kind", [PredecessorKind.RESOURCE, PredecessorKind.ISSUE, None])
def test_overlapping_reads_and_disjoint_writes_are_allowed(kind):
    deps = [Predecessor(0, kind)] if kind else []
    result = report([copy(0), copy(1, offset=8, predecessors=deps)])
    assert result["batch_candidates"][0]["event_ids"] == [0, 1]


@pytest.mark.parametrize("kind", [PredecessorKind.RAW, PredecessorKind.WAR, PredecessorKind.WAW,
                                  PredecessorKind.SYNC, PredecessorKind.PIPELINE,
                                  PredecessorKind.TASK_ORDER])
def test_real_dependencies_exclude_batching(kind):
    assert not report([copy(0), copy(1, offset=8,
        predecessors=[Predecessor(0, kind)])])["batch_candidates"]


def test_overlap_and_transitive_dependency_and_unknown_geometry_are_rejected():
    assert not report([copy(0), copy(1, offset=4)])["batch_candidates"]
    middle = Event(1, TileOpCode.ADD, predecessors=[Predecessor(0, PredecessorKind.RAW)])
    last = copy(2, offset=8, predecessors=[Predecessor(1, PredecessorKind.SYNC)])
    assert not report([copy(0), middle, last])["batch_candidates"]
    missing = copy(1); missing.writes = []
    assert not report([copy(0), missing])["batch_candidates"]


def test_sync_boundary_and_cross_read_write_hazard():
    barrier = Event(1, TileOpCode.BARRIER, subtask_id="task")
    assert not report([copy(0), barrier, copy(2, offset=8)])["batch_candidates"]
    later = copy(1, dst="other")
    later.reads = [region("ub", MemLoc.UB)]
    assert not report([copy(0), later])["batch_candidates"]


def test_unlocated_is_reported_without_inventing_line_numbers():
    row = copy(0); row.attrs["source"] = {"file": "test.ttir", "line": None}
    result = SimpleNamespace(tuning_result={"small_packets": report([row])})
    annotate_source(result, "tt.load\n", "test.ttir", "TTIR")
    r = result.tuning_result["small_packets"]
    assert r["unlocated_records"] == 1 and "SMALL_PACKET" not in r["annotated_ir"]


def test_ttir_end_to_end_without_trace_and_framework(tmp_path):
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N910B1)))
    text = "\n\n" + TTIR.read_text(encoding="utf-8")
    source = tmp_path / "source.ttir"; source.write_text(text, encoding="utf-8")
    default_param = TTIRExtraParam(ttir_path=str(source), output=OutputOptions(output_dir=tmp_path))
    query = ttir_to_eng_sim(text, backend, param=default_param)
    assert "small_packets" not in query.tuning_result
    assert not list(tmp_path.glob("*.small_packets.annotated.mlir"))
    param = TTIRExtraParam(ttir_path=str(source), output=OutputOptions(
        retain_trace=False, retain_analysis_inputs=True, collect_small_packets=True, output_dir=tmp_path))
    result = ttir_to_eng_sim(text, backend, param=param)
    r = result.tuning_result["small_packets"]
    assert result.trace == []
    assert result.data_transfer == {"GM_2_UB": 64, "UB_2_GM": 32}
    assert sum(result.small_pkt_transfer.values()) == 96
    assert query.small_pkt_transfer == result.small_pkt_transfer
    assert [row["source"]["line"] for row in r["records"]] == [12, 13, 15]
    assert len(r["batch_candidates"]) == 1
    for row in r["records"]:
        assert "tt.load" in text.splitlines()[row["source"]["line"]-1] or "tt.store" in text.splitlines()[row["source"]["line"]-1]
    assert source.read_text(encoding="utf-8") == text
    assert Path(r["annotated_ir_path"]).read_text(encoding="utf-8").count("SMALL_PACKET") == 3
    hints = optimization_hints(r)
    assert len(hints) == 3 and hints[0]["候选事件"] and not hints[-1]["候选事件"]
    analysis = analyze_bottlenecks(BottleneckContext(result, "ttir", mir_inputs=result.mir_inputs),
                                  {"bottleneck_types": ["small_packets"]})
    assert len(analysis["findings"]) == 3
    assert analysis["findings"][0]["locations"][0]["line"] == 12
    json.dumps(analysis, allow_nan=False)


def test_multistage_hints_do_not_mix_identical_event_ids():
    a, b = OperatorResult(), OperatorResult()
    b.tuning_result["small_packets"] = report([copy(0), copy(1, offset=8)])
    a.append_result(b)
    other = OperatorResult(tuning_result={"small_packets": report([copy(0)])})
    a.append_result(other)
    hints = optimization_hints(a.tuning_result["small_packets"])
    assert hints[0]["候选事件"] == [0, 1] and not hints[-1]["候选事件"]
    assert hints[-1]["mir_module_index"] == 1


def test_missing_dependency_is_not_a_safety_proof():
    assert not report([copy(0), copy(1, offset=8,
        predecessors=[Predecessor(999, PredecessorKind.RAW)])])["batch_candidates"]


def test_hivm_repeated_loads_keep_distinct_original_lines():
    text = """
func.func @toy_aiv() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c0 = arith.constant 0 : i64
  %src = hivm.hir.pointer_cast(%c0) : memref<8xf32, #hivm.address_space<gm>>
  %dst = hivm.hir.pointer_cast(%c0) : memref<8xf32, #hivm.address_space<ub>>
  hivm.hir.load ins(%src : memref<8xf32, #hivm.address_space<gm>>) outs(%dst : memref<8xf32, #hivm.address_space<ub>>)
  // Identical source instructions must not collapse into one source location.

  hivm.hir.load ins(%src : memref<8xf32, #hivm.address_space<gm>>) outs(%dst : memref<8xf32, #hivm.address_space<ub>>)
  return
}
"""
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N910B1)))
    builder = HIVMToIrBuilder(text, SimpleNamespace(hivm_path="repeated.mlir"), backend)
    nodes = builder.parse_nodes()
    copies = [node for task in nodes for node in task.body
              if getattr(node, "op_code", None) == TileOpCode.COPY]
    assert [node.loc.line for node in copies] == [6, 9]
    assert all(node.loc.file == "repeated.mlir" for node in copies)


def test_cce_copy_has_same_small_byte_evidence_as_plain_copy():
    context = TileOpContext(load_arc_config("910B1"), core_num=1, barrier=False, enable_small_pkt_bw=True)
    src, dst = (TileEntity("src", DType.FP16, MemLoc.GM, [16]),
                TileEntity("dst", DType.FP16, MemLoc.UB, [16]))
    result = tile_op_dispatch(TileOpEntity("api", TileOpCode.DATA_COPY, [src], [dst], context), TileOpType.ASCEND_C_API)
    assert result.data_transfer[(MemLoc.GM, MemLoc.UB)] == 32
    assert result.small_pkt_transfer[(MemLoc.GM, MemLoc.UB)] == 32
    assert result.metadata["small_packet_transfers"][0]["is_small_packet"]


def test_native_bottleneck_example_matches_causal_report_contract(tmp_path):
    native = run_example().bottleneck_analysis
    assert native["analyzed_types"] == ["small_packets"]
    stage = native["analyses"]["small_packets"]["stages"][0]
    assert stage["status"] == "batching_opportunity_found"
    assert stage["small_packet_event_count"] == 3
    assert stage["small_packet_bytes"] == 96
    assert stage["batch_candidate_count"] == 1
    assert len(stage["optimization_hints"]) == 3
    assert stage["annotated_ir"].count("SMALL_PACKET") == 3
    summary = run_example(tmp_path).bottleneck_analysis
    assert len(summary) == 1
    point = summary[0]
    assert set(point) == {"type", "status", "has_better_strategy", "optimization_description", "details_file"}
    assert point["type"] == "small_packets" and point["has_better_strategy"] is None
    assert "MIR module 0" in point["optimization_description"]
    detail = json.loads(Path(point["details_file"]).read_text(encoding="utf-8"))
    assert detail["status"] == point["status"] == stage["status"]
    assert detail["mir_module_index"] == 0
    assert stage["mir_module_index"] == 0
    assert "stage" not in stage and "stage" not in detail
    assert "analyses" not in detail and "stages" not in detail
    assert detail["small_packet_event_count"] == 3
    assert detail["optimization_hints"]


@pytest.mark.parametrize("kind", ["ttir", "hivm"])
def test_worker_snapshot_is_remapped_to_original_without_mutating_mir(tmp_path, kind):
    snapshot = tmp_path / "hanguang-worker-snapshot.mlir"
    snapshot.write_text(IR[kind], encoding="utf-8")
    original = str(tmp_path / "user-source" / "original.mlir")
    cls, param = ((EngTriton, TTIRExtraParam(ttir_path=str(snapshot))) if kind == "ttir"
                  else (EngHivm, HIVMExtraParam(hivm_path=str(snapshot))))
    inputs = OperatorInput(target=BuiltinHardwareTarget(ArchName.N910B1), input_dict={}, param=param)
    result = predict_operator(cls, inputs, source_path=original,
                              bottleneck_analysis={"bottleneck_types": ["small_packets"]},
                              bottleneck_output_dir=tmp_path / "details")
    point = result.bottleneck_analysis[0]
    detail = json.loads(Path(point["details_file"]).read_text(encoding="utf-8"))
    assert detail["source_file"] == original
    assert detail["records"] and detail["optimization_hints"]
    for row in detail["records"]:
        assert row["source"]["file"] == original
        line = row["source"]["line"]
        assert ("tt.load" in IR[kind].splitlines()[line-1] or
                "tt.store" in IR[kind].splitlines()[line-1] or
                "hivm.hir." in IR[kind].splitlines()[line-1])
    for group in detail["batch_candidates"]:
        assert all(source["file"] == original for source in group["sources"] if source)
    assert str(snapshot) not in json.dumps(detail)
    assert result.mir_inputs[0].module.attrs["source_ir"]["file"] == str(snapshot)
    assert "SMALL_PACKET" in detail["annotated_ir"]


def test_ttir_while_small_packets_report_original_lines(tmp_path):
    text = "\n\n" + TTIR.read_text(encoding="utf-8")
    text = text.replace(
        "    %a = tt.load",
        "    %zero = arith.constant 0 : i32\n"
        "    %one = arith.constant 1 : i32\n"
        "    scf.while (%i = %zero) : (i32) -> (i32, tensor<8xf32>) {\n"
        "    %a = tt.load",
    ).replace(
        "    %b = tt.load",
        "    %condition = arith.cmpi slt, %i, %one : i32\n"
        "    scf.condition(%condition) %i, %a : i32, tensor<8xf32>\n"
        "    } do {\n"
        "    ^bb0(%j: i32, %loaded: tensor<8xf32>):\n"
        "    %b = tt.load",
    ).replace("%sum = arith.addf %a, %b", "%sum = arith.addf %loaded, %b")
    text = text.replace(
        "    tt.return",
        "    %next = arith.addi %j, %one : i32\n"
        "    scf.yield %next : i32\n"
        "    }\n"
        "    %tail = tt.load %ptr0 : tensor<8x!tt.ptr<f32>>\n"
        "    tt.return",
    )
    source = tmp_path / "while.ttir"
    source.write_text(text, encoding="utf-8")
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N910B1)))
    param = TTIRExtraParam(ttir_path=str(source), output=OutputOptions(
        retain_trace=False, retain_analysis_inputs=True, collect_small_packets=True,
        output_dir=tmp_path))
    result = ttir_to_eng_sim(text, backend, param=param)
    assert result.mir_inputs[0].module.attrs["source_ir"]["text"] == text
    report = result.tuning_result["small_packets"]
    expected = {i for i, line in enumerate(text.splitlines(), 1)
                if "tt.load" in line or "tt.store" in line}
    assert {row["source"]["line"] for row in report["records"]} == expected
    annotated = Path(report["annotated_ir_path"]).read_text(encoding="utf-8")
    annotated_lines = annotated.splitlines()
    marked = [annotated_lines[i + 1] for i, line in enumerate(annotated_lines)
              if "SMALL_PACKET" in line]
    assert len(marked) == len(expected)
    assert all("tt.load" in line or "tt.store" in line for line in marked)
    analysis = analyze_bottlenecks(
        BottleneckContext(result, "ttir", mir_inputs=result.mir_inputs),
        {"bottleneck_types": ["small_packets"]},
    )
    locations = [loc for finding in analysis["findings"] for loc in finding["locations"]]
    assert locations
    assert all(loc["line"] in expected for loc in locations)
