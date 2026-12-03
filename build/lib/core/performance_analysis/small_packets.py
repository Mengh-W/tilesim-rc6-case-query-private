"""Engineering small-transfer diagnostics and conservative batching suggestions.

Detection is based on bandwidth, not scheduler wait time. Read/read overlap is
allowed; write/write and cross read/write hazards or non-resource dependency
paths exclude a pair. Suggestions do not invent a scatter/gather DMA primitive.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import math

from core.backend.evaluation.budget import EvaluationBudgetExceeded

from core.backend.evaluation import engine
from core.performance_analysis.small_packets_replay import compare_candidate


def annotate_source(result, text, source_file, kind, output_dir=None):
    """Return an annotated original-IR view; never overwrite the input."""
    report = result.tuning_result.get("small_packets")
    if report is None:
        return
    report["source_file"] = str(source_file)
    report["ir_kind"] = kind
    lines = text.splitlines()
    marks = defaultdict(list)
    for row in report["records"]:
        source = row.get("source") or {}
        if source.get("file") != str(source_file) or not isinstance(source.get("line"), int):
            continue
        for transfer in row["transfers"]:
            marks[source["line"]].append(transfer["bandwidth_ratio"])
    rendered = []
    for number, line in enumerate(lines, 1):
        if number in marks:
            rendered.append("// TileSim SMALL_PACKET: bandwidth/reference="
                            f"{min(marks[number]):.2%} < 90%; see optimization_hints")
        rendered.append(line)
    report["annotated_ir"] = "\n".join(rendered) + ("\n" if text.endswith("\n") else "")
    report["unlocated_records"] = sum(not isinstance((row.get("source") or {}).get("line"), int) for row in report["records"])
    if output_dir:
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        destination = folder / (Path(source_file).name + ".small_packets.annotated.mlir")
        # The suffix guarantees a distinct output from the original input.
        destination.write_text(report["annotated_ir"], encoding="utf-8")
        report["annotated_ir_path"] = str(destination.resolve())


def optimization_hints(report):
    if "stages" in report:
        return [dict(hint, mir_module_index=stage.get("mir_module_index", index)) for index, stage in enumerate(report["stages"])
                for hint in optimization_hints(stage)]
    rows = report.get("records", [])
    membership = {}
    for group in report.get("batch_candidates", []):
        for ident in group["event_ids"]:
            membership[ident] = group["event_ids"]
    hints = []
    for row in rows[:128]:
        source = row.get("source") or {}
        ratio = min(t["bandwidth_ratio"] for t in row["transfers"])
        peers = membership.get(row["event_id"], [])
        advice = ("与事件 " + str(peers) + " 联合检查拼包：写入不重叠、无数据或同步依赖；"
                  "读取可重叠。还需确认物理连续性或显式打包成本。") if peers else (
                  "当前未证明存在可拼包伙伴；可检查扩大tile、循环批量预取或复用重叠读取，"
                  "同时验证依赖和缓冲区容量。")
        hints.append({
            "算子性能影响表征": "访存", "根因": "小包搬运",
            "瓶颈定位结果": f"事件 {row['event_id']} 带宽为参考值的 {ratio:.2%}，低于90%",
            "原始IR位置": source, "优化思路": advice,
            "候选事件": peers, "搬运详情": row["transfers"],
        })
    return hints


def _prepare_stage(report, context, source=None):
    """Detach analysis output; remap an IR snapshot to the caller's original source."""
    report = deepcopy(report)
    report.pop("stage", None)
    snapshot = source["file"] if source else report.get("source_file")
    original = (context.source_path if context.input_type in {"ttir", "hivm_ir"} else None)
    if original and snapshot:
        def remap(value):
            if isinstance(value, dict):
                if value.get("file") == snapshot:
                    value["file"] = str(original)
                for child in value.values():
                    remap(child)
            elif isinstance(value, list):
                for child in value:
                    remap(child)
        remap(report)
        if report.get("source_file") == snapshot:
            report["source_file"] = str(original)
    count = len(report.get("records", [])) + report.get("truncated_events", 0)
    candidates = len(report.get("batch_candidates", []))
    report["small_packet_event_count"] = count
    report["retained_small_packet_event_count"] = len(report.get("records", []))
    report["batch_candidate_count"] = candidates
    report["retained_small_packet_bytes"] = sum(
        transfer["bytes"] for row in report.get("records", []) for transfer in row["transfers"])
    report["optimization_hints"] = optimization_hints(report)
    if report.get("status") not in {"not_applicable", "partial", "budget_exceeded", "candidates_failed"} and 'candidate_latency_us' not in report:
        report["status"] = ("batching_opportunity_found" if candidates else
                            "small_packets_detected" if count else "no_small_packets_detected")
    report["transformation_applied"] = False
    return report


def analyze_small_packets(context, options):
    """Use the common native/worker protocol and preserve original IR coordinates."""

    supplied = options.get('small_packets', {})
    if not isinstance(supplied, dict) or set(supplied) - {'max_candidate_evaluations', 'max_simulation_steps', 'max_simulation_seconds'}:
        raise ValueError('Invalid small_packets options')
    budget = supplied.get('max_candidate_evaluations', 12)
    if type(budget) is not int or budget < 1:
        raise ValueError('max_candidate_evaluations must be a positive integer')

    max_steps = supplied.get('max_simulation_steps', 200000)
    max_seconds = supplied.get('max_simulation_seconds', 60.0)
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError('max_simulation_steps must be a positive integer')
    if type(max_seconds) not in (int, float) or not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError('max_simulation_seconds must be finite and positive')

    stages = []
    for index, item in enumerate(context.mir_inputs):
        request = item.evaluation_request
        if request is None:
            stages.append({"mir_module_index": index, "status": "not_applicable",
                           "reason": "Concrete evaluation request was not retained"})
            continue
        request = replace(request, options=replace(request.options, retain_trace=False,
            fast_mode=False, critical_core_only=False, subtask_profile_cache=False,
            collect_small_packets=True,
            max_execution_steps=min(max_steps, request.options.max_execution_steps or max_steps),
            max_execution_seconds=min(max_seconds, request.options.max_execution_seconds or max_seconds)))
        try:
            result = engine.evaluate(item.module, request)
        except EvaluationBudgetExceeded as exc:
            stages.append(dict(mir_module_index=index, status='budget_exceeded',
                               reason=str(exc), measurement_scope='incomplete_baseline',
                               search=dict(stop_reason='baseline_budget_exceeded')))
            continue
        source = item.module.attrs.get("source_ir")
        raw_report = deepcopy(result.tuning_result.get("small_packets", {}))
        compare_candidate(item, request, result, raw_report, budget)
        report = _prepare_stage(raw_report, context, source)
        if source:
            lines = source['text'].splitlines()
            for row in report['candidate_solution']['small_packet_locations']:
                line = (row.get('source') or {}).get('line')
                if type(line) is int and 0 < line <= len(lines):
                    row['original_ir'] = lines[line - 1]
            for group in report['candidate_solution']['merge_groups']:
                for loc in group['sources']:
                    line = loc.get('line')
                    if type(line) is int and 0 < line <= len(lines):
                        loc['original_ir'] = lines[line - 1]
        result.tuning_result["small_packets"] = report
        if source:
            original = (context.source_path if context.input_type in {"ttir", "hivm_ir"} else None)
            annotate_source(result, source["text"], str(original or source["file"]), source["kind"])
        report["small_packet_bytes"] = sum(result.small_pkt_transfer.values())
        stages.append({"mir_module_index": index, **report})
    if not stages and context.prediction is not None:
        report = getattr(context.prediction, "tuning_result", {}).get("small_packets")
        if report is not None:
            for index, stage in enumerate(report.get("stages", [report])):
                stages.append({"mir_module_index": index, **_prepare_stage(stage, context)})
    findings = []
    for stage in stages:
        source_type = {"TTIR": "ttir", "HIVM": "hivm_ir"}.get(
            stage.get("ir_kind"), context.input_type)
        if source_type not in {"ttir", "hivm_ir", "dsl"}:
            source_type = "dsl"
        for hint in stage.get("optimization_hints", []):
            source = hint["原始IR位置"]
            locations = []
            if source.get("file") and type(source.get("line")) is int and source["line"] > 0:
                locations.append({"source_type": source_type, "file": source["file"],
                                  "line": source["line"]})
            findings.append({"bottleneck_type": "small_packets", "locations": locations,
                             "suggestion": hint["瓶颈定位结果"] + "；" + hint["优化思路"]})
    return {"findings": findings,
            "details": {"status": "completed" if stages else "not_applicable",
                        "threshold": 0.9, "stages": stages,
                        "transformation_applied": False}}
