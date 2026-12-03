# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.common.backend_config import ResolvedBackend
from core.common.output_path import get_op_output_path
from core.common.trace_export import operator_result_to_chrome_trace, operator_result_to_tilesim_trace
from core.pipeline.basic_operator import OperatorResult, OutputOptions


@dataclass(frozen=True)
class OutputArtifacts:
    """处理 `OutputArtifacts` 的职责。"""
    output_dir: Path | None = None
    chrome_trace: Path | None = None
    event_trace: Path | None = None
    op_basic_info: Path | None = None
    pipe_utilization: Path | None = None
    diagnostics: Path | None = None
    runtime_profile: Path | None = None


def export_operator_artifacts(
    result: OperatorResult,
    op_name: str,
    *,
    options: OutputOptions,
    backend: ResolvedBackend | None = None,
) -> OutputArtifacts:
    """导出operator artifacts相关内容。"""

    if not options.enabled():
        return OutputArtifacts()

    output_dir = _resolve_output_dir(op_name, options.output_dir)
    chrome_trace = event_trace = op_basic_info = pipe_utilization = diagnostics = runtime_profile = None

    if options.export_chrome_trace:
        chrome_trace = output_dir / "trace.json"
        _write_compact_chrome_trace(chrome_trace, operator_result_to_chrome_trace(result, op_name))

    if options.export_event_trace:
        event_trace = output_dir / "events.json"
        _write_json(event_trace, operator_result_to_tilesim_trace(result, op_name))

    if options.export_pipe_utilization:
        metadata = _build_metadata(backend)
        op_basic_info = output_dir / "OpBasicInfo.csv"
        pipe_utilization = output_dir / "PipeUtilization.csv"
        write_op_basic_info_csv(result, op_name, op_basic_info, metadata=metadata)
        write_pipe_utilization_csv(result, pipe_utilization, metadata=metadata)

    if options.export_diagnostics:
        diagnostics = output_dir / "diagnostics.json"
        runtime_profile = output_dir / "runtime_profile.json"
        _write_json(diagnostics, result._diagnostics)
        _write_json(runtime_profile, result._runtime_profile)

    return OutputArtifacts(
        output_dir=output_dir,
        chrome_trace=chrome_trace,
        event_trace=event_trace,
        op_basic_info=op_basic_info,
        pipe_utilization=pipe_utilization,
        diagnostics=diagnostics,
        runtime_profile=runtime_profile,
    )


def write_op_basic_info_csv(
    result: OperatorResult,
    op_name: str,
    path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """处理 `write_op_basic_info_csv` 的职责。"""

    metadata = metadata or {}
    op_type = _op_type(result)
    header = [
        "Op Name",
        "Op Type",
        "Task Duration(us)",
        "Task Duration(cycles)",
        "Block Dim",
        "Mix Block Dim",
        "Architecture",
        "Current Freq",
        "Rated Freq",
        "CostModel Suite",
    ]
    row = {
        "Op Name": op_name,
        "Op Type": op_type,
        "Task Duration(us)": _fmt_float(result.latency),
        "Task Duration(cycles)": _fmt_int(_latency_cycles(result.latency, metadata.get("clock_freq"))),
        "Block Dim": metadata.get("block_dim"),
        "Mix Block Dim": _mix_block_dim(op_type, metadata),
        "Architecture": metadata.get("architecture"),
        "Current Freq": _fmt_float(metadata.get("clock_freq"), digits=0),
        "Rated Freq": _fmt_float(metadata.get("rated_freq"), digits=0),
        "CostModel Suite": metadata.get("costmodel_suite"),
    }
    return _write_csv(path, header, [row])


def write_pipe_utilization_csv(
    result: OperatorResult,
    path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """处理 `write_pipe_utilization_csv` 的职责。"""

    header = [
        "block_id",
        "sub_block_id",
        "aic_time(us)",
        "aic_total_cycles",
        "aic_cube_time(us)",
        "aic_cube_ratio",
        "aic_mte1_time(us)",
        "aic_mte1_ratio",
        "aic_mte2_time(us)",
        "aic_mte2_ratio",
        "aic_fixpipe_time(us)",
        "aic_fixpipe_ratio",
        "aiv_time(us)",
        "aiv_total_cycles",
        "aiv_vec_time(us)",
        "aiv_vec_ratio",
        "aiv_mte2_time(us)",
        "aiv_mte2_ratio",
        "aiv_mte3_time(us)",
        "aiv_mte3_ratio",
        "event_count",
        "active_start_time(us)",
        "active_end_time(us)",
        "idle_time(us)",
        "utilization",
    ]
    metadata = metadata or {}
    pipe_rows = result.pipe_utilization or (result.tuning_result or {}).get("pipe_utilization", []) or []
    rows = [_pipe_row(row, result.latency, metadata) for row in pipe_rows]
    return _write_csv(path, header, rows)


def _pipe_row(row: dict[str, Any], e2e_latency: float, metadata: dict[str, Any]) -> dict[str, Any]:
    """处理 `_pipe_row` 的职责。"""
    core_type = row.get("core_type")
    result: dict[str, Any] = {
        "block_id": row.get("cv_group"),
        "sub_block_id": row.get("sub_block_id"),
        "event_count": row.get("event_count"),
        "active_start_time(us)": _fmt_float(row.get("active_start")),
        "active_end_time(us)": _fmt_float(row.get("active_end")),
        "idle_time(us)": _fmt_float(row.get("idle_time")),
        "utilization": _fmt_ratio(row.get("utilization")),
    }
    for pipe, value in (row.get("pipe_busy_us") or {}).items():
        prefix = "aic" if core_type == "AIC" else "aiv"
        column_prefix = _pipe_column_prefix(prefix, pipe)
        result[f"{column_prefix}_time(us)"] = _fmt_float(value)
        result[f"{column_prefix}_ratio"] = _fmt_ratio((float(value) / e2e_latency) if e2e_latency > 0 else 0.0)
    if core_type == "AIC":
        result["aic_time(us)"] = _fmt_float(row.get("active_time"))
        result["aic_total_cycles"] = _fmt_int(_latency_cycles(row.get("active_time"), metadata.get("clock_freq")))
    elif core_type == "AIV":
        result["aiv_time(us)"] = _fmt_float(row.get("active_time"))
        result["aiv_total_cycles"] = _fmt_int(_latency_cycles(row.get("active_time"), metadata.get("aiv_clock_freq")))
    return result


def _pipe_column_prefix(core_prefix: str, pipe: str) -> str:
    """处理 `_pipe_column_prefix` 的职责。"""
    if core_prefix == "aic" and pipe == "cube":
        return "aic_cube"
    if core_prefix == "aiv" and pipe == "vec":
        return "aiv_vec"
    return pipe


def _build_metadata(backend: ResolvedBackend | None) -> dict[str, Any]:
    """构建metadata相关内容。"""
    metadata: dict[str, Any] = {}
    if backend is not None:
        metadata["aic_core_num"] = backend.aic_core_num
        metadata["aiv_core_num"] = backend.aiv_core_num
        metadata["block_dim"] = metadata["aic_core_num"] or metadata["aiv_core_num"]
        arch = backend.hardware.config
        metadata["architecture"] = arch.spec_name
        metadata["clock_freq"] = arch.clock_freq
        metadata["aiv_clock_freq"] = arch.aiv_clock_freq
        metadata["rated_freq"] = arch.clock_freq
        suite = backend.costmodel.suite
        metadata["costmodel_suite"] = getattr(suite, "value", suite)
    return metadata


def _mix_block_dim(op_type: str, metadata: dict[str, Any]) -> Any:
    """处理 `_mix_block_dim` 的职责。"""

    aic = metadata.get("aic_core_num")
    aiv = metadata.get("aiv_core_num")
    if op_type == "cube":
        return aic or aiv
    return aiv or aic


def _op_type(result: OperatorResult) -> str:
    """处理 `_op_type` 的职责。"""
    tuning = result.tuning_result or {}
    resources = (tuning.get("event_summary") or {}).get("resource_event_counts", {}) or {}
    keys = set(resources)
    if not keys:
        component = {
            "aic": result.aic_time,
            "aic_cube": result.aic_cube_time,
            "aic_mte1": result.aic_mte1_time,
            "aic_mte2": result.aic_mte2_time,
            "aic_fixpipe": result.aic_fixpipe_time,
            "aiv": result.aiv_time,
            "aiv_vec": result.aiv_vec_time,
            "aiv_mte2": result.aiv_mte2_time,
            "aiv_mte3": result.aiv_mte3_time,
        }
        has_aic = any(float(component.get(key, 0.0) or 0.0) > 0.0 for key in ("aic", "aic_cube", "aic_mte1", "aic_mte2", "aic_fixpipe"))
        has_aiv = any(float(component.get(key, 0.0) or 0.0) > 0.0 for key in ("aiv", "aiv_vec", "aiv_mte2", "aiv_mte3"))
    else:
        has_aic = any(key.startswith(("cube", "aic_")) or key.startswith("aic") for key in keys)
        has_aiv = any(key.startswith(("vec", "aiv_")) or key.startswith("aiv") for key in keys)
    if has_aic and has_aiv:
        return "mix"
    if has_aic:
        return "cube"
    if has_aiv:
        return "vector"
    return ""


def _latency_cycles(latency_us: float, clock_mhz: Any) -> float | None:
    """处理 `_latency_cycles` 的职责。"""
    if latency_us in (None, "") or clock_mhz in (None, ""):
        return None
    return float(latency_us or 0.0) * float(clock_mhz)


def _resolve_output_dir(op_name: str, output_dir: str | Path | None) -> Path:
    """解析output dir相关内容。"""
    path = Path(output_dir) if output_dir is not None else get_op_output_path(op_name, "trace.json").parent
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_compact_chrome_trace(path: Path, trace: dict[str, Any]) -> None:
    """Encode small Chrome events in one write and stream nested event arguments."""
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"))
    scalar_types = (str, int, float, bool, type(None))
    with path.open("w", encoding="utf-8") as stream:
        stream.write("{")
        for field_index, (key, value) in enumerate(trace.items()):
            if field_index:
                stream.write(",")
            stream.write(encoder.encode(key))
            stream.write(":")
            if key != "traceEvents":
                stream.writelines(encoder.iterencode(value))
                continue
            stream.write("[")
            for index, event in enumerate(value):
                if index:
                    stream.write(",")
                # Compact dependency records have only scalar arguments. A nested
                # argument (e.g. predecessors or workspace) can grow arbitrarily.
                args = event.get("args", {})
                if (
                    type(args) is dict
                    and all(type(arg) in scalar_types for arg in args.values())
                    and all(key == "args" or type(val) in scalar_types for key, val in event.items())
                ):
                    stream.write(encoder.encode(event))
                else:
                    stream.writelines(encoder.iterencode(event))
            stream.write("]")
        stream.write("}")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """处理 `_write_json` 的职责。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        # Event traces can be large; compact JSON keeps artifact export from dominating
        # local accuracy-refresh time. Chrome/Perfetto and the validation scripts do not
        # require pretty-printed JSON.
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


def _write_csv(path: str | Path, header: list[str], rows: list[dict[str, Any]]) -> Path:
    """处理 `_write_csv` 的职责。"""
    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in header})
    return csv_path


def _fmt_float(value: Any, *, digits: int = 6) -> str:
    """处理 `_fmt_float` 的职责。"""
    if value in (None, ""):
        return ""
    return f"{float(value):.{digits}f}"


def _fmt_int(value: Any) -> str:
    """处理 `_fmt_int` 的职责。"""
    if value in (None, ""):
        return ""
    return str(int(round(float(value))))


def _fmt_ratio(value: Any) -> str:
    """处理 `_fmt_ratio` 的职责。"""
    if value in (None, ""):
        return ""
    return f"{float(value):.6f}"
