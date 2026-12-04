from __future__ import annotations

import csv
import json

import pytest

from core.common.artifact_export import export_operator_artifacts, write_op_basic_info_csv, write_pipe_utilization_csv
from core.common.trace_export import operator_result_to_chrome_trace
from core.pipeline.basic_operator import OperatorResult, OutputOptions


def _make_result() -> OperatorResult:
    result = OperatorResult(latency=10.0)
    result._diagnostics = {"costmodel": {"non_real_status_count": 1, "fallbacks": [{"tileop": "copy"}]}}
    result._runtime_profile = {"evaluate_s": 0.25}
    result.trace = [
        {
            "event_id": 0,
            "task_id": "load",
            "subtask_id": "load(0)",
            "op": "copy",
            "resource": "aic_mte2",
            "resource_id": "aic_mte2:cv0",
            "cv_group": 0,
            "start": 0.0,
            "end": 2.0,
            "duration": 2.0,
            "predecessors": [],
        }
    ]
    result.tuning_result = {
        "event_summary": {
            "event_count": 1,
            "resource_event_counts": {"aic_mte2:cv0": 1},
        },
        "pipe_utilization": [
            {
                "cv_group": 0,
                "core_type": "AIC",
                "lane": None,
                "sub_block_id": "cube0",
                "active_start": 0.0,
                "active_end": 10.0,
                "active_time": 10.0,
                "idle_time": 3.0,
                "utilization": 0.7,
                "event_count": 2,
                "pipe_busy_us": {"aic_mte2": 2.0, "cube": 5.0},
            },
            {
                "cv_group": 0,
                "core_type": "AIV",
                "lane": 1,
                "sub_block_id": "vector1",
                "active_start": 1.0,
                "active_end": 5.0,
                "active_time": 4.0,
                "idle_time": 1.0,
                "utilization": 0.3,
                "event_count": 1,
                "pipe_busy_us": {"vec": 3.0},
            },
        ],
    }
    return result


def test_export_operator_artifacts_respects_switches(tmp_path):
    options = OutputOptions(
        output_dir=tmp_path,
        export_chrome_trace=True,
        export_event_trace=True,
        export_pipe_utilization=True,
        export_diagnostics=True,
    )

    artifacts = export_operator_artifacts(_make_result(), "DemoOp", options=options)

    assert artifacts.chrome_trace == tmp_path / "trace.json"
    assert artifacts.event_trace == tmp_path / "events.json"
    assert artifacts.op_basic_info == tmp_path / "OpBasicInfo.csv"
    assert artifacts.pipe_utilization == tmp_path / "PipeUtilization.csv"
    assert artifacts.diagnostics == tmp_path / "diagnostics.json"
    assert artifacts.runtime_profile == tmp_path / "runtime_profile.json"
    assert json.loads((tmp_path / "trace.json").read_text())["metadata"]["op_name"] == "DemoOp"
    assert json.loads((tmp_path / "events.json").read_text())["op_name"] == "DemoOp"
    assert json.loads((tmp_path / "diagnostics.json").read_text())["costmodel"]["fallbacks"]
    assert json.loads((tmp_path / "runtime_profile.json").read_text())["evaluate_s"] == 0.25


def test_export_operator_artifacts_disabled_has_no_side_effect(tmp_path):
    artifacts = export_operator_artifacts(
        _make_result(),
        "DemoOp",
        options=OutputOptions(output_dir=tmp_path),
    )

    assert artifacts.output_dir is None
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("has_events", [False, True])
def test_compact_chrome_trace_matches_json_dump(tmp_path, has_events):
    result = _make_result()
    if has_events:
        result.trace.append({
            **result.trace[0],
            "event_id": 1,
            "task_id": '計算"\n',
            "workspace": {"bytes": [0, 2**64], "timings": [float("inf"), -0.0]},
            "predecessors": [{"event_id": 0, "kind": "data", "reason": "依存関係"}],
        })
    else:
        result.trace = []
    op_name = "注意力"
    artifacts = export_operator_artifacts(
        result, op_name, options=OutputOptions(output_dir=tmp_path, export_chrome_trace=True),
    )
    expected = json.dumps(operator_result_to_chrome_trace(result, op_name), ensure_ascii=False, separators=(",", ":"))
    assert artifacts.chrome_trace.read_bytes() == expected.encode("utf-8")


def test_compact_chrome_trace_rejects_unserializable_argument(tmp_path):
    result = _make_result()
    result.trace[0]["workspace"] = [object()]
    with pytest.raises(TypeError, match="is not JSON serializable"):
        export_operator_artifacts(
            result, "DemoOp", options=OutputOptions(output_dir=tmp_path, export_chrome_trace=True),
        )


def test_pipe_utilization_csv_uses_msprof_like_ratio_and_blank_missing_fields(tmp_path):
    path = write_pipe_utilization_csv(
        _make_result(),
        tmp_path / "PipeUtilization.csv",
        metadata={"clock_freq": 1800, "aiv_clock_freq": 1800},
    )

    rows = list(csv.DictReader(path.open()))
    assert rows[0]["block_id"] == "0"
    assert rows[0]["sub_block_id"] == "cube0"
    assert rows[0]["aic_time(us)"] == "10.000000"
    assert rows[0]["aic_total_cycles"] == "18000"
    assert rows[0]["aic_mte2_ratio"] == "0.200000"
    assert rows[0]["aiv_time(us)"] == ""
    assert rows[1]["sub_block_id"] == "vector1"
    assert rows[1]["aiv_vec_ratio"] == "0.300000"


def test_op_basic_info_mix_block_dim_uses_aiv_for_mix_and_aic_for_cube(tmp_path):
    mix_result = _make_result()
    mix_result.tuning_result["event_summary"]["resource_event_counts"] = {"cube:cv0": 1, "vec:cv0:lane0": 1}
    mix_path = write_op_basic_info_csv(
        mix_result,
        "MixOp",
        tmp_path / "mix" / "OpBasicInfo.csv",
        metadata={"aic_core_num": 20, "aiv_core_num": 40, "block_dim": 20},
    )
    mix_row = next(csv.DictReader(mix_path.open()))
    assert mix_row["Op Type"] == "mix"
    assert mix_row["Block Dim"] == "20"
    assert mix_row["Mix Block Dim"] == "40"

    cube_result = _make_result()
    cube_result.tuning_result["event_summary"]["resource_event_counts"] = {"cube:cv0": 1}
    cube_result.tuning_result["pipe_utilization"] = [cube_result.tuning_result["pipe_utilization"][0]]
    cube_path = write_op_basic_info_csv(
        cube_result,
        "CubeOp",
        tmp_path / "cube" / "OpBasicInfo.csv",
        metadata={"aic_core_num": 20, "aiv_core_num": 40, "block_dim": 20},
    )
    cube_row = next(csv.DictReader(cube_path.open()))
    assert cube_row["Op Type"] == "cube"
    assert cube_row["Block Dim"] == "20"
    assert cube_row["Mix Block Dim"] == "20"
