"""Run the documented examples, checking useful results rather than fixed timings."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from importlib import import_module

import pytest

from examples.api.operator_api.eng_examples.common import REPO_ROOT

service_api = import_module("examples.api.operator_api.eng_examples.04_op_latency_predict")


@pytest.fixture(scope="module")
def example_run(tmp_path_factory):
    output_dir = tmp_path_factory.mktemp("eng_examples")
    process = subprocess.run(
        [
            sys.executable, "-B", "-X", "utf8", "-m",
            "examples.api.operator_api.eng_examples.run_all",
            "--output-dir", str(output_dir),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    return output_dir, json.loads((output_dir / "results.json").read_text(encoding="utf-8"))


def test_all_entrypoints_and_operator_families(example_run):
    _, results = example_run
    assert set(results) == {"dsl", "models", "predict", "options", "service"}
    assert set(results["models"]) == {
        "add", "softmax", "rms_norm", "matmul_tile_32", "matmul_tile_64",
        "layer_norm", "attention",
    }
    assert len(results["predict"]) == 9
    for result in results["predict"].values():
        assert result["latency_us"] == pytest.approx(results["dsl"]["add"]["latency_us"])
        assert result["event_count"] == results["dsl"]["add"]["event_count"] > 0
    assert results["models"]["attention"]["cube_us"] > 0
    assert results["models"]["attention"]["vector_us"] > 0
    assert results["models"]["rms_norm"]["vector_us"] > 0


def test_tail_bytes_and_supplied_plan(example_run):
    _, results = example_run
    assert results["dsl"]["add"]["data_transfer_bytes"]["GM_2_UB"] == 2 * 1000 * 2
    assert results["dsl"]["add"]["data_transfer_bytes"]["UB_2_GM"] == 1000 * 2
    mapped = results["options"]["mapped"]
    planned = results["options"]["planned"]
    assert mapped["latency_us"] == pytest.approx(planned["latency_us"])
    assert mapped["schedule"]["subtask_order"] == planned["schedule"]["subtask_order"]
    assert planned["schedule"]["core_mapping"] == "four_aiv"
    assert results["options"]["fast"]["event_count"] == 0
    assert results["options"]["fast"]["latency_us"] > 0


def test_service_shape_dict_equivalence_and_latency_convention(example_run):
    _, results = example_run
    service = results["service"]
    assert service["01_MatMul"]["latency"] == pytest.approx(service["02_MatMul"]["latency"])
    assert service["01_MatMul"]["kernel_body_latency"] == pytest.approx(
        results["models"]["matmul_tile_64"]["latency_us"]
    )
    for result in service.values():
        assert result["latency"] == pytest.approx(
            result["kernel_body_latency"] + result["kernel_launch_overhead"]
        )
        assert result["kernel_launch_overhead"] > 0
        assert "error" not in result


@pytest.mark.parametrize("case", ["dsl/add", "models/attention", "options/planned", "service/01_MatMul"])
def test_exported_artifacts_are_readable(example_run, case):
    output_dir, _ = example_run
    case_dir = output_dir / case
    for filename in ("trace.json", "events.json", "diagnostics.json", "runtime_profile.json"):
        assert json.loads((case_dir / filename).read_text(encoding="utf-8")) is not None
    for filename in ("OpBasicInfo.csv", "PipeUtilization.csv"):
        with (case_dir / filename).open(encoding="utf-8", newline="") as stream:
            assert list(csv.DictReader(stream))


def test_service_paths_work_outside_repository(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = service_api.run(tmp_path / "results")
    assert results["03_RmsNorm"]["latency"] > 0
    assert (tmp_path / "results" / "typed_softmax" / "trace.json").exists()


def test_service_errors_fail_the_example(tmp_path):
    input_path = tmp_path / "bad_request.json"
    input_path.write_text(json.dumps([{
        "op_name": "Add",
        "backend_type": "eng",
        "target": {"type": "builtin", "arch": "910B1"},
        "input_dict": {"col": 1024, "input_dtype": "FLOAT16"},
    }]), encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing required input_dict key 'row'"):
        service_api.run(tmp_path / "failed", input_path)
