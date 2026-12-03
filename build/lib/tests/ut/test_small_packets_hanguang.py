"""Run the real hanguang example, including its isolated TileSim worker.

Set HANGUANG_SOURCE_ROOT to a checkout containing examples/analyze_performance.py.
The hanguang checkout is read only; no mock engine or worker is substituted.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
HANGUANG = os.environ.get("HANGUANG_SOURCE_ROOT")


@pytest.mark.skipif(not HANGUANG, reason="Set HANGUANG_SOURCE_ROOT for real hanguang integration")
@pytest.mark.parametrize("mode,endpoint", [
    ("ttir", "analyze"), ("hivm_ir", "analyze"), ("builtin_dsl", "analyze"), ("ttir", "query"),
])
def test_unmodified_hanguang_performance_script(tmp_path, mode, endpoint):
    hanguang = Path(HANGUANG).resolve()
    if mode == "ttir":
        requests = json.loads((ROOT / "examples/api/bottleneck_analysis/hanguang_small_packets_request.json").read_text(encoding="utf-8"))
        ir_root = ROOT / "examples/api/operator_api/ttir_examples/ttir_code"
    elif mode == "hivm_ir":
        ir_root = hanguang / "tests/fixtures/tilesim"
        requests = [json.loads((ir_root / "ir_requests.json").read_text(encoding="utf-8"))[1]]
    else:
        ir_root = hanguang / "tests/fixtures/tilesim"
        requests = json.loads((ir_root / "matmul_request.json").read_text(encoding="utf-8"))
    source = (ir_root / requests[0]["implementation"]["path"]).resolve() if mode != "builtin_dsl" else None
    request = tmp_path / "request.json"
    request.write_text(json.dumps(requests), encoding="utf-8")
    output = tmp_path / "persisted"
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
               HANGUANG_TILESIM_ROOT=str(ROOT), HANGUANG_TILESIM_PYTHON=sys.executable,
               HANGUANG_TILESIM_OUTPUT_DIR=str(output), HANGUANG_TILESIM_IR_ROOT=str(ir_root),
               HANGUANG_ARTIFACT_DIR=str(tmp_path / "hanguang-logs"))
    env["PYTHONPATH"] = str(hanguang / "src") + os.pathsep + env.get("PYTHONPATH", "")
    # The worker creates and removes its snapshot directory under this test.
    env["TMP"] = env["TEMP"] = str(tmp_path)
    completed = subprocess.run(
        [sys.executable, str(hanguang / f"examples/{endpoint}_performance.py"), "--input", str(request)],
        cwd=hanguang, env=env, capture_output=True, encoding="utf-8", timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    rows = json.loads(completed.stdout)
    assert len(rows) == 1
    row = rows[0]
    assert row["source"]["engine"] == "tilesim" and not row["source"]["is_mock"], completed.stderr
    assert row["source"]["input_type"] == mode
    if endpoint == "query":
        assert "bottleneck_analysis" not in row
        assert not output.exists()
        return
    points = row["bottleneck_analysis"]
    assert {point["type"] for point in points} == {"load_balance", "small_packets"}
    point = next(point for point in points if point["type"] == "small_packets")
    assert set(point) == {"type", "status", "has_better_strategy", "optimization_description", "details_file"}
    path = Path(point["details_file"])
    assert path.is_file() and path.is_relative_to(output)
    assert "hanguang-worker-" not in str(path)
    detail = json.loads(path.read_text(encoding="utf-8"))
    assert detail["status"] == point["status"]
    assert detail["small_packet_event_count"] > 0 and detail["small_packet_bytes"] > 0
    assert detail["optimization_hints"]
    assert "analyses" not in detail and "stages" not in detail
    assert detail["mir_module_index"] == 0 and "stage" not in detail
    assert "MIR module 0" in point["optimization_description"]
    if source:
        assert detail["source_file"] == str(source)
        assert all(record["source"]["file"] == str(source) for record in detail["records"])
        assert str(tmp_path / "hanguang-worker-") not in json.dumps(detail)
        assert "SMALL_PACKET" in detail["annotated_ir"]
    if mode == "ttir":
        assert detail["small_packet_event_count"] == 3
        assert detail["batch_candidate_count"] == 1
        assert [r["source"]["line"] for r in detail["records"]] == [10, 11, 13]
    # Persistence must survive worker shutdown and its temporary directory cleanup.
    assert Path(row["trace"]["file"]).is_file()
