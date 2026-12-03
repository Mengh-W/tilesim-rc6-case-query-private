import json
import os
from pathlib import Path
import subprocess
import sys


def test_new_case_query_cli_returns_online_computer_comm_fuse_model_prediction(tmp_path):
    root = Path(__file__).resolve().parents[4]
    request_case = root / "examples/computer_comm_fuse_model/new_v3_dispatch_ep2_b48.json"
    output = tmp_path / "response.json"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    completed = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/query_computer_comm_fuse_model.py"),
            "--op", "MoeDistributeDispatchV3",
            "--case-json", str(request_case),
            "--target", "critical",
            "--summary-only",
            "--output", str(output),
        ],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["query_mode"] == "new_case_online_inference"
    assert result["domain"] == "V3_SINGLE_DISPATCH_EP2"
    assert result["latency_us"] > 0
    assert result["native_dsl_feature_parity_certified"] is False
