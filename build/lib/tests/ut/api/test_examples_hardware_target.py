import ast
import json
from pathlib import Path

import pytest

from api.operator_api.op_latency_predict import _target_from_serialized_input


REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLES_ROOT = REPO_ROOT / "examples"
DIRECT_TARGET_CALLS = {"OperatorInput", "BackendConfig", "pt_to_roofline"}


def test_9579_is_selectable_by_serialized_target_and_example_cli(monkeypatch):
    from core.arch import ArchName, resolve_hardware
    from examples.api.operator_api.pytorch_examples import main as example

    target = _target_from_serialized_input({"type": "builtin", "arch": "950PR_9579"})
    assert target.arch is ArchName.N950PR_9579
    assert resolve_hardware(target).aiv_core_num == 56
    received = []
    monkeypatch.setattr(example, "run_script", received.append)
    monkeypatch.setattr("sys.argv", ["example", "--script", "model.py", "--arch", "950PR_9579"])
    example.main()
    assert received[0].arch == "950PR_9579"


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


@pytest.mark.parametrize("path", sorted(EXAMPLES_ROOT.rglob("*.py")))
def test_python_examples_use_typed_target(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _call_name(node) not in DIRECT_TARGET_CALLS:
            continue
        keywords = {keyword.arg for keyword in node.keywords}
        assert "accelerator" not in keywords, f"{path} still uses the removed accelerator keyword"
        assert "target" in keywords, f"{path} must pass a typed target"
        if _call_name(node) in {"OperatorInput", "BackendConfig"}:
            assert "aic_core_num" not in keywords
            assert "aiv_core_num" not in keywords


@pytest.mark.parametrize("path", sorted(EXAMPLES_ROOT.rglob("*.json")))
def test_service_examples_use_structured_hardware_targets(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))

    records = data if isinstance(data, list) else [data]
    for record in records:
        if not isinstance(record, dict) or "backend_type" not in record:
            continue
        assert "accelerator" not in record, f"{path} still uses accelerator"
        assert "core_num" not in record, f"{path} still uses an independent core_num"
        target = record.get("target")
        assert isinstance(target, dict), f"{path} must define a structured target"
        assert target.get("type") in {"builtin", "custom"}
        _target_from_serialized_input(target)
