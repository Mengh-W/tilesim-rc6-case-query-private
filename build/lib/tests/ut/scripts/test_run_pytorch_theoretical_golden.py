import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from scripts.validation.theoretical import pytorch_golden as runner
from scripts.validation.theoretical import pytorch_golden_st as runner_st


def _args(**overrides):
    values = {
        "skip_roofline": True,
        "skip_contains": "kda,gdn",
        "skip_goldens": "",
        "golden": [],
        "case_list": "",
        "cases": 0,
        "start_case": 0,
        "operator_timeout": 1200,
        "max_tensor_elems": 0,
        "accelerator": "unused.yaml",
        "strict": True,
        "enable_gemm_ga": False,
        "aiv_mte23_parallel": False,
        "collect_flops": True,
        "flops_only": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_match_golden_supports_case_insensitive_substrings_and_roofline():
    args = _args()
    assert not runner.match_golden("level4", "ChunkKdaFwd", args)
    assert not runner.match_golden("level4", "FusedGdnGatingKernel", args)
    assert not runner.match_golden("level4", "FFN_roofline", args)
    assert runner.match_golden("level4", "FFN", args)


def test_match_golden_uses_exact_name_or_index():
    args = _args(skip_contains="", golden=["FlashAttention"])
    assert runner.match_golden("level4", "FlashAttention", args, idx="27")
    assert not runner.match_golden("level4", "FlashAttentionV2", args, idx="20")
    assert not runner.match_golden("level4", "FlashAttentionFwd", args, idx="28")
    assert not runner.match_golden("level4", "FlashAttentionBwd", args, idx="29")

    args.golden = ["27"]
    assert runner.match_golden("level4", "FlashAttention", args, idx="27")
    assert not runner.match_golden("level4", "FlashAttentionFwd", args, idx="28")

    args.golden = ["27_FlashAttention"]
    assert runner.match_golden("level4", "FlashAttention", args, idx="27")


def test_operator_timeout_records_current_and_remaining_cases(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "load_golden_module", lambda *args: object())
    monkeypatch.setattr(
        runner,
        "run_one_case",
        lambda *args, **kwargs: (_ for _ in ()).throw(runner.OperatorTimeout()),
    )
    monkeypatch.setattr(runner.signal, "signal", lambda *args: None)
    monkeypatch.setattr(runner.signal, "alarm", lambda *args: None)

    path = tmp_path / "cases.jsonl"
    with path.open("w", encoding="utf-8") as out_f:
        records, stats = runner.run_golden_cases(
            "level4", "SlowOp", "SlowOp.py", None, object(),
            _args(case_list="0,1,2"), out_f,
        )

    persisted = [json.loads(line) for line in path.read_text().splitlines()]
    assert records == persisted
    assert records[0]["error"].startswith("OPERATOR_TIMEOUT")
    assert all(r["error"].startswith("SKIP:") for r in records[1:])
    assert stats == {
        "case_count": 1,
        "selected": 3,
        "ok": 0,
        "err": 1,
        "skipped": 2,
        "timed_out": True,
    }


def test_export_wrapper_expands_variadic_golden_inputs():
    class VariadicModel(torch.nn.Module):
        def forward(self, x, scale, *weights):
            return x * scale + sum(weights)

    mod = SimpleNamespace(
        Model=VariadicModel,
        get_init_inputs=lambda: [],
    )
    inputs = [torch.tensor(2.0), 3.0, torch.tensor(5.0), torch.tensor(7.0)]

    wrapped, forward_inputs = runner_st.instantiate_golden_model(mod, inputs)

    assert len(forward_inputs) == 4
    assert wrapped(*forward_inputs).item() == 18.0
