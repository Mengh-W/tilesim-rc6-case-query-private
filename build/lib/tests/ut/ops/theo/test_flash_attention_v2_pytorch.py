"""Unit coverage for the registry-facing PyTorch theoretical wrapper."""

import pytest

torch = pytest.importorskip("torch")

from core.arch import ArchName, BuiltinHardwareTarget
from core.pipeline.basic_operator import OperatorResult
from ops.theo.flash_attention_v2.operator import TheoFlashAttentionV2
from ops.theo.flash_attention_v2.ref_impl import make_meta_inputs


def _request():
    return {
        "target": BuiltinHardwareTarget(ArchName.N910B3),
        "input_shapes": [[1, 4, 64, 16], [1, 4, 64, 16], [1, 4, 64, 16]],
        "output_shapes": [[1, 4, 64, 16]],
        "input_dtypes": ["FLOAT16", "FLOAT16", "FLOAT16"],
        "output_dtypes": ["FLOAT16"],
    }


def test_fa2_builds_cann_qkv_meta_inputs():
    op = TheoFlashAttentionV2(TheoFlashAttentionV2.op_input_convert(_request()))
    op._input_check()
    q, k, v = op.pytorch_sample_inputs()
    assert q.device.type == "meta"
    assert [tuple(tensor.shape) for tensor in (q, k, v)] == [(1, 4, 64, 16)] * 3


def test_fa2_uses_export_frontend_without_legacy_fallback(monkeypatch):
    op = TheoFlashAttentionV2(TheoFlashAttentionV2.op_input_convert(_request()))
    captured = {}

    def fake_pt_to_roofline(**kwargs):
        captured.update(kwargs)
        result = OperatorResult(latency=1.0)
        result.frontend_report = {"frontend": "export"}
        return result

    import core.frontend.adaptor.pytorch.pipeline as pipeline

    monkeypatch.setattr(pipeline, "pt_to_roofline", fake_pt_to_roofline)
    result = op.run()
    assert result.latency == 1.0
    assert captured["theo_frontend_config"].frontend == "export"
    assert captured["theo_frontend_config"].fallback_to_legacy_fx is False
