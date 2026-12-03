"""
Unit tests for core/frontend/adaptor/pytorch/pipeline.py

Tests the end-to-end pipeline with real PyTorch models.
Requires torch installed; skipped otherwise.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

torch = pytest.importorskip("torch")

from core.arch import ArchName, BuiltinHardwareTarget
from core.frontend.adaptor.pytorch.pipeline import (
    TheoFrontendConfig, evaluate_mir_roofline, pt_to_mir, pt_to_roofline,
)
from core.frontend.ir.mir.core import MirOp


def _small_matmul():
    return pt_to_roofline(
        model_fn=lambda a, b: a @ b,
        sample_inputs=[torch.randn(64, 32, dtype=torch.float16),
                       torch.randn(32, 16, dtype=torch.float16)],
        op_name="test_matmul",
    )


def _small_add():
    return pt_to_roofline(
        model_fn=lambda a, b: a + b,
        sample_inputs=[torch.randn(256, dtype=torch.float16),
                       torch.randn(256, dtype=torch.float16)],
        op_name="test_add",
    )


def _small_flash_attn():
    def fn(q, k, v):
        return torch.softmax(q @ k.transpose(-2, -1), dim=-1) @ v
    return pt_to_roofline(
        model_fn=fn,
        sample_inputs=[torch.randn(32, 16, dtype=torch.float16) for _ in range(3)],
        op_name="test_flash_attn",
    )


class TestPipelineBasic:
    """Test pipeline with real PyTorch models."""

    def test_matmul(self):
        result = _small_matmul()
        assert result is not None
        assert result.latency > 0
        assert result.aic_cube_time >= 0

    def test_add(self):
        result = _small_add()
        assert result is not None
        assert result.latency > 0

    def test_flash_attn(self):
        result = _small_flash_attn()
        assert result is not None
        assert result.latency > 0
        assert result.aic_cube_time > 0

    def test_custom_target(self):
        result = pt_to_roofline(
            model_fn=lambda a, b: a + b,
            sample_inputs=[torch.randn(256, dtype=torch.float16),
                           torch.randn(256, dtype=torch.float16)],
            target=BuiltinHardwareTarget(ArchName.N910B1),
        )
        assert result is not None

    def test_fp32_dtype(self):
        result = pt_to_roofline(
            model_fn=lambda a, b: a @ b,
            sample_inputs=[torch.randn(32, 16, dtype=torch.float32),
                           torch.randn(16, 8, dtype=torch.float32)],
        )
        assert result.latency > 0

    def test_bf16_dtype(self):
        result = pt_to_roofline(
            model_fn=lambda a, b: a @ b,
            sample_inputs=[torch.randn(32, 16, dtype=torch.bfloat16),
                           torch.randn(16, 8, dtype=torch.bfloat16)],
        )
        assert result.latency > 0

    def test_materialized_zeros_like_has_latency(self):
        result = pt_to_roofline(
            model_fn=lambda x: torch.zeros_like(x),
            sample_inputs=[torch.randn(256, dtype=torch.bfloat16)],
        )
        assert result.latency > 0
        assert result.aiv_vec_time > 0
        assert result.aiv_mte2_time == 0

    def test_inplace_zero_is_inputless_and_stores_once(self):
        shape = (40, 44, 14, 36)
        input_tensor = torch.empty(shape, dtype=torch.int32)
        mir_result = pt_to_mir(
            model_fn=lambda x: x.zero_(),
            sample_inputs=[input_tensor],
            theo_frontend_config=TheoFrontendConfig(
                frontend="export", decomposition="none", strict=True,
            ),
        )

        # Inspect the actual MIR instead of the optional diagnostic report,
        # then evaluate that same graph to check its transfer accounting.
        ops = [node for node in mir_result.module.funcs[0].body if isinstance(node, MirOp)]
        zero_ops = [op for op in ops if op.op == "ts.vec_dup"]
        assert len(zero_ops) == 1
        assert zero_ops[0].inputs == []
        assert sum(op.op == "ts.store" for op in ops) == 1
        result = evaluate_mir_roofline(mir_result)
        assert result.aiv_vec_time > 0
        assert result.aiv_mte2_time == 0
        assert result.aiv_mte3_time > 0
        assert result.data_transfer.get("GM_2_UB", 0) == 0
        assert result.data_transfer["UB_2_L2"] == input_tensor.numel() * input_tensor.element_size()

    def test_where_bool_mask_runs_on_data_path(self):
        result = pt_to_roofline(
            model_fn=lambda mask, x, y: torch.where(mask, x, y),
            sample_inputs=[
                torch.ones(256, dtype=torch.bool),
                torch.randn(256, dtype=torch.bfloat16),
                torch.randn(256, dtype=torch.bfloat16),
            ],
        )
        assert result.latency > 0
        assert result.aiv_vec_time > 0

    def test_export_failure_falls_back_to_legacy_concrete_trace(self):
        def branchy(x):
            if x.sum() > 0:
                return x + 1
            return x - 1

        result = pt_to_roofline(
            model_fn=branchy,
            sample_inputs=[torch.ones(16, dtype=torch.float16)],
        )
        assert result.latency > 0
        assert result.frontend_report["frontend"] == "legacy_fx"
        assert result.frontend_report["fallback_from"] == "export"

    def test_export_failure_can_disable_legacy_fallback(self):
        def branchy(x):
            if x.sum() > 0:
                return x + 1
            return x - 1

        with pytest.raises(Exception):
            pt_to_roofline(
                model_fn=branchy,
                sample_inputs=[torch.ones(16, dtype=torch.float16)],
                fallback_to_legacy_fx=False,
            )


class TestPipelineResultBreakdown:
    """Test that result breakdowns are internally consistent."""

    def test_latency_includes_kernel_body_and_launch_overhead(self):
        for builder in [_small_matmul, _small_add, _small_flash_attn]:
            result = builder()
            assert result.kernel_body_latency == pytest.approx(max(result.aic_time, result.aiv_time))
            assert result.kernel_launch_overhead > 0
            assert result.latency == pytest.approx(
                result.kernel_body_latency + result.kernel_launch_overhead,
            )

    def test_aic_time_dominant_for_matmul(self):
        result = _small_matmul()
        assert result.aic_time > result.aiv_time
