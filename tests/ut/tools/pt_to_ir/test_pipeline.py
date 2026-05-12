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

from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline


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

    def test_custom_accelerator(self):
        result = pt_to_roofline(
            model_fn=lambda a, b: a + b,
            sample_inputs=[torch.randn(256, dtype=torch.float16),
                           torch.randn(256, dtype=torch.float16)],
            accelerator="core/config/arc_config/910B1/910B1.yaml",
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


class TestPipelineResultBreakdown:
    """Test that result breakdowns are internally consistent."""

    def test_latency_equals_max_of_aic_aiv(self):
        for builder in [_small_matmul, _small_add, _small_flash_attn]:
            result = builder()
            expected = max(result.aic_time, result.aiv_time)
            assert abs(result.latency - expected) < 0.01

    def test_aic_time_dominant_for_matmul(self):
        result = _small_matmul()
        assert result.aic_time > result.aiv_time
