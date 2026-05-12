"""
Unit tests for core/frontend/adaptor/pytorch/pipeline.py

Tests the end-to-end pipeline with mock graphs (no torch required).
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline


class TestPipelineMock:
    """Test pipeline with mock graphs — no torch needed."""

    def test_matmul(self):
        result = pt_to_roofline(mock_op="matmul")
        assert result is not None
        assert result.latency > 0
        assert result.aic_cube_time >= 0

    def test_add(self):
        result = pt_to_roofline(mock_op="add")
        assert result is not None
        assert result.latency > 0

    def test_flash_attn(self):
        result = pt_to_roofline(mock_op="flash_attn")
        assert result is not None
        assert result.latency > 0
        # flash_attn should have both AIC (cube) and AIV (vec) activity
        assert result.aic_cube_time > 0

    def test_ffn_swiglu(self):
        result = pt_to_roofline(mock_op="ffn_swiglu")
        assert result is not None
        assert result.latency > 0
        # 3 large GEMMs → cube dominant
        assert result.aic_cube_time > result.aiv_vec_time

    def test_rms_norm(self):
        result = pt_to_roofline(mock_op="rms_norm")
        assert result is not None
        assert result.latency > 0

    def test_unknown_mock_raises(self):
        with pytest.raises(ValueError, match="Unknown mock op_type"):
            pt_to_roofline(mock_op="nonexistent")

    def test_no_input_raises(self):
        with pytest.raises(ValueError, match="Either mock_op or model_fn"):
            pt_to_roofline()

    def test_custom_accelerator(self):
        """Test that custom accelerator config is accepted."""
        result = pt_to_roofline(
            mock_op="add",
            accelerator="core/config/arc_config/910B1/910B1.yaml",
        )
        assert result is not None


class TestPipelineResultBreakdown:
    """Test that result breakdowns are internally consistent."""

    def test_latency_equals_max_of_aic_aiv(self):
        """Latency should be max(aic_time, aiv_time) for optimal pipeline."""
        for op_type in ["matmul", "add", "flash_attn", "ffn_swiglu", "rms_norm"]:
            result = pt_to_roofline(mock_op=op_type)
            expected = max(result.aic_time, result.aiv_time)
            assert abs(result.latency - expected) < 0.01, \
                f"{op_type}: latency {result.latency} != max(aic={result.aic_time}, aiv={result.aiv_time})"

    def test_aic_time_dominant_for_matmul(self):
        result = pt_to_roofline(mock_op="matmul")
        assert result.aic_time > result.aiv_time
