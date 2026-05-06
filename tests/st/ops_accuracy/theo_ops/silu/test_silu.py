# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
SiLU / Swish 系统测试 — 可运行性验证
公式: SiLU(x) = x * sigma(x) = x / (1 + e^{-x})
"""
import pytest
from core.common import OpType
from tests.st.ops_accuracy.theo_ops._run_util import predict


class TestSiLU:
    """验证 SiLU 在各种 LLM 典型 shapes 下都能正常预测延迟"""

    @pytest.mark.parametrize("shape", [
        [1, 4096],
        [512, 4096],
        [2048, 4096],
        [4096, 4096],
        [4096, 11008],
        [4096, 14336],
        [8192, 4096],
    ])
    def test_shape(self, shape):
        result = predict(OpType.Swish, [shape], [shape])
        assert result.latency > 0, f"SiLU failed at {shape}"

    def test_vec_active(self):
        """SiLU 是纯 AIV 算子，vec 时间应 > 0"""
        result = predict(OpType.Swish, [[2048, 4096]], [[2048, 4096]])
        assert result.aiv_vec_time > 0

    def test_no_cube(self):
        """SiLU 不涉及 GEMM，cube 应为 0"""
        result = predict(OpType.Swish, [[2048, 4096]], [[2048, 4096]])
        assert result.aic_cube_time == 0

    def test_input_output_mismatch(self):
        """输入输出 shape 不一致应报错"""
        with pytest.raises(ValueError, match="input and output shape must be equal"):
            predict(OpType.Swish, [[2048, 4096]], [[2048, 14336]])
