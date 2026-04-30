# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
SwiGLU FFN 系统测试 — 可运行性验证
公式: FFN(x) = (SiLU(x·W_gate) ⊙ (x·W_up)) · W_down
"""
import pytest
from core.common import OpType
from tests.st.ops_accuracy.theo_ops._run_util import predict


def _ffn_shapes(seq, hidden, inter):
    return [
        [seq, hidden],
        [hidden, inter],
        [hidden, inter],
        [inter, hidden],
    ], [[seq, hidden]]


class TestFFNSwiGLU:
    """验证 SwiGLU FFN 在各种典型 shapes 下都能正常预测"""

    @pytest.mark.parametrize("seq, hidden, inter", [
        (2048, 4096, 11008),    # LLaMA-7B
        (2048, 4096, 14336),    # Mistral-7B
        (2048, 5120, 13824),    # LLaMA-13B
        (1024, 4096, 14336),    # LLaMA-7B short seq
        (4096, 4096, 11008),    # LLaMA-7B long seq
    ])
    def test_shape(self, seq, hidden, inter):
        inp, out = _ffn_shapes(seq, hidden, inter)
        result = predict(OpType.AddMM, inp, out)
        assert result.latency > 0, f"FFN failed at seq={seq}, hidden={hidden}, inter={inter}"

    def test_cube_active(self):
        """FFN 包含 3 次 GEMM，cube 时间应 > 0"""
        inp, out = _ffn_shapes(2048, 4096, 11008)
        result = predict(OpType.AddMM, inp, out)
        assert result.aic_cube_time > 0

    def test_vec_active(self):
        """FFN 包含 SiLU，vec 时间应 > 0"""
        inp, out = _ffn_shapes(2048, 4096, 11008)
        result = predict(OpType.AddMM, inp, out)
        assert result.aiv_vec_time > 0

    def test_input_count(self):
        """输入数量不等于 4 应报错"""
        with pytest.raises(ValueError, match="inputs len must be 4"):
            predict(OpType.AddMM, [[2048, 4096], [4096, 11008], [11008, 4096]], [[2048, 4096]])

    def test_shape_mismatch(self):
        """SEQ 不匹配应报错"""
        with pytest.raises(ValueError, match="SEQ mismatch"):
            predict(OpType.AddMM,
                    [[2048, 4096], [4096, 11008], [4096, 11008], [11008, 4096]],
                    [[1024, 4096]])
