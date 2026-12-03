"""
Unit tests for the legacy PyTorch FX tracer.

The default PyTorch adaptor frontend is torch.export; these tests keep the
legacy_fx compatibility path covered.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

torch = pytest.importorskip("torch")

from core.common.entity import DType
from core.frontend.adaptor.pytorch.tracer import trace_model, NodeInfo


class TestTracerBasic:
    """Test basic single-op tracing."""

    def test_matmul(self):
        def fn(a, b):
            return a @ b

        a = torch.randn(64, 32, dtype=torch.float16)
        b = torch.randn(32, 16, dtype=torch.float16)
        nodes, _ = trace_model(fn, [a, b])

        assert len(nodes) == 3  # 2 inputs + 1 matmul
        assert nodes[0].op == "input"
        assert nodes[1].op == "input"
        assert nodes[2].op == "matmul"
        assert nodes[2].input_shapes == [(64, 32), (32, 16)]
        assert nodes[2].output_shapes == [(64, 16)]
        assert nodes[2].input_dtypes == [DType.FP16, DType.FP16]

    def test_add(self):
        def fn(a, b):
            return a + b

        a = torch.randn(256, dtype=torch.float16)
        b = torch.randn(256, dtype=torch.float16)
        nodes, _ = trace_model(fn, [a, b])

        assert len(nodes) == 3
        assert nodes[2].op == "add"
        assert nodes[2].output_shapes == [(256,)]

    def test_mul(self):
        def fn(a, b):
            return a * b

        a = torch.randn(128, dtype=torch.float16)
        b = torch.randn(128, dtype=torch.float16)
        nodes, _ = trace_model(fn, [a, b])

        assert nodes[2].op == "mul"

    def test_exp(self):
        def fn(x):
            return torch.exp(x)

        x = torch.randn(64, dtype=torch.float16)
        nodes, _ = trace_model(fn, [x])

        assert nodes[1].op == "exp"
        assert nodes[1].output_dtypes == [DType.FP16]

    def test_softmax(self):
        def fn(x):
            return torch.softmax(x, dim=-1)

        x = torch.randn(32, 16, dtype=torch.float16)
        nodes, _ = trace_model(fn, [x])

        assert nodes[1].op == "softmax"
        assert nodes[1].output_shapes == [(32, 16)]

    def test_rsqrt(self):
        def fn(x):
            return torch.rsqrt(x)

        x = torch.randn(64, dtype=torch.float16)
        nodes, _ = trace_model(fn, [x])

        assert nodes[1].op == "rsqrt"


class TestTracerComposite:
    """Test composite/multi-op tracing."""

    def test_flash_attn(self):
        def fn(q, k, v):
            scores = q @ k.transpose(-2, -1)
            probs = torch.softmax(scores, dim=-1)
            return probs @ v

        q = torch.randn(64, 32, dtype=torch.float16)
        k = torch.randn(64, 32, dtype=torch.float16)
        v = torch.randn(64, 32, dtype=torch.float16)
        nodes, _ = trace_model(fn, [q, k, v])

        ops = [n.op for n in nodes]
        assert "transpose" in ops
        assert ops.count("matmul") == 2
        assert "softmax" in ops

    def test_rms_norm(self):
        def fn(x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)

        x = torch.randn(4096, dtype=torch.float16)
        nodes, _ = trace_model(fn, [x])

        ops = [n.op for n in nodes]
        assert "pow" in ops
        assert "mean" in ops
        assert "rsqrt" in ops
        assert "mul" in ops

    def test_two_matmul_chain(self):
        def fn(x, w1, w2):
            h = x @ w1
            return h @ w2

        x = torch.randn(64, 32, dtype=torch.float16)
        w1 = torch.randn(32, 16, dtype=torch.float16)
        w2 = torch.randn(16, 8, dtype=torch.float16)
        nodes, _ = trace_model(fn, [x, w1, w2])

        matmul_nodes = [n for n in nodes if n.op == "matmul"]
        assert len(matmul_nodes) == 2
        # chain: first output feeds into second
        assert matmul_nodes[1].inputs[0] == matmul_nodes[0].outputs[0]


class TestTracerDtypes:
    """Test dtype capture across various types."""

    def test_fp32(self):
        def fn(a, b):
            return a @ b

        a = torch.randn(32, 16, dtype=torch.float32)
        b = torch.randn(16, 8, dtype=torch.float32)
        nodes, _ = trace_model(fn, [a, b])

        assert nodes[2].input_dtypes == [DType.FP32, DType.FP32]
        assert nodes[2].output_dtypes == [DType.FP32]

    def test_bf16(self):
        def fn(a, b):
            return a @ b

        a = torch.randn(32, 16, dtype=torch.bfloat16)
        b = torch.randn(16, 8, dtype=torch.bfloat16)
        nodes, _ = trace_model(fn, [a, b])

        assert nodes[2].input_dtypes == [DType.BF16, DType.BF16]


class TestTracerEdgeCases:
    """Test edge cases."""

    def test_single_input(self):
        def fn(x):
            return torch.relu(x)

        x = torch.randn(64, dtype=torch.float16)
        nodes, _ = trace_model(fn, [x])

        assert len(nodes) == 2
        assert nodes[0].op == "input"
        assert nodes[1].op == "relu"

    def test_data_dependent_branch_fallback(self):
        """Data-dependent control flow should fall back to concrete tracing."""
        class BranchModel(torch.nn.Module):
            def forward(self, x):
                if x.sum() > 0:
                    return torch.relu(x)
                return torch.neg(x)

        # Positive input -> relu branch
        x_pos = torch.full((16,), 1.0, dtype=torch.float16)
        nodes, _ = trace_model(BranchModel(), [x_pos])
        ops_pos = [n.op for n in nodes]
        assert "relu" in ops_pos

        # Negative input -> neg branch
        x_neg = torch.full((16,), -1.0, dtype=torch.float16)
        nodes_neg, _ = trace_model(BranchModel(), [x_neg])
        ops_neg = [n.op for n in nodes_neg]
        assert "neg" in ops_neg

        # Condition ops (sum, gt) should be filtered by reachability
        for ops in [ops_pos, ops_neg]:
            assert "sum" not in ops
            assert "gt" not in ops

    def test_data_dependent_max_condition(self):
        """Data-dependent branch with max() condition."""
        class MaxBranchModel(torch.nn.Module):
            def forward(self, x):
                if x.max() > 0:
                    return torch.relu(x)
                return torch.abs(x)

        x_pos = torch.full((8,), 1.0, dtype=torch.float16)
        nodes, _ = trace_model(MaxBranchModel(), [x_pos])
        ops = [n.op for n in nodes]
        assert "relu" in ops
        assert "amax" not in ops  # max condition op filtered

    def test_data_dependent_mean_condition(self):
        """Data-dependent branch with mean() condition."""
        class MeanBranchModel(torch.nn.Module):
            def forward(self, x):
                if x.mean() > 0:
                    return x * 2
                return x * 3

        x_pos = torch.full((8,), 1.0, dtype=torch.float16)
        nodes, _ = trace_model(MeanBranchModel(), [x_pos])
        ops = [n.op for n in nodes]
        assert "mul" in ops
        assert "mean" not in ops  # mean condition op filtered

    def test_data_dependent_condition_reused_in_compute(self):
        """Condition value also used in computation — should be kept as compute op."""
        class ReuseModel(torch.nn.Module):
            def forward(self, x):
                s = x.sum()
                if s > 0:
                    return x + s  # s used in both condition and compute
                return x - s

        x_pos = torch.full((8,), 1.0, dtype=torch.float16)
        nodes, _ = trace_model(ReuseModel(), [x_pos])
        ops = [n.op for n in nodes]
        assert "add" in ops  # compute op kept
        assert "sum" in ops  # sum kept because it feeds into add (not just condition)

    def test_data_dependent_nested_branch(self):
        """Nested data-dependent branches."""
        class NestedModel(torch.nn.Module):
            def forward(self, x):
                if x.sum() > 0:
                    if x.max() > 0.5:
                        return torch.relu(x)
                    return torch.exp(x)
                return torch.neg(x)

        x_pos = torch.full((8,), 2.0, dtype=torch.float16)
        nodes, _ = trace_model(NestedModel(), [x_pos])
        ops = [n.op for n in nodes]
        assert "relu" in ops  # took the innermost branch
