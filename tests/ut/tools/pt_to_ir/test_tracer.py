"""
Unit tests for tools/pt_to_ir/tracer.py

Tests torch.fx trace → NodeInfo extraction for various PyTorch patterns.
Requires torch installed; skipped otherwise.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

torch = pytest.importorskip("torch")

from core.frontend.adaptor.pytorch.tracer import trace_model, NodeInfo


class TestTracerBasic:
    """Test basic single-op tracing."""

    def test_matmul(self):
        def fn(a, b):
            return a @ b

        a = torch.randn(64, 32, dtype=torch.float16)
        b = torch.randn(32, 16, dtype=torch.float16)
        nodes = trace_model(fn, [a, b])

        assert len(nodes) == 3  # 2 inputs + 1 matmul
        assert nodes[0].op == "input"
        assert nodes[1].op == "input"
        assert nodes[2].op == "matmul"
        assert nodes[2].input_shapes == [(64, 32), (32, 16)]
        assert nodes[2].output_shapes == [(64, 16)]
        assert nodes[2].input_dtypes == ["FP16", "FP16"]

    def test_add(self):
        def fn(a, b):
            return a + b

        a = torch.randn(256, dtype=torch.float16)
        b = torch.randn(256, dtype=torch.float16)
        nodes = trace_model(fn, [a, b])

        assert len(nodes) == 3
        assert nodes[2].op == "add"
        assert nodes[2].output_shapes == [(256,)]

    def test_mul(self):
        def fn(a, b):
            return a * b

        a = torch.randn(128, dtype=torch.float16)
        b = torch.randn(128, dtype=torch.float16)
        nodes = trace_model(fn, [a, b])

        assert nodes[2].op == "mul"

    def test_exp(self):
        def fn(x):
            return torch.exp(x)

        x = torch.randn(64, dtype=torch.float16)
        nodes = trace_model(fn, [x])

        assert nodes[1].op == "exp"
        assert nodes[1].output_dtypes == ["FP16"]

    def test_softmax(self):
        def fn(x):
            return torch.softmax(x, dim=-1)

        x = torch.randn(32, 16, dtype=torch.float16)
        nodes = trace_model(fn, [x])

        assert nodes[1].op == "softmax"
        assert nodes[1].output_shapes == [(32, 16)]

    def test_rsqrt(self):
        def fn(x):
            return torch.rsqrt(x)

        x = torch.randn(64, dtype=torch.float16)
        nodes = trace_model(fn, [x])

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
        nodes = trace_model(fn, [q, k, v])

        ops = [n.op for n in nodes]
        assert "transpose" in ops
        assert ops.count("matmul") == 2
        assert "softmax" in ops

    def test_rms_norm(self):
        def fn(x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)

        x = torch.randn(4096, dtype=torch.float16)
        nodes = trace_model(fn, [x])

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
        nodes = trace_model(fn, [x, w1, w2])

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
        nodes = trace_model(fn, [a, b])

        assert nodes[2].input_dtypes == ["FP32", "FP32"]
        assert nodes[2].output_dtypes == ["FP32"]

    def test_bf16(self):
        def fn(a, b):
            return a @ b

        a = torch.randn(32, 16, dtype=torch.bfloat16)
        b = torch.randn(16, 8, dtype=torch.bfloat16)
        nodes = trace_model(fn, [a, b])

        assert nodes[2].input_dtypes == ["BF16", "BF16"]


class TestTracerEdgeCases:
    """Test edge cases."""

    def test_single_input(self):
        def fn(x):
            return torch.relu(x)

        x = torch.randn(64, dtype=torch.float16)
        nodes = trace_model(fn, [x])

        assert len(nodes) == 2
        assert nodes[0].op == "input"
        assert nodes[1].op == "relu"

    def test_unsupported_op_raises(self):
        """Data-dependent control flow should raise."""
        class BadModel(torch.nn.Module):
            def forward(self, x):
                if x.sum() > 0:
                    return x
                return -x

        x = torch.randn(16, dtype=torch.float16)
        with pytest.raises(RuntimeError, match="Tracing failed"):
            trace_model(BadModel(), [x])
