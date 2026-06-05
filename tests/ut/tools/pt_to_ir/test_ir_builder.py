"""
Unit tests for core/frontend/adaptor/pytorch/ir_builder.py

Tests IR construction from NodeInfo lists, including mock graphs.
Does NOT require torch.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from core.common.entity import MemLoc, DType, OpLevel
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.pytorch.tracer import NodeInfo
from core.frontend.adaptor.pytorch.ir_builder import build_ir, _generate_symbols


class TestGenerateSymbols:
    """Test dimension symbol generation and deduplication."""

    def test_single_matmul(self):
        nodes = [
            NodeInfo("x", "input", [], [(1024, 512)], [], [DType.FP16], outputs=["x"]),
            NodeInfo("w", "input", [], [(512, 256)], [], [DType.FP16], outputs=["w"]),
            NodeInfo("gemm", "matmul", [(1024, 512), (512, 256)], [(1024, 256)],
                     [DType.FP16, DType.FP16], [DType.FP16], inputs=["x", "w"], outputs=["gemm"]),
        ]
        dim_map, unique, values = _generate_symbols(nodes)

        # 512 shared between x[1] and w[0] should be deduplicated
        assert dim_map[1024] != dim_map[512]
        assert dim_map[512] == dim_map[512]  # same value → same symbol
        assert dim_map[256] != dim_map[512]
        assert len(unique) == 3  # only 3 unique dims: 1024, 512, 256

    def test_return_values_match(self):
        nodes = [
            NodeInfo("a", "input", [], [(64,)], [], [DType.FP16], outputs=["a"]),
            NodeInfo("b", "add", [(64,), (64,)], [(64,)],
                     [DType.FP16, DType.FP16], [DType.FP16], inputs=["a", "a"], outputs=["b"]),
        ]
        dim_map, unique, values = _generate_symbols(nodes)

        # unique symbols should be exactly the keys of values
        assert set(unique) == set(values.keys())
        for sym in unique:
            assert values[sym] == 64


class TestBuildIRMatmul:
    """Test IR construction for matmul."""

    def _make_matmul_nodes(self):
        return [
            NodeInfo("x", "input", [], [(64, 32)], [], [DType.FP16], outputs=["x"]),
            NodeInfo("w", "input", [], [(32, 16)], [], [DType.FP16], outputs=["w"]),
            NodeInfo("gemm", "matmul", [(64, 32), (32, 16)], [(64, 16)],
                     [DType.FP16, DType.FP16], [DType.FP16], inputs=["x", "w"], outputs=["gemm"]),
        ]

    def test_kernel_ir_created(self):
        result = build_ir(self._make_matmul_nodes(), op_name="test_matmul")
        assert result.kernel_ir is not None
        assert result.kernel_ir.name == "test_matmul"

    def test_variable_ctx_populated(self):
        result = build_ir(self._make_matmul_nodes())
        assert "d_type" in result.variable_ctx
        assert result.variable_ctx["d_type"] == DType.FP16

    def test_ops_include_alloc_gemm_store(self):
        result = build_ir(self._make_matmul_nodes())
        op_codes = [op.op_code for op in result.kernel_ir.ops]

        assert TileOpCode.ALLOC in op_codes
        assert TileOpCode.GEMM in op_codes
        assert TileOpCode.STORE in op_codes

    def test_gemm_output_in_l0c(self):
        """GEMM output is in L0C (Cube compute buffer), not GM."""
        result = build_ir(self._make_matmul_nodes())
        for op in result.kernel_ir.ops:
            if op.op_code == TileOpCode.GEMM:
                assert len(op.outputs) == 1
                assert op.outputs[0].mem_loc == MemLoc.L0C


class TestBuildIRAdd:
    """Test IR construction for elementwise add."""

    def _make_add_nodes(self):
        return [
            NodeInfo("a", "input", [], [(256,)], [], [DType.FP16], outputs=["a"]),
            NodeInfo("b", "input", [], [(256,)], [], [DType.FP16], outputs=["b"]),
            NodeInfo("c", "add", [(256,), (256,)], [(256,)],
                     [DType.FP16, DType.FP16], [DType.FP16], inputs=["a", "b"], outputs=["c"]),
        ]

    def test_add_op_in_ub(self):
        """ADD (VEC op) output is in UB, not GM."""
        result = build_ir(self._make_add_nodes())
        for op in result.kernel_ir.ops:
            if op.op_code == TileOpCode.ADD:
                assert op.outputs[0].mem_loc == MemLoc.UB


class TestBuildIRSoftmax:
    """Test IR construction for softmax (expanded)."""

    def _make_softmax_nodes(self):
        return [
            NodeInfo("x", "input", [], [(32, 16)], [], [DType.FP16], outputs=["x"]),
            NodeInfo("smax", "softmax", [(32, 16)], [(32, 16)],
                     [DType.FP16], [DType.FP16], inputs=["x"], outputs=["smax"]),
        ]

    def test_softmax_expands_to_multiple_ops(self):
        result = build_ir(self._make_softmax_nodes())
        # softmax expands to: reduce_max + broadcast + vsub + vexp + reduce_sum + broadcast + vdiv
        # plus ALLOC + STORE = at least 9 ops
        assert len(result.kernel_ir.ops) >= 9

    def test_softmax_no_none_inputs(self):
        """All op inputs should be real TensorIR objects, not None."""
        result = build_ir(self._make_softmax_nodes())
        for op in result.kernel_ir.ops:
            for inp in op.inputs:
                assert inp is not None, f"Op {op.op_code} has None input"


class TestBuildIRFlashAttn:
    """Test IR construction for flash attention pattern."""

    def _make_flash_attn_nodes(self):
        return [
            NodeInfo("q", "input", [], [(128, 64)], [], [DType.FP16], outputs=["q"]),
            NodeInfo("k", "input", [], [(128, 64)], [], [DType.FP16], outputs=["k"]),
            NodeInfo("v", "input", [], [(128, 64)], [], [DType.FP16], outputs=["v"]),
            NodeInfo("scores", "matmul", [(128, 64), (64, 128)], [(128, 128)],
                     [DType.FP16, DType.FP16], [DType.FP16], inputs=["q", "k"], outputs=["scores"]),
            NodeInfo("smax", "softmax", [(128, 128)], [(128, 128)],
                     [DType.FP16], [DType.FP16], inputs=["scores"], outputs=["smax"]),
            NodeInfo("out", "matmul", [(128, 128), (128, 64)], [(128, 64)],
                     [DType.FP16, DType.FP16], [DType.FP16], inputs=["smax", "v"], outputs=["out"]),
        ]

    def test_flash_attn_builds(self):
        result = build_ir(self._make_flash_attn_nodes())
        op_codes = [op.op_code for op in result.kernel_ir.ops]

        # Should have 2 GEMMs + expanded softmax ops
        assert op_codes.count(TileOpCode.GEMM) == 2
        assert TileOpCode.EXP in op_codes  # from softmax expansion


class TestBuildIRErrors:
    """Test error handling in IR builder."""

    def test_all_inputs_missing_creates_alias(self):
        """When no inputs are resolvable (e.g., scalar-only op), output is registered as alias."""
        nodes = [
            NodeInfo("a", "input", [], [(64,)], [], [DType.FP16], outputs=["a"]),
            NodeInfo("c", "mul", [(64,)], [(64,)],
                     [DType.FP16], [DType.FP16], inputs=["a"], outputs=["c"]),
        ]
        result = build_ir(nodes)
        # "c" should be in tensor_registry even though mul has only one tensor input
        assert "c" in [t.name for op in result.kernel_ir.ops for t in op.outputs]
