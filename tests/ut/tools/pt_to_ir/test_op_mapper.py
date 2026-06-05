"""
Unit tests for core/frontend/adaptor/pytorch/op_mapper.py

Tests op mapping and composite op expansion logic.
Does NOT require torch.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.pytorch.op_mapper import (
    DIRECT_MAP, METADATA_OPS, RESOLVE_THROUGH_OPS, ATEN_ALIASES,
    OpKind, classify_op, normalize_aten_name, map_op, EXPANSIONS,
)
from core.frontend.adaptor.pytorch.expansions.softmax import expand_softmax
from core.frontend.adaptor.pytorch.expansions.rmsnorm import expand_rms_norm
from core.frontend.adaptor.pytorch.expansions.silu import expand_silu


class TestDirectMap:
    """Test DIRECT_MAP lookup."""

    def test_linear_ops(self):
        assert DIRECT_MAP["matmul"] == TileOpCode.GEMM
        assert DIRECT_MAP["mm"] == TileOpCode.GEMM
        assert DIRECT_MAP["bmm"] == TileOpCode.GEMM
        assert DIRECT_MAP["linear"] == TileOpCode.GEMM

    def test_elementwise(self):
        assert DIRECT_MAP["add"] == TileOpCode.ADD
        assert DIRECT_MAP["sub"] == TileOpCode.SUB
        assert DIRECT_MAP["mul"] == TileOpCode.MUL
        assert DIRECT_MAP["div"] == TileOpCode.DIV
        assert DIRECT_MAP["exp"] == TileOpCode.EXP
        assert DIRECT_MAP["sqrt"] == TileOpCode.SQRT
        assert DIRECT_MAP["rsqrt"] == TileOpCode.RSQRT
        assert DIRECT_MAP["relu"] == TileOpCode.RELU

    def test_reduction(self):
        assert DIRECT_MAP["sum"] == TileOpCode.REDUCE_SUM
        assert DIRECT_MAP["max"] == TileOpCode.REDUCE_MAX
        assert DIRECT_MAP["min"] == TileOpCode.REDUCE_MIN

    def test_transpose(self):
        assert DIRECT_MAP["transpose"] == TileOpCode.TRANSPOSE


class TestClassifyOp:
    """Test op classification."""

    def test_metadata_ops(self):
        for op in ("view", "reshape", "contiguous", "dropout"):
            assert classify_op(op) == OpKind.METADATA

    def test_direct_ops(self):
        assert classify_op("matmul") == OpKind.DIRECT
        assert classify_op("transpose") == OpKind.DIRECT
        assert classify_op("permute") == OpKind.DIRECT
        assert classify_op("expand") == OpKind.DIRECT
        assert classify_op("pad") == OpKind.DIRECT
        assert classify_op("gather") == OpKind.DIRECT
        assert classify_op("add") == OpKind.DIRECT

    def test_composite_ops(self):
        assert classify_op("softmax") == OpKind.COMPOSITE
        assert classify_op("silu") == OpKind.COMPOSITE
        assert classify_op("rmsnorm") == OpKind.COMPOSITE

    def test_unknown_returns_none(self):
        assert classify_op("nonexistent_op_xyz") is None


class TestAtenAliases:
    """Test aten op name normalization."""

    def test_known_aliases(self):
        assert normalize_aten_name("t") == "transpose"
        assert normalize_aten_name("_unsafe_view") == "view"
        assert normalize_aten_name("_softmax") == "softmax"

    def test_passthrough(self):
        assert normalize_aten_name("matmul") == "matmul"
        assert normalize_aten_name("add") == "add"


class TestMapOp:
    """Test map_op returns correct OpMapping."""

    def test_gemm_mapping(self):
        m = map_op("matmul", None, None, (1024, 256), ["x", "w"], "out")
        assert m.tile_op == TileOpCode.GEMM
        assert m.input_memloc == MemLoc.GM
        assert m.output_memloc == MemLoc.GM
        assert not m.is_expanded

    def test_vec_op_mapping(self):
        m = map_op("add", None, None, (4096,), ["a", "b"], "out")
        assert m.tile_op == TileOpCode.ADD
        assert m.output_memloc == MemLoc.GM

    def test_transpose_mapping(self):
        m = map_op("transpose", None, None, (128, 64), ["x"], "out")
        assert m.tile_op == TileOpCode.TRANSPOSE
        assert not m.is_expanded

    def test_softmax_expanded(self):
        m = map_op("softmax", None, None, (128, 64), ["x"], "out")
        assert m.is_expanded
        assert len(m.sub_ops) > 0

    def test_silu_expanded(self):
        m = map_op("silu", None, None, (4096,), ["x"], "out")
        assert m.is_expanded

    def test_rmsnorm_expanded(self):
        m = map_op("rmsnorm", None, None, (4096,), ["x"], "out")
        assert m.is_expanded

    def test_unknown_raises_strict_error(self):
        """Strict mode: unknown ops must raise ValueError."""
        with pytest.raises(ValueError, match="Unsupported PyTorch op"):
            map_op("nonexistent_op", None, None, (64,), ["x"], "out")


class TestExpandSoftmax:
    """Test softmax expansion produces correct sub-ops."""

    def test_expansion_steps(self):
        ops = expand_softmax(None, ["x"], "out", None, [128, 64])
        op_codes = [op[0] for op in ops]

        assert TileOpCode.REDUCE_MAX in op_codes
        assert TileOpCode.SUB in op_codes
        assert TileOpCode.EXP in op_codes
        assert TileOpCode.REDUCE_SUM in op_codes
        assert TileOpCode.DIV in op_codes

    def test_no_constant_tensors(self):
        """Softmax expansion should not reference constant tensors."""
        ops = expand_softmax(None, ["x"], "out", None, [128, 64])
        for op in ops:
            for src in op[2]:
                assert not (isinstance(src, str) and src.startswith("_")), \
                    f"Softmax expansion should not use constant tensor: {src}"


class TestExpandRmsNorm:
    """Test RMSNorm expansion correctness."""

    def test_expansion_steps(self):
        ops = expand_rms_norm(None, ["x"], "out", None, [4096])
        op_codes = [op[0] for op in ops]

        assert TileOpCode.MUL in ops[0]             # x^2
        assert TileOpCode.REDUCE_SUM in op_codes     # sum(x^2)
        assert TileOpCode.DIVS in op_codes           # sum / n = mean
        assert TileOpCode.SQRT in op_codes           # sqrt(mean)
        assert TileOpCode.DIV in op_codes            # x / sqrt(mean)

    def test_no_exp(self):
        """RMSNorm should use sqrt + div, NOT exp."""
        ops = expand_rms_norm(None, ["x"], "out", None, [4096])
        op_codes = [op[0] for op in ops]
        assert TileOpCode.EXP not in op_codes

    def test_no_constant_tensors(self):
        ops = expand_rms_norm(None, ["x"], "out", None, [4096])
        for op in ops:
            for src in op[2]:
                assert not (isinstance(src, str) and src.startswith("_")), \
                    f"RMSNorm expansion should not use constant tensor: {src}"


class TestExpandSilu:
    """Test SiLU expansion correctness."""

    def test_expansion_steps(self):
        ops = expand_silu(None, ["x"], "out", None, [4096])
        op_codes = [op[0] for op in ops]

        assert TileOpCode.EXP in op_codes    # exp(x)
        assert TileOpCode.ADDS in op_codes   # exp(x) + exp(x) (scalar add)
        assert TileOpCode.DIV in op_codes    # exp / (exp+exp)
        assert TileOpCode.MUL in op_codes    # x * sigmoid

    def test_no_constant_tensors(self):
        ops = expand_silu(None, ["x"], "out", None, [4096])
        for op in ops:
            for src in op[2]:
                assert not (isinstance(src, str) and src.startswith("_")), \
                    f"SiLU expansion should not use constant tensor: {src}"

    def test_all_srcs_are_real(self):
        """All sub-op sources must be either inputs or previously declared tensors."""
        ops = expand_silu(None, ["x"], "out", None, [4096])
        known = {"x"}
        for op in ops:
            for src in op[2]:
                assert src in known, f"SiLU sub-op source '{src}' not declared before use"
            known.add(op[1])
        assert "out" in known


class TestExpansionsRegistry:
    """Test the EXPANSIONS registry."""

    def test_registered_ops(self):
        assert "softmax" in EXPANSIONS
        assert "rmsnorm" in EXPANSIONS
        assert "silu" in EXPANSIONS
