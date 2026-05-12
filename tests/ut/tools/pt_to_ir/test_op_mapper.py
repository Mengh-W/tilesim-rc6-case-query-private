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
    _to_tile_opcode, map_op, SubOpBuilder,
    expand_softmax, expand_rms_norm, expand_silu,
    EXPANSIONS,
)


class TestToTileOpcode:
    """Test PyTorch op name → TileOpCode mapping."""

    def test_linear_ops(self):
        assert _to_tile_opcode("matmul") == TileOpCode.GEMM
        assert _to_tile_opcode("mm") == TileOpCode.GEMM
        assert _to_tile_opcode("bmm") == TileOpCode.GEMM
        assert _to_tile_opcode("linear") == TileOpCode.GEMM

    def test_elementwise(self):
        assert _to_tile_opcode("add") == TileOpCode.ADD
        assert _to_tile_opcode("sub") == TileOpCode.SUB
        assert _to_tile_opcode("mul") == TileOpCode.MUL
        assert _to_tile_opcode("div") == TileOpCode.DIV
        assert _to_tile_opcode("exp") == TileOpCode.EXP
        assert _to_tile_opcode("sqrt") == TileOpCode.SQRT
        assert _to_tile_opcode("rsqrt") == TileOpCode.RSQRT
        assert _to_tile_opcode("relu") == TileOpCode.RELU

    def test_reduction(self):
        assert _to_tile_opcode("sum") == TileOpCode.REDUCE_SUM
        assert _to_tile_opcode("max") == TileOpCode.REDUCE_MAX
        assert _to_tile_opcode("min") == TileOpCode.REDUCE_MIN

    def test_metadata_ops_return_none(self):
        assert _to_tile_opcode("view") is None
        assert _to_tile_opcode("reshape") is None
        assert _to_tile_opcode("transpose") is None
        assert _to_tile_opcode("permute") is None

    def test_composite_ops_return_none(self):
        assert _to_tile_opcode("softmax") is None
        assert _to_tile_opcode("silu") is None
        assert _to_tile_opcode("rmsnorm") is None
        assert _to_tile_opcode("pow") is None

    def test_unknown_returns_none(self):
        assert _to_tile_opcode("nonexistent_op_xyz") is None


class TestMapOp:
    """Test map_op returns correct OpMapping."""

    def test_gemm_mapping(self):
        m = map_op("matmul", None, None, (1024, 256), ["x", "w"], "out")
        assert m.tile_op == TileOpCode.GEMM
        assert m.input_memloc == MemLoc.GM
        assert m.output_memloc == MemLoc.L0C
        assert not m.is_expanded

    def test_vec_op_mapping(self):
        m = map_op("add", None, None, (4096,), ["a", "b"], "out")
        assert m.tile_op == TileOpCode.ADD
        assert m.output_memloc == MemLoc.UB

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
        b = expand_softmax(None, ["x"], "out", None, [128, 64])
        ops = [op[0] for op in b.ops]

        assert "reduce_max" in ops
        assert "vsub" in ops
        assert "vexp" in ops
        assert "reduce_sum" in ops
        assert "vdiv" in ops

    def test_no_constant_tensors(self):
        """Softmax expansion should not reference constant tensors."""
        b = expand_softmax(None, ["x"], "out", None, [128, 64])
        for op in b.ops:
            for src in op[2]:
                assert not (isinstance(src, str) and src.startswith("_")), \
                    f"Softmax expansion should not use constant tensor: {src}"


class TestExpandRmsNorm:
    """Test RMSNorm expansion correctness."""

    def test_expansion_steps(self):
        b = expand_rms_norm(None, ["x"], "out", None, [4096])
        ops = [op[0] for op in b.ops]

        assert "vmul" in ops      # x^2
        assert "reduce_sum" in ops  # sum(x^2)
        assert "vsqrt" in ops     # sqrt(mean) -- NOT vexp
        assert "vdiv" in ops      # x / sqrt(mean)

    def test_no_vexp(self):
        """RMSNorm should use vsqrt + vdiv, NOT vexp."""
        b = expand_rms_norm(None, ["x"], "out", None, [4096])
        ops = [op[0] for op in b.ops]
        assert "vexp" not in ops, "rms_norm should not use vexp (was mathematically wrong)"

    def test_no_constant_tensors(self):
        b = expand_rms_norm(None, ["x"], "out", None, [4096])
        for op in b.ops:
            for src in op[2]:
                assert not (isinstance(src, str) and src.startswith("_")), \
                    f"RMSNorm expansion should not use constant tensor: {src}"


class TestExpandSilu:
    """Test SiLU expansion correctness."""

    def test_expansion_steps(self):
        b = expand_silu(None, ["x"], "out", None, [4096])
        ops = [op[0] for op in b.ops]

        assert "vexp" in ops   # exp(x)
        assert "vadd" in ops   # exp(x) + exp(x)  (= exp(x) + 1 via vadd self)
        assert "vdiv" in ops   # exp / (exp+1)
        assert "vmul" in ops   # x * sigmoid

    def test_no_constant_tensors(self):
        """SiLU expansion should not reference _const_* tensors."""
        b = expand_silu(None, ["x"], "out", None, [4096])
        for op in b.ops:
            for src in op[2]:
                assert not (isinstance(src, str) and src.startswith("_")), \
                    f"SiLU expansion should not use constant tensor: {src}"

    def test_all_srcs_are_real(self):
        """All sub-op sources must be either inputs or previously declared tensors."""
        b = expand_silu(None, ["x"], "out", None, [4096])
        known = {"x"}
        for op in b.ops:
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
