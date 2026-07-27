"""
Unit tests for core/frontend/adaptor/pytorch/op_mapper.py

Tests op mapping and composite op expansion logic.
Does NOT require torch.
"""

import pytest
import sys
import os
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.pytorch.op_mapper import (
    DIRECT_MAP, METADATA_OPS, RESOLVE_THROUGH_OPS, ATEN_ALIASES, FRONTEND_ONLY_OPS,
    OpKind, classify_op, normalize_aten_name, map_op, EXPANSIONS,
)
from core.frontend.adaptor.pytorch.expansions.softmax import expand_softmax
from core.frontend.adaptor.pytorch.expansions.rmsnorm import expand_rms_norm
from core.frontend.adaptor.pytorch.expansions.silu import expand_silu
from core.frontend.adaptor.pytorch.expansions.clamp import expand_clamp
from core.frontend.adaptor.pytorch.expansions.gather_nd import expand_gather_nd
from core.frontend.adaptor.pytorch.expansions.replication_pad3d import expand_replication_pad3d
from core.frontend.adaptor.pytorch.expansions.pooling import expand_adaptive_max_pool3d_backward


class TestDirectMap:
    """Test DIRECT_MAP lookup."""

    def test_linear_ops(self):
        assert DIRECT_MAP["matmul"] == TileOpCode.GEMM
        assert DIRECT_MAP["mm"] == TileOpCode.GEMM
        assert DIRECT_MAP["bmm"] == TileOpCode.GEMM
        assert DIRECT_MAP["linear"] == TileOpCode.GEMM
        assert DIRECT_MAP["convolution_backward"] == TileOpCode.GEMM

    def test_elementwise(self):
        assert DIRECT_MAP["add"] == TileOpCode.ADD
        assert DIRECT_MAP["sub"] == TileOpCode.SUB
        assert DIRECT_MAP["mul"] == TileOpCode.MUL
        assert DIRECT_MAP["multiply"] == TileOpCode.MUL
        assert DIRECT_MAP["div"] == TileOpCode.DIV
        assert DIRECT_MAP["exp"] == TileOpCode.EXP
        assert DIRECT_MAP["sqrt"] == TileOpCode.SQRT
        assert DIRECT_MAP["rsqrt"] == TileOpCode.RSQRT
        assert DIRECT_MAP["relu"] == TileOpCode.RELU
        assert DIRECT_MAP["zeros_like"] == TileOpCode.VEC_DUP
        assert DIRECT_MAP["zero_"] == TileOpCode.VEC_DUP

    def test_reduction(self):
        assert DIRECT_MAP["sum"] == TileOpCode.REDUCE_SUM
        assert DIRECT_MAP["max"] == TileOpCode.REDUCE_MAX
        assert DIRECT_MAP["min"] == TileOpCode.REDUCE_MIN

    def test_transpose(self):
        assert DIRECT_MAP["transpose"] == TileOpCode.TRANSPOSE

    def test_index_and_pad_backward_ops(self):
        assert DIRECT_MAP["index_add_"] == TileOpCode.INDEX_PUT
        assert DIRECT_MAP["index_copy_"] == TileOpCode.INDEX_PUT
        assert "replication_pad3d" not in DIRECT_MAP
        assert DIRECT_MAP["replication_pad3d_backward"] == TileOpCode.PAD
        assert "adaptive_max_pool3d_backward" not in DIRECT_MAP

    def test_norm_backward_ops(self):
        assert DIRECT_MAP["native_layer_norm_backward"] == TileOpCode.REDUCE_SUM


class TestClassifyOp:
    """Test op classification."""

    def test_metadata_ops(self):
        for op in ("view", "reshape", "contiguous", "dropout"):
            assert classify_op(op) == OpKind.METADATA

    def test_materialized_creation_ops_are_not_metadata(self):
        for op in ("zeros", "zeros_like", "ones", "ones_like", "full", "full_like"):
            assert op not in METADATA_OPS
            assert classify_op(op) == OpKind.DIRECT

    def test_view_autograd_metadata_ops(self):
        for op in ("flatten", "faltten", "view_as", "detach_", "squeeze"):
            assert classify_op(op) == OpKind.METADATA

    def test_direct_ops(self):
        assert classify_op("matmul") == OpKind.DIRECT
        assert classify_op("transpose") == OpKind.DIRECT
        assert classify_op("permute") == OpKind.DIRECT
        assert classify_op("expand") == OpKind.DIRECT
        assert classify_op("pad") == OpKind.DIRECT
        assert classify_op("gather") == OpKind.DIRECT
        assert classify_op("add") == OpKind.DIRECT

    def test_frontend_only_ops(self):
        assert "conv3d" in FRONTEND_ONLY_OPS
        assert classify_op("conv3d") == OpKind.FRONTEND_ONLY

    def test_composite_ops(self):
        assert classify_op("softmax") == OpKind.COMPOSITE
        assert classify_op("silu") == OpKind.COMPOSITE
        assert classify_op("rmsnorm") == OpKind.COMPOSITE
        assert classify_op("clamp") == OpKind.COMPOSITE
        assert classify_op("gather_nd") == OpKind.COMPOSITE
        assert classify_op("replication_pad3d") == OpKind.COMPOSITE
        assert classify_op("adaptive_max_pool3d_backward") == OpKind.COMPOSITE

    def test_unknown_returns_none(self):
        assert classify_op("nonexistent_op_xyz") is None


class TestAtenAliases:
    """Test aten op name normalization."""

    def test_known_aliases(self):
        assert normalize_aten_name("t") == "transpose"
        assert normalize_aten_name("_unsafe_view") == "view"
        assert normalize_aten_name("_softmax") == "softmax"
        assert normalize_aten_name("multiply") == "mul"
        assert normalize_aten_name("zero_") == "zero"
        assert normalize_aten_name("detach_") == "detach"
        assert normalize_aten_name("view_as") == "view"
        assert normalize_aten_name("faltten") == "flatten"
        assert normalize_aten_name("index_add_") == "index_add"
        assert normalize_aten_name("index_copy_") == "index_copy"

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
        m = map_op("rmsnorm", None, None, (4096,), ["x", "gamma"], "out")
        assert m.is_expanded

    def test_clamp_expanded_to_min_max_scalar_ops(self):
        node = SimpleNamespace(kwargs={"min": 0, "max": 7})
        m = map_op("clamp", node, None, (4096,), ["idx"], "idx_clamped")
        assert m.is_expanded
        assert [op[0] for op in m.sub_ops] == [TileOpCode.MINS, TileOpCode.MAXS]
        assert m.sub_ops[0][3]["scalar"] == 7
        assert m.sub_ops[1][3]["scalar"] == 0

    def test_gather_nd_expanded_to_existing_gather(self):
        node = SimpleNamespace(kwargs={"boundary_mode": "replicate", "index_rank": 3})
        m = map_op("gather_nd", node, None, (1, 1, 4, 4, 4), ["x", "idx"], "out")
        assert m.is_expanded
        assert len(m.sub_ops) == 1
        assert m.sub_ops[0][0] == TileOpCode.GATHER
        assert m.sub_ops[0][3]["gather_mode"] == "nd"
        assert m.sub_ops[0][3]["boundary_mode"] == "replicate"

    def test_replication_pad3d_uses_expanded_path(self):
        node = SimpleNamespace(input_shapes=[(1, 1, 4, 4, 4)], kwargs={"padding": (1, 1, 1, 1, 1, 1)})
        m = map_op("replication_pad3d", node, None, (1, 1, 6, 6, 6), ["x"], "out")
        assert m.is_expanded
        assert [op[0] for op in m.sub_ops].count(TileOpCode.RANGE) == 3
        assert [op[0] for op in m.sub_ops].count(TileOpCode.MINS) == 3
        assert [op[0] for op in m.sub_ops].count(TileOpCode.MAXS) == 3
        assert m.sub_ops[-1][0] == TileOpCode.GATHER

    def test_exported_replicate_pad3d_overrides_generic_pad(self):
        node = SimpleNamespace(
            input_shapes=[(16, 4, 17, 9)],
            kwargs={"pad": [1, 2, 3, 4, 1, 2], "mode": "replicate"},
        )
        m = map_op("pad", node, None, (16, 7, 24, 12), ["x"], "out")
        assert m.is_expanded
        assert m.sub_ops[-1][0] == TileOpCode.GATHER

    def test_generic_pad_keeps_direct_path(self):
        node = SimpleNamespace(kwargs={"pad": [1, 2], "mode": "constant"})
        m = map_op("pad", node, None, (16, 11), ["x"], "out")
        assert not m.is_expanded
        assert m.tile_op == TileOpCode.PAD

    def test_adaptive_max_pool3d_backward_expanded_to_index_scatter(self):
        node = SimpleNamespace(
            input_shapes=[(1, 2, 2, 2, 2), (1, 2, 4, 4, 4), (1, 2, 2, 2, 2)],
            output_shapes=[(1, 2, 4, 4, 4)],
            input_dtypes=["float16", "float16", "int32"],
            output_dtypes=["float16"],
        )
        m = map_op("adaptive_max_pool3d_backward", node, "float16", (1, 2, 4, 4, 4),
                   ["grad_output", "self", "indices"], "grad_input")
        op_codes = [op[0] for op in m.sub_ops]
        assert m.is_expanded
        assert m.support_level == "approx"
        assert op_codes[0] == TileOpCode.VEC_DUP
        assert TileOpCode.CAST in op_codes
        assert TileOpCode.RANGE in op_codes
        assert TileOpCode.EQUAL in op_codes
        assert TileOpCode.SELECT in op_codes
        assert op_codes[-1] == TileOpCode.INDEX_PUT

    def test_unknown_raises_strict_error(self):
        """Strict mode: unknown ops must raise ValueError."""
        with pytest.raises(ValueError, match="Unsupported PyTorch op"):
            map_op("nonexistent_op", None, None, (64,), ["x"], "out")

    def test_frontend_only_raises_strict_error(self):
        with pytest.raises(ValueError, match="frontend"):
            map_op("conv3d", None, None, (1, 1, 8, 8, 8), ["x", "w"], "out")

    def test_approx_mapping_is_marked(self):
        m = map_op("floor", None, None, (64,), ["x"], "out")
        assert m.tile_op == TileOpCode.ROUND
        assert m.support_level == "approx"
        assert m.approx_reason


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
        node = SimpleNamespace(
            input_shapes=[(2, 3, 4), (3, 4)],
            output_shapes=[(2, 3, 4), (2, 1, 1)],
            output_dtypes=["bf16", "fp32"],
            outputs=["out", "rstd"],
            kwargs={"epsilon": 1e-6},
        )
        ops = expand_rms_norm(node, ["x", "gamma"], "out", "bf16", [2, 3, 4])
        op_codes = [op[0] for op in ops]

        assert op_codes == [
            TileOpCode.MUL,
            TileOpCode.REDUCE_SUM,
            TileOpCode.DIVS,
            TileOpCode.ADDS,
            TileOpCode.RSQRT,
            TileOpCode.BROADCAST,
            TileOpCode.MUL,
            TileOpCode.MUL,
        ]
        assert ops[1][3]["reduce_axis"] == (1, 2)
        assert ops[2][3]["scalar"] == 12
        assert ops[4][1] == "rstd"
        assert ops[-1][2] == ["rmsnorm_normed", "gamma"]

    def test_no_exp_sqrt_or_div(self):
        """RMSNorm should use rsqrt, not exp or the old sqrt/div path."""
        ops = expand_rms_norm(None, ["x", "gamma"], "out", None, [4096])
        op_codes = [op[0] for op in ops]
        assert TileOpCode.EXP not in op_codes
        assert TileOpCode.SQRT not in op_codes
        assert TileOpCode.DIV not in op_codes

    def test_no_constant_tensors(self):
        ops = expand_rms_norm(None, ["x", "gamma"], "out", None, [4096])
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
        assert "clamp" in EXPANSIONS
        assert "gather_nd" in EXPANSIONS
        assert "replication_pad3d" in EXPANSIONS
        assert "adaptive_max_pool3d_backward" in EXPANSIONS


class TestExpandClampAndGatherNd:
    """Test boundary-index helper expansions."""

    def test_clamp_uses_mins_then_maxs(self):
        node = SimpleNamespace(kwargs={"min": 0, "max": 15})
        ops = expand_clamp(node, ["idx"], "out", None, [128])
        assert ops == [
            (TileOpCode.MINS, "clamp_max", ["idx"], {"scalar": 15}, MemLoc.GM),
            (TileOpCode.MAXS, "out", ["clamp_max"], {"scalar": 0}, MemLoc.GM),
        ]

    def test_gather_nd_uses_existing_gather_opcode(self):
        node = SimpleNamespace(kwargs={"boundary_mode": "replicate"})
        ops = expand_gather_nd(node, ["x", "idx"], "out", "float16", [2, 3, 4])
        assert ops == [
            (
                TileOpCode.GATHER,
                "out",
                ["x", "idx"],
                {
                    "gather_mode": "nd",
                    "_output_shape": [2, 3, 4],
                    "_output_dtype": "float16",
                    "boundary_mode": "replicate",
                },
                MemLoc.GM,
            ),
        ]

    def test_replication_pad3d_uses_range_clamp_gather(self):
        node = SimpleNamespace(input_shapes=[(16, 4, 17, 9)], kwargs={"padding": (1, 2, 3, 4, 1, 2)})
        ops = expand_replication_pad3d(node, ["x"], "out", "int16", [16, 7, 24, 12])
        op_codes = [op[0] for op in ops]
        assert op_codes == [
            TileOpCode.RANGE, TileOpCode.SUBS, TileOpCode.MINS, TileOpCode.MAXS,
            TileOpCode.RANGE, TileOpCode.SUBS, TileOpCode.MINS, TileOpCode.MAXS,
            TileOpCode.RANGE, TileOpCode.SUBS, TileOpCode.MINS, TileOpCode.MAXS,
            TileOpCode.GATHER,
        ]
        assert ops[1][3]["scalar"] == 1
        assert ops[2][3]["scalar"] == 3
        assert ops[5][3]["scalar"] == 3
        assert ops[6][3]["scalar"] == 16
        assert ops[9][3]["scalar"] == 1
        assert ops[10][3]["scalar"] == 8
        assert ops[-1][3]["gather_mode"] == "nd"


class TestExpandAdaptiveMaxPool3dBackward:
    """Test AdaptiveMaxPool3dBackward expansion structure."""

    def test_expansion_uses_index_decode_mask_select_and_scatter(self):
        node = SimpleNamespace(
            input_shapes=[(1, 2, 2, 2, 2), (1, 2, 4, 4, 4), (1, 2, 2, 2, 2)],
            output_shapes=[(1, 2, 4, 4, 4)],
            output_dtypes=["float16"],
        )
        ops = expand_adaptive_max_pool3d_backward(
            node, ["grad_output", "self", "indices"], "grad_input", "float16", (1, 2, 4, 4, 4)
        )

        op_codes = [op[0] for op in ops]
        assert op_codes[0] == TileOpCode.VEC_DUP
        assert op_codes.count(TileOpCode.DIVS) == 3
        assert TileOpCode.RANGE in op_codes
        assert TileOpCode.EQUAL in op_codes
        assert TileOpCode.SELECT in op_codes
        assert ops[-1][0] == TileOpCode.INDEX_PUT
        assert ops[-1][3]["accumulate"] is True
