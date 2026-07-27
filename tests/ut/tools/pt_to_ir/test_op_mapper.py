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

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.pytorch.op_mapper import (
    DIRECT_MAP, METADATA_OPS, RESOLVE_THROUGH_OPS, ATEN_ALIASES, FRONTEND_ONLY_OPS,
    OpKind, classify_op, normalize_aten_name, map_op, EXPANSIONS,
)
from core.frontend.adaptor.pytorch.expansions.softmax import expand_softmax
from core.frontend.adaptor.pytorch.expansions.rmsnorm import expand_rms_norm
from core.frontend.adaptor.pytorch.expansions.silu import expand_silu
from core.frontend.adaptor.pytorch.expansions.clamp import expand_clamp, expand_clamp_max
from core.frontend.adaptor.pytorch.expansions.gather_nd import expand_gather_nd
from core.frontend.adaptor.pytorch.expansions.replication_pad3d import (
    expand_replication_pad3d,
    expand_replication_pad3d_backward,
)
from core.frontend.adaptor.pytorch.expansions.pooling import expand_adaptive_max_pool3d_backward
from core.frontend.adaptor.pytorch.expansions.convolution_backward import expand_convolution_backward
from core.frontend.adaptor.pytorch.expansions.glu_backward import expand_glu_backward
from core.frontend.adaptor.pytorch.expansions.im2col import expand_im2col
from core.frontend.adaptor.pytorch.expansions.col2im import expand_col2im


class TestDirectMap:
    """Test DIRECT_MAP lookup."""

    def test_linear_ops(self):
        assert DIRECT_MAP["matmul"] == TileOpCode.GEMM
        assert DIRECT_MAP["mm"] == TileOpCode.GEMM
        assert DIRECT_MAP["bmm"] == TileOpCode.GEMM
        assert DIRECT_MAP["linear"] == TileOpCode.GEMM
        assert "convolution_backward" not in DIRECT_MAP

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
        assert DIRECT_MAP["sort"] == TileOpCode.SORT_INDICES
        assert "replication_pad3d" not in DIRECT_MAP
        assert "replication_pad3d_backward" not in DIRECT_MAP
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
        assert classify_op("sort") == OpKind.DIRECT
        assert classify_op("add") == OpKind.DIRECT

    def test_frontend_only_ops(self):
        assert "conv3d" in FRONTEND_ONLY_OPS
        assert classify_op("conv3d") == OpKind.FRONTEND_ONLY

    def test_composite_ops(self):
        assert classify_op("softmax") == OpKind.COMPOSITE
        assert classify_op("silu") == OpKind.COMPOSITE
        assert classify_op("rmsnorm") == OpKind.COMPOSITE
        assert classify_op("clamp") == OpKind.COMPOSITE
        assert classify_op("clamp_max") == OpKind.COMPOSITE
        assert classify_op("gather_nd") == OpKind.COMPOSITE
        assert classify_op("replication_pad3d") == OpKind.COMPOSITE
        assert classify_op("replication_pad3d_backward") == OpKind.COMPOSITE
        assert classify_op("avg_pool3d") == OpKind.COMPOSITE
        assert classify_op("convolution") == OpKind.COMPOSITE
        assert classify_op("conv1d") == OpKind.COMPOSITE
        assert classify_op("conv2d") == OpKind.COMPOSITE
        assert classify_op("adaptive_max_pool3d_backward") == OpKind.COMPOSITE
        assert classify_op("convolution_backward") == OpKind.COMPOSITE
        assert classify_op("glu_backward") == OpKind.COMPOSITE
        assert classify_op("im2col") == OpKind.COMPOSITE
        assert classify_op("col2im") == OpKind.COMPOSITE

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

    def test_clamp_max_scalar_expanded_to_mins(self):
        node = SimpleNamespace(kwargs={"max": 7})
        m = map_op("clamp_max", node, None, (4096,), ["x"], "out")
        assert m.is_expanded
        assert m.sub_ops == [(TileOpCode.MINS, "out", ["x"], {"scalar": 7}, MemLoc.GM)]

    def test_clamp_max_tensor_expanded_to_min(self):
        node = SimpleNamespace(kwargs={})
        m = map_op("clamp_max", node, None, (4096,), ["x", "limit"], "out")
        assert m.is_expanded
        assert m.sub_ops == [(TileOpCode.MIN, "out", ["x", "limit"], {}, MemLoc.GM)]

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

    def test_replication_pad3d_backward_uses_scatter_accumulation(self):
        node = SimpleNamespace(
            input_shapes=[(1, 2, 7, 11, 9), (1, 2, 4, 4, 6)],
            input_dtypes=["float16", "float16"],
            kwargs={"padding": [1, 2, 3, 4, 1, 2]},
        )
        m = map_op("replication_pad3d_backward", node, "float16", (1, 2, 4, 4, 6),
                   ["grad_output", "self"], "grad_input")
        op_codes = [op[0] for op in m.sub_ops]
        assert m.is_expanded
        assert op_codes[0] == TileOpCode.VEC_DUP
        assert op_codes.count(TileOpCode.RANGE) == 3
        assert op_codes.count(TileOpCode.MINS) == 3
        assert op_codes.count(TileOpCode.MAXS) == 3
        assert op_codes[-1] == TileOpCode.INDEX_PUT
        assert m.sub_ops[-1][3]["accumulate"] is True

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

    def test_avg_pool3d_expanded_to_window_sum_and_divisor(self):
        node = SimpleNamespace(
            input_shapes=[(1, 3, 8, 8, 8)],
            output_shapes=[(1, 3, 4, 4, 4)],
            input_dtypes=["float16"],
            output_dtypes=["float16"],
            kwargs={"kernel_size": (2, 2, 2), "stride": (2, 2, 2), "padding": (0, 0, 0)},
        )
        m = map_op("avg_pool3d", node, "float16", (1, 3, 8, 8, 8), ["x"], "out")
        op_codes = [op[0] for op in m.sub_ops]
        assert m.is_expanded
        assert m.support_level == "approx"
        assert op_codes == [TileOpCode.REDUCE_SUM, TileOpCode.DIVS]
        assert m.sub_ops[-1][3]["scalar"] == 8

    def test_convolution_expanded_to_gemm_proxy_with_bias(self):
        node = SimpleNamespace(
            input_shapes=[(1, 3, 8, 8), (16, 3, 3, 3), (16,)],
            output_shapes=[(1, 16, 6, 6)],
            input_dtypes=["float16", "float16", "float16"],
            output_dtypes=["float16"],
            kwargs={"stride": (1, 1), "padding": (0, 0), "dilation": (1, 1), "groups": 1},
        )
        m = map_op("convolution", node, "float16", (1, 16, 6, 6), ["x", "w", "bias"], "out")
        op_codes = [op[0] for op in m.sub_ops]
        assert m.is_expanded
        assert m.support_level == "approx"
        assert op_codes == [TileOpCode.VIEW, TileOpCode.VIEW, TileOpCode.GEMM, TileOpCode.ADD]
        assert m.sub_ops[0][3]["_output_shape"] == (36, 27)
        assert m.sub_ops[1][3]["_output_shape"] == (27, 16)

    def test_convolution_backward_expanded_to_executable_proxy_ops(self):
        node = SimpleNamespace(
            input_shapes=[(1, 2, 3, 3), (1, 3, 5, 5), (2, 3, 3, 3)],
            output_shapes=[(1, 3, 5, 5), (2, 3, 3, 3), (2,)],
            input_dtypes=["float32", "float32", "float32"],
            output_dtypes=["float32", "float32", "float32"],
            outputs=["convolution_backward_0", "convolution_backward_1", "convolution_backward_2"],
            kwargs={"output_mask": [True, True, True], "groups": 1},
        )
        m = map_op("convolution_backward", node, "float32", (1, 3, 5, 5),
                   ["grad_output", "input", "weight"], "convolution_backward_0")
        op_codes = [op[0] for op in m.sub_ops]
        assert m.is_expanded
        assert m.support_level == "approx"
        assert op_codes == [
            TileOpCode.VIEW, TileOpCode.VIEW, TileOpCode.GEMM,
            TileOpCode.VIEW, TileOpCode.VIEW, TileOpCode.GEMM,
            TileOpCode.REDUCE_SUM,
        ]
        assert m.sub_ops[2][1] == "convolution_backward_0"
        assert m.sub_ops[5][1] == "convolution_backward_1"
        assert m.sub_ops[6][1] == "convolution_backward_2"

    def test_glu_backward_expanded_to_aclnn_a2_formula(self):
        node = SimpleNamespace(
            input_shapes=[(2, 32, 64), (2, 32, 128)],
            output_shapes=[(2, 32, 128)],
            input_dtypes=[DType.FP32, DType.FP32],
            output_dtypes=[DType.FP32],
            kwargs={"dim": -1},
        )
        m = map_op("glu_backward", node, DType.FP32, (2, 32, 128),
                   ["grad_out", "self"], "out")
        op_codes = [op[0] for op in m.sub_ops]
        assert m.is_expanded
        assert op_codes == [
            TileOpCode.VIEW,
            TileOpCode.VIEW,
            TileOpCode.MULS,
            TileOpCode.EXP,
            TileOpCode.ADDS,
            TileOpCode.DIVS,
            TileOpCode.MUL,
            TileOpCode.MUL,
            TileOpCode.SUB,
            TileOpCode.MUL,
            TileOpCode.ASSEMBLE,
        ]
        assert m.sub_ops[0][3]["_output_shape"] == (2, 32, 64)
        assert m.sub_ops[-1][3]["axis"] == 2

    def test_glu_backward_fp16_expansion_models_a2_casts(self):
        node = SimpleNamespace(
            input_shapes=[(2, 64), (2, 128)],
            output_shapes=[(2, 128)],
            input_dtypes=[DType.FP16, DType.FP16],
            output_dtypes=[DType.FP16],
            kwargs={"dim": 1},
        )
        ops = expand_glu_backward(node, ["grad_out", "self"], "out", DType.FP16, (2, 128))
        assert [op[0] for op in ops[:2]] == [TileOpCode.CAST, TileOpCode.CAST]
        assert ops[-1][0] == TileOpCode.CAST
        assert ops[-2][0] == TileOpCode.ASSEMBLE
        assert ops[-2][3]["_output_dtype"] == DType.FP32

    def test_im2col_expanded_to_sliding_window_gather(self):
        node = SimpleNamespace(
            input_shapes=[(2, 3, 8, 8)],
            output_shapes=[(2, 27, 16)],
            output_dtypes=[DType.FP16],
            kwargs={"kernel_size": [3, 3], "dilation": [1, 1], "padding": [1, 1], "stride": [2, 2]},
        )
        m = map_op("im2col", node, DType.FP16, (2, 27, 16), ["x"], "out")
        assert m.is_expanded
        assert m.support_level == "approx"
        assert m.sub_ops == [(
            TileOpCode.GATHER,
            "out",
            ["x"],
            {
                "gather_mode": "im2col",
                "kernel_size": (3, 3),
                "dilation": (1, 1),
                "padding": (1, 1),
                "stride": (2, 2),
                "boundary_mode": "zero",
                "_output_shape": (2, 27, 16),
                "_output_dtype": DType.FP16,
            },
            MemLoc.GM,
        )]

    def test_col2im_expanded_to_zero_and_scatter_add(self):
        node = SimpleNamespace(
            input_shapes=[(2, 27, 16)],
            output_shapes=[(2, 3, 8, 8)],
            output_dtypes=[DType.FP16],
            kwargs={"output_size": [8, 8], "kernel_size": [3, 3],
                    "dilation": [1, 1], "padding": [1, 1], "stride": [2, 2]},
        )
        m = map_op("col2im", node, DType.FP16, (2, 3, 8, 8), ["grad_out"], "out")
        assert m.is_expanded
        assert m.support_level == "approx"
        assert [op[0] for op in m.sub_ops] == [TileOpCode.VEC_DUP, TileOpCode.INDEX_PUT]
        assert m.sub_ops[0][3]["_output_shape"] == (2, 3, 8, 8)
        assert m.sub_ops[1][2] == ["out_zero", "grad_out"]
        assert m.sub_ops[1][3]["scatter_mode"] == "col2im"
        assert m.sub_ops[1][3]["accumulate"] is True
        assert m.sub_ops[1][3]["output_size"] == (8, 8)
        assert m.sub_ops[1][3]["kernel_size"] == (3, 3)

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
        assert "clamp_max" in EXPANSIONS
        assert "gather_nd" in EXPANSIONS
        assert "replication_pad3d" in EXPANSIONS
        assert "adaptive_max_pool3d_backward" in EXPANSIONS
        assert "convolution_backward" in EXPANSIONS
        assert "glu_backward" in EXPANSIONS
        assert "im2col" in EXPANSIONS
        assert "col2im" in EXPANSIONS


class TestExpandClampAndGatherNd:
    """Test boundary-index helper expansions."""

    def test_clamp_uses_mins_then_maxs(self):
        node = SimpleNamespace(kwargs={"min": 0, "max": 15})
        ops = expand_clamp(node, ["idx"], "out", None, [128])
        assert ops == [
            (TileOpCode.MINS, "clamp_max", ["idx"], {"scalar": 15}, MemLoc.GM),
            (TileOpCode.MAXS, "out", ["clamp_max"], {"scalar": 0}, MemLoc.GM),
        ]

    def test_clamp_max_uses_mins_for_scalar_bound(self):
        node = SimpleNamespace(kwargs={"max": 15})
        ops = expand_clamp_max(node, ["x"], "out", None, [128])
        assert ops == [(TileOpCode.MINS, "out", ["x"], {"scalar": 15}, MemLoc.GM)]

    def test_clamp_max_uses_min_for_tensor_bound(self):
        node = SimpleNamespace(kwargs={})
        ops = expand_clamp_max(node, ["x", "limit"], "out", None, [128])
        assert ops == [(TileOpCode.MIN, "out", ["x", "limit"], {}, MemLoc.GM)]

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

    def test_replication_pad3d_backward_uses_range_clamp_scatter(self):
        node = SimpleNamespace(
            input_shapes=[(1, 2, 7, 11, 9), (1, 2, 4, 4, 6)],
            input_dtypes=["float16", "float16"],
            kwargs={"padding": (1, 2, 3, 4, 1, 2)},
        )
        ops = expand_replication_pad3d_backward(
            node, ["grad_output", "self"], "grad_input", "float16", [1, 2, 4, 4, 6],
        )
        op_codes = [op[0] for op in ops]
        assert op_codes == [
            TileOpCode.VEC_DUP,
            TileOpCode.RANGE, TileOpCode.SUBS, TileOpCode.MINS, TileOpCode.MAXS,
            TileOpCode.RANGE, TileOpCode.SUBS, TileOpCode.MINS, TileOpCode.MAXS,
            TileOpCode.RANGE, TileOpCode.SUBS, TileOpCode.MINS, TileOpCode.MAXS,
            TileOpCode.INDEX_PUT,
        ]
        assert ops[2][3]["scalar"] == 1
        assert ops[3][3]["scalar"] == 3
        assert ops[6][3]["scalar"] == 3
        assert ops[7][3]["scalar"] == 3
        assert ops[10][3]["scalar"] == 1
        assert ops[11][3]["scalar"] == 5
        assert ops[-1][3]["accumulate"] is True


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


class TestExpandConvolutionBackward:
    """Test ConvolutionBackward proxy expansion structure."""

    def test_bias_only_honors_output_mask(self):
        node = SimpleNamespace(
            input_shapes=[(1, 2, 3, 3), (1, 3, 5, 5), (2, 3, 3, 3)],
            output_shapes=[(2,)],
            output_dtypes=["float32"],
            outputs=["convolution_backward_2"],
            kwargs={"output_mask": [False, False, True], "groups": 1},
        )
        ops = expand_convolution_backward(
            node, ["grad_output", "input", "weight"], "convolution_backward_2", "float32", (2,)
        )
        assert ops == [(
            TileOpCode.REDUCE_SUM,
            "convolution_backward_2",
            ["grad_output"],
            {"reduce_axis": (0, 2, 3), "keepdim": False,
             "_output_shape": (2,), "_output_dtype": "float32"},
            MemLoc.UB,
        )]


class TestExpandIm2col:
    """Test Im2col sliding-window gather expansion."""

    def test_infers_3d_output_shape_without_node_output_shape(self):
        node = SimpleNamespace(
            input_shapes=[(3, 8, 8)],
            output_shapes=[],
            output_dtypes=[DType.FP32],
            kwargs={"kernelSize": [3, 3], "dilation": [1, 1], "padding": [0, 0], "stride": [1, 1]},
        )
        ops = expand_im2col(node, ["x"], "out", DType.FP32, None)
        assert ops[0][0] == TileOpCode.GATHER
        assert ops[0][3]["_output_shape"] == (27, 36)
        assert ops[0][3]["boundary_mode"] == "valid"


class TestExpandCol2im:
    """Test Col2im scatter-add expansion."""

    def test_infers_2d_output_shape_without_node_output_shape(self):
        node = SimpleNamespace(
            input_shapes=[(27, 16)],
            output_shapes=[],
            output_dtypes=[DType.FP32],
            kwargs={"output_size": [8, 8], "kernelSize": [3, 3],
                    "dilation": [1, 1], "padding": [1, 1], "stride": [2, 2]},
        )
        ops = expand_col2im(node, ["cols"], "out", DType.FP32, None)
        assert [op[0] for op in ops] == [TileOpCode.VEC_DUP, TileOpCode.INDEX_PUT]
        assert ops[0][3]["_output_shape"] == (3, 8, 8)
        assert ops[1][3]["accumulate"] is True
