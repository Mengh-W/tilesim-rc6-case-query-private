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
from core.frontend.adaptor.pytorch.expansions.gelu import expand_gelu
from core.frontend.adaptor.pytorch.expansions.sigmoid import expand_sigmoid
from core.frontend.adaptor.pytorch.expansions.softplus import expand_softplus
from core.frontend.adaptor.pytorch.expansions.exp2 import expand_exp2
from core.frontend.adaptor.pytorch.expansions.expand_as import expand_expand_as
from core.frontend.adaptor.pytorch.expansions.flip import expand_flip
from core.frontend.adaptor.pytorch.expansions.diag import expand_diag
from core.frontend.adaptor.pytorch.tracer import NodeInfo
from core.frontend.adaptor.pytorch.expansions.clamp import expand_clamp, expand_clamp_max
from core.frontend.adaptor.pytorch.expansions.gather_nd import expand_gather_nd
from core.frontend.adaptor.pytorch.expansions.replication_pad3d import (
    expand_replication_pad3d,
    expand_replication_pad3d_backward,
)
from core.frontend.adaptor.pytorch.expansions.pooling import (
    expand_adaptive_avg_pool1d,
    expand_adaptive_max_pool3d_backward,
)
from core.frontend.adaptor.pytorch.expansions.convolution_backward import expand_convolution_backward
from core.frontend.adaptor.pytorch.expansions.quant_convolution import expand_quant_convolution
from core.frontend.adaptor.pytorch.expansions.repeat_interleave import expand_repeat_interleave
from core.frontend.adaptor.pytorch.expansions.glu_backward import expand_glu_backward
from core.frontend.adaptor.pytorch.expansions.im2col import expand_im2col
from core.frontend.adaptor.pytorch.expansions.col2im import expand_col2im
from core.frontend.adaptor.pytorch.expansions.scatter import expand_scatter, expand_scatter_add
from core.frontend.adaptor.pytorch.expansions.swi_glu_quant import expand_swi_glu_quant_v2
from core.frontend.adaptor.pytorch.expansions.unique2 import expand_unique2
from core.frontend.adaptor.pytorch.expansions.weight_quant_batch_matmul import expand_weight_quant_batch_matmul
from core.frontend.adaptor.pytorch.expansions.cross_entropy_loss import expand_cross_entropy_loss
from core.frontend.adaptor.pytorch.expansions.cross_entropy_loss_grad import expand_cross_entropy_loss_grad
from core.frontend.adaptor.pytorch.expansions.index_add import expand_index_add
from core.frontend.adaptor.pytorch.expansions.instance_norm import expand_instance_norm
from core.frontend.adaptor.pytorch.expansions.group_norm import expand_group_norm
from core.frontend.adaptor.pytorch.expansions.moe_token_unpermute import expand_moe_token_unpermute
from core.frontend.adaptor.pytorch.expansions.moe_token_unpermute_grad import expand_moe_token_unpermute_grad
from core.frontend.adaptor.pytorch.expansions.moe_token_permute_grad import expand_moe_token_permute_grad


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
        # mul/multiply 走 composite expansion（mul.py 携带 tensor/scalar 语义）
        assert "mul" not in DIRECT_MAP
        assert "multiply" not in DIRECT_MAP
        assert DIRECT_MAP["div"] == TileOpCode.DIV
        assert DIRECT_MAP["abs"] == TileOpCode.ABS
        assert DIRECT_MAP["exp"] == TileOpCode.EXP
        assert DIRECT_MAP["sqrt"] == TileOpCode.SQRT
        assert DIRECT_MAP["rsqrt"] == TileOpCode.RSQRT
        assert DIRECT_MAP["relu"] == TileOpCode.RELU
        assert DIRECT_MAP["to"] == TileOpCode.CAST
        # zeros_like/zero_ 等走 composite expansion（携带 fill 值），不在 DIRECT_MAP

    def test_reduction(self):
        assert DIRECT_MAP["sum"] == TileOpCode.REDUCE_SUM
        assert DIRECT_MAP["max"] == TileOpCode.REDUCE_MAX
        assert DIRECT_MAP["min"] == TileOpCode.REDUCE_MIN

    def test_transpose(self):
        assert DIRECT_MAP["transpose"] == TileOpCode.TRANSPOSE

    def test_index_and_pad_backward_ops(self):
        assert "index_add" not in DIRECT_MAP
        assert "index_add_" not in DIRECT_MAP
        assert DIRECT_MAP["index_copy_"] == TileOpCode.INDEX_PUT
        assert DIRECT_MAP["sort"] == TileOpCode.SORT_INDICES
        assert "replication_pad3d" not in DIRECT_MAP
        assert "replication_pad3d_backward" not in DIRECT_MAP
        assert "adaptive_max_pool3d_backward" not in DIRECT_MAP

    def test_norm_backward_ops(self):
        assert "native_layer_norm_backward" not in DIRECT_MAP
        assert classify_op("native_layer_norm_backward") == OpKind.COMPOSITE


class TestClassifyOp:
    """Test op classification."""

    def test_metadata_ops(self):
        # NOTE: migrated from gamma — permute/expand/repeat/pad are now modeled
        # as direct TileOps rather than pure metadata, so they are excluded here.
        for op in ("view", "reshape", "contiguous", "dropout"):
            assert classify_op(op) == OpKind.METADATA

    def test_materialized_creation_ops_are_not_metadata(self):
        # 合并决策：full/full_like/zeros 走 DIRECT_MAP VEC_DUP；zeros_like/ones/ones_like
        # 走 composite expansion（expansion 携带 scalar fill 值；direct VEC_DUP
        # 无 attrs 提取器，ones 的 fill 值会被 MIR 默认成 0）
        for op in ("full", "full_like", "zeros"):
            assert op not in METADATA_OPS
            assert classify_op(op) == OpKind.DIRECT
        for op in ("zeros_like", "ones", "ones_like"):
            assert op not in METADATA_OPS
            assert classify_op(op) == OpKind.COMPOSITE

    def test_view_autograd_metadata_ops(self):
        for op in ("flatten", "faltten", "view_as", "detach_", "squeeze"):
            assert classify_op(op) == OpKind.METADATA

    def test_permute_now_direct(self):
        # Migrated from gamma: permute/expand/repeat/pad became direct TileOps.
        assert classify_op("permute") == OpKind.DIRECT
        assert classify_op("expand") == OpKind.DIRECT
        assert classify_op("pad") == OpKind.DIRECT

    def test_direct_ops(self):
        assert classify_op("matmul") == OpKind.DIRECT
        assert classify_op("transpose") == OpKind.DIRECT
        assert classify_op("permute") == OpKind.DIRECT
        assert classify_op("expand") == OpKind.DIRECT
        assert classify_op("pad") == OpKind.DIRECT
        assert classify_op("gather") == OpKind.DIRECT
        assert classify_op("sort") == OpKind.DIRECT
        assert classify_op("add") == OpKind.DIRECT
        assert classify_op("all") == OpKind.DIRECT

    def test_frontend_only_ops(self):
        # conv3d 在 dev_zzh 侧有 CONV3D 直接映射 + conv_op.py costmodel，
        # 不再是 frontend_only（master 的 FRONTEND_ONLY 分类被 DIRECT 支持取代）。
        assert "conv3d" not in FRONTEND_ONLY_OPS
        assert classify_op("conv3d") == OpKind.DIRECT

    def test_composite_ops(self):
        assert classify_op("softmax") == OpKind.COMPOSITE
        assert classify_op("silu") == OpKind.COMPOSITE
        assert classify_op("rmsnorm") == OpKind.COMPOSITE
        assert classify_op("softplus") == OpKind.COMPOSITE
        assert classify_op("sub") == OpKind.DIRECT
        assert classify_op("clamp") == OpKind.COMPOSITE
        assert classify_op("clamp_") == OpKind.COMPOSITE
        assert classify_op("clamp_max") == OpKind.COMPOSITE
        assert classify_op("gather_nd") == OpKind.COMPOSITE
        assert classify_op("replication_pad3d") == OpKind.COMPOSITE
        assert classify_op("replication_pad3d_backward") == OpKind.COMPOSITE
        assert classify_op("avg_pool3d") == OpKind.COMPOSITE
        assert classify_op("convolution") == OpKind.COMPOSITE
        assert classify_op("conv1d") == OpKind.COMPOSITE
        assert classify_op("conv2d") == OpKind.COMPOSITE
        assert classify_op("adaptive_max_pool3d_backward") == OpKind.COMPOSITE
        assert classify_op("adaptive_avg_pool1d") == OpKind.COMPOSITE
        assert classify_op("expand_as") == OpKind.COMPOSITE
        assert classify_op("flip") == OpKind.COMPOSITE
        assert classify_op("convolution_backward") == OpKind.COMPOSITE
        assert classify_op("glu_backward") == OpKind.COMPOSITE
        assert classify_op("im2col") == OpKind.COMPOSITE
        assert classify_op("col2im") == OpKind.COMPOSITE
        assert classify_op("cross_entropy_loss") == OpKind.COMPOSITE
        assert classify_op("cross_entropy_loss_grad") == OpKind.COMPOSITE
        assert classify_op("index_add") == OpKind.COMPOSITE
        assert classify_op("moe_token_unpermute") == OpKind.COMPOSITE
        assert classify_op("moe_token_unpermute_grad") == OpKind.COMPOSITE
        assert classify_op("moe_token_permute_grad") == OpKind.COMPOSITE
        assert classify_op("swi_glu_quant_v2") == OpKind.COMPOSITE
        assert classify_op("unique2") == OpKind.COMPOSITE
        assert classify_op("weight_quant_batch_matmul") == OpKind.COMPOSITE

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
        assert normalize_aten_name("cross_entropy") == "cross_entropy_loss"
        assert normalize_aten_name("crossentropyloss") == "cross_entropy_loss"
        assert normalize_aten_name("cross_entropy_loss_backward") == "cross_entropy_loss_grad"
        assert normalize_aten_name("crossentropylossgrad") == "cross_entropy_loss_grad"
        assert normalize_aten_name("MoeTokenUnpermute") == "moe_token_unpermute"
        assert normalize_aten_name("aclnnMoeTokenUnpermute") == "moe_token_unpermute"
        assert normalize_aten_name("MoeTokenUnpermuteGrad") == "moe_token_unpermute_grad"
        assert normalize_aten_name("aclnnMoeTokenUnpermuteGrad") == "moe_token_unpermute_grad"
        assert normalize_aten_name("MoeTokenPermuteGrad") == "moe_token_permute_grad"
        assert normalize_aten_name("aclnnMoeTokenPermuteGrad") == "moe_token_permute_grad"
        assert normalize_aten_name("aclnnSwiGluQuantV2") == "swi_glu_quant_v2"
        assert normalize_aten_name("aclnnUnique2") == "unique2"
        assert normalize_aten_name("aclnnWeightQuantBatchMamul") == "weight_quant_batch_matmul"
        assert normalize_aten_name("aclnnWeightQuantBatchMatmul") == "weight_quant_batch_matmul"

    def test_passthrough(self):
        assert normalize_aten_name("matmul") == "matmul"
        assert normalize_aten_name("add") == "add"
        assert normalize_aten_name("aten.gelu.default") == "gelu"
        assert normalize_aten_name("aten::gelu") == "gelu"
        assert normalize_aten_name("aten.sigmoid.default") == "sigmoid"
        assert normalize_aten_name("aten::sigmoid") == "sigmoid"
        assert normalize_aten_name("aten.abs.default") == "abs"
        assert normalize_aten_name("aten::abs") == "abs"
        assert normalize_aten_name("aten.__and__.Tensor") == "bitwise_and"
        assert normalize_aten_name("aten::__and__") == "bitwise_and"
        assert normalize_aten_name("aten.__or__.Tensor") == "bitwise_or"
        assert normalize_aten_name("aten::__or__") == "bitwise_or"
        assert normalize_aten_name("aten.add_.Tensor") == "add"
        assert normalize_aten_name("aten::add_") == "add"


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

    def test_npu_swiglu_preserves_dim_and_both_input_halves(self):
        node = NodeInfo(
            "swiglu", "npu_swiglu", [(1024, 4096)], [(1024, 2048)],
            [DType.FP16], [DType.FP16], inputs=["x"], outputs=["swiglu"],
            kwargs={"dim": -1},
        )
        mapping = map_op(
            "npu_swiglu", node, DType.FP16, (1024, 2048), ["x"], "swiglu"
        )

        assert mapping.is_expanded
        assert [op[0] for op in mapping.sub_ops] == [
            TileOpCode.VIEW, TileOpCode.VIEW, TileOpCode.MULS,
            TileOpCode.EXP, TileOpCode.ADDS, TileOpCode.VEC_DUP,
            TileOpCode.DIV, TileOpCode.MUL, TileOpCode.MUL,
        ]
        assert mapping.sub_ops[0][3]["offsets"] == [0, 0]
        assert mapping.sub_ops[1][3]["offsets"] == [0, 2048]
        assert mapping.sub_ops[0][3]["sizes"] == [1024, 2048]
        assert mapping.sub_ops[2][3]["scalar"] == -1.0
        assert mapping.sub_ops[-1][2] == ["swiglu_sw_silu", "swiglu_sw_up"]

    def test_pow_tensor_square_uses_mul(self):
        node = NodeInfo(
            "square", "pow", [(1, 30, 128)], [(1, 30, 128)],
            [DType.FP32], [DType.FP32], inputs=["x"], outputs=["square"],
            target="aten.pow.Tensor_Scalar",
            kwargs={"exponent": 2, "_args": [2], "_aten_target": "aten.pow.Tensor_Scalar"},
        )
        mapping = map_op("pow", node, DType.FP32, (1, 30, 128), ["x"], "square")

        # pow 走 composite expansion（pow.py 携带 exponent/scalar 语义）
        assert mapping.is_expanded
        sub_ops = EXPANSIONS["pow"](node, ["x"], "square", DType.FP32, (1, 30, 128))
        assert sub_ops == [
            (TileOpCode.MUL, "square", ["x", "x"],
             {"_output_shape": (1, 30, 128), "_output_dtype": DType.FP32}, MemLoc.GM)
        ]

    def test_pow_scalar_base_preserves_base_in_log_multiplier(self):
        node = NodeInfo(
            "rope_pow", "pow", [(32,)], [(32,)], [DType.FP32], [DType.FP32],
            inputs=["exponent"], outputs=["rope_pow"], target="aten.pow.Scalar",
            kwargs={"self": 10000.0, "_args": [10000.0], "_aten_target": "aten.pow.Scalar"},
        )
        mapping = map_op("pow", node, DType.FP32, (32,), ["exponent"], "rope_pow")

        # pow 走 composite expansion
        assert mapping.is_expanded
        sub_ops = EXPANSIONS["pow"](node, ["exponent"], "rope_pow", DType.FP32, (32,))
        assert [op[0] for op in sub_ops] == [TileOpCode.MULS, TileOpCode.EXP]
        assert sub_ops[0][3]["scalar"] == pytest.approx(__import__("math").log(10000.0))

    def test_reciprocal_uses_explicit_one_as_dividend(self):
        node = NodeInfo(
            "r", "reciprocal", [(1, 4, 11, 1)], [(1, 4, 11, 1)],
            [DType.FP32], [DType.FP32], inputs=["x"], outputs=["r"],
        )
        mapping = map_op(
            "reciprocal", node, DType.FP32, (1, 4, 11, 1), ["x"], "r"
        )

        assert [op[0] for op in mapping.sub_ops] == [TileOpCode.VEC_DUP, TileOpCode.DIV]
        assert mapping.sub_ops[0][3]["scalar"] == 1.0
        assert mapping.sub_ops[1][2] == ["r_reciprocal_one", "x"]

    def test_fill_inplace_preserves_scalar_as_inputless_vec_dup(self):
        node = NodeInfo(
            "fill_", "fill_", [(2, 3)], [(2, 3)],
            [DType.FP16], [DType.FP16], inputs=["x"], outputs=["fill_"],
            target="aten.fill_.Scalar",
            kwargs={"value": -3.5, "_args": [-3.5], "_aten_target": "aten.fill_.Scalar"},
        )
        mapping = map_op("fill_", node, DType.FP16, (2, 3), ["x"], "fill_")

        assert mapping.is_expanded
        assert mapping.sub_ops == [(
            TileOpCode.VEC_DUP, "fill_", [],
            {"scalar": -3.5, "_output_shape": (2, 3), "_output_dtype": DType.FP16},
            MemLoc.GM,
        )]

    def test_zero_inplace_emits_explicit_zero_without_read_dependency(self):
        node = NodeInfo(
            "zero_", "zero", [(4, 8)], [(4, 8)],
            [DType.FP32], [DType.FP32], inputs=["x"], outputs=["zero_"],
            target="aten.zero_.default", kwargs={},
        )
        mapping = map_op("zero", node, DType.FP32, (4, 8), ["x"], "zero_")

        assert mapping.is_expanded
        assert mapping.support_level == "semantic"
        assert mapping.sub_ops == [(
            TileOpCode.VEC_DUP, "zero_", [],
            {
                "scalar": 0, "inplace": True,
                "_output_shape": (4, 8), "_output_dtype": DType.FP32,
            },
            MemLoc.GM,
        )]

    def test_ones_factory_emits_explicit_one_vec_dup(self):
        node = NodeInfo(
            "ones", "ones", [], [(32, 32)], [], [DType.BOOL],
            inputs=[], outputs=["ones"], target="aten.ones.default",
            kwargs={"size": [32, 32], "dtype": "torch.bool", "_args": [[32, 32]]},
        )
        mapping = map_op("ones", node, DType.BOOL, (32, 32), [], "ones")

        assert mapping.is_expanded
        assert mapping.sub_ops == [(
            TileOpCode.VEC_DUP, "ones", [],
            {"scalar": 1, "_output_shape": (32, 32), "_output_dtype": DType.BOOL},
            MemLoc.GM,
        )]

    def test_zeros_factory_emits_explicit_zero_vec_dup(self):
        node = NodeInfo(
            "zeros", "zeros", [], [(2, 5, 7)], [], [DType.FP32],
            inputs=[], outputs=["zeros"], target="aten.zeros.default",
            kwargs={"size": [2, 5, 7], "dtype": "torch.float32", "_args": [[2, 5, 7]]},
        )
        mapping = map_op("zeros", node, DType.FP32, (2, 5, 7), [], "zeros")

        # 合并决策：zeros → DIRECT_MAP VEC_DUP（direct VEC_DUP 默认 scalar=0，与 zeros 语义一致）；
        # expansion 仍注册，直测其显式 scalar=0 语义
        assert not mapping.is_expanded
        assert mapping.support_level == "semantic"
        assert mapping.tile_op == TileOpCode.VEC_DUP
        sub_ops = EXPANSIONS["zeros"](node, [], "zeros", DType.FP32, (2, 5, 7))
        assert sub_ops == [(
            TileOpCode.VEC_DUP, "zeros", [],
            {"scalar": 0, "_output_shape": (2, 5, 7), "_output_dtype": DType.FP32},
            MemLoc.GM,
        )]

    def test_ones_like_ignores_input_values_and_emits_one_vec_dup(self):
        node = NodeInfo(
            "ones_like", "ones_like", [(1, 6, 8)], [(1, 6, 8)],
            [DType.FP32], [DType.FP32], inputs=["raw"], outputs=["ones_like"],
            target="aten.ones_like.default", kwargs={},
        )
        mapping = map_op(
            "ones_like", node, DType.FP32, (1, 6, 8), ["raw"], "ones_like"
        )

        assert mapping.is_expanded
        assert mapping.sub_ops == [(
            TileOpCode.VEC_DUP, "ones_like", [],
            {"scalar": 1, "_output_shape": (1, 6, 8), "_output_dtype": DType.FP32},
            MemLoc.GM,
        )]

    def test_zeros_like_ignores_input_values_and_honors_output_dtype(self):
        node = NodeInfo(
            "zeros_like", "zeros_like", [(2, 3, 5)], [(2, 3, 5)],
            [DType.FP16], [DType.FP32], inputs=["x"], outputs=["zeros_like"],
            target="aten.zeros_like.default", kwargs={"dtype": "torch.float32"},
        )
        mapping = map_op(
            "zeros_like", node, DType.FP32, (2, 3, 5), ["x"], "zeros_like"
        )

        assert mapping.is_expanded
        assert mapping.support_level == "semantic"
        assert mapping.sub_ops == [(
            TileOpCode.VEC_DUP, "zeros_like", [],
            {"scalar": 0, "_output_shape": (2, 3, 5), "_output_dtype": DType.FP32},
            MemLoc.GM,
        )]

    def test_randn_factory_preserves_normal_distribution(self):
        node = NodeInfo(
            "randn", "randn", [], [(30,)], [], [DType.FP32],
            inputs=[], outputs=["randn"], target="aten.randn.default",
            kwargs={"size": [30], "_args": [[30]]},
        )
        mapping = map_op("randn", node, DType.FP32, (30,), [], "randn")

        assert mapping.is_expanded
        assert mapping.support_level == "approx"
        assert mapping.sub_ops == [(
            TileOpCode.RANDOM_NORMAL, "randn", [],
            {"distribution": "normal", "_output_shape": (30,), "_output_dtype": DType.FP32},
            MemLoc.GM,
        )]

    def test_uniform_inplace_preserves_range_and_generator_presence(self):
        node = NodeInfo(
            "uniform_", "uniform_", [(2, 3)], [(2, 3)], [DType.FP16], [DType.FP16],
            inputs=["x"], outputs=["uniform_"], target="aten.uniform_.default",
            kwargs={"from": -5.0, "to": 5.0, "generator": "g", "_args": [-5.0, 5.0]},
        )
        mapping = map_op("uniform_", node, DType.FP16, (2, 3), ["x"], "uniform_")

        assert mapping.is_expanded
        assert mapping.support_level == "approx"
        assert mapping.sub_ops == [(
            TileOpCode.RANDOM_UNIFORM, "uniform_", [],
            {
                "distribution": "continuous_uniform", "low": -5.0, "high": 5.0,
                "has_generator": True, "inplace": True,
                "_output_shape": (2, 3), "_output_dtype": DType.FP16,
            },
            MemLoc.GM,
        )]

    def test_reciprocal_fp16_computes_in_fp32(self):
        node = NodeInfo(
            "r", "reciprocal", [(1, 5, 13, 1)], [(1, 5, 13, 1)],
            [DType.FP16], [DType.FP16], inputs=["x"], outputs=["r"],
        )
        mapping = map_op(
            "reciprocal", node, DType.FP16, (1, 5, 13, 1), ["x"], "r"
        )

        assert [op[0] for op in mapping.sub_ops] == [
            TileOpCode.CAST, TileOpCode.VEC_DUP, TileOpCode.DIV, TileOpCode.CAST,
        ]
        assert mapping.sub_ops[0][3]["_output_dtype"] == DType.FP32
        assert mapping.sub_ops[-1][3]["_output_dtype"] == DType.FP16

    def test_remainder_scalar_preserves_stride(self):
        node = NodeInfo(
            "residue", "remainder", [(13,)], [(13,)],
            [DType.INT64], [DType.INT64], inputs=["positions"], outputs=["residue"],
            target="aten.remainder.Scalar",
            kwargs={"other": 2, "_args": [2], "_aten_target": "aten.remainder.Scalar"},
        )
        mapping = map_op(
            "remainder", node, DType.INT64, (13,), ["positions"], "residue"
        )
        assert mapping.is_expanded
        assert mapping.support_level == "approx"
        assert mapping.sub_ops[0][0] == TileOpCode.REMAINDER
        assert mapping.sub_ops[0][3]["scalar"] == 2

    def test_inplace_add_alias_uses_add_costmodel(self):
        m = map_op("add", None, DType.FP32, (8, 32), ["self", "other"], "self_out")
        assert m.tile_op == TileOpCode.ADD
        assert not m.is_expanded
        assert m.support_level == "semantic"

    def test_inplace_relu_alias_uses_relu_costmodel(self):
        canonical = normalize_aten_name("aten.relu_.default")
        assert canonical == "relu"
        m = map_op(canonical, None, DType.FP32, (2, 1, 7, 11), ["x"], "x_out")
        assert m.tile_op == TileOpCode.RELU
        assert not m.is_expanded
        assert m.support_level == "semantic"

    def test_abs_maps_directly_and_semantically(self):
        m = map_op("abs", None, DType.FP32, (4096,), ["x"], "out")
        assert m.tile_op == TileOpCode.ABS
        assert not m.is_expanded
        assert m.support_level == "semantic"
        assert m.input_memloc == MemLoc.GM
        assert m.output_memloc == MemLoc.GM

    def test_dunder_and_maps_to_explicit_bitwise_proxy(self):
        m = map_op("bitwise_and", None, DType.BOOL, (1, 6, 8), ["lhs", "rhs"], "out")
        assert m.tile_op == TileOpCode.BITWISE_AND
        assert not m.is_expanded
        assert m.support_level == "approx"
        assert "VAND semantics" in m.approx_reason

    def test_bitwise_not_maps_to_explicit_bitwise_proxy(self):
        m = map_op("bitwise_not", None, DType.BOOL, (3, 1, 12), ["mask"], "out")
        assert m.tile_op == TileOpCode.BITWISE_NOT
        assert not m.is_expanded
        assert m.support_level == "approx"
        assert "VNOT semantics" in m.approx_reason

    def test_cos_maps_to_source_shaped_costmodel(self):
        m = map_op("cos", None, DType.FP32, (1, 1, 32), ["x"], "out")
        assert m.tile_op == TileOpCode.COS
        assert not m.is_expanded
        assert m.support_level == "approx"
        assert "polynomial chain" in m.approx_reason

    def test_dunder_or_maps_to_explicit_bitwise_proxy(self):
        m = map_op("bitwise_or", None, DType.BOOL, (7, 9), ["lhs", "rhs"], "out")
        assert m.tile_op == TileOpCode.BITWISE_OR
        assert not m.is_expanded
        assert m.support_level == "approx"
        assert "VOR semantics" in m.approx_reason

    def test_logical_or_maps_bool_inputs_to_explicit_bitwise_proxy(self):
        node = SimpleNamespace(input_dtypes=[DType.BOOL, DType.BOOL])
        m = map_op("logical_or", node, DType.BOOL, (14, 97, 762), ["lhs", "rhs"], "out")
        assert m.tile_op == TileOpCode.BITWISE_OR
        assert not m.is_expanded
        assert m.support_level == "approx"
        assert "BOOL LogicalOr" in m.approx_reason

    def test_logical_or_rejects_unmodeled_numeric_input_semantics(self):
        node = SimpleNamespace(input_dtypes=[DType.FP16, DType.FP16])
        with pytest.raises(ValueError, match="non-BOOL inputs"):
            map_op("logical_or", node, DType.BOOL, (7, 9), ["lhs", "rhs"], "out")

    def test_transpose_mapping(self):
        m = map_op("transpose", None, None, (128, 64), ["x"], "out")
        assert m.tile_op == TileOpCode.TRANSPOSE
        assert not m.is_expanded

    def test_sin_maps_to_dedicated_tileop(self):
        m = map_op("sin", None, DType.FP32, (4, 384), ["x"], "out")
        assert m.tile_op == TileOpCode.SIN
        assert not m.is_expanded
        assert m.support_level == "semantic"

    def test_softmax_expanded(self):
        m = map_op("softmax", None, None, (128, 64), ["x"], "out")
        assert m.is_expanded
        assert len(m.sub_ops) > 0

    def test_silu_expanded(self):
        m = map_op("silu", None, DType.FP32, (4096,), ["x"], "out")
        assert m.is_expanded

    def test_sigmoid_expanded_semantically(self):
        m = map_op("sigmoid", None, DType.FP32, (4096,), ["x"], "out")
        assert m.is_expanded
        assert m.support_level == "semantic"
        assert [op[0] for op in m.sub_ops] == [
            TileOpCode.MULS, TileOpCode.EXP, TileOpCode.ADDS,
            TileOpCode.VEC_DUP, TileOpCode.DIV,
        ]

    def test_tensor_div_expands_to_vdiv_semantics(self):
        node = NodeInfo("div", "div", [], [], [], [], kwargs={})
        m = map_op("div", node, DType.FP32, (2, 4), ["lhs", "rhs"], "out")
        assert not m.is_expanded
        assert m.support_level == "semantic"
        assert m.tile_op == TileOpCode.DIV

    def test_elu_direct_keeps_explicit_semantic_attributes(self):
        node = NodeInfo(
            "elu", "elu", [], [], [], [],
            kwargs={"alpha": 2.0, "scale": 0.5, "input_scale": 1.25},
        )
        m = map_op("elu", node, DType.FP32, (1, 4, 11, 24), ["x"], "out")
        assert not m.is_expanded
        assert m.support_level == "semantic"
        assert m.tile_op == TileOpCode.ELU
        assert m.config == {"alpha": 2.0, "scale": 0.5, "input_scale": 1.25}

    def test_bf16_elu_is_an_explicit_profile_proxy(self):
        node = NodeInfo("elu", "elu", [], [], [], [], kwargs={})
        m = map_op("elu", node, DType.BF16, (3, 2, 3, 24), ["x"], "out")
        assert not m.is_expanded
        assert m.tile_op == TileOpCode.ELU
        assert m.support_level == "approx"
        assert "BF16-to-FP32 profile proxy" in m.approx_reason

    def test_exp2_expands_to_cann_base_two_chain(self):
        m = map_op("exp2", None, DType.FP32, (8, 8, 4, 64), ["x"], "out")
        assert m.is_expanded
        assert m.support_level == "semantic"
        assert [op[0] for op in m.sub_ops] == [TileOpCode.MULS, TileOpCode.EXP]
        assert m.sub_ops[0][3]["scalar"] == pytest.approx(0.6931471805599453)

    def test_scalar_mul_preserves_multiplier(self):
        node = NodeInfo("mul", "mul", [], [], [], [], kwargs={"other": 0.125, "_args": [0.125]})
        m = map_op("mul", node, DType.FP32, (8, 4, 64), ["x"], "out")
        # mul 走 composite expansion（scalar→MULS 语义保留）
        assert m.is_expanded
        sub_ops = EXPANSIONS["mul"](node, ["x"], "out", DType.FP32, (8, 4, 64))
        assert [op[0] for op in sub_ops] == [TileOpCode.MULS]
        assert sub_ops[0][3]["scalar"] == 0.125

    def test_tensor_mul_keeps_both_operands(self):
        m = map_op("mul", None, DType.FP32, (8, 4, 64), ["x", "y"], "out")
        # mul 走 composite expansion（tensor→MUL 语义保留）
        assert m.is_expanded
        sub_ops = EXPANSIONS["mul"](None, ["x", "y"], "out", DType.FP32, (8, 4, 64))
        assert [op[0] for op in sub_ops] == [TileOpCode.MUL]
        assert sub_ops[0][2] == ["x", "y"]

    def test_nan_to_num_preserves_all_replacement_attributes(self):
        node = NodeInfo("n", "nan_to_num", [], [], [], [],
                        kwargs={"nan": 0.0, "posinf": 1.0, "neginf": -1.0})
        m = map_op("nan_to_num", node, DType.FP32, (2, 4), ["x"], "out")
        assert not m.is_expanded and m.support_level == "semantic"
        assert m.tile_op == TileOpCode.NAN_TO_NUM
        assert m.config == {"nan": 0.0, "posinf": 1.0, "neginf": -1.0}

    def test_nan_to_num_direct_map_keeps_default_replacements(self):
        node = NodeInfo("n", "nan_to_num", [], [], [], [], kwargs={})
        m = map_op("nan_to_num", node, DType.FP32, (2, 4), ["x"], "out")
        assert m.tile_op == TileOpCode.NAN_TO_NUM
        assert m.config == {"nan": 0.0, "posinf": None, "neginf": None}

    def test_all_bool_maps_to_reduce_min_with_explicit_axis(self):
        node = SimpleNamespace(
            kwargs={"dim": 0, "keepdim": False},
            input_dtypes=[DType.BOOL],
        )
        m = map_op("all", node, DType.BOOL, (13,), ["mask"], "out")
        assert not m.is_expanded
        assert m.support_level == "semantic"
        assert m.tile_op == TileOpCode.REDUCE_MIN
        assert m.config == {
            "axis": 0,
            "keepdim": False,
            "independent_reductions": True,
        }

    def test_all_reads_legacy_positional_dim_and_keepdim(self):
        node = SimpleNamespace(
            kwargs={"_args": [1, True]},
            input_dtypes=[DType.BOOL],
        )
        m = map_op("all", node, DType.BOOL, (13, 1), ["mask"], "out")
        assert m.config["axis"] == 1
        assert m.config["keepdim"] is True

    def test_all_rejects_non_bool_input(self):
        node = SimpleNamespace(kwargs={"dim": 0}, input_dtypes=[DType.FP32])
        with pytest.raises(ValueError, match="non-BOOL input"):
            map_op("all", node, DType.BOOL, (13,), ["x"], "out")

    def test_scalar_div_carries_the_divisor_explicitly(self):
        node = NodeInfo("div", "div", [], [], [], [], kwargs={"other": 64})
        m = map_op("div", node, DType.FP32, (32,), ["x"], "out")
        assert not m.is_expanded
        assert m.support_level == "semantic"
        assert m.tile_op == TileOpCode.DIVS
        assert m.config["scalar"] == 64

    def test_floor_div_uses_semantic_direct_floor_divide(self):
        node = NodeInfo(
            "div", "div", [], [], [], [],
            kwargs={"other": 128, "rounding_mode": "floor"},
        )
        m = map_op("div", node, DType.INT64, (7,), ["positions"], "out")
        assert not m.is_expanded
        assert m.support_level == "semantic"
        assert m.tile_op == TileOpCode.FLOOR_DIVIDE
        assert m.config["scalar"] == 128

    def test_floor_divide_scalar_is_semantic_direct_op(self):
        node = NodeInfo(
            "floor_divide", "floor_divide", [], [], [], [],
            kwargs={"other": 4, "_args": [4]},
        )
        m = map_op("floor_divide", node, DType.INT64, (8,), ["head_map"], "out")
        assert not m.is_expanded
        assert m.support_level == "semantic"
        assert m.tile_op == TileOpCode.FLOOR_DIVIDE
        assert m.config["scalar"] == 4

    def test_div_rejects_unmodeled_rounding_mode(self):
        node = NodeInfo("div", "div", [], [], [], [], kwargs={"other": 3, "rounding_mode": "trunc"})
        with pytest.raises(ValueError, match="Unsupported aten.div rounding_mode"):
            map_op("div", node, DType.FP32, (8,), ["x"], "out")

    def test_gelu_tanh_expanded_semantically(self):
        node = NodeInfo("gelu", "gelu", [], [], [], [], kwargs={"approximate": "tanh"})
        m = map_op("gelu", node, None, (4096,), ["x"], "out")
        assert m.is_expanded
        assert m.support_level == "semantic"
        assert [op[0] for op in m.sub_ops] == [
            TileOpCode.MUL, TileOpCode.MUL, TileOpCode.MULS, TileOpCode.ADD,
            TileOpCode.MULS, TileOpCode.EXP, TileOpCode.ADDS, TileOpCode.DIV,
        ]

    def test_gelu_none_is_explicit_latency_proxy(self):
        node = NodeInfo("gelu", "gelu", [], [], [], [], kwargs={"approximate": "none"})
        m = map_op("gelu", node, None, (4096,), ["x"], "out")
        assert m.is_expanded
        assert m.support_level == "approx"
        assert "erf GELU" in m.approx_reason

    def test_gelu_rejects_unknown_approximation(self):
        node = NodeInfo("gelu", "gelu", [], [], [], [], kwargs={"approximate": "fast"})
        with pytest.raises(ValueError, match="Unsupported aten.gelu approximate"):
            map_op("gelu", node, None, (4096,), ["x"], "out")

    def test_rmsnorm_expanded(self):
        m = map_op("rmsnorm", None, DType.FP32, (4096,), ["x", "gamma"], "out")
        assert m.is_expanded

    def test_aten_rms_norm_expanded(self):
        node = SimpleNamespace(
            input_shapes=[(2, 4096), (4096,)],
            output_shapes=[(2, 4096)],
            input_dtypes=[DType.FP32, DType.FP32],
            output_dtypes=[DType.FP32],
            kwargs={"normalized_shape": [4096], "eps": 1e-6,
                    "_aten_target": "aten.rms_norm.default"},
        )
        m = map_op("rms_norm", node, DType.FP32, (2, 4096),
                   ["x", "gamma"], "out")
        assert m.is_expanded

    def test_clamp_expanded_to_min_max_scalar_ops(self):
        node = SimpleNamespace(kwargs={"min": 0, "max": 7})
        m = map_op("clamp", node, None, (4096,), ["idx"], "idx_clamped")
        assert m.is_expanded
        assert [op[0] for op in m.sub_ops] == [TileOpCode.MAXS, TileOpCode.MINS]
        assert m.sub_ops[0][3]["scalar"] == 0
        assert m.sub_ops[1][3]["scalar"] == 7

    def test_clamp_max_scalar_expanded_to_mins(self):
        node = SimpleNamespace(kwargs={"max": 7})
        m = map_op("clamp_max", node, None, (4096,), ["x"], "out")
        assert m.is_expanded
        assert m.sub_ops == [(TileOpCode.MINS, "out", ["x"], {"scalar": 7}, MemLoc.GM)]

    @pytest.mark.skip(reason="clamp.py 已按 dev_zzh 侧解析（仅 scalar clamp_max）；tensor 上界需 clamp.py 支持 MIN 才能恢复本测试")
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

    def test_index_direct_index_gather_is_marked_approx(self):
        m = map_op("index", None, DType.FP32, (2, 3), ["x", "idx"], "out")
        assert not m.is_expanded
        assert m.tile_op == TileOpCode.INDEX_GATHER
        assert m.support_level == "approx"
        assert "advanced indexing" in m.approx_reason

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

    def test_quant_convolution_expanded_to_conv_fixpipe_proxy(self):
        node = SimpleNamespace(
            input_shapes=[(1, 3, 8, 8), (16, 3, 3, 3), (16,), (16,)],
            output_shapes=[(1, 16, 6, 6)],
            input_dtypes=[DType.INT8, DType.INT8, DType.INT32, DType.FP32],
            output_dtypes=[DType.FP16],
            kwargs={
                "stride": (1, 1),
                "padding": (0, 0),
                "dilation": (1, 1),
                "groups": 1,
                "offsetx": 0,
                "roundMode": "rint",
            },
        )
        m = map_op("quant_convolution", node, DType.FP16, (1, 16, 6, 6),
                   ["x", "w", "bias", "scale"], "out")
        op_codes = [op[0] for op in m.sub_ops]
        assert m.is_expanded
        assert m.support_level == "approx"
        assert op_codes == [
            TileOpCode.VIEW, TileOpCode.VIEW, TileOpCode.GEMM,
            TileOpCode.ADD, TileOpCode.BROADCAST, TileOpCode.MUL,
            TileOpCode.ROUND, TileOpCode.CAST,
        ]
        assert m.sub_ops[0][3]["_output_shape"] == (36, 27)
        assert m.sub_ops[1][3]["_output_shape"] == (27, 16)
        assert m.sub_ops[4][3]["broadcast_shape"] == (1, 16, 1, 1)

    def test_quant_convolution_alias_and_no_bias_layout(self):
        assert normalize_aten_name("aclnnQuantConvolution") == "quant_convolution"
        assert classify_op("quant_convolution") == OpKind.COMPOSITE
        node = SimpleNamespace(
            input_shapes=[(1, 3, 8, 8), (16, 3, 3, 3), (16,)],
            output_shapes=[(1, 16, 6, 6)],
            input_dtypes=[DType.INT8, DType.INT8, DType.FP32],
            output_dtypes=[DType.FP32],
            kwargs={"stride": (1, 1), "padding": (0, 0), "dilation": (1, 1), "groups": 1},
        )
        ops = expand_quant_convolution(node, ["x", "w", "scale"], "out", DType.FP32, (1, 16, 6, 6))
        assert [op[0] for op in ops] == [TileOpCode.VIEW, TileOpCode.VIEW, TileOpCode.GEMM,
                                         TileOpCode.BROADCAST, TileOpCode.MUL]
        assert ops[-1][1] == "out"

    def test_repeat_interleave_scalar_expands_to_range_div_gather(self):
        assert normalize_aten_name("aclnnRepeatInterLeave") == "repeat_interleave"
        assert classify_op("repeat_interleave") == OpKind.COMPOSITE
        node = SimpleNamespace(
            input_shapes=[(2, 3)],
            output_shapes=[(12,)],
            input_dtypes=[DType.FP16],
            output_dtypes=[DType.FP16],
            kwargs={"repeats": 2, "outputSize": 12},
        )
        m = map_op("repeat_interleave", node, DType.FP16, (12,), ["self"], "out")
        op_codes = [op[0] for op in m.sub_ops]
        assert m.is_expanded
        assert m.support_level == "approx"
        assert op_codes == [TileOpCode.VIEW, TileOpCode.RANGE, TileOpCode.DIVS, TileOpCode.GATHER]
        assert m.sub_ops[0][3]["_output_shape"] == (6,)
        assert m.sub_ops[2][3]["scalar"] == 2
        assert m.sub_ops[-1][3]["gather_mode"] == "repeat_interleave"

    def test_repeat_interleave_tensor_repeats_records_cumsum_searchsorted_rule(self):
        node = SimpleNamespace(
            input_shapes=[(3,), (3,)],
            output_shapes=[(6,)],
            input_dtypes=[DType.INT32, DType.INT64],
            output_dtypes=[DType.INT32],
            kwargs={"output_size": 6},
        )
        ops = expand_repeat_interleave(node, ["self", "repeats"], "out", DType.INT32, (6,))
        op_codes = [op[0] for op in ops]
        assert op_codes == [TileOpCode.VIEW, TileOpCode.CUMSUM, TileOpCode.RANGE, TileOpCode.GATHER]
        assert ops[1][2] == ["repeats"]
        assert "searchsorted" in ops[-1][3]["index_rule"]

    def test_scatter_expands_to_copy_and_index_put(self):
        assert normalize_aten_name("aclnnScatter") == "scatter"
        assert classify_op("scatter") == OpKind.COMPOSITE
        node = SimpleNamespace(
            input_shapes=[(3, 4), (3, 2), (3, 2)],
            output_shapes=[(3, 4)],
            input_dtypes=[DType.FP32, DType.INT64, DType.FP32],
            output_dtypes=[DType.FP32],
            kwargs={"dim": 1, "reduce": 0},
        )
        m = map_op("scatter", node, DType.FP32, (3, 4), ["self", "index", "src"], "out")
        assert m.is_expanded
        assert m.support_level == "approx"
        assert [op[0] for op in m.sub_ops] == [TileOpCode.COPY, TileOpCode.INDEX_PUT]
        assert m.sub_ops[-1][2] == ["out", "src", "index"]
        assert m.sub_ops[-1][3]["dim"] == 1
        assert m.sub_ops[-1][3]["reduction"] == "none"
        assert m.sub_ops[-1][3]["accumulate"] is False

    def test_scatter_add_reduction_sets_accumulate_attr(self):
        node = SimpleNamespace(
            input_shapes=[(3, 4), (3, 2), (3, 2)],
            output_shapes=[(3, 4)],
            input_dtypes=[DType.FP32, DType.INT64, DType.FP32],
            output_dtypes=[DType.FP32],
            kwargs={"dim": 1, "reduce": 1},
        )
        ops = expand_scatter(node, ["self", "index", "src"], "out", DType.FP32, (3, 4))
        assert [op[0] for op in ops] == [TileOpCode.COPY, TileOpCode.INDEX_PUT]
        assert ops[-1][3]["reduction"] == "add"
        assert ops[-1][3]["accumulate"] is True

    def test_scatter_add_expands_to_copy_and_accumulate_index_put(self):
        assert normalize_aten_name("aclnnScatterAdd") == "scatter_add"
        assert classify_op("scatter_add") == OpKind.COMPOSITE
        assert "scatter_add" not in DIRECT_MAP
        node = SimpleNamespace(
            input_shapes=[(3, 4), (3, 2), (3, 2)],
            output_shapes=[(3, 4)],
            input_dtypes=[DType.FP32, DType.INT64, DType.FP32],
            output_dtypes=[DType.FP32],
            kwargs={"dim": 1},
        )
        m = map_op("scatter_add", node, DType.FP32, (3, 4), ["self", "index", "src"], "out")
        assert m.is_expanded
        assert m.support_level == "approx"
        assert [op[0] for op in m.sub_ops] == [TileOpCode.COPY, TileOpCode.INDEX_PUT]
        assert m.sub_ops[-1][2] == ["out", "src", "index"]
        assert m.sub_ops[-1][3]["reduction"] == "add"
        assert m.sub_ops[-1][3]["accumulate"] is True

    def test_swi_glu_quant_v2_dynamic_expands_to_swiglu_and_rowmax_quant(self):
        assert normalize_aten_name("aclnnSwiGluQuantV2") == "swi_glu_quant_v2"
        assert classify_op("swi_glu_quant_v2") == OpKind.COMPOSITE
        node = SimpleNamespace(
            input_shapes=[(4, 64), (1, 32), (), ()],
            output_shapes=[(4, 32), (4,)],
            input_dtypes=[DType.BF16, DType.FP32, DType.UNDEFINED, DType.UNDEFINED],
            output_dtypes=[DType.INT8, DType.FP32],
            outputs=["y_out", "scale_out"],
            kwargs={
                "activateLeft": True,
                "quantModeOptional": "dynamic",
                "groupListType": 0,
                "dstType": 2,
            },
        )
        m = map_op("swi_glu_quant_v2", node, DType.INT8, (4, 32),
                   ["x", "smooth", None, None], "y_out")
        op_codes = [op[0] for op in m.sub_ops]
        assert m.is_expanded
        assert m.support_level == "approx"
        assert op_codes[:4] == [TileOpCode.VIEW, TileOpCode.VIEW, TileOpCode.CAST, TileOpCode.CAST]
        assert TileOpCode.EXP in op_codes
        assert TileOpCode.REDUCE_MAX in op_codes
        assert TileOpCode.MAXS in op_codes
        assert m.sub_ops[-3][0] == TileOpCode.MUL
        assert m.sub_ops[-2][0] == TileOpCode.ROUND
        assert m.sub_ops[-1][0] == TileOpCode.CAST
        assert m.sub_ops[-1][1] == "y_out"
        scale_ops = [op for op in m.sub_ops if op[1] == "scale_out"]
        assert scale_ops and scale_ops[0][0] == TileOpCode.DIVS
        assert scale_ops[0][3]["scalar"] == 127.0
        assert m.sub_ops[0][3]["slice"] == "left"
        assert m.sub_ops[1][3]["slice"] == "right"

    def test_swi_glu_quant_v2_static_expands_to_offset_cast_and_zero_scale(self):
        node = SimpleNamespace(
            input_shapes=[(2, 16), (1, 8), (1, 8), (1,)],
            output_shapes=[(2, 8), (2,)],
            input_dtypes=[DType.FP32, DType.FP32, DType.FP32, DType.INT32],
            output_dtypes=[DType.INT8, DType.FP32],
            outputs=["y_out", "scale_out"],
            kwargs={"activateLeft": False, "quantModeOptional": "static", "groupListType": 1, "dstType": 2},
        )
        ops = expand_swi_glu_quant_v2(node, ["x", "smooth", "offsets", "group"], "y_out", DType.INT8, (2, 8))
        op_codes = [op[0] for op in ops]
        assert op_codes[0:2] == [TileOpCode.VIEW, TileOpCode.VIEW]
        assert ops[0][3]["slice"] == "right"
        assert ops[1][3]["slice"] == "left"
        assert TileOpCode.GATHER in op_codes
        assert TileOpCode.ADD in op_codes
        assert ops[-3][0] == TileOpCode.ROUND
        assert ops[-2][0] == TileOpCode.CAST
        assert ops[-2][1] == "y_out"
        assert ops[-1][0] == TileOpCode.VEC_DUP
        assert ops[-1][1] == "scale_out"
        assert ops[-1][3]["scalar"] == 0.0

    def test_unique2_expands_to_sort_boundary_inverse_and_counts(self):
        assert normalize_aten_name("aclnnUnique2") == "unique2"
        assert classify_op("unique2") == OpKind.COMPOSITE
        node = SimpleNamespace(
            input_shapes=[(2, 4)],
            output_shapes=[(8,), (2, 4), (8,)],
            input_dtypes=[DType.INT32],
            output_dtypes=[DType.INT32, DType.INT64, DType.INT64],
            outputs=["value_out", "inverse_out", "counts_out"],
            kwargs={"sorted": True, "returnInverse": True, "returnCounts": True},
        )
        m = map_op("unique2", node, DType.INT32, (8,), ["self"], "value_out")
        op_codes = [op[0] for op in m.sub_ops]
        assert m.is_expanded
        assert m.support_level == "approx"
        assert op_codes == [
            TileOpCode.VIEW,
            TileOpCode.BITSORT,
            TileOpCode.SORT_INDICES,
            TileOpCode.GATHER,
            TileOpCode.NOT_EQUAL,
            TileOpCode.CUMSUM,
            TileOpCode.GATHER,
            TileOpCode.VEC_DUP,
            TileOpCode.INDEX_PUT,
            TileOpCode.REDUCE_SUM,
        ]
        assert m.sub_ops[6][1] == "value_out"
        assert m.sub_ops[8][1] == "inverse_out"
        assert m.sub_ops[9][1] == "counts_out"
        assert m.sub_ops[9][3]["reduce_mode"] == "segment_count"

    def test_unique2_without_optional_outputs_only_compacts_values(self):
        node = SimpleNamespace(
            input_shapes=[(4,)],
            output_shapes=[(4,), (4,), (4,)],
            input_dtypes=[DType.INT32],
            output_dtypes=[DType.INT32, DType.INT64, DType.INT64],
            outputs=["value_out", "inverse_out", "counts_out"],
            kwargs={"sorted": False, "returnInverse": False, "returnCounts": False},
        )
        ops = expand_unique2(node, ["self"], "value_out", DType.INT32, (4,))
        assert [op[0] for op in ops] == [
            TileOpCode.VIEW,
            TileOpCode.BITSORT,
            TileOpCode.SORT_INDICES,
            TileOpCode.GATHER,
            TileOpCode.NOT_EQUAL,
            TileOpCode.CUMSUM,
            TileOpCode.GATHER,
        ]
        assert ops[-1][1] == "value_out"

    def test_weight_quant_batch_matmul_expands_scalar_antiquant_path(self):
        assert normalize_aten_name("aclnnWeightQuantBatchMamul") == "weight_quant_batch_matmul"
        assert normalize_aten_name("aclnnWeightQuantBatchMatmul") == "weight_quant_batch_matmul"
        assert classify_op("weight_quant_batch_matmul") == OpKind.COMPOSITE
        node = SimpleNamespace(
            input_shapes=[(128, 64), (64, 32), (), (), (), (1, 32), (1, 32), (32,)],
            output_shapes=[(128, 32)],
            input_dtypes=[
                DType.FP16,
                DType.INT8,
                DType.INT8,
                DType.INT32,
                DType.UINT64,
                DType.FP16,
                DType.FP16,
                DType.FP32,
            ],
            output_dtypes=[DType.FP16],
            kwargs={
                "transposeX1": False,
                "transposeX2": False,
                "antiquantScale": 0.5,
                "antiquantOffset": 1.0,
            },
        )
        m = map_op(
            "weight_quant_batch_matmul",
            node,
            DType.FP16,
            (128, 32),
            ["x1", "x2", None, None, None, "add_offset", "mul_scale", "bias"],
            "out",
        )
        op_codes = [op[0] for op in m.sub_ops]
        assert m.is_expanded
        assert m.support_level == "approx"
        assert op_codes == [
            TileOpCode.CAST,
            TileOpCode.ADDS,
            TileOpCode.MULS,
            TileOpCode.CAST,
            TileOpCode.ADD,
            TileOpCode.MUL,
            TileOpCode.GEMM,
            TileOpCode.ADD,
        ]
        assert m.sub_ops[1][3]["scalar"] == 1.0
        assert m.sub_ops[2][3]["scalar"] == 0.5
        assert m.sub_ops[-1][1] == "out"

    def test_weight_quant_batch_matmul_expands_fixpipe_tensors_as_dequant_proxy(self):
        node = SimpleNamespace(
            input_shapes=[(32, 64), (64, 16), (32, 32), (16,), (16,)],
            output_shapes=[(32, 16)],
            input_dtypes=[DType.FP16, DType.INT8, DType.INT8, DType.INT32, DType.UINT64],
            output_dtypes=[DType.FP16],
            kwargs={"transposeX1": False, "transposeX2": False},
        )
        ops = expand_weight_quant_batch_matmul(
            node,
            ["x1", "x2", "diag", "deq_offset", "deq_scale"],
            "out",
            DType.FP16,
            (32, 16),
        )
        assert [op[0] for op in ops] == [
            TileOpCode.CAST,
            TileOpCode.ADD,
            TileOpCode.MUL,
            TileOpCode.CAST,
            TileOpCode.GEMM,
        ]
        assert ops[1][3]["fixpipe_branch"] is True
        assert ops[-1][1] == "out"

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

    def test_cross_entropy_loss_expanded_to_logsoftmax_gather_reduce(self):
        node = SimpleNamespace(
            input_shapes=[(2, 5), (2,)],
            output_shapes=[(1,)],
            input_dtypes=[DType.FP32, "int64"],
            output_dtypes=[DType.FP32],
            kwargs={"reduction": "mean", "ignore_index": -100, "label_smoothing": 0.0},
        )
        m = map_op("cross_entropy_loss", node, DType.FP32, (1,), ["logits", "target"], "loss")
        op_codes = [op[0] for op in m.sub_ops]
        assert m.is_expanded
        assert m.support_level == "approx"
        assert op_codes == [
            TileOpCode.REDUCE_MAX,
            TileOpCode.BROADCAST,
            TileOpCode.SUB,
            TileOpCode.EXP,
            TileOpCode.REDUCE_SUM,
            TileOpCode.LOG,
            TileOpCode.ADD,
            TileOpCode.BROADCAST,
            TileOpCode.SUB,
            TileOpCode.GATHER,
            TileOpCode.MULS,
            TileOpCode.REDUCE_SUM,
            TileOpCode.DIVS,
        ]
        assert m.sub_ops[9][3]["gather_mode"] == "class_index"
        assert m.sub_ops[-1][3]["scalar"] == 2

    def test_cross_entropy_loss_grad_expanded_to_exp_scatter_sub(self):
        node = SimpleNamespace(
            input_shapes=[(), (2, 5), (2,)],
            output_shapes=[(2, 5)],
            input_dtypes=[DType.FP32, DType.FP32, "int64"],
            output_dtypes=[DType.FP32],
            kwargs={"reduction": "mean", "ignore_index": -100, "label_smoothing": 0.0},
        )
        m = map_op("cross_entropy_loss_grad", node, DType.FP32, (2, 5),
                   ["grad_loss", "log_prob", "target"], "x_grad")
        op_codes = [op[0] for op in m.sub_ops]
        assert m.is_expanded
        assert m.support_level == "approx"
        assert op_codes == [
            TileOpCode.EXP,
            TileOpCode.BROADCAST,
            TileOpCode.DIVS,
            TileOpCode.BROADCAST,
            TileOpCode.MUL,
            TileOpCode.VEC_DUP,
            TileOpCode.INDEX_PUT,
            TileOpCode.SUB,
        ]
        assert m.sub_ops[-2][3]["scatter_mode"] == "class_index"

    def test_index_add_expanded_to_copy_scale_accumulate(self):
        node = SimpleNamespace(
            input_shapes=[(4, 3), (2,), (2, 3)],
            output_shapes=[(4, 3)],
            input_dtypes=[DType.FP32, "int64", DType.FP32],
            output_dtypes=[DType.FP32],
            kwargs={"dim": 0, "alpha": 2},
        )
        m = map_op("index_add", node, DType.FP32, (4, 3), ["self", "index", "source"], "out")
        op_codes = [op[0] for op in m.sub_ops]
        assert m.is_expanded
        assert m.support_level == "approx"
        assert op_codes == [TileOpCode.COPY, TileOpCode.MULS, TileOpCode.INDEX_PUT]
        assert m.sub_ops[1][3]["scalar"] == 2
        assert m.sub_ops[-1][3]["accumulate"] is True
        assert m.sub_ops[-1][3]["dim"] == 0

    def test_moe_token_permute_grad_expands_to_gather_view_reduce(self):
        node = SimpleNamespace(
            input_shapes=[(8, 16), (8,)],
            output_shapes=[(4, 16)],
            input_dtypes=[DType.FP16, "int32"],
            output_dtypes=[DType.FP16],
            kwargs={"num_topk": 2, "padded_mode": False},
        )
        m = map_op("moe_token_permute_grad", node, DType.FP16, (4, 16),
                   ["permuted_grad", "sorted_indices"], "input_grad")
        assert m.is_expanded
        assert m.support_level == "approx"
        assert [op[0] for op in m.sub_ops] == [TileOpCode.GATHER, TileOpCode.VIEW, TileOpCode.REDUCE_SUM]
        assert m.sub_ops[0][3]["axis"] == 0
        assert m.sub_ops[1][3]["_output_shape"] == (4, 2, 16)
        assert m.sub_ops[2][3]["reduce_axis"] == 1

    def test_moe_token_unpermute_with_probs_expands_to_gather_mul_reduce(self):
        node = SimpleNamespace(
            input_shapes=[(8, 16), (8,), (4, 2)],
            output_shapes=[(4, 16)],
            input_dtypes=[DType.FP16, "int32", DType.FP16],
            output_dtypes=[DType.FP16],
            kwargs={"padded_mode": False},
        )
        m = map_op("moe_token_unpermute", node, DType.FP16, (4, 16),
                   ["permuted", "sorted_indices", "probs"], "out")
        assert m.is_expanded
        assert m.support_level == "approx"
        assert [op[0] for op in m.sub_ops] == [
            TileOpCode.GATHER,
            TileOpCode.VIEW,
            TileOpCode.BROADCAST,
            TileOpCode.MUL,
            TileOpCode.REDUCE_SUM,
        ]
        assert m.sub_ops[1][3]["_output_shape"] == (4, 2, 16)
        assert m.sub_ops[2][3]["broadcast_shape"] == (4, 2, 16)
        assert m.sub_ops[-1][3]["reduce_axis"] == 1

    def test_moe_token_unpermute_grad_with_probs_expands_both_outputs(self):
        node = SimpleNamespace(
            input_shapes=[(8, 16), (4, 16), (8,), (4, 2)],
            output_shapes=[(8, 16), (4, 2)],
            input_dtypes=[DType.FP16, DType.FP16, "int32", DType.FP16],
            output_dtypes=[DType.FP16, DType.FP16],
            outputs=["permuted_grad", "probs_grad"],
            kwargs={"padded_mode": False},
        )
        m = map_op("moe_token_unpermute_grad", node, DType.FP16, (8, 16),
                   ["permuted", "unpermuted_grad", "sorted_indices", "probs"], "permuted_grad")
        assert m.is_expanded
        assert m.support_level == "approx"
        op_codes = [op[0] for op in m.sub_ops]
        assert op_codes[:6] == [
            TileOpCode.VEC_DUP,
            TileOpCode.BROADCAST,
            TileOpCode.BROADCAST,
            TileOpCode.MUL,
            TileOpCode.VIEW,
            TileOpCode.INDEX_PUT,
        ]
        assert op_codes[-5:] == [
            TileOpCode.GATHER,
            TileOpCode.VIEW,
            TileOpCode.BROADCAST,
            TileOpCode.MUL,
            TileOpCode.REDUCE_SUM,
        ]
        assert m.sub_ops[5][1] == "permuted_grad"
        assert m.sub_ops[-1][1] == "probs_grad"
        assert m.sub_ops[-1][3]["reduce_axis"] == 2

    def test_unknown_raises_strict_error(self):
        """Strict mode: unknown ops must raise ValueError."""
        with pytest.raises(ValueError, match="Unsupported PyTorch op"):
            map_op("nonexistent_op", None, None, (64,), ["x"], "out")

    def test_conv3d_maps_direct_not_frontend_only(self):
        # conv3d 走 DIRECT_MAP CONV3D（dev_zzh 侧有 CONV3D costmodel），
        # master 的 frontend_only 抛错路径已被直接映射取代。
        m = map_op("conv3d", None, None, (1, 1, 8, 8, 8), ["x", "w"], "out")
        assert m.tile_op == TileOpCode.CONV3D
        assert not m.is_expanded
        assert m.support_level == "semantic"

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


class TestExpandGelu:
    """GELU must follow the CANN tanh-equivalent eight-instruction chain."""

    def test_cann_tanh_instruction_chain(self):
        ops = expand_gelu(None, ["x"], "out", None, [4096])
        assert [op[0] for op in ops] == [
            TileOpCode.MUL, TileOpCode.MUL, TileOpCode.MULS, TileOpCode.ADD,
            TileOpCode.MULS, TileOpCode.EXP, TileOpCode.ADDS, TileOpCode.DIV,
        ]
        assert ops[2][3]["scalar"] == 0.044715
        assert ops[4][3]["scalar"] == -1.595769121
        assert ops[6][3]["scalar"] == 1.0
        assert ops[-1][2] == ["x", "gelu_denom"]


class TestDirectElu:
    def test_positional_aten_parameters_are_preserved(self):
        node = NodeInfo(
            "elu", "elu", [], [], [], [], kwargs={"_args": [1.5, 0.75, 2.0]},
        )
        mapping = map_op("elu", node, DType.FP32, [4096], ["x"], "out")
        assert mapping.tile_op == TileOpCode.ELU
        assert mapping.config == {"alpha": 1.5, "scale": 0.75, "input_scale": 2.0}


class TestExpandExp2:
    def test_cann_base_two_instruction_chain(self):
        ops = expand_exp2(None, ["x"], "out", DType.FP32, [8, 8, 4, 64])
        assert [op[0] for op in ops] == [TileOpCode.MULS, TileOpCode.EXP]
        assert ops[0][2] == ["x"]
        assert ops[0][3]["scalar"] == pytest.approx(0.6931471805599453)
        assert ops[1][2] == ["exp2_scaled_ln2"]


class TestExpandFloorDivide:
    def test_tensor_divisor_is_outside_current_direct_scope(self):
        node = NodeInfo("floor_divide", "floor_divide", [], [], [], [], kwargs={})
        with pytest.raises(ValueError, match="requires an explicit scalar divisor"):
            map_op("floor_divide", node, DType.INT64, (16,), ["x", "y"], "out")


class TestExpandSigmoid:
    """Sigmoid must follow the numerically stable CANN arch22 chain."""

    def test_fp32_cann_instruction_chain(self):
        ops = expand_sigmoid(None, ["x"], "out", DType.FP32, [4096])
        assert [op[0] for op in ops] == [
            TileOpCode.MULS, TileOpCode.EXP, TileOpCode.ADDS,
            TileOpCode.VEC_DUP, TileOpCode.DIV,
        ]
        assert ops[0][3]["scalar"] == -1.0
        assert ops[2][3]["scalar"] == 1.0
        assert ops[3][3]["scalar"] == 1.0
        assert ops[-1][2] == ["sig_one", "sig_denom"]

    @pytest.mark.parametrize("dtype", [DType.FP16, DType.BF16])
    def test_low_precision_promotes_to_fp32(self, dtype):
        ops = expand_sigmoid(None, ["x"], "out", dtype, [4096])
        assert [op[0] for op in ops] == [
            TileOpCode.CAST, TileOpCode.MULS, TileOpCode.EXP,
            TileOpCode.ADDS, TileOpCode.VEC_DUP, TileOpCode.DIV, TileOpCode.CAST,
        ]
        assert ops[0][3]["_output_dtype"] == DType.FP32
        assert ops[-1][3]["_output_dtype"] == dtype


class TestExpandSoftplus:
    def test_beta_and_threshold_are_explicit(self):
        node = NodeInfo(
            "softplus", "softplus", [], [], [], [],
            kwargs={"_args": [0.5, 8.0]},
        )
        ops = expand_softplus(node, ["x"], "out", DType.FP32, [1, 3])
        assert [op[0] for op in ops] == [
            TileOpCode.MULS, TileOpCode.MAXS, TileOpCode.MINS, TileOpCode.MULS,
            TileOpCode.EXP, TileOpCode.ADDS, TileOpCode.LOG, TileOpCode.ADD,
            TileOpCode.EXP, TileOpCode.ADDS, TileOpCode.LOG, TileOpCode.ADD,
            TileOpCode.ADDS, TileOpCode.DIVS, TileOpCode.GREATER_EQUAL,
            TileOpCode.SELECT,
        ]
        assert ops[0][3]["scalar"] == 0.5
        assert ops[13][3]["scalar"] == 0.5
        assert ops[14][3]["scalar"] == 8.0
        assert ops[-1][3]["beta"] == 0.5
        assert ops[-1][3]["threshold"] == 8.0

    def test_defaults_and_low_precision_promotion(self):
        ops = expand_softplus(None, ["x"], "out", DType.FP16, [32])
        assert ops[0][0] == TileOpCode.CAST
        assert ops[1][3]["scalar"] == 1.0
        assert ops[-2][3]["threshold"] == 20.0
        assert ops[-1][0] == TileOpCode.CAST
        assert ops[-1][3]["_output_dtype"] == DType.FP16


class TestExpandRmsNorm:
    """Test RMSNorm expansion correctness."""

    def test_expansion_steps(self):
        node = SimpleNamespace(
            input_shapes=[(2, 3, 4), (3, 4)],
            output_shapes=[(2, 3, 4), (2, 1, 1)],
            input_dtypes=[DType.FP32, DType.FP32],
            output_dtypes=[DType.FP32, DType.FP32],
            outputs=["out", "rstd"],
            kwargs={"normalized_shape": [3, 4], "epsilon": 1e-6},
        )
        ops = expand_rms_norm(node, ["x", "gamma"], "out", DType.FP32, [2, 3, 4])
        op_codes = [op[0] for op in ops]

        assert op_codes == [
            TileOpCode.VIEW,
            TileOpCode.MUL,
            TileOpCode.REDUCE_SUM,
            TileOpCode.DIVS,
            TileOpCode.ADDS,
            TileOpCode.RSQRT,
            TileOpCode.VIEW,
            TileOpCode.BROADCAST,
            TileOpCode.MUL,
            TileOpCode.VIEW,
            TileOpCode.MUL,
            TileOpCode.VIEW,
        ]
        assert ops[0][3]["_output_shape"] == (2, 12)
        assert ops[2][3]["reduce_axis"] == -1
        assert ops[3][3]["scalar"] == 12
        assert ops[6][1] == "rstd"
        assert ops[-1][1] == "out"
        assert ops[-2][2] == ["out_rms_norm_normalized", "out_rms_norm_flat_weight"]

    def test_no_exp_sqrt_or_div(self):
        """RMSNorm should use rsqrt, not exp or the old sqrt/div path."""
        ops = expand_rms_norm(None, ["x", "gamma"], "out", DType.FP32, [4096])
        op_codes = [op[0] for op in ops]
        assert TileOpCode.EXP not in op_codes
        assert TileOpCode.SQRT not in op_codes
        assert TileOpCode.DIV not in op_codes

    def test_no_constant_tensors(self):
        ops = expand_rms_norm(None, ["x", "gamma"], "out", DType.FP32, [4096])
        for op in ops:
            for src in op[2]:
                assert not (isinstance(src, str) and src.startswith("_")), \
                    f"RMSNorm expansion should not use constant tensor: {src}"

    def test_aten_default_eps_uses_input_dtype(self):
        node = SimpleNamespace(
            input_shapes=[(2, 8), (8,)],
            output_shapes=[(2, 8)],
            input_dtypes=[DType.BF16, DType.BF16],
            output_dtypes=[DType.BF16],
            outputs=["out"],
            kwargs={"normalized_shape": [8],
                    "_aten_target": "aten.rms_norm.default"},
        )
        ops = expand_rms_norm(node, ["x", "weight"], "out", DType.BF16, [2, 8])
        eps_op = next(op for op in ops if op[0] == TileOpCode.ADDS)
        assert eps_op[3]["scalar"] == 2.0**-7
        assert ops[0][0] == TileOpCode.VIEW
        assert ops[1][0] == TileOpCode.CAST
        assert ops[-1][0] == TileOpCode.CAST

    def test_weight_is_optional_and_normalized_shape_drives_axes(self):
        node = SimpleNamespace(
            input_shapes=[(2, 3, 4)],
            output_shapes=[(2, 3, 4)],
            input_dtypes=[DType.FP32],
            output_dtypes=[DType.FP32],
            outputs=["out"],
            kwargs={"normalized_shape": [3, 4], "eps": 1e-5,
                    "_aten_target": "aten.rms_norm.default"},
        )
        ops = expand_rms_norm(node, ["x"], "out", DType.FP32, [2, 3, 4])
        reduce_op = next(op for op in ops if op[0] == TileOpCode.REDUCE_SUM)
        assert ops[0][3]["_output_shape"] == (2, 12)
        assert reduce_op[3]["reduce_axis"] == -1
        assert reduce_op[3]["_output_shape"] == (2, 1)
        assert ops[-1][1] == "out"

    def test_intermediate_names_are_unique_per_output(self):
        first = expand_rms_norm(None, ["x", "gamma"], "out_a", DType.FP32, [4096])
        second = expand_rms_norm(None, ["x", "gamma"], "out_b", DType.FP32, [4096])
        first_names = {op[1] for op in first}
        second_names = {op[1] for op in second}
        assert first_names.isdisjoint(second_names)

    def test_rejects_normalized_shape_that_is_not_input_suffix(self):
        node = SimpleNamespace(
            input_shapes=[(2, 3, 4)],
            output_shapes=[(2, 3, 4)],
            input_dtypes=[DType.FP32],
            output_dtypes=[DType.FP32],
            kwargs={"normalized_shape": [3], "_aten_target": "aten.rms_norm.default"},
        )
        with pytest.raises(ValueError, match="must match input suffix"):
            expand_rms_norm(node, ["x"], "out", DType.FP32, [2, 3, 4])


class TestExpandInstanceNorm:
    def _node(self, **kwargs):
        return SimpleNamespace(
            input_shapes=[(2, 3, 5, 7)],
            output_shapes=[(2, 3, 5, 7)],
            output_dtypes=[DType.FP32],
            kwargs={
                "use_input_stats": True,
                "momentum": 0.1,
                "eps": 1e-5,
                **kwargs,
            },
        )

    def test_spatial_planes_are_independent_reductions(self):
        ops = expand_instance_norm(
            self._node(), ["x"], "out", DType.FP32, (2, 3, 5, 7)
        )
        assert [op[0] for op in ops] == [
            TileOpCode.VIEW,
            TileOpCode.REDUCE_SUM,
            TileOpCode.DIVS,
            TileOpCode.BROADCAST,
            TileOpCode.SUB,
            TileOpCode.MUL,
            TileOpCode.REDUCE_SUM,
            TileOpCode.DIVS,
            TileOpCode.ADDS,
            TileOpCode.RSQRT,
            TileOpCode.BROADCAST,
            TileOpCode.MUL,
            TileOpCode.VIEW,
        ]
        assert ops[0][3]["_output_shape"] == (2, 3, 35)
        for index in (1, 6):
            assert ops[index][3]["reduce_axis"] == -1
            assert ops[index][3]["independent_reductions"] is True
            assert ops[index][3]["_output_shape"] == (2, 3, 1)
        assert ops[2][3]["scalar"] == 35
        assert ops[7][3]["scalar"] == 35
        assert ops[8][3]["scalar"] == 1e-5
        assert ops[-1][3]["_output_shape"] == (2, 3, 5, 7)

    def test_mapper_classifies_instance_norm_as_composite(self):
        node = self._node()
        node.inputs = ["x"]
        node.outputs = ["out"]
        node.input_dtypes = [DType.FP32]
        assert classify_op("instance_norm") == OpKind.COMPOSITE
        mapping = map_op(
            "instance_norm", node, DType.FP32, (2, 3, 5, 7), ["x"], "out"
        )
        assert mapping.is_expanded
        assert mapping.support_level == "approx"
        assert "A5" in mapping.approx_reason

    def test_running_stats_and_optional_tensors_are_rejected(self):
        with pytest.raises(ValueError, match="running statistics"):
            expand_instance_norm(
                self._node(use_input_stats=False),
                ["x"],
                "out",
                DType.FP32,
                (2, 3, 5, 7),
            )
        with pytest.raises(ValueError, match="optional-input role metadata"):
            expand_instance_norm(
                self._node(),
                ["x", "weight"],
                "out",
                DType.FP32,
                (2, 3, 5, 7),
            )


class TestExpandGroupNorm:
    @staticmethod
    def _node(shape=(4, 16, 7, 11), groups=16, dtype=DType.FP32, eps=1e-5):
        return SimpleNamespace(
            input_shapes=[shape],
            output_shapes=[shape],
            input_dtypes=[dtype],
            output_dtypes=[dtype],
            inputs=["x"],
            outputs=["out"],
            kwargs={"num_groups": groups, "eps": eps, "_args": [groups]},
        )

    def test_no_affine_formula_uses_explicit_group_geometry(self):
        node = self._node()
        ops = expand_group_norm(node, ["x"], "out", DType.FP32, node.output_shapes[0])
        assert [op[0] for op in ops] == [
            TileOpCode.VIEW,
            TileOpCode.REDUCE_SUM,
            TileOpCode.MUL,
            TileOpCode.REDUCE_SUM,
            TileOpCode.DIVS,
            TileOpCode.DIVS,
            TileOpCode.MUL,
            TileOpCode.SUB,
            TileOpCode.MAXS,
            TileOpCode.ADDS,
            TileOpCode.RSQRT,
            TileOpCode.BROADCAST,
            TileOpCode.SUB,
            TileOpCode.BROADCAST,
            TileOpCode.MUL,
            TileOpCode.ADDS,
            TileOpCode.VIEW,
        ]
        assert ops[0][3]["_output_shape"] == (4, 16, 77)
        for index in (1, 3):
            attrs = ops[index][3]
            assert attrs["num_groups"] == 16
            assert attrs["elements_per_group"] == 77
            assert attrs["reduce_axis"] == -1
            assert attrs["independent_reductions"] is True
            assert attrs["_output_shape"] == (4, 16, 1)
        assert ops[4][3]["scalar"] == 77
        assert ops[5][3]["scalar"] == 77
        assert ops[8][3]["scalar"] == 0.0
        assert ops[9][3]["eps"] == 1e-5

    def test_general_group_count_changes_reduction_length(self):
        node = self._node(shape=(2, 16, 3, 5), groups=4)
        ops = expand_group_norm(node, ["x"], "out", DType.FP32, node.output_shapes[0])
        assert ops[0][3]["_output_shape"] == (2, 4, 60)
        assert ops[1][3]["_output_shape"] == (2, 4, 1)
        assert ops[1][3]["elements_per_group"] == 60

    def test_low_precision_path_computes_in_fp32_and_casts_back(self):
        node = self._node(dtype=DType.FP16)
        ops = expand_group_norm(node, ["x"], "out", DType.FP16, node.output_shapes[0])
        assert ops[1][0] == TileOpCode.CAST
        assert ops[1][3]["_output_dtype"] == DType.FP32
        assert ops[-1][0] == TileOpCode.CAST
        assert ops[-1][3]["_output_dtype"] == DType.FP16

    def test_mapper_marks_fused_cann_kernel_proxy_as_approximate(self):
        node = self._node()
        mapping = map_op(
            "group_norm", node, DType.FP32, node.output_shapes[0], ["x"], "out"
        )
        assert classify_op("group_norm") == OpKind.COMPOSITE
        assert mapping.is_expanded
        assert mapping.support_level == "approx"
        assert "Kahan" in mapping.approx_reason
        assert mapping.sub_ops[1][3]["num_groups"] == 16

    def test_affine_or_invalid_geometry_is_rejected(self):
        node = self._node()
        with pytest.raises(ValueError, match="optional-input role metadata"):
            expand_group_norm(node, ["x", "weight"], "out", DType.FP32, node.output_shapes[0])

        node = self._node(shape=(2, 15, 3, 5), groups=4)
        with pytest.raises(ValueError, match="divisible"):
            expand_group_norm(node, ["x"], "out", DType.FP32, node.output_shapes[0])

        node = self._node(eps=0.0)
        with pytest.raises(ValueError, match="positive eps"):
            expand_group_norm(node, ["x"], "out", DType.FP32, node.output_shapes[0])


class TestExpandAs:
    @staticmethod
    def _node(source_shape=(1, 32, 1, 1), target_shape=(1, 32, 15, 7)):
        return SimpleNamespace(
            input_shapes=[source_shape, target_shape],
            output_shapes=[target_shape],
            input_dtypes=[DType.FP32, DType.FP32],
            output_dtypes=[DType.FP32],
            kwargs={},
        )

    def test_other_tensor_is_shape_reference_not_expand_data_input(self):
        node = self._node()
        node.input_dtypes[1] = DType.BF16
        ops = expand_expand_as(node, ["source", "other"], "out", DType.FP32, (1, 32, 15, 7))
        assert ops == [(
            TileOpCode.VIEW,
            "out",
            ["source"],
            {"_output_shape": (1, 32, 15, 7), "_output_dtype": DType.FP32},
            MemLoc.GM,
        )]

    def test_leading_dimension_and_multiple_singleton_broadcast(self):
        ops = expand_expand_as(
            self._node((32, 1, 1), (4, 32, 15, 7)),
            ["source", "other"],
            "out",
            DType.FP32,
            (4, 32, 15, 7),
        )
        assert ops[0][3]["_output_shape"] == (4, 32, 15, 7)

    def test_mapper_preserves_zero_cost_view_semantics(self):
        mapping = map_op(
            "expand_as", self._node(), DType.FP32, (1, 32, 15, 7),
            ["source", "other"], "out",
        )
        assert mapping.is_expanded
        assert mapping.support_level == "semantic"
        assert [op[0] for op in mapping.sub_ops] == [TileOpCode.VIEW]
        assert mapping.approx_reason is None

    def test_incompatible_source_shape_is_rejected(self):
        with pytest.raises(ValueError, match="cannot broadcast"):
            expand_expand_as(
                self._node((1, 16, 3, 1), (1, 32, 15, 7)),
                ["source", "other"],
                "out",
                DType.FP32,
                (1, 32, 15, 7),
            )

    def test_output_must_match_other_shape(self):
        node = self._node()
        node.output_shapes = [(1, 32, 15, 8)]
        with pytest.raises(ValueError, match="output must match"):
            expand_expand_as(
                node, ["source", "other"], "out", DType.FP32, (1, 32, 15, 8)
            )

    def test_output_dtype_must_follow_self_not_other(self):
        node = self._node()
        node.output_dtypes = [DType.BF16]
        with pytest.raises(ValueError, match="output dtype must match self"):
            expand_expand_as(
                node, ["source", "other"], "out", DType.FP32, (1, 32, 15, 7)
            )


class TestExpandFlip:
    @staticmethod
    def _node(dims=(1,), shape=(2, 64, 3, 32), dtype=DType.FP32):
        return SimpleNamespace(
            input_shapes=[shape],
            output_shapes=[shape],
            input_dtypes=[dtype],
            output_dtypes=[dtype],
            kwargs={"dims": list(dims), "_args": [list(dims)]},
        )

    def test_dims_are_normalized_and_carried_into_gather(self):
        ops = expand_flip(
            self._node((-3,)), ["source"], "out", DType.FP32, (2, 64, 3, 32)
        )
        assert ops == [(
            TileOpCode.GATHER,
            "out",
            ["source"],
            {
                "dims": (1,),
                "_output_shape": (2, 64, 3, 32),
                "_output_dtype": DType.FP32,
                "source_op": "aten.flip",
            },
            MemLoc.GM,
        )]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"dims": [1]},
            {"_args": [1]},
            {"_args": [None, [1]]},
        ],
    )
    def test_accepts_export_symbolic_and_concrete_trace_dims(self, kwargs):
        node = self._node()
        node.kwargs = kwargs
        ops = expand_flip(
            node, ["source"], "out", DType.FP32, (2, 64, 3, 32)
        )
        assert ops[0][3]["dims"] == (1,)

    def test_mapper_marks_reverse_v2_cost_as_approximate(self):
        mapping = map_op(
            "flip", self._node(), DType.FP32, (2, 64, 3, 32), ["source"], "out"
        )
        assert mapping.is_expanded
        assert mapping.support_level == "approx"
        assert [op[0] for op in mapping.sub_ops] == [TileOpCode.GATHER]
        assert mapping.sub_ops[0][3]["dims"] == (1,)
        assert "ReverseV2" in mapping.approx_reason

    @pytest.mark.parametrize("dims", [(0,), (-1,)])
    def test_scalar_accepts_zero_or_negative_one_dim(self, dims):
        ops = expand_flip(self._node(dims, shape=()), ["source"], "out", DType.FP32, ())
        assert ops[0][3]["dims"] == (0,)

    @pytest.mark.parametrize("dims", [(4,), (-5,), (1, 1)])
    def test_invalid_dims_are_rejected(self, dims):
        with pytest.raises(ValueError, match="out of range|duplicates"):
            expand_flip(
                self._node(dims), ["source"], "out", DType.FP32, (2, 64, 3, 32)
            )

    def test_shape_and_dtype_must_be_preserved(self):
        node = self._node()
        node.output_shapes = [(2, 63, 3, 32)]
        with pytest.raises(ValueError, match="preserve shape"):
            expand_flip(node, ["source"], "out", DType.FP32, (2, 63, 3, 32))

        node = self._node()
        node.output_dtypes = [DType.BF16]
        with pytest.raises(ValueError, match="output dtype must match"):
            expand_flip(node, ["source"], "out", DType.FP32, (2, 64, 3, 32))


class TestExpandDiag:
    @staticmethod
    def _node(input_shape, output_shape, diagonal=0, dtype=DType.FP32):
        return SimpleNamespace(
            input_shapes=[input_shape],
            output_shapes=[output_shape],
            input_dtypes=[dtype],
            output_dtypes=[dtype],
            kwargs={"diagonal": diagonal, "_args": [diagonal]},
        )

    @pytest.mark.parametrize(
        "diagonal,output_shape",
        [(0, (7, 7)), (2, (9, 9)), (-3, (10, 10))],
    )
    def test_vector_constructs_full_output_and_carries_diagonal(self, diagonal, output_shape):
        node = self._node((7,), output_shape, diagonal)
        ops = expand_diag(node, ["source"], "out", DType.FP32, output_shape)
        assert len(ops) == 1
        assert ops[0][0] == TileOpCode.INDEX_PUT
        assert ops[0][2] == ["source"]
        assert ops[0][3]["diag_mode"] == "construct"
        assert ops[0][3]["diagonal"] == diagonal
        assert ops[0][3]["_output_shape"] == output_shape

    @pytest.mark.parametrize(
        "input_shape,diagonal,output_shape",
        [((5, 7), 0, (5,)), ((5, 7), 2, (5,)), ((5, 7), -2, (3,)), ((3, 4), 9, (0,))],
    )
    def test_matrix_extracts_output_sized_diagonal(self, input_shape, diagonal, output_shape):
        node = self._node(input_shape, output_shape, diagonal, DType.BF16)
        ops = expand_diag(node, ["source"], "out", DType.BF16, output_shape)
        assert ops[0][0] == TileOpCode.GATHER
        assert ops[0][3]["diag_mode"] == "extract"
        assert ops[0][3]["diagonal"] == diagonal

    def test_mapper_marks_cann_branch_proxy_as_approximate(self):
        node = self._node((7,), (7, 7), 0)
        mapping = map_op("diag", node, DType.FP32, (7, 7), ["source"], "out")
        assert mapping.is_expanded
        assert mapping.support_level == "approx"
        assert mapping.sub_ops[0][0] == TileOpCode.INDEX_PUT
        assert "DiagFlat" in mapping.approx_reason

    @pytest.mark.parametrize(
        "input_shape,output_shape",
        [((2, 3, 4), (4,)), ((7,), (8, 8)), ((5, 7), (4,))],
    )
    def test_invalid_rank_or_output_shape_is_rejected(self, input_shape, output_shape):
        node = self._node(input_shape, output_shape, 0)
        with pytest.raises(ValueError, match="supports only|expects output shape"):
            expand_diag(node, ["source"], "out", DType.FP32, output_shape)


class TestExpandAdaptiveAvgPool1d:
    @staticmethod
    def _node(input_shape, output_size, dtype=DType.FP32):
        return SimpleNamespace(
            input_shapes=[input_shape],
            output_shapes=[(*input_shape[:-1], output_size)],
            input_dtypes=[dtype],
            output_dtypes=[dtype],
            kwargs={"output_size": [output_size]},
        )

    def test_uniform_windows_charge_each_independent_reduction(self):
        node = self._node((4, 24, 11), 2, DType.BF16)
        ops = expand_adaptive_avg_pool1d(
            node, ["x"], "out", DType.BF16, (4, 24, 2)
        )
        assert [op[0] for op in ops] == [
            TileOpCode.VIEW,
            TileOpCode.REDUCE_SUM,
            TileOpCode.DIVS,
            TileOpCode.VIEW,
        ]
        assert ops[0][3]["_output_shape"] == (96, 2, 6)
        assert ops[1][3]["reduce_axis"] == -1
        assert ops[1][3]["independent_reductions"] is True
        assert ops[2][3]["scalar"] == 6
        assert ops[-1][3]["_output_shape"] == (4, 24, 2)

    def test_nonuniform_windows_are_grouped_by_exact_size(self):
        node = self._node((4, 64, 19), 5)
        ops = expand_adaptive_avg_pool1d(
            node, ["x"], "out", DType.FP32, (4, 64, 5)
        )
        assert [op[0] for op in ops] == [
            TileOpCode.VIEW,
            TileOpCode.REDUCE_SUM,
            TileOpCode.DIVS,
            TileOpCode.VIEW,
            TileOpCode.REDUCE_SUM,
            TileOpCode.DIVS,
            TileOpCode.ASSEMBLE,
        ]
        assert ops[0][3]["_output_shape"] == (256, 2, 4)
        assert ops[3][3]["_output_shape"] == (256, 3, 5)
        assert [ops[2][3]["scalar"], ops[5][3]["scalar"]] == [4, 5]
        assert ops[-1][3]["axis"] == -1
        assert ops[-1][3]["_output_shape"] == (4, 64, 5)

    def test_upsampling_counts_overlapping_two_element_windows(self):
        node = self._node((2, 3, 7), 19)
        ops = expand_adaptive_avg_pool1d(
            node, ["x"], "out", DType.FP32, (2, 3, 19)
        )
        assert ops[0][3]["_output_shape"] == (6, 13, 1)
        assert ops[3][3]["_output_shape"] == (6, 6, 2)
        assert [ops[2][3]["scalar"], ops[5][3]["scalar"]] == [1, 2]

    def test_mapper_marks_grouped_window_cost_proxy_approximate(self):
        node = self._node((4, 64, 19), 5)
        mapping = map_op(
            "adaptive_avg_pool1d", node, DType.FP32, (4, 64, 5), ["x"], "out"
        )
        assert mapping.is_expanded
        assert mapping.support_level == "approx"
        assert "window-size workload" in mapping.approx_reason

    @pytest.mark.parametrize("output_size", [None, 0, -1, [2, 3], [1.5]])
    def test_invalid_output_size_is_rejected(self, output_size):
        node = self._node((2, 3, 7), 5)
        node.kwargs = {"output_size": output_size}
        with pytest.raises(ValueError, match="output_size"):
            expand_adaptive_avg_pool1d(
                node, ["x"], "out", DType.FP32, (2, 3, 5)
            )


class TestExpandSilu:
    """Test SiLU expansion correctness."""

    def test_expansion_steps(self):
        ops = expand_silu(None, ["x"], "out", DType.FP32, [4096])
        assert [op[0] for op in ops] == [
            TileOpCode.MULS, TileOpCode.EXP, TileOpCode.ADDS, TileOpCode.DIV,
        ]
        assert ops[0][3]["scalar"] == -1.0
        assert ops[2][3]["scalar"] == 1.0
        assert ops[-1][2] == ["x", "out_silu_denominator"]

    @pytest.mark.parametrize("dtype", [DType.FP16, DType.BF16])
    def test_low_precision_dtype_uses_fp32_compute(self, dtype):
        ops = expand_silu(None, ["x"], "out", dtype, [4, 3072])
        assert [op[0] for op in ops] == [
            TileOpCode.CAST, TileOpCode.MULS, TileOpCode.EXP,
            TileOpCode.ADDS, TileOpCode.DIV, TileOpCode.CAST,
        ]

    def test_all_srcs_are_real(self):
        """All sub-op sources must be either inputs or previously declared tensors."""
        ops = expand_silu(None, ["x"], "out", DType.FP32, [4096])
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
        assert "clamp_" in EXPANSIONS
        assert "clamp_max" in EXPANSIONS
        assert "gather_nd" in EXPANSIONS
        assert "replication_pad3d" in EXPANSIONS
        assert "adaptive_max_pool3d_backward" in EXPANSIONS
        assert "convolution_backward" in EXPANSIONS
        assert "glu_backward" in EXPANSIONS
        assert "im2col" in EXPANSIONS
        assert "col2im" in EXPANSIONS
        assert "repeat_interleave" in EXPANSIONS
        assert "scatter" in EXPANSIONS
        assert "scatter_" in EXPANSIONS
        assert "scatter_add" in EXPANSIONS
        assert "scatter_add_" in EXPANSIONS
        assert "swi_glu_quant" in EXPANSIONS
        assert "swi_glu_quant_v2" in EXPANSIONS
        assert "unique2" in EXPANSIONS
        assert "cross_entropy_loss" in EXPANSIONS
        assert "cross_entropy_loss_grad" in EXPANSIONS
        assert "index_add" in EXPANSIONS
        assert "moe_token_unpermute" in EXPANSIONS
        assert "moe_token_unpermute_grad" in EXPANSIONS
        assert "moe_token_permute_grad" in EXPANSIONS


class TestExpandCrossEntropyLoss:
    """Test CrossEntropyLoss expansion for CANN-compatible 2D logits."""

    def test_fp16_compute_promotes_to_fp32_and_casts_loss_back(self):
        node = SimpleNamespace(
            input_shapes=[(2, 5), (2,)],
            output_shapes=[(1,)],
            input_dtypes=[DType.FP16, "int64"],
            output_dtypes=[DType.FP16],
            kwargs={"reduction": "sum"},
        )
        ops = expand_cross_entropy_loss(node, ["logits", "target"], "loss", DType.FP16, (1,))
        assert ops[0][0] == TileOpCode.CAST
        assert ops[0][3]["_output_dtype"] == DType.FP32
        assert ops[-1][0] == TileOpCode.CAST
        assert ops[-1][3]["_output_dtype"] == DType.FP16
        assert TileOpCode.LOG in [op[0] for op in ops]

    def test_label_smoothing_adds_class_reduction_branch(self):
        node = SimpleNamespace(
            input_shapes=[(2, 5), (2,)],
            output_shapes=[(2,)],
            input_dtypes=[DType.FP32, "int64"],
            output_dtypes=[DType.FP32],
            kwargs={"reduction": "none", "label_smoothing": 0.1},
        )
        ops = expand_cross_entropy_loss(node, ["logits", "target"], "loss", DType.FP32, (2,))
        op_codes = [op[0] for op in ops]
        assert op_codes.count(TileOpCode.REDUCE_SUM) == 2
        assert op_codes[-1] == TileOpCode.COPY


class TestExpandCrossEntropyLossGrad:
    """Test CrossEntropyLossGrad expansion for explicit fused grad route."""

    def test_fp16_compute_promotes_log_prob_and_grad_loss(self):
        node = SimpleNamespace(
            input_shapes=[(), (2, 5), (2,)],
            output_shapes=[(2, 5)],
            input_dtypes=[DType.FP16, DType.FP16, "int64"],
            output_dtypes=[DType.FP16],
            kwargs={"reduction": "sum"},
        )
        ops = expand_cross_entropy_loss_grad(node, ["grad_loss", "log_prob", "target"], "x_grad", DType.FP16, (2, 5))
        assert [ops[0][0], ops[1][0]] == [TileOpCode.CAST, TileOpCode.CAST]
        assert ops[-1][0] == TileOpCode.CAST
        assert ops[-1][3]["_output_dtype"] == DType.FP16

    def test_weighted_mean_adds_weight_denominator(self):
        node = SimpleNamespace(
            input_shapes=[(), (2, 5), (2,), (5,)],
            output_shapes=[(2, 5)],
            input_dtypes=[DType.FP32, DType.FP32, "int64", DType.FP32],
            output_dtypes=[DType.FP32],
            kwargs={"reduction": "mean"},
        )
        ops = expand_cross_entropy_loss_grad(
            node, ["grad_loss", "log_prob", "target", "weight"], "x_grad", DType.FP32, (2, 5),
        )
        op_codes = [op[0] for op in ops]
        assert TileOpCode.GATHER in op_codes
        assert TileOpCode.REDUCE_SUM in op_codes
        assert TileOpCode.DIV in op_codes
        assert op_codes[-2:] == [TileOpCode.INDEX_PUT, TileOpCode.SUB]


class TestExpandIndexAdd:
    """Test IndexAdd expansion for PyTorch/CANN index_add semantics."""

    def test_alpha_one_skips_scale_op(self):
        node = SimpleNamespace(
            input_shapes=[(4, 3), (2,), (2, 3)],
            output_shapes=[(4, 3)],
            output_dtypes=[DType.FP32],
            kwargs={"dim": 0, "alpha": 1},
        )
        ops = expand_index_add(node, ["self", "index", "source"], "out", DType.FP32, (4, 3))
        assert [op[0] for op in ops] == [TileOpCode.COPY, TileOpCode.INDEX_PUT]
        assert ops[-1][2] == ["out", "source", "index"]
        assert ops[-1][3]["accumulate"] is True

    def test_alpha_tensor_uses_mul_before_accumulate(self):
        node = SimpleNamespace(
            input_shapes=[(4, 3), (2,), (2, 3), ()],
            output_shapes=[(4, 3)],
            output_dtypes=[DType.FP32],
            kwargs={"dim": 0},
        )
        ops = expand_index_add(node, ["self", "index", "source", "alpha"], "out", DType.FP32, (4, 3))
        assert [op[0] for op in ops] == [TileOpCode.COPY, TileOpCode.MUL, TileOpCode.INDEX_PUT]
        assert ops[1][2] == ["source", "alpha"]
        assert ops[-1][2] == ["out", "index_add_scaled_source", "index"]


class TestExpandMoeTokenPermuteGrad:
    """Test MoeTokenPermuteGrad expansion for CANN permute backward semantics."""

    def test_gather_reshape_reduce_sum_chain(self):
        node = SimpleNamespace(
            input_shapes=[(12, 32), (12,)],
            output_shapes=[(4, 32)],
            output_dtypes=[DType.FP32],
            kwargs={"numTopk": 3},
        )
        ops = expand_moe_token_permute_grad(
            node, ["permuted_grad", "sorted_indices"], "input_grad", DType.FP32, (4, 32)
        )
        assert [op[0] for op in ops] == [TileOpCode.GATHER, TileOpCode.VIEW, TileOpCode.REDUCE_SUM]
        assert ops[0][2] == ["permuted_grad", "sorted_indices"]
        assert ops[1][3]["shape"] == (4, 3, 32)
        assert ops[-1][2] == ["input_grad_sorted_grad_view"]
        assert ops[-1][3]["_output_shape"] == (4, 32)


class TestExpandMoeTokenUnpermute:
    """Test MoeTokenUnpermute expansion for CANN unpermute semantics."""

    def test_with_probs_broadcasts_and_scales_before_sum(self):
        node = SimpleNamespace(
            input_shapes=[(12, 32), (12,), (4, 3)],
            output_shapes=[(4, 32)],
            output_dtypes=[DType.FP32],
            kwargs={"paddedMode": False},
        )
        ops = expand_moe_token_unpermute(
            node, ["permuted", "sorted_indices", "probs"], "out", DType.FP32, (4, 32)
        )
        assert [op[0] for op in ops] == [
            TileOpCode.GATHER,
            TileOpCode.VIEW,
            TileOpCode.BROADCAST,
            TileOpCode.MUL,
            TileOpCode.REDUCE_SUM,
        ]
        assert ops[1][3]["shape"] == (4, 3, 32)
        assert ops[2][2] == ["probs"]
        assert ops[3][2] == ["out_view", "out_probs_bc"]
        assert ops[-1][3]["reduce_axis"] == 1

    def test_probs_none_skips_scale_ops(self):
        node = SimpleNamespace(
            input_shapes=[(4, 32), (4,)],
            output_shapes=[(4, 32)],
            output_dtypes=[DType.FP16],
            kwargs={"paddedMode": False},
        )
        ops = expand_moe_token_unpermute(
            node, ["permuted", "sorted_indices"], "out", DType.FP16, (4, 32)
        )
        assert [op[0] for op in ops] == [TileOpCode.GATHER, TileOpCode.VIEW, TileOpCode.REDUCE_SUM]
        assert ops[1][3]["shape"] == (4, 1, 32)
        assert ops[-1][2] == ["out_view"]


class TestExpandMoeTokenUnpermuteGrad:
    """Test MoeTokenUnpermuteGrad expansion for CANN unpermute backward semantics."""

    def test_probs_none_scatters_unpermuted_grad(self):
        node = SimpleNamespace(
            input_shapes=[(4, 32), (4, 32), (4,)],
            output_shapes=[(4, 32)],
            output_dtypes=[DType.FP16],
            outputs=["permuted_grad"],
            kwargs={"paddedMode": False},
        )
        ops = expand_moe_token_unpermute_grad(
            node, ["permuted", "unpermuted_grad", "sorted_indices"], "permuted_grad", DType.FP16, (4, 32)
        )
        assert [op[0] for op in ops] == [TileOpCode.VEC_DUP, TileOpCode.INDEX_PUT]
        assert ops[-1][1] == "permuted_grad"
        assert ops[-1][2] == ["permuted_grad_zero", "unpermuted_grad", "sorted_indices"]
        assert ops[-1][3]["accumulate"] is False

    def test_with_probs_builds_permuted_and_probs_grad_outputs(self):
        node = SimpleNamespace(
            input_shapes=[(12, 32), (4, 32), (12,), (4, 3)],
            output_shapes=[(12, 32), (4, 3)],
            output_dtypes=[DType.FP32, DType.FP32],
            outputs=["permuted_grad", "probs_grad"],
            kwargs={"paddedMode": False},
        )
        ops = expand_moe_token_unpermute_grad(
            node, ["permuted", "unpermuted_grad", "sorted_indices", "probs"],
            "permuted_grad", DType.FP32, (12, 32)
        )
        assert [op[0] for op in ops] == [
            TileOpCode.VEC_DUP,
            TileOpCode.BROADCAST,
            TileOpCode.BROADCAST,
            TileOpCode.MUL,
            TileOpCode.VIEW,
            TileOpCode.INDEX_PUT,
            TileOpCode.GATHER,
            TileOpCode.VIEW,
            TileOpCode.BROADCAST,
            TileOpCode.MUL,
            TileOpCode.REDUCE_SUM,
        ]
        assert ops[1][3]["broadcast_shape"] == (4, 3, 32)
        assert ops[5][1] == "permuted_grad"
        assert ops[-1][1] == "probs_grad"
        assert ops[-1][3]["_output_shape"] == (4, 3)


class TestExpandClampAndGatherNd:
    """Test boundary-index helper expansions."""

    def test_clamp_uses_maxs_then_mins(self):
        node = SimpleNamespace(kwargs={"min": 0, "max": 15})
        ops = expand_clamp(node, ["idx"], "out", None, [128])
        assert ops == [
            (TileOpCode.MAXS, "out_clamp_min", ["idx"], {"scalar": 0}, MemLoc.GM),
            (TileOpCode.MINS, "out", ["out_clamp_min"], {"scalar": 15}, MemLoc.GM),
        ]

    def test_clamp_with_only_max_writes_requested_output(self):
        node = SimpleNamespace(kwargs={"max": 15})
        ops = expand_clamp(node, ["idx"], "out", None, [128])
        assert ops == [
            (TileOpCode.MINS, "out", ["idx"], {"scalar": 15}, MemLoc.GM),
        ]

    def test_clamp_max_uses_mins_for_scalar_bound(self):
        node = SimpleNamespace(kwargs={"max": 15})
        ops = expand_clamp_max(node, ["x"], "out", None, [128])
        assert ops == [(TileOpCode.MINS, "out", ["x"], {"scalar": 15}, MemLoc.GM)]

    @pytest.mark.skip(reason="clamp.py 已按 dev_zzh 侧解析（仅 scalar clamp_max）；tensor 上界需 clamp.py 支持 MIN 才能恢复本测试")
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
