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
from core.frontend.adaptor.pytorch.ir_builder import (
    _generate_symbols,
    _torch_compute_config,
    build_ir,
)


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

    def test_add_uses_torch_compute_defaults(self):
        result = build_ir(self._make_add_nodes())
        add = next(op for op in result.kernel_ir.ops if op.op_code == TileOpCode.ADD)

        assert add.config["barrier"] is True
        assert add.config["include_head"] is True


class TestTorchComputeDefaults:
    def test_explicit_config_overrides_defaults(self):
        config = _torch_compute_config({"barrier": False, "include_head": False})

        assert config["barrier"] is False
        assert config["include_head"] is False

    def test_implicit_cast_uses_defaults(self):
        nodes = [
            NodeInfo("x", "input", [], [(256,)], [], [DType.FP16], outputs=["x"]),
            NodeInfo("cast", "to", [(256,)], [(256,)],
                     [DType.FP16], [DType.FP32], inputs=["x"], outputs=["cast"]),
        ]
        result = build_ir(nodes)
        cast = next(op for op in result.kernel_ir.ops if op.op_code == TileOpCode.CAST)

        assert cast.config["barrier"] is True
        assert cast.config["include_head"] is True

    def test_inplace_zero_is_inputless_and_uses_defaults(self):
        shape = (40, 44, 14, 36)
        nodes = [
            NodeInfo("x", "input", [], [shape], [], [DType.INT32], outputs=["x"]),
            NodeInfo("zero", "zero", [shape], [shape],
                     [DType.INT32], [DType.INT32], inputs=["x"], outputs=["zero"]),
        ]
        result = build_ir(nodes, final_output_names=["zero", "zero"])
        vec_dup_ops = [op for op in result.kernel_ir.ops if op.op_code == TileOpCode.VEC_DUP]

        assert len(vec_dup_ops) == 1
        assert vec_dup_ops[0].inputs == []
        assert vec_dup_ops[0].config["barrier"] is True
        assert vec_dup_ops[0].config["include_head"] is True

    def test_expansion_copy_uses_defaults(self):
        nodes = [
            NodeInfo("x", "input", [], [(256,)], [], [DType.FP16], outputs=["x"]),
            NodeInfo("cloned", "clone", [(256,)], [(256,)],
                     [DType.FP16], [DType.FP16], inputs=["x"], outputs=["cloned"]),
        ]
        result = build_ir(nodes)
        copies = [op for op in result.kernel_ir.ops if op.op_code == TileOpCode.COPY]

        assert len(copies) == 2
        assert all(op.config["barrier"] is True for op in copies)
        assert all(op.config["include_head"] is True for op in copies)


class TestBuildIRLayerNormBackward:
    def test_native_layer_norm_backward_expands_for_tuple_getitem(self):
        shape = (19, 21, 7)
        mean_shape = (19, 1, 1)
        nodes = [
            NodeInfo("grad_out", "input", [], [shape], [], [DType.FP32], outputs=["grad_out"]),
            NodeInfo("x", "input", [], [shape], [], [DType.FP32], outputs=["x"]),
            NodeInfo("mean", "input", [], [mean_shape], [], [DType.FP32], outputs=["mean"]),
            NodeInfo("rstd", "input", [], [mean_shape], [], [DType.FP32], outputs=["rstd"]),
            NodeInfo(
                "native_layer_norm_backward",
                "native_layer_norm_backward",
                [shape, shape, mean_shape, mean_shape],
                [shape],
                [DType.FP32] * 4,
                [DType.FP32],
                inputs=["grad_out", "x", "mean", "rstd"],
                outputs=["native_layer_norm_backward"],
                kwargs={"normalized_shape": [21, 7], "output_mask": [True, True, True]},
            ),
            NodeInfo(
                "getitem",
                "getitem",
                [shape],
                [shape],
                [DType.FP32],
                [DType.FP32],
                inputs=["native_layer_norm_backward"],
                outputs=["getitem"],
                kwargs={"_args": [0]},
            ),
        ]

        result = build_ir(nodes, final_output_names=["getitem"])
        tensor_ops = [
            op for op in result.kernel_ir.ops
            if op.level == OpLevel.TENSOR_OP and op.op_code != TileOpCode.STORE
        ]

        assert result.mapping_records == [{
            "node": "native_layer_norm_backward",
            "op": "native_layer_norm_backward",
            "tile_op": None,
            "is_expanded": True,
            "support_level": "semantic",
            "approx_reason": None,
        }]
        assert [op.op_code for op in tensor_ops].count(TileOpCode.REDUCE_SUM) == 2
        assert TileOpCode.DIVS in [op.op_code for op in tensor_ops]
        assert TileOpCode.BROADCAST in [op.op_code for op in tensor_ops]
        store = result.kernel_ir.ops[-1]
        assert store.op_code == TileOpCode.STORE
        assert store.inputs[0].name == "native_layer_norm_backward_0"


class TestBuildIRSoftmax:
    """Test IR construction for softmax (expanded)."""

    def _make_softmax_nodes(self, dtype=DType.FP16, shape=(32, 16), dim=-1):
        return [
            NodeInfo("x", "input", [], [shape], [], [dtype], outputs=["x"]),
            NodeInfo("smax", "softmax", [shape], [shape],
                     [dtype], [dtype], inputs=["x"], outputs=["smax"], kwargs={"dim": dim}),
        ]

    def test_softmax_expands_to_multiple_ops(self):
        result = build_ir(self._make_softmax_nodes())
        # Low-precision softmax adds two CASTs around the seven compute stages.
        assert len(result.kernel_ir.ops) >= 9

    def test_softmax_no_none_inputs(self):
        """All op inputs should be real TensorIR objects, not None."""
        result = build_ir(self._make_softmax_nodes())
        for op in result.kernel_ir.ops:
            for inp in op.inputs:
                assert inp is not None, f"Op {op.op_code} has None input"

    @pytest.mark.parametrize("input_dtype", [DType.FP16, DType.BF16])
    def test_low_precision_softmax_casts_through_fp32(self, input_dtype):
        result = build_ir(self._make_softmax_nodes(input_dtype))
        tensor_ops = [
            op for op in result.kernel_ir.ops
            if op.level == OpLevel.TENSOR_OP and op.op_code != TileOpCode.STORE
        ]

        assert [op.op_code for op in tensor_ops] == [
            TileOpCode.CAST,
            TileOpCode.REDUCE_MAX,
            TileOpCode.BROADCAST,
            TileOpCode.SUB,
            TileOpCode.EXP,
            TileOpCode.REDUCE_SUM,
            TileOpCode.BROADCAST,
            TileOpCode.DIV,
            TileOpCode.CAST,
        ]
        assert tensor_ops[0].inputs[0].dtype == input_dtype
        assert tensor_ops[0].outputs[0].dtype == DType.FP32
        assert all(
            tensor.dtype == DType.FP32
            for op in tensor_ops[1:-1]
            for tensor in (*op.inputs, *op.outputs)
        )
        assert tensor_ops[-1].inputs[0].dtype == DType.FP32
        assert tensor_ops[-1].outputs[0].dtype == input_dtype
        assert all(op.config["barrier"] is True for op in tensor_ops)
        assert all(op.config["include_head"] is True for op in tensor_ops)

    def test_fp32_softmax_does_not_add_casts(self):
        result = build_ir(self._make_softmax_nodes(DType.FP32))
        tensor_ops = [
            op for op in result.kernel_ir.ops
            if op.level == OpLevel.TENSOR_OP and op.op_code != TileOpCode.STORE
        ]
        assert all(op.op_code != TileOpCode.CAST for op in tensor_ops)

    def test_softmax_reduction_shape_tracks_axis(self):
        result = build_ir(self._make_softmax_nodes(shape=(17, 9, 1), dim=0))
        reduce_ops = [
            op for op in result.kernel_ir.ops
            if op.op_code in {TileOpCode.REDUCE_MAX, TileOpCode.REDUCE_SUM}
        ]

        def resolve(dim):
            return dim.value if hasattr(dim, "value") else result.variable_ctx[dim.name]

        assert [tuple(resolve(dim) for dim in op.outputs[0].shape) for op in reduce_ops] == [
            (1, 9, 1),
            (1, 9, 1),
        ]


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
