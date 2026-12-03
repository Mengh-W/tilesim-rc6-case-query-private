"""Smoke + structural checks for the PyTorch theoretical (gamma) migration.

These checks run WITHOUT torch (pure IR construction), validating that the
migrated frontend (op_mapper + expansions + ir_builder -> TS-MIR) is correctly
wired end-to-end. Golden numerical validation (which requires torch + torch_npu
+ ascendc-kernelgen-data) is gated behind ``pytest.importorskip("torch")`` and
runs in CI environments that provide those dependencies.
"""

import pytest

from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.pytorch.tracer import NodeInfo
from core.frontend.adaptor.pytorch.op_mapper import map_op, normalize_aten_name, EXPANSIONS
from core.frontend.adaptor.pytorch.ir_builder import build_mir, build_nodes

# Expansions ported from gamma in this migration.
NEW_EXPANSIONS = [
    "convolution", "conv1d", "conv2d",
    "_grouped_mm", "grouped_mm",
    "repeat_interleave", "scatter", "scatter_add",
    "npu_fused_infer_attention_score",
    "lstm",
]


def test_new_expansions_registered():
    for name in NEW_EXPANSIONS:
        assert name in EXPANSIONS, f"missing migrated expansion: {name}"


def test_conv2d_is_approx_expansion():
    m = map_op("conv2d", None, DType.FP16, (1, 8, 28, 28), ["x", "w"], "o")
    assert m.is_expanded and m.support_level == "approx"


def test_level3_direct_mappings():
    assert map_op("conv3d", None, DType.FP16, (1, 8, 8, 8, 8), ["x", "w"], "o").tile_op.value == "conv3d"
    assert map_op("conv_transpose2d", None, DType.FP16, (1, 8, 16, 16), ["x", "w"], "o").tile_op.value == "conv_transpose2d"


def _build(nodes):
    return build_mir(list(nodes), op_name="smoke")


def test_conv_expansion_builds_mir():
    res = _build([
        NodeInfo(name="x", op="input", input_shapes=[], output_shapes=[(1, 8, 28, 28)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["x"]),
        NodeInfo(name="w", op="input", input_shapes=[], output_shapes=[(16, 8, 3, 3)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["w"]),
        NodeInfo(name="c", op="conv2d", input_shapes=[(1, 8, 28, 28), (16, 8, 3, 3)],
                 output_shapes=[(1, 16, 26, 26)], input_dtypes=[DType.FP16, DType.FP16],
                 output_dtypes=[DType.FP16], inputs=["x", "w"], outputs=["o"],
                 kwargs={"stride": (1, 1), "padding": (0, 0), "dilation": (1, 1),
                         "groups": 1, "transposed": False}),
    ])
    assert len(res.module.funcs[0].body) > 0


def test_fused_infer_attention_builds_mir():
    res = _build([
        NodeInfo(name="q", op="input", input_shapes=[], output_shapes=[(2, 4, 64)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["q"]),
        NodeInfo(name="k", op="input", input_shapes=[], output_shapes=[(2, 4, 64)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["k"]),
        NodeInfo(name="v", op="input", input_shapes=[], output_shapes=[(2, 4, 64)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["v"]),
        NodeInfo(name="a", op="npu_fused_infer_attention_score",
                 input_shapes=[(2, 4, 64), (2, 4, 64), (2, 4, 64)],
                 output_shapes=[(2, 4, 64)],
                 input_dtypes=[DType.FP16, DType.FP16, DType.FP16],
                 output_dtypes=[DType.FP16], inputs=["q", "k", "v"], outputs=["o"],
                 kwargs={"num_heads": 2, "inputLayout": "BSH", "scale": 1.0, "keepProb": 1.0}),
    ])
    assert len(res.module.funcs[0].body) > 0


def test_lstm_builds_mir():
    res = _build([
        NodeInfo(name="x", op="input", input_shapes=[], output_shapes=[(4, 2, 8)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["x"]),
        NodeInfo(name="wih", op="input", input_shapes=[], output_shapes=[(64, 8)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["wih"]),
        NodeInfo(name="whh", op="input", input_shapes=[], output_shapes=[(64, 16)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["whh"]),
        NodeInfo(name="bih", op="input", input_shapes=[], output_shapes=[(64,)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["bih"]),
        NodeInfo(name="bhh", op="input", input_shapes=[], output_shapes=[(64,)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["bhh"]),
        NodeInfo(name="h0", op="input", input_shapes=[], output_shapes=[(1, 2, 16)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["h0"]),
        NodeInfo(name="c0", op="input", input_shapes=[], output_shapes=[(1, 2, 16)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["c0"]),
        NodeInfo(name="l", op="lstm",
                 input_shapes=[(4, 2, 8), (64, 8), (64, 16), (64,), (64,), (1, 2, 16), (1, 2, 16)],
                 output_shapes=[(4, 2, 16)],
                 input_dtypes=[DType.FP16] * 7,
                 output_dtypes=[DType.FP16],
                 inputs=["x", "wih", "whh", "bih", "bhh", "h0", "c0"],
                 outputs=["o"]),
    ])
    assert len(res.module.funcs[0].body) > 0


@pytest.mark.parametrize(
    ("x_shape", "out_shape", "batch"),
    [
        ((8, 16, 8), (8, 16, 16), 16),
        ((16, 8, 8), (16, 8, 16), 16),  # batch_first=True: B=16, T=8.
        ((256, 1, 8), (256, 1, 16), 1),
    ],
)
def test_lstm_recurrent_gemm_models_all_time_steps(x_shape, out_shape, batch):
    """The recurrent GEMM must use T*B rows, not the B rows present in h_0."""
    node = NodeInfo(
        name="l",
        op="lstm",
        input_shapes=[x_shape, (64, 8), (64, 16), (64,), (64,), (1, batch, 16),
                      (1, batch, 16)],
        output_shapes=[out_shape],
        input_dtypes=[DType.FP16] * 7,
        output_dtypes=[DType.FP16],
        inputs=["x", "wih", "whh", "bih", "bhh", "h0", "c0"],
        outputs=["o"],
    )
    mapping = map_op("lstm", node, DType.FP16, out_shape, node.inputs, "o")
    recurrent_gemm = next(op for op in mapping.sub_ops if op[1] == "o_lstm_h_gates")
    proxy = next(op for op in mapping.sub_ops if op[1] == "o_lstm_recurrent_h")
    tokens = out_shape[0] * out_shape[1]

    assert proxy[3]["_output_shape"] == [tokens, 16]
    assert recurrent_gemm[2][0] == "o_lstm_recurrent_h"
    assert recurrent_gemm[3]["_output_shape"] == [tokens, 64]
    input_nodes = [
        NodeInfo(name=name, op="input", input_shapes=[], output_shapes=[shape],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=[name])
        for name, shape in zip(node.inputs, node.input_shapes)
    ]
    assert len(_build([*input_nodes, node]).module.funcs[0].body) > 0


def test_mkldnn_rnn_layer_reuses_lstm_expansion():
    """Linux oneDNN lowering must not make LSTM platform-dependent."""
    op = normalize_aten_name("aten.mkldnn_rnn_layer.default")
    assert op == "lstm"
    node = NodeInfo(
        name="l",
        op=op,
        input_shapes=[(1, 32, 32), (128, 32), (128, 32), (128,), (128,),
                      (1, 1, 32), (1, 1, 32)],
        output_shapes=[(1, 32, 32)],
        input_dtypes=[DType.FP32] * 7,
        output_dtypes=[DType.FP32],
        inputs=["x", "wih", "whh", "bih", "bhh", "h0", "c0"],
        outputs=["o"],
    )
    mapping = map_op(op, node, DType.FP32, (1, 32, 32), node.inputs, "o")
    assert mapping.is_expanded
    assert mapping.support_level == "approx"
    assert any(item[0] == TileOpCode.GEMM for item in mapping.sub_ops)


def _int_matmul_nodes(input_dtype, cast_to_int64):
    nodes = [
        NodeInfo(name="a", op="input", input_shapes=[], output_shapes=[(4, 8)],
                 input_dtypes=[], output_dtypes=[input_dtype], inputs=[], outputs=["a"]),
        NodeInfo(name="b", op="input", input_shapes=[], output_shapes=[(8, 16)],
                 input_dtypes=[], output_dtypes=[input_dtype], inputs=[], outputs=["b"]),
    ]
    lhs, rhs = "a", "b"
    if cast_to_int64:
        nodes.extend([
            NodeInfo(name="a64", op="to", input_shapes=[(4, 8)], output_shapes=[(4, 8)],
                     input_dtypes=[input_dtype], output_dtypes=[DType.INT64],
                     inputs=["a"], outputs=["a64"]),
            NodeInfo(name="b64", op="to", input_shapes=[(8, 16)], output_shapes=[(8, 16)],
                     input_dtypes=[input_dtype], output_dtypes=[DType.INT64],
                     inputs=["b"], outputs=["b64"]),
        ])
        lhs, rhs = "a64", "b64"
    nodes.append(
        NodeInfo(name="mm", op="matmul", input_shapes=[(4, 8), (8, 16)],
                 output_shapes=[(4, 16)], input_dtypes=[DType.INT64, DType.INT64],
                 output_dtypes=[DType.INT64], inputs=[lhs, rhs], outputs=["o"])
    )
    return nodes


def test_int8_to_int64_matmul_is_normalized_to_hardware_int8_gemm():
    ops, _ = build_nodes(_int_matmul_nodes(DType.INT8, cast_to_int64=True))
    gemm = next(op for op in ops if op.op_code == TileOpCode.GEMM)

    assert [tensor.dtype for tensor in gemm.inputs] == [DType.INT8, DType.INT8]
    assert gemm.outputs[0].dtype == DType.INT32
    assert not any(op.op_code == TileOpCode.CAST for op in ops)


def test_quantized_gemm_bias_add_stays_in_int32():
    nodes = _int_matmul_nodes(DType.INT8, cast_to_int64=True)
    nodes.extend([
        NodeInfo(name="bias", op="input", input_shapes=[], output_shapes=[(16,)],
                 input_dtypes=[], output_dtypes=[DType.INT32], inputs=[], outputs=["bias"]),
        NodeInfo(name="bias64", op="to", input_shapes=[(16,)], output_shapes=[(16,)],
                 input_dtypes=[DType.INT32], output_dtypes=[DType.INT64],
                 inputs=["bias"], outputs=["bias64"]),
        NodeInfo(name="add", op="add", input_shapes=[(4, 16), (16,)],
                 output_shapes=[(4, 16)], input_dtypes=[DType.INT64, DType.INT64],
                 output_dtypes=[DType.INT64], inputs=["o", "bias64"], outputs=["biased"]),
    ])
    ops, _ = build_nodes(nodes)
    add = next(op for op in ops if op.op_code == TileOpCode.ADD)

    assert [tensor.dtype for tensor in add.inputs] == [DType.INT32, DType.INT32]
    assert add.outputs[0].dtype == DType.INT32
    assert not any(op.op_code == TileOpCode.CAST for op in ops)


def test_genuine_int64_matmul_is_not_normalized():
    ops, _ = build_nodes(_int_matmul_nodes(DType.INT64, cast_to_int64=False))
    gemm = next(op for op in ops if op.op_code == TileOpCode.GEMM)

    assert [tensor.dtype for tensor in gemm.inputs] == [DType.INT64, DType.INT64]


def test_repeat_interleave_builds_mir():
    res = _build([
        NodeInfo(name="x", op="input", input_shapes=[], output_shapes=[(8,)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["x"]),
        NodeInfo(name="r", op="repeat_interleave", input_shapes=[(8,)], output_shapes=[(16,)],
                 input_dtypes=[DType.FP16], output_dtypes=[DType.FP16], inputs=["x"], outputs=["o"],
                 kwargs={"repeats": 2, "dim": 0, "output_size": 16}),
    ])
    assert len(res.module.funcs[0].body) > 0


def test_scatter_builds_mir():
    res = _build([
        NodeInfo(name="s", op="input", input_shapes=[], output_shapes=[(4, 4)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["s"]),
        NodeInfo(name="i", op="input", input_shapes=[], output_shapes=[(4, 2)],
                 input_dtypes=[], output_dtypes=[DType.INT64], inputs=[], outputs=["i"]),
        NodeInfo(name="src", op="input", input_shapes=[], output_shapes=[(4, 2)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["src"]),
        NodeInfo(name="sc", op="scatter", input_shapes=[(4, 4), (4, 2), (4, 2)],
                 output_shapes=[(4, 4)],
                 input_dtypes=[DType.FP16, DType.INT64, DType.FP16],
                 output_dtypes=[DType.FP16], inputs=["s", "i", "src"], outputs=["o"],
                 kwargs={"dim": 1}),
    ])
    assert len(res.module.funcs[0].body) > 0


def test_grouped_mm_builds_mir():
    res = _build([
        NodeInfo(name="a", op="input", input_shapes=[], output_shapes=[(4, 8)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["a"]),
        NodeInfo(name="b", op="input", input_shapes=[], output_shapes=[(2, 8, 16)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["b"]),
        NodeInfo(name="g", op="_grouped_mm", input_shapes=[(4, 8), (2, 8, 16)],
                 output_shapes=[(4, 16)],
                 input_dtypes=[DType.FP16, DType.FP16],
                 output_dtypes=[DType.FP16], inputs=["a", "b"], outputs=["o"]),
    ])
    assert len(res.module.funcs[0].body) > 0


def test_pipeline_symbolic_import():
    """The full pipeline module must import (torch is deferred inside it)."""
    pytest.importorskip("torch")
    from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline
    assert callable(pt_to_roofline)
