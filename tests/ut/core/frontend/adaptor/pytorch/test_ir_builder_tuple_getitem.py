from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.pytorch.ir_builder import build_ir
from core.frontend.adaptor.pytorch.tracer import NodeInfo


def test_tuple_getitem_aliases_multi_output_tensor_for_final_store():
    nodes = _native_layer_norm_nodes()

    result = build_ir(nodes, op_name="layer_norm_getitem", final_output_names=["getitem"])
    store_ops = [op for op in result.kernel_ir.ops if op.op_code == TileOpCode.STORE]

    assert store_ops
    final_store = store_ops[-1]
    assert final_store.inputs[0].name == "native_layer_norm_0"


def test_native_layer_norm_preserves_mean_and_rstd_dtype():
    nodes = _native_layer_norm_nodes(final_getitem_index=1, final_shape=(4, 1), final_dtype=DType.FP32)
    result = build_ir(nodes, op_name="layer_norm_getitem_mean", final_output_names=["getitem"])
    outputs = {
        out.name: out.dtype
        for op in result.kernel_ir.ops
        for out in op.outputs
    }

    assert outputs["native_layer_norm_1"] == DType.FP32
    assert outputs["native_layer_norm_2"] == DType.FP32
    assert outputs["layer_norm_var"] == DType.FP32
    store_ops = [op for op in result.kernel_ir.ops if op.op_code == TileOpCode.STORE]
    assert store_ops[-1].inputs[0].dtype == DType.FP32


def _native_layer_norm_nodes(final_getitem_index=0, final_shape=(4, 8), final_dtype=DType.BF16):
    return [
        NodeInfo(
            name="x",
            op="input",
            input_shapes=[],
            output_shapes=[(4, 8)],
            input_dtypes=[],
            output_dtypes=[DType.BF16],
            outputs=["x"],
        ),
        NodeInfo(
            name="weight",
            op="input",
            input_shapes=[],
            output_shapes=[(8,)],
            input_dtypes=[],
            output_dtypes=[DType.BF16],
            outputs=["weight"],
        ),
        NodeInfo(
            name="bias",
            op="input",
            input_shapes=[],
            output_shapes=[(8,)],
            input_dtypes=[],
            output_dtypes=[DType.BF16],
            outputs=["bias"],
        ),
        NodeInfo(
            name="native_layer_norm",
            op="native_layer_norm",
            input_shapes=[(4, 8), (8,), (8,)],
            output_shapes=[(4, 8), (4, 1), (4, 1)],
            input_dtypes=[DType.BF16, DType.BF16, DType.BF16],
            output_dtypes=[DType.BF16, DType.FP32, DType.FP32],
            inputs=["x", "weight", "bias"],
            outputs=["native_layer_norm_0", "native_layer_norm_1", "native_layer_norm_2"],
            kwargs={"normalized_shape": [8], "eps": 1e-5},
        ),
        NodeInfo(
            name="getitem",
            op="getitem",
            input_shapes=[(4, 8), (4, 1), (4, 1)],
            output_shapes=[final_shape],
            input_dtypes=[DType.BF16, DType.FP32, DType.FP32],
            output_dtypes=[final_dtype],
            inputs=["native_layer_norm"],
            outputs=["getitem"],
            kwargs={"_args": [final_getitem_index]},
        ),
    ]
