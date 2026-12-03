from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.pytorch.expansions.npu_level4 import (
    expand_npu_lightning_indexer,
)
from core.frontend.adaptor.pytorch.ir_builder import _namespace_sub_ops
from core.frontend.adaptor.pytorch.tracer import NodeInfo


def _node(
    q_shape,
    k_shape,
    w_shape,
    *,
    sparse_count=2048,
    sparse_mode=3,
    layout_key="BSND",
    block_table_shape=None,
    return_value=True,
):
    input_shapes = [q_shape, k_shape, w_shape, (q_shape[0],), (q_shape[0],)]
    input_dtypes = [DType.BF16, DType.BF16, DType.BF16, DType.INT32, DType.INT32]
    inputs = ["q", "k", "w", "actual_q", "actual_k"]
    if block_table_shape is not None:
        input_shapes.append(block_table_shape)
        input_dtypes.append(DType.INT32)
        inputs.append("block_table")
    output_shape = (q_shape[0], q_shape[1], k_shape[-2], sparse_count)
    return NodeInfo(
        name="lightning",
        op="npu_lightning_indexer",
        input_shapes=input_shapes,
        output_shapes=[output_shape, output_shape],
        input_dtypes=input_dtypes,
        output_dtypes=[DType.INT32, DType.BF16],
        inputs=inputs,
        outputs=["lightning_0", "lightning_1"],
        kwargs={
            "sparse_count": sparse_count,
            "sparse_mode": sparse_mode,
            "layout_query": "BSND",
            "layout_key": layout_key,
            "return_value": return_value,
        },
    )


def _expand(node):
    return expand_npu_lightning_indexer(
        node,
        node.inputs,
        node.outputs[0],
        DType.INT32,
        node.output_shapes[0],
    )


def _one(ops, opcode):
    matches = [op for op in ops if op[0] == opcode]
    assert len(matches) == 1
    return matches[0]


def test_bsnd_models_grouped_qk_weight_reduce_and_sparse_topk():
    node = _node(
        (2, 1, 64, 128),
        (2, 4096, 1, 128),
        (2, 1, 64),
    )
    ops = _expand(node)

    gemm = _one(ops, TileOpCode.GEMM)
    assert gemm[3]["_output_shape"] == [128, 4096]
    assert gemm[3]["_output_dtype"] == DType.FP32

    assert _one(ops, TileOpCode.RELU)[3]["_output_shape"] == [128, 4096]
    assert _one(ops, TileOpCode.BROADCAST)[3]["_output_shape"] == [128, 4096]
    assert _one(ops, TileOpCode.MUL)[3]["_output_shape"] == [128, 4096]

    reduce_sum = _one(ops, TileOpCode.REDUCE_SUM)
    assert reduce_sum[3]["reduce_axis"] == 1
    assert reduce_sum[3]["independent_reductions"] is True
    assert reduce_sum[3]["_output_shape"] == [2, 4096]

    topk = _one(ops, TileOpCode.TOPK)
    assert topk[3]["k"] == 2048
    assert topk[3]["sparse_mode"] == 3
    assert topk[3]["causal_right_down"] is True
    assert topk[3]["_output_shape"] == [2, 1, 1, 2048]
    causal = _one(ops, TileOpCode.SELECT)
    assert causal[2] == [reduce_sum[1]]
    assert causal[3]["mask_type"] == "right_down_causal"
    assert causal[3]["masked_value"] == "-inf"

    value_gathers = [op for op in ops if op[0] == TileOpCode.GATHER]
    assert len(value_gathers) == 1
    assert value_gathers[0][1] == "lightning_1"


def test_batch_is_not_folded_into_candidate_sequence_dimension():
    single = _expand(_node((1, 1, 64, 128), (1, 8192, 1, 128), (1, 1, 64)))
    batched = _expand(_node((2, 1, 64, 128), (2, 4096, 1, 128), (2, 1, 64)))

    single_shape = _one(single, TileOpCode.GEMM)[3]["_output_shape"]
    batched_shape = _one(batched, TileOpCode.GEMM)[3]["_output_shape"]
    assert single_shape == [64, 8192]
    assert batched_shape == [128, 4096]
    # Both cases have the same QK MAC count.  The old expansion produced
    # [128, 8192] for the batched case and over-counted by B=2.
    assert single_shape[0] * single_shape[1] == batched_shape[0] * batched_shape[1]


def test_pa_bsnd_uses_per_request_page_capacity_not_global_cache_size():
    node = _node(
        (2, 1, 64, 128),
        (32, 256, 1, 128),
        (2, 1, 64),
        layout_key="PA_BSND",
        block_table_shape=(2, 16),
        return_value=False,
    )
    ops = _expand(node)

    page_gather = _one(ops, TileOpCode.GATHER)
    assert page_gather[2] == ["k", "block_table"]
    assert page_gather[3]["_output_shape"] == [2, 1, 4096, 128]
    assert _one(ops, TileOpCode.GEMM)[3]["_output_shape"] == [128, 4096]
    assert not any(op[1] == "lightning_1" for op in ops)


def test_sparse_count_controls_topk_not_qk_cube_geometry():
    one = _expand(
        _node((1, 1, 64, 128), (1, 8192, 1, 128), (1, 1, 64), sparse_count=1)
    )
    many = _expand(
        _node((1, 1, 64, 128), (1, 8192, 1, 128), (1, 1, 64), sparse_count=2048)
    )
    assert _one(one, TileOpCode.GEMM)[3] == _one(many, TileOpCode.GEMM)[3]
    assert _one(one, TileOpCode.TOPK)[3]["k"] == 1
    assert _one(many, TileOpCode.TOPK)[3]["k"] == 2048


def test_sparse_mode_zero_skips_causal_mask_pass():
    dense = _expand(
        _node(
            (1, 1, 64, 128),
            (1, 8192, 1, 128),
            (1, 1, 64),
            sparse_mode=0,
        )
    )
    assert not any(op[0] == TileOpCode.SELECT for op in dense)
    assert _one(dense, TileOpCode.TOPK)[3]["causal_right_down"] is False


def test_namespace_preserves_both_formal_custom_op_outputs():
    ops = [
        (TileOpCode.TOPK, "lightning_0", ["scores"], {}),
        (TileOpCode.GATHER, "lightning_1", ["scores", "lightning_0"], {}),
    ]
    namespaced = _namespace_sub_ops(
        ops,
        "lightning",
        ["scores"],
        "lightning_0",
        output_names=["lightning_0", "lightning_1"],
    )
    assert [op[1] for op in namespaced] == ["lightning_0", "lightning_1"]
