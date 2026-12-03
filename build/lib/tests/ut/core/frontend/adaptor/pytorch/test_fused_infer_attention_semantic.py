from core.backend.theoretical_costmodel.logical_graph.mir_to_logical_graph import (
    mir_to_logical_graph,
)
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.pytorch.ir_builder import build_mir
from core.frontend.adaptor.pytorch.sparse_attention_cost import count_structured_pairs
from core.frontend.adaptor.pytorch.tracer import NodeInfo


def _input(name, shape):
    return NodeInfo(
        name=name, op="input", input_shapes=[], output_shapes=[shape],
        input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=[name],
    )


def test_sparse_pair_count_covers_left_right_and_band_modes():
    assert count_structured_pairs(4, 4, 2) == 10
    assert count_structured_pairs(3, 5, 3) == 12
    assert count_structured_pairs(4, 4, 4, 1, 0) == 7
    assert count_structured_pairs(4, 4, 0) == 16


def test_sparse_semantic_macs_survive_expansion_and_mir_lowering():
    nodes = [
        _input("q", (1, 4, 2, 8)),
        _input("k", (1, 4, 1, 8)),
        _input("v", (1, 4, 1, 8)),
        NodeInfo(
            name="fia", op="sparse_attention_semantic",
            input_shapes=[(1, 4, 2, 8), (1, 4, 1, 8), (1, 4, 1, 8)],
            output_shapes=[(1, 4, 2, 8), (1, 2, 4)],
            input_dtypes=[DType.FP16] * 3,
            output_dtypes=[DType.FP16, DType.FP32],
            inputs=["q", "k", "v"], outputs=["out", "lse"],
            kwargs={
                "rows": 8, "width": 3, "qk_dim": 8, "value_dim": 8,
                "qk_macs": 160, "pv_macs": 160, "scale": 1.0,
                "emit_aux": False,
            },
        ),
    ]

    graph = mir_to_logical_graph(
        build_mir(nodes, op_name="fia_sparse", final_output_names=["out"]).module,
    )
    gemms = [op for op in graph.ops if op.op_code == TileOpCode.GEMM]

    assert len(gemms) == 2
    # 10 causal pairs * 2 query heads * D=8 for each QK/PV GEMM.
    assert [op.attrs["semantic_macs"] for op in gemms] == [160, 160]
    # Average valid width ceil(10 / 4) = 3 drives the latency proxy.
    assert gemms[0].outputs[0].shape == [8, 3]
    assert gemms[1].inputs[0].shape == [8, 3]
