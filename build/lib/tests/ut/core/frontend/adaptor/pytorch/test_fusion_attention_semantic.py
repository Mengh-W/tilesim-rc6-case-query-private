from core.backend.theoretical_costmodel.logical_graph.mir_to_logical_graph import (
    mir_to_logical_graph,
)
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.pytorch.ir_builder import build_mir
from core.frontend.adaptor.pytorch.semantic_trace_adapter import (
    adapt_model_for_theoretical_trace,
)
from core.frontend.adaptor.pytorch.sparse_attention_cost import count_structured_pairs
from core.frontend.adaptor.pytorch.tracer import NodeInfo
import pytest


pytest.importorskip("torch")


def _input(name, shape):
    return NodeInfo(
        name=name, op="input", input_shapes=[], output_shapes=[shape],
        input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=[name],
    )


def test_mode_zero_and_arbitrary_mask_mode_stay_dense():
    assert count_structured_pairs(4, 4, 0, 1, 0) == 16
    assert count_structured_pairs(4, 4, 1, 1, 0) == 16


def test_fusion_band_uses_common_sparse_macs_and_preserves_aux_outputs():
    nodes = [
        _input("q", (1, 2, 4, 8)),
        _input("k", (1, 2, 4, 8)),
        _input("v", (1, 2, 4, 8)),
        NodeInfo(
            name="fa", op="sparse_attention_semantic",
            input_shapes=[(1, 2, 4, 8)] * 3,
            output_shapes=[(1, 2, 4, 8), (1, 2, 4), (1, 2, 4), (0,)],
            input_dtypes=[DType.FP16] * 3,
            output_dtypes=[DType.FP16, DType.FP32, DType.FP32, DType.FP16],
            inputs=["q", "k", "v"], outputs=["out", "mx", "sum", "reserved"],
            kwargs={
                "rows": 8, "width": 2, "qk_dim": 8, "value_dim": 8,
                "qk_macs": 112, "pv_macs": 112, "scale": 0.125,
                "emit_aux": True,
            },
        ),
    ]
    graph = mir_to_logical_graph(build_mir(
        nodes, op_name="fusion_sparse",
        final_output_names=["out", "mx", "sum", "reserved"],
    ).module)
    gemms = [op for op in graph.ops if op.op_code == TileOpCode.GEMM]

    # Four rows with widths 1,2,2,2 => seven valid pairs per head.
    assert [op.attrs["semantic_macs"] for op in gemms] == [112, 112]
    assert gemms[0].outputs[0].shape == [8, 2]
    assert {"out", "mx", "sum", "reserved"}.issubset(graph.tensors)


def test_fusion_golden_signature_is_replaced_by_semantic_wrapper():
    import torch
    import torch.nn as nn

    def forward(self, query, key, value, head_num, input_layout, pse=None,
                padding_mask=None, atten_mask=None, scale=1.0, keep_prob=1.0,
                pre_tockens=2147483647, next_tockens=2147483647,
                inner_precise=0, prefix=None, actual_seq_qlen=None,
                actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True,
                sync=False, softmax_layout="", sink=None):
        raise AssertionError("semantic wrapper should bypass the numerical golden")

    Model = type("Model", (nn.Module,), {"forward": forward})
    Model.__module__ = "_golden_FusionAttention"
    inputs = [
        torch.empty(1, 2, 4, 8), torch.empty(1, 2, 4, 8),
        torch.empty(1, 2, 4, 8), 2, "BNSD", None, None, None,
        0.125, 1.0, 1, 0, 0, None, None, None, 4,
        True, False, "", None,
    ]

    adapted, report = adapt_model_for_theoretical_trace(Model(), inputs)
    outputs = adapted(*inputs)

    assert report["name"] == "fusion_attention"
    assert tuple(outputs[0].shape) == (1, 2, 4, 8)
    assert tuple(outputs[1].shape) == (1, 2, 4)
    assert outputs[4:] == (0, 0, 0)
