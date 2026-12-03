from core.backend.theoretical_costmodel.logical_graph.mir_to_logical_graph import (
    mir_to_logical_graph,
)
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.pytorch.ir_builder import build_mir
from core.frontend.adaptor.pytorch.semantic_trace_adapter import (
    adapt_model_for_theoretical_trace,
)
from core.frontend.adaptor.pytorch.sparse_attention_cost import (
    count_mixed_head_pairs,
)
from core.frontend.adaptor.pytorch.tracer import NodeInfo
import pytest


pytest.importorskip("torch")


def _brute_pairs(sq, sk, head_types, stream, mask, *, block, causal):
    total, shift = 0, sk - sq
    block_rank = {head: rank for rank, head in enumerate(
        index for index, kind in enumerate(head_types) if kind == 1
    )}
    for head, kind in enumerate(head_types):
        for row in range(sq):
            for col in range(sk):
                keep = not causal or col <= row + shift
                if kind == 1:
                    keep &= mask[0][block_rank[head]][row // block][col // block]
                elif kind == -1:
                    row_block, col_block = row // block, col // block
                    ncol = (sk + block - 1) // block
                    start = max((sq - sk) // block, 0) if causal else 0
                    mr = ((max(sk - sq, 0) + block - 1) // block + 1
                          + row_block - start) if causal else ncol
                    win = max(mr - stream[2 * head + 1], 0) <= col_block < min(mr, ncol)
                    keep &= (not causal or row_block >= start)
                    keep &= col_block < stream[2 * head] or win
                total += int(keep)
    return total


def test_mixed_head_pair_count_matches_token_bruteforce():
    head_types = [0, 1, -1]
    stream = [0, 0, 0, 0, 1, 1]
    mask = [[[[True, False], [False, True]]]]
    expected = _brute_pairs(
        3, 4, head_types, stream, mask, block=2, causal=True,
    )
    actual = count_mixed_head_pairs(
        [3], [4], head_types, stream, mask,
        causal=True, exact_streaming=False, block_size=2,
    )
    assert actual == expected


def _input(name, shape):
    return NodeInfo(
        name=name, op="input", input_shapes=[], output_shapes=[shape],
        input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=[name],
    )


def test_sparse_backward_expands_five_gemms_with_exact_macs():
    nodes = [
        _input("q", (3, 2, 4)), _input("k", (4, 1, 4)),
        _input("v", (4, 1, 4)), _input("dy", (3, 2, 4)),
        NodeInfo(
            name="bwd", op="sparse_attention_bwd_semantic",
            input_shapes=[(3, 2, 4), (4, 1, 4), (4, 1, 4), (3, 2, 4)],
            output_shapes=[(3, 2, 4), (4, 1, 4), (4, 1, 4)],
            input_dtypes=[DType.FP16] * 4,
            output_dtypes=[DType.FP16] * 3,
            inputs=["q", "k", "v", "dy"], outputs=["dq", "dk", "dv"],
            kwargs={"rows": 6, "width": 2, "dim": 4,
                    "gemm_macs": 40, "scale": 0.5},
        ),
    ]
    graph = mir_to_logical_graph(build_mir(
        nodes, op_name="block_sparse_bwd",
        final_output_names=["dq", "dk", "dv"],
    ).module)
    gemms = [op for op in graph.ops if op.op_code == TileOpCode.GEMM]
    assert len(gemms) == 5
    assert [op.attrs["semantic_macs"] for op in gemms] == [40] * 5


def test_block_sparse_forward_golden_uses_compact_wrapper():
    import torch
    import torch.nn as nn

    def forward(self, q, k, v, cu_seqlens_q, cu_seqlens_k,
                head_mask_type, streaming_info, base_blockmask,
                softmax_scale, is_causal, exact_streaming):
        raise AssertionError("semantic wrapper should bypass dense reference")

    Model = type("Model", (nn.Module,), {"forward": forward})
    Model.__module__ = "_golden_BlockSparseAttnFwd"
    inputs = [
        torch.empty(3, 3, 4), torch.empty(4, 1, 4), torch.empty(4, 1, 4),
        torch.tensor([0, 3], dtype=torch.int32),
        torch.tensor([0, 4], dtype=torch.int32),
        torch.tensor([0, 1, -1], dtype=torch.int32),
        torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.int32),
        torch.tensor([[[[True, False], [False, True]]]]),
        0.5, True, False,
    ]
    adapted, report = adapt_model_for_theoretical_trace(Model(), inputs)
    output = adapted(*inputs)
    assert tuple(output.shape) == (3, 3, 4)
    assert report["name"] == "block_sparse_attention_fwd"
    assert report["valid_head_pairs"] < report["dense_head_pairs"]
