"""TileSim DSL contract front-end for the frozen Computer-Comm-Fuse-Model.

This is deliberately a *logical payload contract*, not a source-faithful A5
kernel model.  It gives the RC6 operator a real TileSim DSL -> TS-MIR lowering
path while preserving the frozen RC6 feature formulas and coefficients.

The generated MIR is diagnostic only in release 1.0.0: its operation counts do
not replace the historical 40+8 feature ledger and are not priced into RC6.
Native A5 routing, Window protocol, Count/Flag polling, quantization, tiling,
per-AIV scheduling and cross-rank visibility must be added only after the
corresponding Host/Kernel source branch has been verified.
"""
from __future__ import annotations

from core.frontend.dsl import T

P, B, H, K, DTYPE_X, DTYPE_PAYLOAD = T.define_symbol(6)
DTYPE_FP32 = "float32"


@T.prim_func
def dispatch_payload_contract(
    x: T.Tensor((P, B, H), DTYPE_X),
    payload: T.Tensor((P, B, K, H), DTYPE_PAYLOAD),
):
    with T.task("dispatch_payload_contract", grid=(P, B), core_type="AIV") as (rank, token):
        token_ub = T.alloc.ub((H,), DTYPE_X)
        T.copy(x[rank, token, 0:H], token_ub[0:H])
        payload_ub = T.compute.cast(token_ub[0:H], shape=(H,), dtype=DTYPE_PAYLOAD)
        for topk in T.serial(K):
            T.copy(payload_ub[0:H], payload[rank, token, topk, 0:H])


@T.prim_func
def combine_reduce_contract(
    payload: T.Tensor((P, B, K, H), DTYPE_PAYLOAD),
    weights: T.Tensor((P, B, K), DTYPE_FP32),
    output: T.Tensor((P, B, H), DTYPE_X),
):
    with T.task("combine_weighted_reduce_contract", grid=(P, B), core_type="AIV") as (rank, token):
        payload_ub = T.alloc.ub((K, H), DTYPE_PAYLOAD)
        weight_ub = T.alloc.ub((K,), DTYPE_FP32)
        T.copy(payload[rank, token, 0:K, 0:H], payload_ub[0:K, 0:H])
        T.copy(weights[rank, token, 0:K], weight_ub[0:K])
        payload_fp32 = T.compute.cast(payload_ub[0:K, 0:H], shape=(K, H), dtype=DTYPE_FP32)
        weight_broadcast = T.compute.broadcast(weight_ub[0:K], axis=-1, shape=(K, H), dtype=DTYPE_FP32)
        weighted = T.compute.mul(payload_fp32[0:K, 0:H], weight_broadcast[0:K, 0:H])
        reduced = T.compute.reduce_sum(weighted[0:K, 0:H], axis=0, shape=(H,), dtype=DTYPE_FP32)
        output_x = T.compute.cast(reduced[0:H], shape=(H,), dtype=DTYPE_X)
        T.copy(output_x[0:H], output[rank, token, 0:H])
