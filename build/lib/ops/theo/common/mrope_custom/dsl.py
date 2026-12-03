# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from __future__ import annotations
from core.frontend.dsl import T
from core.common import DType

S, H, Q_N, K_N, D, N, N_3, half_D, dtype = T.define_symbol(9)

@T.prim_func
def mrope_golden(
    position: T.Tensor((3, S), DType.INT64),
    key_in: T.Tensor((S, D), DType.BF16),
    query_in: T.Tensor((S, H), DType.BF16),
    value_in: T.Tensor((S, D), DType.BF16),
    sincos: T.Tensor((32000, 128), DType.BF16),
    q_gamma: T.Tensor((128,), DType.BF16),
    k_gamma: T.Tensor((128,), DType.BF16),
    query_out: T.Tensor((S, H), DType.BF16),
    key_out: T.Tensor((S, D), DType.BF16),
):
    pos = T.compute.view(position, shape=(3, S), dtype=DType.INT64)
    q = T.compute.view(query_in, shape=(S, H), dtype=DType.BF16)
    k = T.compute.view(key_in, shape=(S, D), dtype=DType.BF16)
    v = T.compute.view(value_in, shape=(S, D), dtype=DType.BF16)
    qg = T.compute.view(q_gamma, shape=(128,), dtype=DType.BF16)
    kg = T.compute.view(k_gamma, shape=(128,), dtype=DType.BF16)
    _ = T.compute.add(qg, kg, shape=(128,), dtype=DType.BF16)

    cos_sin = T.compute.view(sincos, shape=(3 * S, 128), dtype=DType.BF16)
    cos = T.compute.view(cos_sin, offsets=(0, 0), shape=(3 * S, 64), dtype=DType.BF16)
    sin = T.compute.view(cos_sin, offsets=(0, 64), shape=(3 * S, 64), dtype=DType.BF16)
    cos = T.compute.view(cos, shape=(S, 1, 64), dtype=DType.BF16)
    sin = T.compute.view(sin, shape=(S, 1, 64), dtype=DType.BF16)

    q_rot = T.compute.view(q, shape=(S, Q_N, 128), dtype=DType.BF16)
    q_x1 = T.compute.view(q_rot, offsets=(0, 0, 0), shape=(S, Q_N, 64), dtype=DType.BF16)
    q_x2 = T.compute.view(q_rot, offsets=(0, 0, 64), shape=(S, Q_N, 64), dtype=DType.BF16)
    q_cos = T.compute.broadcast(cos, axis=1, shape=(S, Q_N, 64), dtype=DType.BF16)
    q_sin = T.compute.broadcast(sin, axis=1, shape=(S, Q_N, 64), dtype=DType.BF16)
    term1 = T.compute.mul(q_x1, q_cos, shape=(S, Q_N, 64), dtype=DType.BF16)
    term2 = T.compute.mul(q_x2, q_sin, shape=(S, Q_N, 64), dtype=DType.BF16)
    q_o1 = T.compute.sub(term1, term2, shape=(S, Q_N, 64), dtype=DType.BF16)
    term1 = T.compute.mul(q_x2, q_cos, shape=(S, Q_N, 64), dtype=DType.BF16)
    term2 = T.compute.mul(q_x1, q_sin, shape=(S, Q_N, 64), dtype=DType.BF16)
    q_o2 = T.compute.add(term1, term2, shape=(S, Q_N, 64), dtype=DType.BF16)
    q_rot = T.compute.add(q_o1, q_o2, shape=(S, Q_N, 64), dtype=DType.BF16)
    query = T.compute.view(q_rot, shape=(S, H), dtype=DType.BF16)
    T.copy(query, query_out)

    k_rot = T.compute.view(k, shape=(S, K_N, 128), dtype=DType.BF16)
    k_x1 = T.compute.view(k_rot, offsets=(0, 0, 0), shape=(S, K_N, 64), dtype=DType.BF16)
    k_x2 = T.compute.view(k_rot, offsets=(0, 0, 64), shape=(S, K_N, 64), dtype=DType.BF16)
    k_cos = T.compute.broadcast(cos, axis=1, shape=(S, K_N, 64), dtype=DType.BF16)
    k_sin = T.compute.broadcast(sin, axis=1, shape=(S, K_N, 64), dtype=DType.BF16)
    term1 = T.compute.mul(k_x1, k_cos, shape=(S, K_N, 64), dtype=DType.BF16)
    term2 = T.compute.mul(k_x2, k_sin, shape=(S, K_N, 64), dtype=DType.BF16)
    k_o1 = T.compute.sub(term1, term2, shape=(S, K_N, 64), dtype=DType.BF16)
    term1 = T.compute.mul(k_x2, k_cos, shape=(S, K_N, 64), dtype=DType.BF16)
    term2 = T.compute.mul(k_x1, k_sin, shape=(S, K_N, 64), dtype=DType.BF16)
    k_o2 = T.compute.add(term1, term2, shape=(S, K_N, 64), dtype=DType.BF16)
    key = T.compute.add(k_o1, k_o2, shape=(S, K_N, 64), dtype=DType.BF16)
    key = T.compute.view(key, shape=(S, D), dtype=DType.BF16)
    v = T.compute.add(v, v, shape=(S, D), dtype=DType.BF16)
    T.copy(key, key_out)
    T.copy(pos, position)

@T.prim_func
def matmul_split_mrope(
    mat_a: T.Tensor((N, 5120), DType.BF16),
    mat_b: T.Tensor((2560, 5120), DType.BF16),
    q_gamma: T.Tensor((D,), DType.BF16),
    k_gamma: T.Tensor((D,), DType.BF16),
    position: T.Tensor((3, N), DType.INT64),
    cos_sin: T.Tensor((65536, D), DType.BF16),
    q_out: T.Tensor((N, 16, D), DType.BF16),
    k_out: T.Tensor((N, 2, D), DType.BF16),
    v_out: T.Tensor((N, 2, D), DType.BF16),
):
    pos = T.compute.view(position, shape=(N_3,), dtype=DType.INT64)
    rope = T.compute.view(cos_sin, shape=(N_3, D), dtype=DType.BF16)
    rope_cos = T.compute.view(rope, offsets=(0, 0), shape=(N_3, 1, half_D), dtype=DType.BF16)
    rope_sin = T.compute.view(rope, offsets=(0, half_D), shape=(N_3, 1, half_D), dtype=DType.BF16)
    rope_cos = T.compute.view(rope_cos, shape=(3, N, half_D), dtype=DType.BF16)
    rope_sin = T.compute.view(rope_sin, shape=(3, N, half_D), dtype=DType.BF16)

    mat_b_t = T.compute.view(mat_b, shape=(5120, 2560), dtype=DType.BF16)
    res = T.compute.gemm(mat_a, mat_b_t, shape=(N, 2560), dtype=DType.BF16)
    for _ in T.serial(99):
        res = T.compute.gemm(mat_a, mat_b_t, shape=(N, 2560), dtype=DType.BF16)

    q = T.compute.view(res, offsets=(0, 0), shape=(N, 2048), dtype=DType.BF16)
    k = T.compute.view(res, offsets=(0, 2048), shape=(N, 256), dtype=DType.BF16)
    v = T.compute.view(res, offsets=(0, 2304), shape=(N, 256), dtype=DType.BF16)
    T.copy(v, v_out)

    q = T.compute.mul(q, q, shape=(N, 2048), dtype=DType.BF16)
    q = T.compute.mul(q, q_gamma, shape=(N, 2048), dtype=DType.BF16)
    k = T.compute.mul(k, k, shape=(N, 256), dtype=DType.BF16)
    k = T.compute.mul(k, k_gamma, shape=(N, 256), dtype=DType.BF16)

    q_rot = T.compute.view(q, shape=(N, 16, D), dtype=DType.BF16)
    x1 = T.compute.view(q_rot, offsets=(0, 0, 0), shape=(N, 16, half_D), dtype=DType.BF16)
    x2 = T.compute.view(q_rot, offsets=(0, 0, half_D), shape=(N, 16, half_D), dtype=DType.BF16)
    cos_q = T.compute.broadcast(rope_cos, axis=1, shape=(N, 16, half_D), dtype=DType.BF16)
    sin_q = T.compute.broadcast(rope_sin, axis=1, shape=(N, 16, half_D), dtype=DType.BF16)
    term1 = T.compute.mul(x1, cos_q, shape=(N, 16, half_D), dtype=DType.BF16)
    term2 = T.compute.mul(x2, sin_q, shape=(N, 16, half_D), dtype=DType.BF16)
    q_o1 = T.compute.sub(term1, term2, shape=(N, 16, half_D), dtype=DType.BF16)
    term1 = T.compute.mul(x1, sin_q, shape=(N, 16, half_D), dtype=DType.BF16)
    term2 = T.compute.mul(x2, cos_q, shape=(N, 16, half_D), dtype=DType.BF16)
    q_o2 = T.compute.add(term1, term2, shape=(N, 16, half_D), dtype=DType.BF16)
    q_rot = T.compute.add(q_o1, q_o2, shape=(N, 16, half_D), dtype=DType.BF16)
    q_rot = T.compute.view(q_rot, shape=(N, 16, D), dtype=DType.BF16)
    T.copy(q_rot, q_out)

    k_rot = T.compute.view(k, shape=(N, 2, D), dtype=DType.BF16)
    x1 = T.compute.view(k_rot, offsets=(0, 0, 0), shape=(N, 2, half_D), dtype=DType.BF16)
    x2 = T.compute.view(k_rot, offsets=(0, 0, half_D), shape=(N, 2, half_D), dtype=DType.BF16)
    cos_k = T.compute.broadcast(rope_cos, axis=1, shape=(N, 2, half_D), dtype=DType.BF16)
    sin_k = T.compute.broadcast(rope_sin, axis=1, shape=(N, 2, half_D), dtype=DType.BF16)
    term1 = T.compute.mul(x1, cos_k, shape=(N, 2, half_D), dtype=DType.BF16)
    term2 = T.compute.mul(x2, sin_k, shape=(N, 2, half_D), dtype=DType.BF16)
    k_o1 = T.compute.sub(term1, term2, shape=(N, 2, half_D), dtype=DType.BF16)
    term1 = T.compute.mul(x1, sin_k, shape=(N, 2, half_D), dtype=DType.BF16)
    term2 = T.compute.mul(x2, cos_k, shape=(N, 2, half_D), dtype=DType.BF16)
    k_o2 = T.compute.add(term1, term2, shape=(N, 2, half_D), dtype=DType.BF16)
    k_rot = T.compute.add(k_o1, k_o2, shape=(N, 2, half_D), dtype=DType.BF16)
    k_rot = T.compute.view(k_rot, shape=(N, 2, D), dtype=DType.BF16)
    T.copy(k_rot, k_out)
    T.copy(pos, position)
