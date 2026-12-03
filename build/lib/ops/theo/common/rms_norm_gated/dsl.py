# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T

ROW, COL, dtype_x, dtype_gamma, dtype_y = T.define_symbol(5)

# RMSNorm(x)·weight × SiLU(gate) 理论极限 DSL（移植自 master）。
# RMSNorm: square → reduce_sum(axis=-1) → muls(1/DIM 代理) → add(+eps 代理)
#          → sqrt → div(1/x 代理) → broadcast → mul(x) → mul(weight)
# SiLU:    muls(-1) → exp → add(+1 代理) → div(1/x 代理) → mul(gate)


@T.prim_func
def rms_norm_gated(x: T.Tensor((ROW, COL), dtype_x),
                   weight: T.Tensor((COL,), dtype_gamma),
                   gate: T.Tensor((ROW, COL), dtype_x),
                   out: T.Tensor((ROW, COL), dtype_y)):
    sq = T.compute.mul(x, x)
    reduce_n = T.compute.reduce_sum(sq, axis=-1, shape=(ROW, 1), dtype=dtype_x)
    # 同规模 MUL/ADD 代理 MULS(1/DIM) 与 ADDS(eps)，避免标量 GM 搬运
    reduce_n = T.compute.mul(reduce_n, reduce_n)
    reduce_n = T.compute.add(reduce_n, reduce_n)
    reduce_n = T.compute.sqrt(reduce_n, shape=(ROW, 1), dtype=dtype_x)
    inv_rms = T.compute.div(reduce_n, reduce_n)
    inv_bc = T.compute.broadcast(inv_rms, axis=-1, shape=(ROW, COL), dtype=dtype_x)
    normed = T.compute.mul(inv_bc, x)
    weighted = T.compute.mul(normed, weight)

    sig = T.compute.muls(gate, -1.0)
    sig = T.compute.exp(sig)
    sig = T.compute.add(sig, sig)
    sig = T.compute.div(sig, sig)
    gated = T.compute.mul(gate, sig)

    y = T.compute.mul(weighted, gated)
    T.copy(y, out)
