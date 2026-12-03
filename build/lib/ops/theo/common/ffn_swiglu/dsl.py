# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T

SEQ, HIDDEN, INTER, dtype_x, dtype_w = T.define_symbol(5)

@T.prim_func
def ffn_swiglu(x: T.Tensor((SEQ, HIDDEN), dtype_x),
                  W_gate: T.Tensor((HIDDEN, INTER), dtype_w),
                  W_up: T.Tensor((HIDDEN, INTER), dtype_w),
                  W_down: T.Tensor((INTER, HIDDEN), dtype_w),
                  out: T.Tensor((SEQ, HIDDEN), dtype_x)):
    gate = T.compute.gemm(x, W_gate, shape=(SEQ, INTER), dtype=dtype_x)
    up = T.compute.gemm(x, W_up, shape=(SEQ, INTER), dtype=dtype_x)
    sig = T.compute.muls(gate, gate, shape=(SEQ, INTER), dtype=dtype_x)
    sig = T.compute.exp(sig, shape=(SEQ, INTER), dtype=dtype_x)
    sig = T.compute.add(sig, sig, shape=(SEQ, INTER), dtype=dtype_x)
    sig = T.compute.div(sig, sig, shape=(SEQ, INTER), dtype=dtype_x)
    gated = T.compute.mul(gate, sig, shape=(SEQ, INTER), dtype=dtype_x)
    gated = T.compute.mul(gated, up, shape=(SEQ, INTER), dtype=dtype_x)
    out_l0c = T.compute.gemm(gated, W_down, shape=(SEQ, HIDDEN), dtype=dtype_x)
    T.copy(out_l0c, out)
