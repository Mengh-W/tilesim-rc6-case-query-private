# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T

ROW, COL = T.define_symbol(2)

dtype_x, dtype_gamma, dtype_eps, dtype_rstd = T.define_symbol(4)

@T.prim_func
def rms_norm(x: T.Tensor((ROW, COL), dtype_x),
                gamma: T.Tensor((ROW,), dtype_gamma),
                epsilon: T.Tensor((1,), dtype_eps),
                y_out: T.Tensor((ROW, COL), dtype_x),
                rstd_out: T.Tensor((ROW, 1), dtype_rstd)):
    x_square = T.compute.mul(x, x)
    reduce_n = T.compute.reduce_sum(x_square, axis=-1, shape=(ROW, 1), dtype=dtype_x)
    reduce_n = T.compute.muls(reduce_n, 1.0)
    reduce_n = T.compute.add(reduce_n, reduce_n)

    rstd = T.compute.sqrt(reduce_n, shape=(ROW, 1), dtype=dtype_rstd)
    T.copy(rstd, rstd_out)

    inv_rms = T.compute.div(reduce_n, reduce_n)
    inv_rms_brcb = T.compute.broadcast(inv_rms, axis=-1, shape=(ROW, COL), dtype=dtype_x)
    norm_x = T.compute.mul(inv_rms_brcb, x_square)
    y = T.compute.mul(norm_x, gamma)
    T.copy(y, y_out)
