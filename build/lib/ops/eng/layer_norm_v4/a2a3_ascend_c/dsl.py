# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""LayerNormV4SingleRead::ProcessBasicBlock, BF16 X/gamma/beta.

The tail still casts/scales tileLength, as the source does. Scalar register
operands retain reduction -> GetAccVal -> arithmetic -> vector dependencies.
"""
from core.frontend.dsl import T

R, N, EPS, COEF, NR, BLOCKS, LOOPS, TL, TR, BF16, F32 = T.define_symbol(11)


@T.prim_func
def layer_norm_v4_ascend_c(
    X: T.Tensor((R, N), BF16),
    Gamma: T.Tensor((N,), BF16),
    Beta: T.Tensor((N,), BF16),
    Y: T.Tensor((R, N), BF16),
    Mean: T.Tensor((R,), F32),
    Rstd: T.Tensor((R,), F32),
):
    with T.task("single_read", grid=(BLOCKS, LOOPS + 2), core_type="AIV") as (core, tile):
        full_loops = LOOPS + (core < TL)
        if tile < full_loops or (core == BLOCKS - 1 and tile == full_loops and TR > 0):
            rows = NR if tile < full_loops else TR
            start = (core * LOOPS + T.min(core, TL) + tile) * NR
            xin = T.alloc.ub((NR, N), BF16)
            x = T.alloc.ub((NR, N), F32)
            y = T.alloc.ub((NR, N), F32)
            means = T.alloc.ub((32,), F32)
            rstds = T.alloc.ub((32,), F32)
            gamma_in = T.alloc.ub((N,), BF16)
            beta_in = T.alloc.ub((N,), BF16)
            gamma = T.alloc.ub((N,), F32)
            beta = T.alloc.ub((N,), F32)
            T.compute.data_copy_pad(X[start:start + rows, 0:N], dst=xin[0:rows, 0:N],
                block_count=rows, block_len=N * 2)
            T.compute.cast(xin, dst=x, round_mode="CAST_NONE", pipe_barrier_after=True)
            T.compute.muls(x, COEF, dst=y, pipe_barrier_after=True)
            for row in T.serial(rows):
                reduced_mean = T.compute.reduce_sum(y[row:row + 1, 0:N], y[row:row + 1, 0:N],
                    overload="count", count=N, shape=(1,))
                mean = T.compute.get_acc_val(reduced_mean)
                T.compute.set_value(mean, dst=means[row:row + 1], dependency_source="accumulator")
                minus_mean = T.compute.scalar_expr(mean, operation="neg")
                T.compute.adds_register(x[row:row + 1, 0:N], minus_mean, dst=y[row:row + 1, 0:N], count=N, pipe_barrier_after=(row == rows - 1))
            T.compute.data_copy_pad(means[0:rows], dst=Mean[start:start + rows], block_count=1, block_len=rows * 4)
            T.compute.mul(y, y, dst=x, pipe_barrier_after=True)
            T.compute.muls(x, COEF, dst=x, pipe_barrier_after=True)
            for row in T.serial(rows):
                reduced_var = T.compute.reduce_sum(x[row:row + 1, 0:N], x[row:row + 1, 0:N],
                    overload="count", count=N, shape=(1,))
                variance = T.compute.get_acc_val(reduced_var)
                var_eps = T.compute.scalar_expr(variance, operation="add", scalar=EPS)
                std = T.compute.scalar_expr(var_eps, operation="sqrt")
                rstd = T.compute.scalar_expr(std, operation="reciprocal")
                T.compute.set_value(rstd, dst=rstds[row:row + 1])
                if row == 0:
                    T.compute.data_copy_pad(Gamma, dst=gamma_in, after=rstd, block_count=1, block_len=N * 2)
                if row == 1:
                    T.compute.data_copy_pad(Beta, dst=beta_in, after=rstd, block_count=1, block_len=N * 2)
                T.compute.muls_register(y[row:row + 1, 0:N], rstd, dst=y[row:row + 1, 0:N], count=N, pipe_barrier_after=(rows > 2 and row == rows - 1))
                if row == 0:
                    T.compute.cast(gamma_in, dst=gamma, round_mode="CAST_NONE", pipe_barrier_after=(rows == 1))
                if row == 1:
                    T.compute.cast(beta_in, dst=beta, round_mode="CAST_NONE", pipe_barrier_after=(rows == 2))
            T.compute.data_copy_pad(rstds[0:rows], dst=Rstd[start:start + rows], block_count=1, block_len=rows * 4)
            for row in T.serial(rows):
                T.compute.mul(y[row:row + 1, 0:N], gamma, dst=y[row:row + 1, 0:N], pipe_barrier_after=(rows > 1 and row == rows - 1))
            if rows == 1:
                T.compute.data_copy_pad(Beta, dst=beta_in, after=y, block_count=1, block_len=N * 2)
                T.compute.cast(beta_in, dst=beta, round_mode="CAST_NONE", pipe_barrier_after=True)
            for row in T.serial(rows):
                T.compute.add(y[row:row + 1, 0:N], beta, dst=y[row:row + 1, 0:N], pipe_barrier_after=(row == rows - 1))
            out = T.alloc.ub((NR, N), BF16)
            T.compute.cast(y, dst=out, round_mode="CAST_ROUND")
            T.compute.data_copy_pad(out[0:rows, 0:N], dst=Y[start:start + rows, 0:N],
                block_count=rows, block_len=N * 2)
