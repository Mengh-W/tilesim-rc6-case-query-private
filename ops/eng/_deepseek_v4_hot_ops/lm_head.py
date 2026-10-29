# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""DeepSeek-V4 lm_head 重点算子工程可达模型。

参考：pypto-lib/models/deepseek/v4/lm_head.py

LM head 投影（TP 分片）：per-token INT8 量化 + TP sharded matmul + dequant。

内部计算流程：
  1. per-token INT8 量化：x[T,D] → x_i8[T,D] + x_scale[T,1]
  2. TP sharded matmul：w_lm_head[VOCAB_TP, D] @ x_i8^T → logits_i32[T, VOCAB_TP]
     VOCAB_TP = VOCAB / LM_HEAD_TP_SIZE = 129280 / 8 = 16160
  3. dequant：logits_i32 * x_scale * w_scale → logits[T, VOCAB_TP] BF16

输入张量：
  - x[T, D] BF16：最后一层 hidden states（已过 final RMSNorm）
  - w_lm_head[VOCAB_TP, D] INT8：TP 分片后的 lm_head 权重（W8A8 量化）
  - w_scale[VOCAB_TP] FP32：权重 per-channel 反量化 scale

输出张量：
  - logits[T, VOCAB_TP] BF16：本地 TP 分片的 logits（all-reduce 在算子入口类中做）

跨 task 数据流（pipe 只做同步，数据通过显式 T.copy 写入 GM workspace）：
  - x_i8_pipe    : Task1(AIV) --[token=tc, fanout=n_tiles_mm]--> Task2(AIC)
  - x_scale_pipe : Task1(AIV) --[token=tc, fanout=n_tiles_mm]--> Task3(AIV)
  - logits_i32_pipe: Task2(AIC) --[token=tc*n_tiles_mm+nb]--> Task3(AIV)
  Task1 按 t 维产出整块 x_i8[T_TILE, D] 与 x_scale[T_TILE, 1]；同一 t 块被 n_tiles_mm
  个 Task2/Task3 消费，故用 BroadcastPipe。logits 一一对应，用 QueuePipe。

近似说明：
  - PyPTO 源码 lm_head_weight 为 BF16，直接 BF16×BF16→FP32 matmul
  - 本模型按 W8A8 部署形态建模：x 量化到 INT8，权重 INT8，INT8×INT8→INT32 后 dequant
  - TP all-reduce / hidden publish / logits route 均在算子入口类中处理，DSL 只表达本地分片
  - VOCAB_TAIL（VOCAB_PER_TP % VOCAB_CHUNK != 0 的尾块）不单独建模，
    选择能整除 VOCAB_TP 的 N_TILE 即可（16160 = 128×126.56 → 用 N_TILE=128 覆盖 126 块 + 尾 32）
"""
from __future__ import annotations

from core.frontend.dsl import T


# 符号定义（默认值参考 FLASH 预设：D=4096, VOCAB=129280, LM_HEAD_TP_SIZE=8）
# VOCAB_TP = VOCAB / LM_HEAD_TP_SIZE = 16160
T_TOKENS, D, VOCAB_TP, \
    T_TILE, M_TILE, N_TILE, K_TILE, \
    DTYPE_X, DTYPE_WI8, DTYPE_SCALE, DTYPE_OUT, \
    INT8_SCALE_MAX, INT8_AMAX_EPS = T.define_symbol(13)


@T.prim_func
def lm_head(
    x: T.Tensor((T_TOKENS, D), DTYPE_X),                        # BF16 输入（final RMSNorm 后）
    w_lm_head: T.Tensor((VOCAB_TP, D), DTYPE_WI8),              # INT8 TP 分片权重
    w_scale: T.Tensor((VOCAB_TP,), DTYPE_SCALE),                # FP32 per-channel scale
    logits: T.Tensor((T_TOKENS, VOCAB_TP), DTYPE_OUT),          # BF16 输出
):
    # ============== 跨 task 数据流 pipe ==============
    # x_i8: AIV(quant) -> AIC(matmul)，同一 t 块被 n_tiles_mm 个 Task2 消费 -> BroadcastPipe
    x_i8_pipe = T.BroadcastPipe(
        capacity=4,
        fanout=T.ceildiv(VOCAB_TP, N_TILE),
        bind="same_cv_group",
        workspace="x_i8_ws",
        stage_count=4,
    )
    # x_scale: AIV(quant) -> AIV(dequant)，同一 t 块被 n_tiles_mm 个 Task3 消费 -> BroadcastPipe
    x_scale_pipe = T.BroadcastPipe(
        capacity=4,
        fanout=T.ceildiv(VOCAB_TP, N_TILE),
        bind="same_cv_group",
        workspace="x_scale_ws",
        stage_count=4,
    )
    # logits_i32: AIC(matmul) -> AIV(dequant)，token=(tc,nb) 一一对应 -> QueuePipe
    logits_i32_pipe = T.QueuePipe(
        capacity=4,
        bind="same_cv_group",
        workspace="logits_i32_ws",
        stage_count=4,
    )

    # ============== Task 1: per-token INT8 量化（AIV） ==============
    # x[T,D] → x_i8[T,D] INT8 + x_scale[T,1] FP32
    # 两趟：pass1 算 amax；pass2 量化到 INT8
    t_tiles_q = T.ceildiv(T_TOKENS, T_TILE)
    d_tiles = T.ceildiv(D, K_TILE)

    with T.task(
        "lm_head_quant",
        grid=(t_tiles_q,),
        core_type="AIV",
    ) as (tc,):
        t0 = tc * T_TILE
        # pass1: row amax
        amax_ub = T.alloc.ub((T_TILE, 1), "float32")
        eps_ub = T.alloc.ub((1,), "float32")
        for nb in T.serial(d_tiles):
            d0 = nb * K_TILE
            chunk = T.alloc.ub((T_TILE, K_TILE), "float32")
            T.copy(x[t0:t0 + T_TILE, d0:d0 + K_TILE], chunk[0:T_TILE, 0:K_TILE])
            x_fp32 = T.compute.cast(chunk[0:T_TILE, 0:K_TILE], dtype="float32")
            x_abs = T.compute.abs(x_fp32[0:T_TILE, 0:K_TILE])
            x_max = T.compute.reduce_max(x_abs, axis=-1, shape=(T_TILE, 1))
            amax_ub = T.compute.max(amax_ub[0:T_TILE, 0:1], x_max[0:T_TILE, 0:1])

        # scale_q = INT8_SCALE_MAX / max(amax, eps)
        # x_scale 存反量化 scale = 1 / scale_q
        scale_max_ub = T.alloc.ub((1,), "float32")
        one_ub = T.alloc.ub((1,), "float32")
        amax_floor = T.compute.max(amax_ub[0:T_TILE, 0:1], eps_ub[0:1])
        scale_q = T.compute.div(scale_max_ub[0:1], amax_floor[0:T_TILE, 0:1])
        scale_dq = T.compute.div(one_ub[0:1], scale_q[0:T_TILE, 0:1])
        # push x_scale 到 pipe（整块 [T_TILE, 1]，token=tc）
        T.copy(scale_dq, x_scale_pipe)
        x_scale_pipe.push(
            token=tc,
            workspace_slot=tc % 4,
            pipeline_stage=0,
            pipeline_role="quant_write_x_scale_ws",
        )

        # pass2: quantize x * scale_q → int32 → fp16 → int8，累加到 x_i8_ub 整块
        x_i8_ub = T.alloc.ub((T_TILE, D), "int8")
        for nb in T.serial(d_tiles):
            d0 = nb * K_TILE
            chunk = T.alloc.ub((T_TILE, K_TILE), "float32")
            T.copy(x[t0:t0 + T_TILE, d0:d0 + K_TILE], chunk[0:T_TILE, 0:K_TILE])
            x_fp32 = T.compute.cast(chunk[0:T_TILE, 0:K_TILE], dtype="float32")
            scale_bc = T.compute.broadcast(scale_q[0:T_TILE, 0:1], axis=-1, shape=(T_TILE, K_TILE))
            scaled = T.compute.mul(x_fp32[0:T_TILE, 0:K_TILE], scale_bc[0:T_TILE, 0:K_TILE])
            i32 = T.compute.cast(scaled[0:T_TILE, 0:K_TILE], dtype="int32")
            fp16 = T.compute.cast(i32[0:T_TILE, 0:K_TILE], dtype="float16")
            i8 = T.compute.cast(fp16[0:T_TILE, 0:K_TILE], dtype="int8")
            T.copy(i8[0:T_TILE, 0:K_TILE], x_i8_ub[0:T_TILE, d0:d0 + K_TILE])
        # push x_i8 整块 [T_TILE, D] 到 pipe（token=tc）
        T.copy(x_i8_ub, x_i8_pipe)
        x_i8_pipe.push(
            token=tc,
            workspace_slot=tc % 4,
            pipeline_stage=0,
            pipeline_role="quant_write_x_i8_ws",
        )

    # ============== Task 2: lm_head matmul INT8×INT8→INT32（AIC） ==============
    # w_lm_head[VOCAB_TP, D] @ x_i8^T → logits_i32[T, VOCAB_TP]
    # M=T, N=VOCAB_TP, K=D；按 (M_TILE, N_TILE) 切分，K 维累加
    t_tiles_mm = T.ceildiv(T_TOKENS, M_TILE)
    n_tiles_mm = T.ceildiv(VOCAB_TP, N_TILE)
    k_tiles_mm = T.ceildiv(D, K_TILE)

    with T.task(
        "lm_head_matmul",
        grid=(t_tiles_mm, n_tiles_mm),
        core_type="AIC",
    ) as (tc, nb):
        t0 = tc * M_TILE
        n0 = nb * N_TILE
        # 尾块 valid_shape：最后一个 N_TILE 可能不足 N_TILE 列
        n_end = T.min(n0 + N_TILE, VOCAB_TP)
        n_size = n_end - n0

        # pop x_i8 整块 [M_TILE, D]（token=tc，consumer=nb 区分同一 t 块的 n 个消费者）
        x_i8_token = x_i8_pipe.pop(
            token=tc,
            consumer=nb,
            shape=(M_TILE, D),
            dtype="int8",
            mem_loc="GM",
        )
        x_i8_l1 = T.alloc.l1((M_TILE, D), "int8")
        T.copy(
            x_i8_token,
            x_i8_l1[0:M_TILE, 0:D],
            workspace="x_i8_ws",
            workspace_slot=tc % 4,
            pipeline_stage=1,
            pipeline_role="matmul_read_x_i8_ws",
        )

        b_l1 = T.alloc.l1((K_TILE, N_TILE), "int8")
        a_l0a = T.alloc.l0a((M_TILE, K_TILE), "int8")
        b_l0b = T.alloc.l0b((K_TILE, N_TILE), "int8")
        acc_l0c = T.alloc.l0c((M_TILE, N_TILE), "int32")

        for kb in T.serial(k_tiles_mm):
            k_start = kb * K_TILE
            k_end = k_start + K_TILE
            # x_i8[T, D] 作为 A 矩阵：从 L1 整块切片直接搬到 L0A（L1->L0A）
            T.copy(x_i8_l1[0:M_TILE, k_start:k_end], a_l0a[0:M_TILE, 0:K_TILE])
            # w_lm_head[VOCAB_TP, D] 作为 B 矩阵（N 维=VOCAB_TP, K 维=D）
            # [近似] transpose_b 语义；valid_shape 标注有效搬运列数（尾块）
            T.copy(
                w_lm_head[n0:n_end, k_start:k_end],
                b_l1[0:K_TILE, 0:n_size],
                valid_shape=(n_size, K_TILE),
            )
            T.copy(b_l1[0:K_TILE, 0:n_size], b_l0b[0:K_TILE, 0:n_size])
            T.compute.gemm(
                a_l0a[0:M_TILE, 0:K_TILE],
                b_l0b[0:K_TILE, 0:n_size],
                acc_l0c[0:M_TILE, 0:n_size],
                init=(kb == 0),
            )
        # push logits_i32[t, n_slice] 到 pipe（token=tc*n_tiles_mm+nb，一一对应）
        T.copy(acc_l0c, logits_i32_pipe)
        logits_i32_pipe.push(
            token=tc * n_tiles_mm + nb,
            workspace_slot=nb % 4,
            pipeline_stage=1,
            pipeline_role="matmul_write_logits_i32_ws",
        )

    # ============== Task 3: dequant（AIV） ==============
    # logits = logits_i32 * x_scale * w_scale → BF16
    t_tiles_dq = T.ceildiv(T_TOKENS, M_TILE)

    with T.task(
        "lm_head_dequant",
        grid=(t_tiles_dq, n_tiles_mm),
        core_type="AIV",
    ) as (tc, nb):
        t0 = tc * M_TILE
        n0 = nb * N_TILE
        n_end = T.min(n0 + N_TILE, VOCAB_TP)
        n_size = n_end - n0

        i32_ub = T.alloc.ub((M_TILE, N_TILE), "int32")
        w_scale_ub = T.alloc.ub((N_TILE,), "float32")
        row_scale_ub = T.alloc.ub((M_TILE, 1), "float32")
        # pop logits_i32[t, n_slice]（token=tc*n_tiles_mm+nb，QueuePipe 一一对应）
        logits_token = logits_i32_pipe.pop(
            token=tc * n_tiles_mm + nb,
            shape=(M_TILE, n_size),
            dtype="int32",
            mem_loc="GM",
        )
        T.copy(
            logits_token,
            i32_ub[0:M_TILE, 0:n_size],
            workspace="logits_i32_ws",
            workspace_slot=nb % 4,
            pipeline_stage=2,
            pipeline_role="dequant_read_logits_i32_ws",
        )
        T.copy(w_scale[n0:n_end], w_scale_ub[0:n_size])
        # pop x_scale[t]（token=tc，consumer=nb 区分同一 t 块的 n 个消费者）
        x_scale_token = x_scale_pipe.pop(
            token=tc,
            consumer=nb,
            shape=(M_TILE, 1),
            dtype="float32",
            mem_loc="GM",
        )
        T.copy(
            x_scale_token,
            row_scale_ub[0:M_TILE, 0:1],
            workspace="x_scale_ws",
            workspace_slot=tc % 4,
            pipeline_stage=1,
            pipeline_role="dequant_read_x_scale_ws",
        )

        # dequant: fp32 = int32 * row_scale * col_scale → BF16
        fp32 = T.compute.cast(i32_ub[0:M_TILE, 0:n_size], dtype="float32")
        row_bc = T.compute.broadcast(
            row_scale_ub[0:M_TILE, 0:1], axis=-1, shape=(M_TILE, n_size),
        )
        col_bc = T.compute.broadcast(
            w_scale_ub[0:n_size], axis=0, shape=(M_TILE, n_size),
        )
        dq = T.compute.mul(fp32[0:M_TILE, 0:n_size], row_bc[0:M_TILE, 0:n_size])
        logits_fp32 = T.compute.mul(dq[0:M_TILE, 0:n_size], col_bc[0:M_TILE, 0:n_size])
        out_bf = T.compute.cast(logits_fp32[0:M_TILE, 0:n_size], dtype=DTYPE_OUT)
        T.copy(out_bf[0:M_TILE, 0:n_size], logits[t0:t0 + M_TILE, n0:n_end])
