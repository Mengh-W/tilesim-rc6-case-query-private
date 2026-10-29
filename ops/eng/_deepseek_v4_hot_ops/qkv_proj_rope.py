# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""DeepSeek-V4 qkv_proj_rope 重点算子工程可达模型。

参考：pypto-lib/models/deepseek/v4/qkv_proj_rope.py

MLA Q/KV LoRA 投影 + YaRN RoPE：
  Q 路径：  x[D]  -> wq_a[D,Q_LORA]      -> qr[Q_LORA]
           qr   -> RMSNorm + per-token INT8 量化 -> qr_i8[Q_LORA]
           qr_i8 -> wq_b[Q_LORA, H*HEAD_DIM]  -> q[H*HEAD_DIM] -> dequant
  KV 路径： x[D] -> wkv[D, HEAD_DIM]     -> kv[HEAD_DIM]
           kv   -> RMSNorm + interleaved A3 RoPE -> kv_rotated[HEAD_DIM]

跨 task 数据流（pipe 只做同步，数据通过显式 T.copy 写入 GM workspace）：
  - qr_fp32_pipe     : Task1(AIC) --[token=tc]--> Task2(AIV)
  - qr_i8_pipe       : Task2(AIV) --[token=tc]--> Task3(AIC)
  - q_proj_i32_pipe  : Task3(AIC) --[token=tc]--> Task4(AIV)
  - kv_fp32_pipe     : Task5(AIC) --[token=tc]--> Task6(AIV)
  所有 task grid=(t_tiles,)，n 维在 task 内部循环（smoke 优先跑通，n 维并行后续做）。
  QR_OK=1/KV_OK=1 时不需要 split-K，已去掉 qr_proj_seed/qr_proj_reduce。

[近似模型]
- pl.pipeline(stage=2) 双缓冲不显式表达
- RoPE interleaved A3 旋转用一次 vec mul+add 近似
- per-head RMSNorm（Q 路径最后一步）合并到 dequant 之后
"""
from __future__ import annotations

from core.frontend.dsl import T


# 符号定义（默认值参考 FLASH 预设）
T_TOKENS, D, H, HEAD_DIM, ROPE_DIM, Q_LORA, \
    QR_M_TILE, QR_N_TILE, QR_K_TILE, QR_OK, \
    KV_M_TILE, KV_N_TILE, KV_K_TILE, KV_OK, \
    QPROJ_M_TILE, QPROJ_N_TILE, QPROJ_K_TILE, \
    DTYPE_X, DTYPE_WBF, DTYPE_WI8, DTYPE_OUT = T.define_symbol(21)


@T.prim_func
def qkv_proj_rope(
    x: T.Tensor((T_TOKENS, D), DTYPE_X),                # BF16 输入（rms_norm 之后）
    wq_a: T.Tensor((D, Q_LORA), DTYPE_WBF),             # BF16
    wq_b: T.Tensor((Q_LORA, H * HEAD_DIM), DTYPE_WI8),  # INT8
    wq_b_scale: T.Tensor((H * HEAD_DIM,), "float32"),
    wkv: T.Tensor((D, HEAD_DIM), DTYPE_WBF),            # BF16
    gamma_cq: T.Tensor((Q_LORA,), "float32"),           # per-token RMSNorm gamma
    gamma_ckv: T.Tensor((HEAD_DIM,), "float32"),
    rope_cos: T.Tensor((T_TOKENS, ROPE_DIM), "float32"),
    rope_sin: T.Tensor((T_TOKENS, ROPE_DIM), "float32"),
    q: T.Tensor((T_TOKENS, H * HEAD_DIM), DTYPE_OUT),   # BF16
    kv: T.Tensor((T_TOKENS, HEAD_DIM), DTYPE_OUT),      # BF16
    qr_scale: T.Tensor((T_TOKENS, 1), "float32"),       # per-token INT8 scale，给下游 sparse_attn 用
):
    # ============== 跨 task 数据流 pipe ==============
    qr_fp32_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="qr_fp32_ws", stage_count=4,
    )
    qr_i8_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="qr_i8_ws", stage_count=4,
    )
    q_proj_i32_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="q_proj_i32_ws", stage_count=4,
    )
    kv_fp32_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="kv_fp32_ws", stage_count=4,
    )

    # 注：smoke 配置 QR_M_TILE == QPROJ_M_TILE == KV_M_TILE，t_tiles 一致
    t_tiles = T.ceildiv(T_TOKENS, QR_M_TILE)

    # ============== Task 1: qr_proj_matmul (AIC) ==============
    # x[T,D] @ wq_a[D,Q_LORA] -> qr_fp32[T,Q_LORA]
    # QR_OK=1: 不需要 split-K，grid=(t_tiles,)，n 维内部循环
    with T.task(
        "qr_proj_matmul", grid=(t_tiles,), core_type="AIC",
    ) as (tc,):
        t0 = tc * QR_M_TILE
        k_chunks = T.ceildiv(D, QR_K_TILE)
        n_tiles = T.ceildiv(Q_LORA, QR_N_TILE)
        # 整行 L0C [QR_M_TILE, Q_LORA]，n_slice gemm 输出到对应列切片
        acc_l0c = T.alloc.l0c((QR_M_TILE, Q_LORA), "float32")
        x_l1 = T.alloc.l1((QR_M_TILE, QR_K_TILE), DTYPE_X)
        w_l1 = T.alloc.l1((QR_K_TILE, QR_N_TILE), DTYPE_WBF)
        x_l0a = T.alloc.l0a((QR_M_TILE, QR_K_TILE), DTYPE_X)
        w_l0b = T.alloc.l0b((QR_K_TILE, QR_N_TILE), DTYPE_WBF)
        for nb in T.serial(n_tiles):
            n0 = nb * QR_N_TILE
            for kb in T.serial(k_chunks):
                k_start = kb * QR_K_TILE
                k_end = k_start + QR_K_TILE
                T.copy(x[t0:t0 + QR_M_TILE, k_start:k_end], x_l1[0:QR_M_TILE, 0:QR_K_TILE])
                T.copy(wq_a[k_start:k_end, n0:n0 + QR_N_TILE], w_l1[0:QR_K_TILE, 0:QR_N_TILE])
                T.copy(x_l1[0:QR_M_TILE, 0:QR_K_TILE], x_l0a[0:QR_M_TILE, 0:QR_K_TILE])
                T.copy(w_l1[0:QR_K_TILE, 0:QR_N_TILE], w_l0b[0:QR_K_TILE, 0:QR_N_TILE])
                T.compute.gemm(
                    x_l0a[0:QR_M_TILE, 0:QR_K_TILE],
                    w_l0b[0:QR_K_TILE, 0:QR_N_TILE],
                    acc_l0c[0:QR_M_TILE, n0:n0 + QR_N_TILE],
                    init=(kb == 0),
                )
        T.copy(acc_l0c, qr_fp32_pipe)
        qr_fp32_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=0,
            pipeline_role="qr_proj_write_qr_fp32_ws",
        )

    # ============== Task 2: qr_rms_norm_quant (AIV) ==============
    # per-token RMSNorm + INT8 量化
    with T.task(
        "qr_rms_norm_quant", grid=(t_tiles,), core_type="AIV",
    ) as (tc,):
        t0 = tc * QR_M_TILE
        n_tiles = T.ceildiv(Q_LORA, QR_N_TILE)

        # pop qr_fp32 整块 [QR_M_TILE, Q_LORA]
        qr_fp32_token = qr_fp32_pipe.pop(
            token=tc, shape=(QR_M_TILE, Q_LORA), dtype="float32", mem_loc="GM",
        )
        qr_fp32_ub = T.alloc.ub((QR_M_TILE, Q_LORA), "float32")
        T.copy(
            qr_fp32_token, qr_fp32_ub[0:QR_M_TILE, 0:Q_LORA],
            workspace="qr_fp32_ws", workspace_slot=tc % 4,
            pipeline_stage=1, pipeline_role="quant_read_qr_fp32_ws",
        )

        # pass1: row sum of squares + row max of (x * gamma)
        sq_sum_ub = T.alloc.ub((QR_M_TILE, 1), "float32")
        amax_ub = T.alloc.ub((QR_M_TILE, 1), "float32")
        for nb in T.serial(n_tiles):
            n0 = nb * QR_N_TILE
            chunk = T.alloc.ub((QR_M_TILE, QR_N_TILE), "float32")
            gamma_ub = T.alloc.ub((QR_N_TILE,), "float32")
            T.copy(qr_fp32_ub[0:QR_M_TILE, n0:n0 + QR_N_TILE], chunk[0:QR_M_TILE, 0:QR_N_TILE])
            T.copy(gamma_cq[n0:n0 + QR_N_TILE], gamma_ub[0:QR_N_TILE])
            sq = T.compute.mul(chunk[0:QR_M_TILE, 0:QR_N_TILE], chunk[0:QR_M_TILE, 0:QR_N_TILE])
            sq_red = T.compute.reduce_sum(sq, axis=-1, shape=(QR_M_TILE, 1))
            sq_sum_ub = T.compute.add(sq_sum_ub[0:QR_M_TILE, 0:1], sq_red[0:QR_M_TILE, 0:1])
            gamma_bc = T.compute.broadcast(gamma_ub[0:QR_N_TILE], axis=0, shape=(QR_M_TILE, QR_N_TILE))
            xg = T.compute.mul(chunk[0:QR_M_TILE, 0:QR_N_TILE], gamma_bc[0:QR_M_TILE, 0:QR_N_TILE])
            xg_abs = T.compute.abs(xg[0:QR_M_TILE, 0:QR_N_TILE])
            xg_max = T.compute.reduce_max(xg_abs, axis=-1, shape=(QR_M_TILE, 1))
            amax_ub = T.compute.max(amax_ub[0:QR_M_TILE, 0:1], xg_max[0:QR_M_TILE, 0:1])

        # inv_rms = 1 / sqrt(sq_sum / Q_LORA + eps)；amax / inv_rms 给 scale
        d_inv_ub = T.alloc.ub((1,), "float32")
        eps_ub = T.alloc.ub((1,), "float32")
        scale_max_ub = T.alloc.ub((1,), "float32")
        mean_sq = T.compute.muls(sq_sum_ub[0:QR_M_TILE, 0:1], d_inv_ub[0:1])
        mean_eps = T.compute.add(mean_sq[0:QR_M_TILE, 0:1], eps_ub[0:1])
        sqrt_v = T.compute.sqrt(mean_eps[0:QR_M_TILE, 0:1])
        inv_rms = T.compute.div(d_inv_ub[0:1], sqrt_v[0:QR_M_TILE, 0:1])
        amax_floor = T.compute.max(amax_ub[0:QR_M_TILE, 0:1], eps_ub[0:1])
        amax_normed = T.compute.mul(inv_rms[0:QR_M_TILE, 0:1], amax_floor[0:QR_M_TILE, 0:1])
        scale_q = T.compute.div(scale_max_ub[0:1], amax_normed[0:QR_M_TILE, 0:1])
        T.copy(scale_q[0:1, 0:1], qr_scale[t0:t0 + QR_M_TILE, 0:1])

        # pass2: 量化 累加到 qr_i8_ub 整块
        qr_i8_ub = T.alloc.ub((QR_M_TILE, Q_LORA), "int8")
        for nb in T.serial(n_tiles):
            n0 = nb * QR_N_TILE
            chunk = T.alloc.ub((QR_M_TILE, QR_N_TILE), "float32")
            gamma_ub = T.alloc.ub((QR_N_TILE,), "float32")
            T.copy(qr_fp32_ub[0:QR_M_TILE, n0:n0 + QR_N_TILE], chunk[0:QR_M_TILE, 0:QR_N_TILE])
            T.copy(gamma_cq[n0:n0 + QR_N_TILE], gamma_ub[0:QR_N_TILE])
            gamma_bc = T.compute.broadcast(gamma_ub[0:QR_N_TILE], axis=0, shape=(QR_M_TILE, QR_N_TILE))
            xg = T.compute.mul(chunk[0:QR_M_TILE, 0:QR_N_TILE], gamma_bc[0:QR_M_TILE, 0:QR_N_TILE])
            inv_rms_bc = T.compute.broadcast(inv_rms[0:QR_M_TILE, 0:1], axis=-1, shape=(QR_M_TILE, QR_N_TILE))
            normed = T.compute.mul(xg[0:QR_M_TILE, 0:QR_N_TILE], inv_rms_bc[0:QR_M_TILE, 0:QR_N_TILE])
            scale_bc = T.compute.broadcast(scale_q[0:QR_M_TILE, 0:1], axis=-1, shape=(QR_M_TILE, QR_N_TILE))
            scaled = T.compute.mul(normed[0:QR_M_TILE, 0:QR_N_TILE], scale_bc[0:QR_M_TILE, 0:QR_N_TILE])
            i32 = T.compute.cast(scaled[0:QR_M_TILE, 0:QR_N_TILE], dtype="int32")
            fp16 = T.compute.cast(i32[0:QR_M_TILE, 0:QR_N_TILE], dtype="float16")
            i8 = T.compute.cast(fp16[0:QR_M_TILE, 0:QR_N_TILE], dtype="int8")
            T.copy(i8[0:QR_M_TILE, 0:QR_N_TILE], qr_i8_ub[0:QR_M_TILE, n0:n0 + QR_N_TILE])
        T.copy(qr_i8_ub, qr_i8_pipe)
        qr_i8_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=1,
            pipeline_role="quant_write_qr_i8_ws",
        )

    # ============== Task 3: qproj_matmul (AIC) ==============
    # qr_i8[T, Q_LORA] @ wq_b[Q_LORA, H*HEAD_DIM] -> q_proj_i32[T, H*HEAD_DIM]
    # grid=(t_tiles,)，n 维内部循环，gemm 输出到大 L0C 列切片
    with T.task(
        "qproj_matmul", grid=(t_tiles,), core_type="AIC",
    ) as (tc,):
        t0 = tc * QPROJ_M_TILE
        n_tiles = T.ceildiv(H * HEAD_DIM, QPROJ_N_TILE)
        k_tiles = T.ceildiv(Q_LORA, QPROJ_K_TILE)

        # pop qr_i8 整块 [QPROJ_M_TILE, Q_LORA]
        qr_i8_token = qr_i8_pipe.pop(
            token=tc, shape=(QPROJ_M_TILE, Q_LORA), dtype="int8", mem_loc="GM",
        )
        qr_i8_l1 = T.alloc.l1((QPROJ_M_TILE, Q_LORA), "int8")
        T.copy(
            qr_i8_token, qr_i8_l1[0:QPROJ_M_TILE, 0:Q_LORA],
            workspace="qr_i8_ws", workspace_slot=tc % 4,
            pipeline_stage=2, pipeline_role="qproj_read_qr_i8_ws",
        )

        # 整行 L0C [QPROJ_M_TILE, H*HEAD_DIM]，n_slice gemm 输出到对应列切片
        acc_l0c = T.alloc.l0c((QPROJ_M_TILE, H * HEAD_DIM), "int32")
        a_l0a = T.alloc.l0a((QPROJ_M_TILE, QPROJ_K_TILE), "int8")
        b_l1 = T.alloc.l1((QPROJ_K_TILE, QPROJ_N_TILE), "int8")
        b_l0b = T.alloc.l0b((QPROJ_K_TILE, QPROJ_N_TILE), "int8")
        for nb in T.serial(n_tiles):
            n0 = nb * QPROJ_N_TILE
            for kb in T.serial(k_tiles):
                k_start = kb * QPROJ_K_TILE
                k_end = k_start + QPROJ_K_TILE
                T.copy(qr_i8_l1[0:QPROJ_M_TILE, k_start:k_end], a_l0a[0:QPROJ_M_TILE, 0:QPROJ_K_TILE])
                T.copy(wq_b[k_start:k_end, n0:n0 + QPROJ_N_TILE], b_l1[0:QPROJ_K_TILE, 0:QPROJ_N_TILE])
                T.copy(b_l1[0:QPROJ_K_TILE, 0:QPROJ_N_TILE], b_l0b[0:QPROJ_K_TILE, 0:QPROJ_N_TILE])
                T.compute.gemm(
                    a_l0a[0:QPROJ_M_TILE, 0:QPROJ_K_TILE],
                    b_l0b[0:QPROJ_K_TILE, 0:QPROJ_N_TILE],
                    acc_l0c[0:QPROJ_M_TILE, n0:n0 + QPROJ_N_TILE],
                    init=(kb == 0),
                )
        T.copy(acc_l0c, q_proj_i32_pipe)
        q_proj_i32_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=2,
            pipeline_role="qproj_write_q_proj_i32_ws",
        )

    # ============== Task 4: qproj_dequant (AIV) ==============
    # q = q_proj_i32 * qr_scale * wq_b_scale  (per-row × per-channel)
    with T.task(
        "qproj_dequant", grid=(t_tiles,), core_type="AIV",
    ) as (tc,):
        t0 = tc * QPROJ_M_TILE
        n_tiles = T.ceildiv(H * HEAD_DIM, QPROJ_N_TILE)

        # pop q_proj_i32 整块 [QPROJ_M_TILE, H*HEAD_DIM]
        q_proj_i32_token = q_proj_i32_pipe.pop(
            token=tc, shape=(QPROJ_M_TILE, H * HEAD_DIM), dtype="int32", mem_loc="GM",
        )
        i32_ub_full = T.alloc.ub((QPROJ_M_TILE, H * HEAD_DIM), "int32")
        T.copy(
            q_proj_i32_token, i32_ub_full[0:QPROJ_M_TILE, 0:H * HEAD_DIM],
            workspace="q_proj_i32_ws", workspace_slot=tc % 4,
            pipeline_stage=3, pipeline_role="dequant_read_q_proj_i32_ws",
        )
        row_scale_ub = T.alloc.ub((QPROJ_M_TILE, 1), "float32")
        T.copy(qr_scale[t0:t0 + QPROJ_M_TILE, 0:1], row_scale_ub[0:QPROJ_M_TILE, 0:1])

        for nb in T.serial(n_tiles):
            n0 = nb * QPROJ_N_TILE
            i32_ub = T.alloc.ub((QPROJ_M_TILE, QPROJ_N_TILE), "int32")
            w_scale_ub = T.alloc.ub((QPROJ_N_TILE,), "float32")
            T.copy(i32_ub_full[0:QPROJ_M_TILE, n0:n0 + QPROJ_N_TILE], i32_ub[0:QPROJ_M_TILE, 0:QPROJ_N_TILE])
            T.copy(wq_b_scale[n0:n0 + QPROJ_N_TILE], w_scale_ub[0:QPROJ_N_TILE])
            fp32 = T.compute.cast(i32_ub[0:QPROJ_M_TILE, 0:QPROJ_N_TILE], dtype="float32")
            row_bc = T.compute.broadcast(row_scale_ub[0:QPROJ_M_TILE, 0:1], axis=-1, shape=(QPROJ_M_TILE, QPROJ_N_TILE))
            col_bc = T.compute.broadcast(w_scale_ub[0:QPROJ_N_TILE], axis=0, shape=(QPROJ_M_TILE, QPROJ_N_TILE))
            dq = T.compute.mul(fp32[0:QPROJ_M_TILE, 0:QPROJ_N_TILE], row_bc[0:QPROJ_M_TILE, 0:QPROJ_N_TILE])
            dq = T.compute.mul(dq[0:QPROJ_M_TILE, 0:QPROJ_N_TILE], col_bc[0:QPROJ_M_TILE, 0:QPROJ_N_TILE])
            out_bf = T.compute.cast(dq[0:QPROJ_M_TILE, 0:QPROJ_N_TILE], dtype=DTYPE_OUT)
            T.copy(out_bf[0:QPROJ_M_TILE, 0:QPROJ_N_TILE], q[t0:t0 + QPROJ_M_TILE, n0:n0 + QPROJ_N_TILE])

    # ============== Task 5: kv_proj_matmul (AIC) ==============
    # x[T,D] @ wkv[D, HEAD_DIM] -> kv_fp32[T, HEAD_DIM]
    # KV_OK=1: 不需要 split-K，grid=(t_tiles,)，n 维内部循环
    with T.task(
        "kv_proj_matmul", grid=(t_tiles,), core_type="AIC",
    ) as (tc,):
        t0 = tc * KV_M_TILE
        k_chunks = T.ceildiv(D, KV_K_TILE)
        n_tiles = T.ceildiv(HEAD_DIM, KV_N_TILE)
        # 整行 L0C [KV_M_TILE, HEAD_DIM]，n_slice gemm 输出到对应列切片
        acc_l0c = T.alloc.l0c((KV_M_TILE, HEAD_DIM), "float32")
        x_l1 = T.alloc.l1((KV_M_TILE, KV_K_TILE), DTYPE_X)
        w_l1 = T.alloc.l1((KV_K_TILE, KV_N_TILE), DTYPE_WBF)
        x_l0a = T.alloc.l0a((KV_M_TILE, KV_K_TILE), DTYPE_X)
        w_l0b = T.alloc.l0b((KV_K_TILE, KV_N_TILE), DTYPE_WBF)
        for nb in T.serial(n_tiles):
            n0 = nb * KV_N_TILE
            for kb in T.serial(k_chunks):
                k_start = kb * KV_K_TILE
                k_end = k_start + KV_K_TILE
                T.copy(x[t0:t0 + KV_M_TILE, k_start:k_end], x_l1[0:KV_M_TILE, 0:KV_K_TILE])
                T.copy(wkv[k_start:k_end, n0:n0 + KV_N_TILE], w_l1[0:KV_K_TILE, 0:KV_N_TILE])
                T.copy(x_l1[0:KV_M_TILE, 0:KV_K_TILE], x_l0a[0:KV_M_TILE, 0:KV_K_TILE])
                T.copy(w_l1[0:KV_K_TILE, 0:KV_N_TILE], w_l0b[0:KV_K_TILE, 0:KV_N_TILE])
                T.compute.gemm(
                    x_l0a[0:KV_M_TILE, 0:KV_K_TILE],
                    w_l0b[0:KV_K_TILE, 0:KV_N_TILE],
                    acc_l0c[0:KV_M_TILE, n0:n0 + KV_N_TILE],
                    init=(kb == 0),
                )
        T.copy(acc_l0c, kv_fp32_pipe)
        kv_fp32_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=0,
            pipeline_role="kv_proj_write_kv_fp32_ws",
        )

    # ============== Task 6: kv_rms_rope (AIV) ==============
    # KV reduce + RMSNorm + RoPE (fused on AIV)
    with T.task(
        "kv_rms_rope", grid=(t_tiles,), core_type="AIV",
    ) as (tc,):
        t0 = tc * KV_M_TILE
        n_tiles = T.ceildiv(HEAD_DIM, KV_N_TILE)

        # pop kv_fp32 整块 [KV_M_TILE, HEAD_DIM]
        kv_fp32_token = kv_fp32_pipe.pop(
            token=tc, shape=(KV_M_TILE, HEAD_DIM), dtype="float32", mem_loc="GM",
        )
        kv_fp32_ub = T.alloc.ub((KV_M_TILE, HEAD_DIM), "float32")
        T.copy(
            kv_fp32_token, kv_fp32_ub[0:KV_M_TILE, 0:HEAD_DIM],
            workspace="kv_fp32_ws", workspace_slot=tc % 4,
            pipeline_stage=1, pipeline_role="rope_read_kv_fp32_ws",
        )

        # step1: per-token RMSNorm pass1 (整行 HEAD_DIM 维 sq_sum)
        sq_sum_ub = T.alloc.ub((KV_M_TILE, 1), "float32")
        for nb in T.serial(n_tiles):
            n0 = nb * KV_N_TILE
            chunk = T.alloc.ub((KV_M_TILE, KV_N_TILE), "float32")
            T.copy(kv_fp32_ub[0:KV_M_TILE, n0:n0 + KV_N_TILE], chunk[0:KV_M_TILE, 0:KV_N_TILE])
            sq = T.compute.mul(chunk[0:KV_M_TILE, 0:KV_N_TILE], chunk[0:KV_M_TILE, 0:KV_N_TILE])
            sq_red = T.compute.reduce_sum(sq, axis=-1, shape=(KV_M_TILE, 1))
            sq_sum_ub = T.compute.add(sq_sum_ub[0:KV_M_TILE, 0:1], sq_red[0:KV_M_TILE, 0:1])

        d_inv_ub = T.alloc.ub((1,), "float32")
        eps_ub = T.alloc.ub((1,), "float32")
        mean_sq = T.compute.muls(sq_sum_ub[0:KV_M_TILE, 0:1], d_inv_ub[0:1])
        mean_eps = T.compute.add(mean_sq[0:KV_M_TILE, 0:1], eps_ub[0:1])
        sqrt_v = T.compute.sqrt(mean_eps[0:KV_M_TILE, 0:1])
        inv_rms = T.compute.div(d_inv_ub[0:1], sqrt_v[0:KV_M_TILE, 0:1])

        # step2: pass2 normalize + gamma + RoPE
        for nb in T.serial(n_tiles):
            n0 = nb * KV_N_TILE
            chunk = T.alloc.ub((KV_M_TILE, KV_N_TILE), "float32")
            gamma_ub = T.alloc.ub((KV_N_TILE,), "float32")
            T.copy(kv_fp32_ub[0:KV_M_TILE, n0:n0 + KV_N_TILE], chunk[0:KV_M_TILE, 0:KV_N_TILE])
            T.copy(gamma_ckv[n0:n0 + KV_N_TILE], gamma_ub[0:KV_N_TILE])
            inv_rms_bc = T.compute.broadcast(inv_rms[0:KV_M_TILE, 0:1], axis=-1, shape=(KV_M_TILE, KV_N_TILE))
            normed = T.compute.mul(chunk[0:KV_M_TILE, 0:KV_N_TILE], inv_rms_bc[0:KV_M_TILE, 0:KV_N_TILE])
            gamma_bc = T.compute.broadcast(gamma_ub[0:KV_N_TILE], axis=0, shape=(KV_M_TILE, KV_N_TILE))
            normed = T.compute.mul(normed[0:KV_M_TILE, 0:KV_N_TILE], gamma_bc[0:KV_M_TILE, 0:KV_N_TILE])

            # interleaved A3 RoPE [近似：vec mul+add]
            cos_ub = T.alloc.ub((KV_M_TILE, KV_N_TILE), "float32")
            sin_ub = T.alloc.ub((KV_M_TILE, KV_N_TILE), "float32")
            T.copy(rope_cos[t0:t0 + KV_M_TILE, 0:ROPE_DIM], cos_ub[0:KV_M_TILE, 0:ROPE_DIM], valid_shape=(KV_M_TILE, ROPE_DIM))
            T.copy(rope_sin[t0:t0 + KV_M_TILE, 0:ROPE_DIM], sin_ub[0:KV_M_TILE, 0:ROPE_DIM], valid_shape=(KV_M_TILE, ROPE_DIM))
            cos_part = T.compute.mul(normed[0:KV_M_TILE, 0:KV_N_TILE], cos_ub[0:KV_M_TILE, 0:KV_N_TILE])
            sin_part = T.compute.mul(normed[0:KV_M_TILE, 0:KV_N_TILE], sin_ub[0:KV_M_TILE, 0:KV_N_TILE])
            rotated = T.compute.add(cos_part[0:KV_M_TILE, 0:KV_N_TILE], sin_part[0:KV_M_TILE, 0:KV_N_TILE])
            out_bf = T.compute.cast(rotated[0:KV_M_TILE, 0:KV_N_TILE], dtype=DTYPE_OUT)
            T.copy(out_bf[0:KV_M_TILE, 0:KV_N_TILE], kv[t0:t0 + KV_M_TILE, n0:n0 + KV_N_TILE])
