# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""DeepSeek-V4 gate 重点算子工程可达模型。

参考：pypto-lib/models/deepseek/v4/gate.py

MoE 门控（decode）：RMSNorm + per-token INT8 量化 + gate matmul + sqrtsoftplus + topk。

内部计算流程：
  1. RMSNorm：x[T,D] → mean(x^2) → 1/sqrt → x*rstd*gamma → x_norm[T,D] BF16
  2. per-token INT8 量化：x_norm → amax → scale → x_norm_i8[T,D] + x_norm_scale[T,1]
  3. gate matmul：w_gate[N_EXPERTS,D] @ x_norm_i8^T → gate_i32[T, N_EXPERTS]
     dequant × x_norm_scale × w_gate_scale → gate_fp32[T, N_EXPERTS]
  4. sqrtsoftplus 激活：score = sqrt(softplus(gate_fp32))
  5. topk：选 top-K 专家，归一化权重 = (score / sum(score)) * ROUTE_SCALE

跨 task 数据流（pipe 只做同步，数据通过显式 T.copy 写入 GM workspace）：
  - x_norm_pipe        : Task1(AIV) --[token=tc]--> Task2(AIV)
  - x_norm_i8_pipe     : Task2(AIV) --[token=tc]--> Task3(AIC)
  - x_norm_scale_pipe  : Task2(AIV) --[token=tc]--> Task4(AIV)
  - gate_i32_pipe      : Task3(AIC) --[token=tc]--> Task4(AIV)
  - gate_score_pipe    : Task4(AIV) --[token=tc]--> Task5(AIV)
  所有 task grid=(t_tiles,)，n 维在 task 内部循环（smoke 优先跑通，n 维并行后续做）。

输入张量：
  - x[T, D] BF16：上一层残差输出
  - gamma[D] FP32：RMSNorm 权重
  - w_gate[N_EXPERTS, D] INT8：gate 权重（W8A8 量化部署形态）
  - w_gate_scale[N_EXPERTS] FP32：gate 权重 per-channel 反量化 scale

输出张量：
  - expert_ids[T, K] INT32：选中的专家 id
  - expert_weights[T, K] FP32：归一化后的路由权重

近似说明：
  - PyPTO 源码 gate_w 为 FP32；本模型按 W8A8 部署形态建模为 INT8 + scale
  - sqrtsoftplus 用 relu(x) + log(1+exp(-|x|)) 数值稳定形式
  - bitonic sort32 + mrgsort topk 用 T.compute.topk 占位（costmodel 暂不精确）
  - hash layer 的 tid2eid gather 路径不建模，只覆盖 score layer 的 sort topk
  - pl.pipeline(stage=2) 双缓冲不显式表达
  - gate_bias 暂不建模
"""
from __future__ import annotations

from core.frontend.dsl import T


# 符号定义（默认值参考 FLASH 预设：D=4096, N_EXPERTS=256, TOPK=6）
T_TOKENS, D, N_EXPERTS, TOPK, ROUTE_SCALE, \
    T_TILE, M_TILE, N_TILE, K_TILE, \
    DTYPE_X, DTYPE_GAMMA, DTYPE_WI8, DTYPE_SCALE, DTYPE_OUT, DTYPE_IDX, \
    NORM_EPS, INT8_SCALE_MAX, INT8_AMAX_EPS = T.define_symbol(18)


@T.prim_func
def gate(
    x: T.Tensor((T_TOKENS, D), DTYPE_X),                        # BF16 输入（残差输出）
    gamma: T.Tensor((D,), DTYPE_GAMMA),                         # FP32 RMSNorm 权重
    w_gate: T.Tensor((N_EXPERTS, D), DTYPE_WI8),                # INT8 gate 权重
    w_gate_scale: T.Tensor((N_EXPERTS,), DTYPE_SCALE),          # FP32 per-channel scale
    expert_ids: T.Tensor((T_TOKENS, TOPK), DTYPE_IDX),          # INT32 输出
    expert_weights: T.Tensor((T_TOKENS, TOPK), DTYPE_SCALE),    # FP32 输出
):
    # ============== 跨 task 数据流 pipe ==============
    x_norm_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="x_norm_ws", stage_count=4,
    )
    x_norm_i8_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="x_norm_i8_ws", stage_count=4,
    )
    x_norm_scale_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="x_norm_scale_ws", stage_count=4,
    )
    gate_i32_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="gate_i32_ws", stage_count=4,
    )

    t_tiles = T.ceildiv(T_TOKENS, T_TILE)
    d_tiles = T.ceildiv(D, K_TILE)
    n_tiles = T.ceildiv(N_EXPERTS, N_TILE)

    # ============== Task 1: RMSNorm（AIV） ==============
    with T.task(
        "gate_rms_norm", grid=(t_tiles,), core_type="AIV",
    ) as (tc,):
        t0 = tc * T_TILE
        # pass1: row sum of squares
        sq_sum_ub = T.alloc.ub((T_TILE, 1), "float32")
        for nb in T.serial(d_tiles):
            d0 = nb * K_TILE
            chunk = T.alloc.ub((T_TILE, K_TILE), "float32")
            T.copy(x[t0:t0 + T_TILE, d0:d0 + K_TILE], chunk[0:T_TILE, 0:K_TILE])
            x_fp32 = T.compute.cast(chunk[0:T_TILE, 0:K_TILE], dtype="float32")
            sq = T.compute.mul(x_fp32[0:T_TILE, 0:K_TILE], x_fp32[0:T_TILE, 0:K_TILE])
            sq_red = T.compute.reduce_sum(sq, axis=-1, shape=(T_TILE, 1))
            sq_sum_ub = T.compute.add(sq_sum_ub[0:T_TILE, 0:1], sq_red[0:T_TILE, 0:1])

        d_inv_ub = T.alloc.ub((1,), "float32")
        eps_ub = T.alloc.ub((1,), "float32")
        one_ub = T.alloc.ub((1,), "float32")
        mean_sq = T.compute.muls(sq_sum_ub[0:T_TILE, 0:1], d_inv_ub[0:1])
        mean_eps = T.compute.add(mean_sq[0:T_TILE, 0:1], eps_ub[0:1])
        sqrt_v = T.compute.sqrt(mean_eps[0:T_TILE, 0:1])
        inv_rms = T.compute.div(one_ub[0:1], sqrt_v[0:T_TILE, 0:1])

        # pass2: normalize + gamma → x_norm BF16 整块
        x_norm_ub = T.alloc.ub((T_TILE, D), DTYPE_X)
        for nb in T.serial(d_tiles):
            d0 = nb * K_TILE
            chunk = T.alloc.ub((T_TILE, K_TILE), "float32")
            gamma_ub = T.alloc.ub((K_TILE,), "float32")
            T.copy(x[t0:t0 + T_TILE, d0:d0 + K_TILE], chunk[0:T_TILE, 0:K_TILE])
            T.copy(gamma[d0:d0 + K_TILE], gamma_ub[0:K_TILE])
            x_fp32 = T.compute.cast(chunk[0:T_TILE, 0:K_TILE], dtype="float32")
            gamma_fp32 = T.compute.cast(gamma_ub[0:K_TILE], dtype="float32")
            rms_bc = T.compute.broadcast(inv_rms[0:T_TILE, 0:1], axis=-1, shape=(T_TILE, K_TILE))
            normed = T.compute.mul(x_fp32[0:T_TILE, 0:K_TILE], rms_bc[0:T_TILE, 0:K_TILE])
            g_bc = T.compute.broadcast(gamma_fp32[0:K_TILE], axis=0, shape=(T_TILE, K_TILE))
            normed = T.compute.mul(normed[0:T_TILE, 0:K_TILE], g_bc[0:T_TILE, 0:K_TILE])
            out_bf = T.compute.cast(normed[0:T_TILE, 0:K_TILE], dtype=DTYPE_X)
            T.copy(out_bf[0:T_TILE, 0:K_TILE], x_norm_ub[0:T_TILE, d0:d0 + K_TILE])
        T.copy(x_norm_ub, x_norm_pipe)
        T.copy(x_norm_ub, x_norm_pipe)
        x_norm_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=0,
            pipeline_role="norm_write_x_norm_ws",
        )

    # ============== Task 2: per-token INT8 量化（AIV） ==============
    with T.task(
        "gate_quant", grid=(t_tiles,), core_type="AIV",
    ) as (tc,):
        t0 = tc * T_TILE
        x_norm_token = x_norm_pipe.pop(
            token=tc, shape=(T_TILE, D), dtype=DTYPE_X, mem_loc="GM",
        )
        x_norm_ub = T.alloc.ub((T_TILE, D), DTYPE_X)
        T.copy(
            x_norm_token, x_norm_ub[0:T_TILE, 0:D],
            workspace="x_norm_ws", workspace_slot=tc % 4,
            pipeline_stage=1, pipeline_role="quant_read_x_norm_ws",
        )
        # pass1: row amax
        amax_ub = T.alloc.ub((T_TILE, 1), "float32")
        eps_ub = T.alloc.ub((1,), "float32")
        for nb in T.serial(d_tiles):
            d0 = nb * K_TILE
            chunk = T.alloc.ub((T_TILE, K_TILE), "float32")
            T.copy(x_norm_ub[0:T_TILE, d0:d0 + K_TILE], chunk[0:T_TILE, 0:K_TILE])
            x_fp32 = T.compute.cast(chunk[0:T_TILE, 0:K_TILE], dtype="float32")
            x_abs = T.compute.abs(x_fp32[0:T_TILE, 0:K_TILE])
            x_max = T.compute.reduce_max(x_abs, axis=-1, shape=(T_TILE, 1))
            amax_ub = T.compute.max(amax_ub[0:T_TILE, 0:1], x_max[0:T_TILE, 0:1])

        scale_max_ub = T.alloc.ub((1,), "float32")
        one_ub = T.alloc.ub((1,), "float32")
        amax_floor = T.compute.max(amax_ub[0:T_TILE, 0:1], eps_ub[0:1])
        scale_q = T.compute.div(scale_max_ub[0:1], amax_floor[0:T_TILE, 0:1])
        scale_dq = T.compute.div(one_ub[0:1], scale_q[0:T_TILE, 0:1])
        T.copy(scale_dq, x_norm_scale_pipe)
        T.copy(scale_dq, x_norm_scale_pipe)
        x_norm_scale_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=1,
            pipeline_role="quant_write_scale_ws",
        )

        # pass2: quantize 累加到 x_norm_i8_ub 整块
        x_norm_i8_ub = T.alloc.ub((T_TILE, D), "int8")
        for nb in T.serial(d_tiles):
            d0 = nb * K_TILE
            chunk = T.alloc.ub((T_TILE, K_TILE), "float32")
            T.copy(x_norm_ub[0:T_TILE, d0:d0 + K_TILE], chunk[0:T_TILE, 0:K_TILE])
            x_fp32 = T.compute.cast(chunk[0:T_TILE, 0:K_TILE], dtype="float32")
            scale_bc = T.compute.broadcast(scale_q[0:T_TILE, 0:1], axis=-1, shape=(T_TILE, K_TILE))
            scaled = T.compute.mul(x_fp32[0:T_TILE, 0:K_TILE], scale_bc[0:T_TILE, 0:K_TILE])
            i32 = T.compute.cast(scaled[0:T_TILE, 0:K_TILE], dtype="int32")
            fp16 = T.compute.cast(i32[0:T_TILE, 0:K_TILE], dtype="float16")
            i8 = T.compute.cast(fp16[0:T_TILE, 0:K_TILE], dtype="int8")
            T.copy(i8[0:T_TILE, 0:K_TILE], x_norm_i8_ub[0:T_TILE, d0:d0 + K_TILE])
        T.copy(x_norm_i8_ub, x_norm_i8_pipe)
        T.copy(x_norm_i8_ub, x_norm_i8_pipe)
        x_norm_i8_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=1,
            pipeline_role="quant_write_i8_ws",
        )

    # ============== Task 3: gate matmul INT8×INT8→INT32（AIC） ==============
    # grid=(t_tiles,)，n 维内部循环，gemm 输出到大 L0C 的不同列切片，最后 push 整行
    with T.task(
        "gate_matmul", grid=(t_tiles,), core_type="AIC",
    ) as (tc,):
        x_norm_i8_token = x_norm_i8_pipe.pop(
            token=tc, shape=(T_TILE, D), dtype="int8", mem_loc="GM",
        )
        x_norm_i8_l1 = T.alloc.l1((T_TILE, D), "int8")
        T.copy(
            x_norm_i8_token, x_norm_i8_l1[0:T_TILE, 0:D],
            workspace="x_norm_i8_ws", workspace_slot=tc % 4,
            pipeline_stage=2, pipeline_role="matmul_read_i8_ws",
        )
        # 整行 L0C [T_TILE, N_EXPERTS]，n_slice gemm 输出到对应列切片
        gate_i32_l0c = T.alloc.l0c((T_TILE, N_EXPERTS), "int32")
        a_l0a = T.alloc.l0a((T_TILE, K_TILE), "int8")
        b_l1 = T.alloc.l1((K_TILE, N_TILE), "int8")
        b_l0b = T.alloc.l0b((K_TILE, N_TILE), "int8")
        for nb in T.serial(n_tiles):
            n0 = nb * N_TILE
            for kb in T.serial(d_tiles):
                k0 = kb * K_TILE
                T.copy(x_norm_i8_l1[0:T_TILE, k0:k0 + K_TILE], a_l0a[0:T_TILE, 0:K_TILE])
                T.copy(w_gate[n0:n0 + N_TILE, k0:k0 + K_TILE], b_l1[0:K_TILE, 0:N_TILE])
                T.copy(b_l1[0:K_TILE, 0:N_TILE], b_l0b[0:K_TILE, 0:N_TILE])
                T.compute.gemm(
                    a_l0a[0:T_TILE, 0:K_TILE], b_l0b[0:K_TILE, 0:N_TILE],
                    gate_i32_l0c[0:T_TILE, n0:n0 + N_TILE], init=(kb == 0),
                )
        T.copy(gate_i32_l0c, gate_i32_pipe)
        T.copy(gate_i32_l0c, gate_i32_pipe)
        gate_i32_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=2,
            pipeline_role="matmul_write_gate_i32_ws",
        )

    # ============== Task 4: dequant + sqrtsoftplus + topk（AIV） ==============
    with T.task(
        "gate_score_topk", grid=(t_tiles,), core_type="AIV",
    ) as (tc,):
        t0 = tc * T_TILE
        gate_i32_token = gate_i32_pipe.pop(
            token=tc, shape=(T_TILE, N_EXPERTS), dtype="int32", mem_loc="GM",
        )
        i32_ub = T.alloc.ub((T_TILE, N_EXPERTS), "int32")
        T.copy(
            gate_i32_token, i32_ub[0:T_TILE, 0:N_EXPERTS],
            workspace="gate_i32_ws", workspace_slot=tc % 4,
            pipeline_stage=3, pipeline_role="score_read_gate_i32_ws",
        )
        x_norm_scale_token = x_norm_scale_pipe.pop(
            token=tc, shape=(T_TILE, 1), dtype="float32", mem_loc="GM",
        )
        row_scale_ub = T.alloc.ub((T_TILE, 1), "float32")
        T.copy(
            x_norm_scale_token, row_scale_ub[0:T_TILE, 0:1],
            workspace="x_norm_scale_ws", workspace_slot=tc % 4,
            pipeline_stage=2, pipeline_role="score_read_scale_ws",
        )
        w_scale_ub = T.alloc.ub((N_EXPERTS,), "float32")
        T.copy(w_gate_scale[0:N_EXPERTS], w_scale_ub[0:N_EXPERTS])
        fp32 = T.compute.cast(i32_ub[0:T_TILE, 0:N_EXPERTS], dtype="float32")
        row_bc = T.compute.broadcast(row_scale_ub[0:T_TILE, 0:1], axis=-1, shape=(T_TILE, N_EXPERTS))
        col_bc = T.compute.broadcast(w_scale_ub[0:N_EXPERTS], axis=0, shape=(T_TILE, N_EXPERTS))
        dq = T.compute.mul(fp32[0:T_TILE, 0:N_EXPERTS], row_bc[0:T_TILE, 0:N_EXPERTS])
        logits = T.compute.mul(dq[0:T_TILE, 0:N_EXPERTS], col_bc[0:T_TILE, 0:N_EXPERTS])

        # sqrtsoftplus: score = sqrt(relu(x) + log(1 + exp(-|x|)))
        one_ub = T.alloc.ub((1,), "float32")
        abs_x = T.compute.abs(logits[0:T_TILE, 0:N_EXPERTS])
        exp_abs = T.compute.exp(abs_x[0:T_TILE, 0:N_EXPERTS])
        exp_neg = T.compute.div(one_ub[0:1], exp_abs[0:T_TILE, 0:N_EXPERTS])
        one_plus = T.compute.add(exp_neg[0:T_TILE, 0:N_EXPERTS], one_ub[0:1])
        log_term = T.compute.log(one_plus[0:T_TILE, 0:N_EXPERTS])
        half_ub = T.alloc.ub((1,), "float32")
        x_plus_abs = T.compute.add(logits[0:T_TILE, 0:N_EXPERTS], abs_x[0:T_TILE, 0:N_EXPERTS])
        relu_x = T.compute.muls(x_plus_abs[0:T_TILE, 0:N_EXPERTS], half_ub[0:1])
        softplus = T.compute.add(relu_x[0:T_TILE, 0:N_EXPERTS], log_term[0:T_TILE, 0:N_EXPERTS])
        score_ub = T.compute.sqrt(softplus[0:T_TILE, 0:N_EXPERTS])

        # topk + 归一化
        topk_vals_ub = T.alloc.ub((T_TILE, TOPK), "float32")
        topk_idx_ub = T.alloc.ub((T_TILE, TOPK), "int32")
        topk_vals = T.compute.topk(score_ub[0:T_TILE, 0:N_EXPERTS], topk_vals_ub[0:T_TILE, 0:TOPK])
        topk_idx = T.compute.topk(score_ub[0:T_TILE, 0:N_EXPERTS], topk_idx_ub[0:T_TILE, 0:TOPK])
        sum_ub = T.compute.reduce_sum(topk_vals[0:T_TILE, 0:TOPK], axis=-1, shape=(T_TILE, 1))
        route_scale_ub = T.alloc.ub((1,), "float32")
        sum_bc = T.compute.broadcast(sum_ub[0:T_TILE, 0:1], axis=-1, shape=(T_TILE, TOPK))
        normed = T.compute.div(topk_vals[0:T_TILE, 0:TOPK], sum_bc[0:T_TILE, 0:TOPK])
        weights = T.compute.muls(normed[0:T_TILE, 0:TOPK], route_scale_ub[0:1])
        T.copy(topk_idx[0:T_TILE, 0:TOPK], expert_ids[t0:t0 + T_TILE, 0:TOPK])
        T.copy(weights[0:T_TILE, 0:TOPK], expert_weights[t0:t0 + T_TILE, 0:TOPK])
