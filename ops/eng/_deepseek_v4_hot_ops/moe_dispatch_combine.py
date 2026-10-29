# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""DeepSeek-V4 moe_dispatch_combine 重点算子工程可达模型。

参考：pypto-lib/models/deepseek/v4/moe.py（dispatch / combine 实现）

MoE EP 通信 dispatch + combine（简化工程模型）：
  Task1 dispatch_scatter (AIV): per t 内部 k 循环 scatter x[t,:] 到 dispatch_buf[t,k,:]
  Task2 a2a_send       (AIV): per t 占位 HCCL all-to-all 发送
  Task3 a2a_recv       (AIV): per t 从 expert_outs gather 到 combine_buf[t,k,:]
  Task4 combine_reduce (AIV): per t 内部 k 循环加权求和 out[t,:] = sum_k w[t,k]*combine[t,k,:]

跨 task 数据流（pipe 只做同步，数据通过显式 T.copy 搬运）：
  - dispatch_pipe : Task1 -> Task2 (token=tc)
  - a2a_send_pipe : Task2 -> Task3 (token=tc)
  - combine_pipe  : Task3 -> Task4 (token=tc)
  所有 task grid=(T_TOKENS,)，K/EP 维内部循环（smoke 优先跑通）。

近似说明：
  - HCCL all-to-all 不建模通信延迟，只表达数据搬运量（GM copy 占位）
  - dispatch_scatter 的 t_local/per-expert cursor 用 t0 近似
  - combine 的 (token,topk) -> (local_expert,slot) 反向索引用线性近似
  - 真实 expert_routed FFN 计算不建模，只表达 dispatch/combine 通信边界
"""
from __future__ import annotations

from core.frontend.dsl import T


# ============ 符号定义 ============
T_TOKENS, D, K_TOPK, E_LOCAL, T_RECV_MAX, EP_WORLD_SIZE = T.define_symbol(6)
DTYPE_BF16, DTYPE_FP32, DTYPE_I32_IDX = T.define_symbol(3)


@T.prim_func
def moe_dispatch_combine(
    x: T.Tensor((T_TOKENS, D), DTYPE_BF16),                        # BF16 输入 hidden
    expert_ids: T.Tensor((T_TOKENS, K_TOPK), DTYPE_I32_IDX),       # INT32 topk 专家 id
    expert_weights: T.Tensor((T_TOKENS, K_TOPK), DTYPE_FP32),      # FP32 topk 权重
    expert_outs: T.Tensor((E_LOCAL, T_RECV_MAX, D), DTYPE_BF16),   # BF16 本地专家 FFN 输出
    out: T.Tensor((T_TOKENS, D), DTYPE_BF16),                      # BF16 加权求和输出
):
    # ============== 跨 task pipe ==============
    dispatch_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="dispatch_ws", stage_count=4,
    )
    a2a_send_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="a2a_send_ws", stage_count=4,
    )
    combine_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="combine_ws", stage_count=4,
    )

    # ============== Task 1: dispatch_scatter（AIV） ==============
    # per t: 内部 k 循环把 x[t,:] 搬到 dispatch_buf[t,k,:]（整块 [K_TOPK, D]）
    with T.task(
        "dispatch_scatter", grid=(T_TOKENS,), core_type="AIV",
    ) as (tc,):
        t0 = tc
        dispatch_ub = T.alloc.ub((K_TOPK, D), DTYPE_BF16)
        for kc in T.serial(K_TOPK):
            x_row = T.alloc.ub((1, D), DTYPE_BF16)
            T.copy(x[t0:t0 + 1, 0:D], x_row[0:1, 0:D])
            T.copy(x_row[0:1, 0:D], dispatch_ub[kc:kc + 1, 0:D])
        T.copy(dispatch_ub, dispatch_pipe)
        dispatch_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=0,
            pipeline_role="dispatch_write_ws",
        )

    # ============== Task 2: a2a_send（AIV，HCCL 占位） ==============
    # per t: pop dispatch_buf，内部 rank 循环占位 GM->GM copy
    with T.task(
        "a2a_send", grid=(T_TOKENS,), core_type="AIV",
    ) as (tc,):
        dispatch_token = dispatch_pipe.pop(
            token=tc, shape=(K_TOPK, D), dtype=DTYPE_BF16, mem_loc="GM",
        )
        dispatch_ub = T.alloc.ub((K_TOPK, D), DTYPE_BF16)
        T.copy(
            dispatch_token, dispatch_ub[0:K_TOPK, 0:D],
            workspace="dispatch_ws", workspace_slot=tc % 4,
            pipeline_stage=1, pipeline_role="a2a_send_read_ws",
        )
        # 占位 HCCL all-to-all：只表达通信边界（pop + push），不建模 GM->GM 带宽
        T.copy(dispatch_ub, a2a_send_pipe)
        a2a_send_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=1,
            pipeline_role="a2a_send_write_ws",
        )

    # ============== Task 3: a2a_recv（AIV，HCCL 占位） ==============
    # per t: pop a2a_send，从 expert_outs gather 到 combine_buf[t,k,:]
    with T.task(
        "a2a_recv", grid=(T_TOKENS,), core_type="AIV",
    ) as (tc,):
        t0 = tc
        a2a_token = a2a_send_pipe.pop(
            token=tc, shape=(K_TOPK, D), dtype=DTYPE_BF16, mem_loc="GM",
        )
        a2a_ub = T.alloc.ub((K_TOPK, D), DTYPE_BF16)
        T.copy(
            a2a_token, a2a_ub[0:K_TOPK, 0:D],
            workspace="a2a_send_ws", workspace_slot=tc % 4,
            pipeline_stage=2, pipeline_role="a2a_recv_read_ws",
        )
        # 从 expert_outs gather 到 combine_buf（占位：用固定 slot=0 近似）
        combine_ub = T.alloc.ub((K_TOPK, D), DTYPE_BF16)
        for kc in T.serial(K_TOPK):
            expert_row = T.alloc.ub((1, D), DTYPE_BF16)
            T.copy(expert_outs[0:1, 0:1, 0:D], expert_row[0:1, 0:D])
            T.copy(expert_row[0:1, 0:D], combine_ub[kc:kc + 1, 0:D])
        T.copy(combine_ub, combine_pipe)
        combine_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=2,
            pipeline_role="a2a_recv_write_ws",
        )

    # ============== Task 4: combine_gather_reduce（AIV） ==============
    # per t: pop combine_buf，内部 k 循环加权求和 out[t,:]
    with T.task(
        "combine_gather_reduce", grid=(T_TOKENS,), core_type="AIV",
    ) as (tc,):
        t0 = tc
        combine_token = combine_pipe.pop(
            token=tc, shape=(K_TOPK, D), dtype=DTYPE_BF16, mem_loc="GM",
        )
        combine_ub = T.alloc.ub((K_TOPK, D), DTYPE_BF16)
        T.copy(
            combine_token, combine_ub[0:K_TOPK, 0:D],
            workspace="combine_ws", workspace_slot=tc % 4,
            pipeline_stage=3, pipeline_role="combine_read_ws",
        )
        acc_ub = T.alloc.ub((1, D), DTYPE_FP32)
        for kc in T.serial(K_TOPK):
            w_ub = T.alloc.ub((1, 1), DTYPE_FP32)
            T.copy(expert_weights[t0:t0 + 1, kc:kc + 1], w_ub[0:1, 0:1])
            expert_fp32 = T.compute.cast(combine_ub[kc:kc + 1, 0:D], dtype=DTYPE_FP32)
            w_bc = T.compute.broadcast(w_ub[0:1, 0:1], axis=-1, shape=(1, D))
            weighted = T.compute.mul(expert_fp32[0:1, 0:D], w_bc[0:1, 0:D])
            added = T.compute.add(acc_ub[0:1, 0:D], weighted[0:1, 0:D])
            T.copy(added[0:1, 0:D], acc_ub[0:1, 0:D])
        out_bf = T.compute.cast(acc_ub[0:1, 0:D], dtype=DTYPE_BF16)
        T.copy(out_bf[0:1, 0:D], out[t0:t0 + 1, 0:D])
