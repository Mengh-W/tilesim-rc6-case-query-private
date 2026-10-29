# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""DeepSeek-V4 expert_routed 重点算子工程可达模型。

参考：pypto-lib/models/deepseek/v4/expert_routed.py

MoE 路由专家 SwiGLU FFN（W8A8 量化 + A8 requant），单专家本地视角：
  x[T,D] BF16 -> per-token INT8 量化 -> x_i8[T,D] + act_scale[T,1]
  gate: x_i8 @ w1_i8^T -> gate_i32[T,INTER] -> dequant(act_scale * w1_scale) -> BF16
  up:   x_i8 @ w3_i8^T -> up_i32[T,INTER]  -> dequant(act_scale * w3_scale) -> BF16
  SwiGLU: silu(gate) * up (含 SWIGLU_LIMIT clamp) -> h_fp32[T,INTER]
  h_fp32 -> per-token INT8 量化 (A8 requant) -> h_i8[T,INTER] + h_scale[T,1]
  down: h_i8 @ w2_i8^T -> out_i32[T,D] -> dequant(h_scale * w2_scale) -> out BF16

跨 task 数据流（pipe 只做同步，数据通过显式 T.copy 写入 GM workspace）：
  - x_i8_pipe      : Task1(AIV) --[token=tc, fanout=2]--> Task2(AIC, consumer=0) + Task3(AIC, consumer=1)
  - gate_i32_pipe  : Task2(AIC) --[token=tc]--> Task4(AIV)
  - up_i32_pipe    : Task3(AIC) --[token=tc]--> Task4(AIV)
  - h_fp32_pipe    : Task4(AIV) --[token=tc]--> Task5(AIV)
  - h_i8_pipe      : Task5(AIV) --[token=tc]--> Task6(AIC)
  - h_scale_pipe   : Task5(AIV) --[token=tc]--> Task7(AIV)
  - out_i32_pipe   : Task6(AIC) --[token=tc]--> Task7(AIV)
  所有 task grid=(t_tiles,)，n 维在 task 内部用 T.serial 循环（参考 gate.py）。

输入张量：
  x[T,D] BF16              - dispatch 后的 per-expert tokens
  w1_i8[INTER,D] INT8      - gate proj 权重（per-channel symmetric INT8）
  w1_scale[INTER] FP32     - gate proj per-channel dequant scale
  w3_i8[INTER,D] INT8      - up proj 权重
  w3_scale[INTER] FP32     - up proj per-channel dequant scale
  w2_i8[D,INTER] INT8      - down proj 权重
  w2_scale[D] FP32         - down proj per-channel dequant scale

输出张量：
  out[T,D] BF16            - 单专家 FFN 输出（多专家求和在 moe_dispatch_combine 中做）
  act_scale[T,1] FP32      - per-token INT8 scale（x 量化产生，供下游对齐/调试）

[近似说明]
- pl.matmul(b_trans=True) -> T.compute.gemm(transpose_b=True)，K-tile 累加用 init=(kb==0)
- pl.pipeline(stage=2) 双缓冲不显式表达
- 动态 valid_rows / recv_expert_count 不建模，假设 T 为该专家满 token 数
- routing weight 乘法不在本算子做，留给 moe_dispatch_combine
- SwiGLU_LIMIT clamp 用 HAS_SWIGLU_LIMIT 符号开关
- E=1 单专家本地视角；算子入口类注入 E 个并行 kernel 实现多专家
"""
from __future__ import annotations

from core.frontend.dsl import T


# ============ 符号定义（默认参考 FLASH 预设） ============
# 形状
T_TOKENS, D, MOE_INTER = T.define_symbol(3)
# tiling（参考 PyPTO：RECV_TILE=16, MM_INTER_TILE=256, K_TILE=256, D_OUT_TILE=256）
M_TILE, GATE_N_TILE, GATE_K_TILE, W2_N_TILE, W2_K_TILE, QUANT_TILE = T.define_symbol(6)
# dtype
DTYPE_X, DTYPE_WI8, DTYPE_OUT = T.define_symbol(3)
# 常量
INT8_SCALE_MAX, INT8_AMAX_EPS, SWIGLU_LIMIT, HAS_SWIGLU_LIMIT = T.define_symbol(4)


@T.prim_func
def expert_routed(
    x: T.Tensor((T_TOKENS, D), DTYPE_X),
    w1_i8: T.Tensor((MOE_INTER, D), DTYPE_WI8),
    w1_scale: T.Tensor((MOE_INTER,), "float32"),
    w3_i8: T.Tensor((MOE_INTER, D), DTYPE_WI8),
    w3_scale: T.Tensor((MOE_INTER,), "float32"),
    w2_i8: T.Tensor((D, MOE_INTER), DTYPE_WI8),
    w2_scale: T.Tensor((D,), "float32"),
    out: T.Tensor((T_TOKENS, D), DTYPE_OUT),
    act_scale: T.Tensor((T_TOKENS, 1), "float32"),
):
    # ============== 跨 task 数据流 pipe ==============
    # x_i8: AIV(quant) -> AIC(gate_mm, consumer=0) + AIC(up_mm, consumer=1) -> BroadcastPipe
    x_i8_pipe = T.BroadcastPipe(
        capacity=4, fanout=2, bind="same_cv_group",
        workspace="x_i8_ws", stage_count=7,
    )
    gate_i32_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="gate_i32_ws", stage_count=7,
    )
    up_i32_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="up_i32_ws", stage_count=7,
    )
    h_fp32_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="h_fp32_ws", stage_count=7,
    )
    h_i8_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="h_i8_ws", stage_count=7,
    )
    h_scale_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="h_scale_ws", stage_count=7,
    )
    out_i32_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="out_i32_ws", stage_count=7,
    )

    t_tiles = T.ceildiv(T_TOKENS, M_TILE)
    gate_n_tiles = T.ceildiv(MOE_INTER, GATE_N_TILE)
    gate_k_tiles = T.ceildiv(D, GATE_K_TILE)
    w2_n_tiles = T.ceildiv(D, W2_N_TILE)
    w2_k_tiles = T.ceildiv(MOE_INTER, W2_K_TILE)
    x_quant_tiles = T.ceildiv(D, QUANT_TILE)
    h_quant_tiles = T.ceildiv(MOE_INTER, QUANT_TILE)

    # ============== stage 1: per-token INT8 量化 x -> x_i8 ==============
    # 两趟：pass1 算 amax；pass2 量化（参考 qkv_proj_rope.py::qr_rms_norm_quant）
    with T.task(
        "x_quant",
        grid=(t_tiles,),
        core_type="AIV",
    ) as (tc,):
        t0 = tc * M_TILE

        # pass1: per-row amax across D
        amax_ub = T.alloc.ub((M_TILE, 1), "float32")
        for nb in T.serial(x_quant_tiles):
            n0 = nb * QUANT_TILE
            chunk = T.alloc.ub((M_TILE, QUANT_TILE), DTYPE_X)
            T.copy(x[t0:t0 + M_TILE, n0:n0 + QUANT_TILE], chunk[0:M_TILE, 0:QUANT_TILE])
            fp32 = T.compute.cast(chunk[0:M_TILE, 0:QUANT_TILE], dtype="float32")
            abs_v = T.compute.abs(fp32[0:M_TILE, 0:QUANT_TILE])
            row_max = T.compute.reduce_max(abs_v, axis=-1, shape=(M_TILE, 1))
            amax_ub = T.compute.max(amax_ub[0:M_TILE, 0:1], row_max[0:M_TILE, 0:1])

        # scale = INT8_SCALE_MAX / max(amax, eps)
        eps_ub = T.alloc.ub((1,), "float32")
        scale_max_ub = T.alloc.ub((1,), "float32")
        amax_floor = T.compute.max(amax_ub[0:M_TILE, 0:1], eps_ub[0:1])
        scale_q = T.compute.div(scale_max_ub[0:1], amax_floor[0:M_TILE, 0:1])
        T.copy(scale_q[0:M_TILE, 0:1], act_scale[t0:t0 + M_TILE, 0:1])

        # pass2: 量化 x -> x_i8，累加到整块 x_i8_ub [M_TILE, D]
        x_i8_ub = T.alloc.ub((M_TILE, D), "int8")
        for nb in T.serial(x_quant_tiles):
            n0 = nb * QUANT_TILE
            chunk = T.alloc.ub((M_TILE, QUANT_TILE), DTYPE_X)
            T.copy(x[t0:t0 + M_TILE, n0:n0 + QUANT_TILE], chunk[0:M_TILE, 0:QUANT_TILE])
            fp32 = T.compute.cast(chunk[0:M_TILE, 0:QUANT_TILE], dtype="float32")
            scale_bc = T.compute.broadcast(scale_q[0:M_TILE, 0:1], axis=-1, shape=(M_TILE, QUANT_TILE))
            scaled = T.compute.mul(fp32[0:M_TILE, 0:QUANT_TILE], scale_bc[0:M_TILE, 0:QUANT_TILE])
            i32 = T.compute.cast(scaled[0:M_TILE, 0:QUANT_TILE], dtype="int32")
            fp16 = T.compute.cast(i32[0:M_TILE, 0:QUANT_TILE], dtype="float16")
            i8 = T.compute.cast(fp16[0:M_TILE, 0:QUANT_TILE], dtype="int8")
            T.copy(i8[0:M_TILE, 0:QUANT_TILE], x_i8_ub[0:M_TILE, n0:n0 + QUANT_TILE])
        T.copy(x_i8_ub, x_i8_pipe)
        x_i8_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=0,
            pipeline_role="x_quant_write_x_i8_ws",
        )

    # ============== stage 2: gate proj matmul (INT8×INT8→INT32) ==============
    # x_i8[T,D] @ w1_i8[INTER,D]^T -> gate_i32[T,INTER]
    # grid=(t_tiles,)，n 维内部循环，大 L0C [M_TILE, MOE_INTER] 列切片累加
    with T.task(
        "gate_proj_mm",
        grid=(t_tiles,),
        core_type="AIC",
    ) as (tc,):
        # pop x_i8 整块 [M_TILE, D]（consumer=0）
        x_i8_token = x_i8_pipe.pop(
            token=tc, consumer=0,
            shape=(M_TILE, D), dtype="int8", mem_loc="GM",
        )
        x_i8_l1 = T.alloc.l1((M_TILE, D), "int8")
        T.copy(
            x_i8_token, x_i8_l1[0:M_TILE, 0:D],
            workspace="x_i8_ws", workspace_slot=tc % 4,
            pipeline_stage=1, pipeline_role="gate_mm_read_x_i8_ws",
        )

        # 大 L0C [M_TILE, MOE_INTER]，n_slice gemm 输出到对应列切片
        gate_i32_l0c = T.alloc.l0c((M_TILE, MOE_INTER), "int32")
        a_l0a = T.alloc.l0a((M_TILE, GATE_K_TILE), "int8")
        b_l1 = T.alloc.l1((GATE_N_TILE, GATE_K_TILE), "int8")
        b_l0b = T.alloc.l0b((GATE_N_TILE, GATE_K_TILE), "int8")
        for nb in T.serial(gate_n_tiles):
            n0 = nb * GATE_N_TILE
            for kb in T.serial(gate_k_tiles):
                k_start = kb * GATE_K_TILE
                k_end = k_start + GATE_K_TILE
                T.copy(x_i8_l1[0:M_TILE, k_start:k_end], a_l0a[0:M_TILE, 0:GATE_K_TILE])
                T.copy(w1_i8[n0:n0 + GATE_N_TILE, k_start:k_end], b_l1[0:GATE_N_TILE, 0:GATE_K_TILE])
                T.copy(b_l1[0:GATE_N_TILE, 0:GATE_K_TILE], b_l0b[0:GATE_N_TILE, 0:GATE_K_TILE])
                T.compute.gemm(
                    a_l0a[0:M_TILE, 0:GATE_K_TILE],
                    b_l0b[0:GATE_N_TILE, 0:GATE_K_TILE],
                    gate_i32_l0c[0:M_TILE, n0:n0 + GATE_N_TILE],
                    transpose_b=True,
                    init=(kb == 0),
                )
        T.copy(gate_i32_l0c, gate_i32_pipe)
        gate_i32_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=1,
            pipeline_role="gate_mm_write_gate_i32_ws",
        )

    # ============== stage 3: up proj matmul (INT8×INT8→INT32) ==============
    # x_i8[T,D] @ w3_i8[INTER,D]^T -> up_i32[T,INTER]
    # grid=(t_tiles,)，n 维内部循环，大 L0C [M_TILE, MOE_INTER] 列切片累加
    with T.task(
        "up_proj_mm",
        grid=(t_tiles,),
        core_type="AIC",
    ) as (tc,):
        # pop x_i8 整块 [M_TILE, D]（consumer=1）
        x_i8_token = x_i8_pipe.pop(
            token=tc, consumer=1,
            shape=(M_TILE, D), dtype="int8", mem_loc="GM",
        )
        x_i8_l1 = T.alloc.l1((M_TILE, D), "int8")
        T.copy(
            x_i8_token, x_i8_l1[0:M_TILE, 0:D],
            workspace="x_i8_ws", workspace_slot=tc % 4,
            pipeline_stage=2, pipeline_role="up_mm_read_x_i8_ws",
        )

        # 大 L0C [M_TILE, MOE_INTER]，n_slice gemm 输出到对应列切片
        up_i32_l0c = T.alloc.l0c((M_TILE, MOE_INTER), "int32")
        a_l0a = T.alloc.l0a((M_TILE, GATE_K_TILE), "int8")
        b_l1 = T.alloc.l1((GATE_N_TILE, GATE_K_TILE), "int8")
        b_l0b = T.alloc.l0b((GATE_N_TILE, GATE_K_TILE), "int8")
        for nb in T.serial(gate_n_tiles):
            n0 = nb * GATE_N_TILE
            for kb in T.serial(gate_k_tiles):
                k_start = kb * GATE_K_TILE
                k_end = k_start + GATE_K_TILE
                T.copy(x_i8_l1[0:M_TILE, k_start:k_end], a_l0a[0:M_TILE, 0:GATE_K_TILE])
                T.copy(w3_i8[n0:n0 + GATE_N_TILE, k_start:k_end], b_l1[0:GATE_N_TILE, 0:GATE_K_TILE])
                T.copy(b_l1[0:GATE_N_TILE, 0:GATE_K_TILE], b_l0b[0:GATE_N_TILE, 0:GATE_K_TILE])
                T.compute.gemm(
                    a_l0a[0:M_TILE, 0:GATE_K_TILE],
                    b_l0b[0:GATE_N_TILE, 0:GATE_K_TILE],
                    up_i32_l0c[0:M_TILE, n0:n0 + GATE_N_TILE],
                    transpose_b=True,
                    init=(kb == 0),
                )
        T.copy(up_i32_l0c, up_i32_pipe)
        up_i32_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=2,
            pipeline_role="up_mm_write_up_i32_ws",
        )

    # ============== stage 4: dequant + SwiGLU -> h_fp32 ==============
    # gate_i32 * act_scale * w1_scale -> gate_fp32
    # up_i32   * act_scale * w3_scale -> up_fp32
    # silu(gate) * up -> h_fp32  (silu(x) = x * exp(x) / (1 + exp(x)))
    with T.task(
        "gate_up_act",
        grid=(t_tiles,),
        core_type="AIV",
    ) as (tc,):
        t0 = tc * M_TILE

        # pop gate_i32 + up_i32 整块 [M_TILE, MOE_INTER]
        gate_i32_token = gate_i32_pipe.pop(
            token=tc, shape=(M_TILE, MOE_INTER), dtype="int32", mem_loc="GM",
        )
        gate_i32_ub = T.alloc.ub((M_TILE, MOE_INTER), "int32")
        T.copy(
            gate_i32_token, gate_i32_ub[0:M_TILE, 0:MOE_INTER],
            workspace="gate_i32_ws", workspace_slot=tc % 4,
            pipeline_stage=3, pipeline_role="act_read_gate_i32_ws",
        )
        up_i32_token = up_i32_pipe.pop(
            token=tc, shape=(M_TILE, MOE_INTER), dtype="int32", mem_loc="GM",
        )
        up_i32_ub = T.alloc.ub((M_TILE, MOE_INTER), "int32")
        T.copy(
            up_i32_token, up_i32_ub[0:M_TILE, 0:MOE_INTER],
            workspace="up_i32_ws", workspace_slot=tc % 4,
            pipeline_stage=3, pipeline_role="act_read_up_i32_ws",
        )

        w1_scale_ub = T.alloc.ub((MOE_INTER,), "float32")
        w3_scale_ub = T.alloc.ub((MOE_INTER,), "float32")
        row_scale_ub = T.alloc.ub((M_TILE, 1), "float32")
        T.copy(w1_scale[0:MOE_INTER], w1_scale_ub[0:MOE_INTER])
        T.copy(w3_scale[0:MOE_INTER], w3_scale_ub[0:MOE_INTER])
        T.copy(act_scale[t0:t0 + M_TILE, 0:1], row_scale_ub[0:M_TILE, 0:1])

        # dequant gate
        gate_fp32 = T.compute.cast(gate_i32_ub[0:M_TILE, 0:MOE_INTER], dtype="float32")
        row_bc = T.compute.broadcast(row_scale_ub[0:M_TILE, 0:1], axis=-1, shape=(M_TILE, MOE_INTER))
        col_bc = T.compute.broadcast(w1_scale_ub[0:MOE_INTER], axis=0, shape=(M_TILE, MOE_INTER))
        gate_fp32 = T.compute.mul(gate_fp32[0:M_TILE, 0:MOE_INTER], row_bc[0:M_TILE, 0:MOE_INTER])
        gate_fp32 = T.compute.mul(gate_fp32[0:M_TILE, 0:MOE_INTER], col_bc[0:M_TILE, 0:MOE_INTER])

        # dequant up
        up_fp32 = T.compute.cast(up_i32_ub[0:M_TILE, 0:MOE_INTER], dtype="float32")
        col3_bc = T.compute.broadcast(w3_scale_ub[0:MOE_INTER], axis=0, shape=(M_TILE, MOE_INTER))
        up_fp32 = T.compute.mul(up_fp32[0:M_TILE, 0:MOE_INTER], row_bc[0:M_TILE, 0:MOE_INTER])
        up_fp32 = T.compute.mul(up_fp32[0:M_TILE, 0:MOE_INTER], col3_bc[0:M_TILE, 0:MOE_INTER])

        # SwiGLU_LIMIT clamp（HAS_SWIGLU_LIMIT != 0 时启用；smoke 传 0 跳过）
        if HAS_SWIGLU_LIMIT != 0:
            limit_ub = T.alloc.ub((M_TILE, MOE_INTER), "float32")
            neg_limit_ub = T.alloc.ub((M_TILE, MOE_INTER), "float32")
            gate_fp32 = T.compute.min(gate_fp32[0:M_TILE, 0:MOE_INTER], limit_ub[0:M_TILE, 0:MOE_INTER])
            up_fp32 = T.compute.min(up_fp32[0:M_TILE, 0:MOE_INTER], limit_ub[0:M_TILE, 0:MOE_INTER])
            up_fp32 = T.compute.max(up_fp32[0:M_TILE, 0:MOE_INTER], neg_limit_ub[0:M_TILE, 0:MOE_INTER])

        # silu(gate) = gate * exp(gate) / (1 + exp(gate))，避免显式 neg
        one_ub = T.alloc.ub((M_TILE, MOE_INTER), "float32")
        exp_gate = T.compute.exp(gate_fp32[0:M_TILE, 0:MOE_INTER])
        denom = T.compute.add(exp_gate[0:M_TILE, 0:MOE_INTER], one_ub[0:M_TILE, 0:MOE_INTER])
        sig = T.compute.div(exp_gate[0:M_TILE, 0:MOE_INTER], denom[0:M_TILE, 0:MOE_INTER])
        silu = T.compute.mul(gate_fp32[0:M_TILE, 0:MOE_INTER], sig[0:M_TILE, 0:MOE_INTER])
        gated = T.compute.mul(silu[0:M_TILE, 0:MOE_INTER], up_fp32[0:M_TILE, 0:MOE_INTER])

        h_fp32_ub = T.alloc.ub((M_TILE, MOE_INTER), "float32")
        T.copy(gated[0:M_TILE, 0:MOE_INTER], h_fp32_ub[0:M_TILE, 0:MOE_INTER])
        T.copy(h_fp32_ub, h_fp32_pipe)
        h_fp32_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=3,
            pipeline_role="act_write_h_fp32_ws",
        )

    # ============== stage 5: per-token INT8 量化 h -> h_i8 (A8 requant) ==============
    with T.task(
        "h_quant",
        grid=(t_tiles,),
        core_type="AIV",
    ) as (tc,):
        t0 = tc * M_TILE

        # pop h_fp32 整块 [M_TILE, MOE_INTER]
        h_fp32_token = h_fp32_pipe.pop(
            token=tc, shape=(M_TILE, MOE_INTER), dtype="float32", mem_loc="GM",
        )
        h_fp32_ub = T.alloc.ub((M_TILE, MOE_INTER), "float32")
        T.copy(
            h_fp32_token, h_fp32_ub[0:M_TILE, 0:MOE_INTER],
            workspace="h_fp32_ws", workspace_slot=tc % 4,
            pipeline_stage=4, pipeline_role="h_quant_read_h_fp32_ws",
        )

        # pass1: per-row amax across MOE_INTER
        amax_ub = T.alloc.ub((M_TILE, 1), "float32")
        for nb in T.serial(h_quant_tiles):
            n0 = nb * QUANT_TILE
            chunk = T.alloc.ub((M_TILE, QUANT_TILE), "float32")
            T.copy(h_fp32_ub[0:M_TILE, n0:n0 + QUANT_TILE], chunk[0:M_TILE, 0:QUANT_TILE])
            abs_v = T.compute.abs(chunk[0:M_TILE, 0:QUANT_TILE])
            row_max = T.compute.reduce_max(abs_v, axis=-1, shape=(M_TILE, 1))
            amax_ub = T.compute.max(amax_ub[0:M_TILE, 0:1], row_max[0:M_TILE, 0:1])

        # h_scale = 1 / scale_q (dequant scale)
        eps_ub = T.alloc.ub((1,), "float32")
        scale_max_ub = T.alloc.ub((1,), "float32")
        amax_floor = T.compute.max(amax_ub[0:M_TILE, 0:1], eps_ub[0:1])
        scale_q = T.compute.div(scale_max_ub[0:1], amax_floor[0:M_TILE, 0:1])
        h_scale = T.compute.div(eps_ub[0:1], scale_q[0:M_TILE, 0:1])
        T.copy(h_scale, h_scale_pipe)
        h_scale_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=4,
            pipeline_role="h_quant_write_h_scale_ws",
        )

        # pass2: 量化 h -> h_i8，累加到整块 h_i8_ub [M_TILE, MOE_INTER]
        h_i8_ub = T.alloc.ub((M_TILE, MOE_INTER), "int8")
        for nb in T.serial(h_quant_tiles):
            n0 = nb * QUANT_TILE
            chunk = T.alloc.ub((M_TILE, QUANT_TILE), "float32")
            T.copy(h_fp32_ub[0:M_TILE, n0:n0 + QUANT_TILE], chunk[0:M_TILE, 0:QUANT_TILE])
            scale_bc = T.compute.broadcast(scale_q[0:M_TILE, 0:1], axis=-1, shape=(M_TILE, QUANT_TILE))
            scaled = T.compute.mul(chunk[0:M_TILE, 0:QUANT_TILE], scale_bc[0:M_TILE, 0:QUANT_TILE])
            i32 = T.compute.cast(scaled[0:M_TILE, 0:QUANT_TILE], dtype="int32")
            fp16 = T.compute.cast(i32[0:M_TILE, 0:QUANT_TILE], dtype="float16")
            i8 = T.compute.cast(fp16[0:M_TILE, 0:QUANT_TILE], dtype="int8")
            T.copy(i8[0:M_TILE, 0:QUANT_TILE], h_i8_ub[0:M_TILE, n0:n0 + QUANT_TILE])
        T.copy(h_i8_ub, h_i8_pipe)
        h_i8_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=4,
            pipeline_role="h_quant_write_h_i8_ws",
        )

    # ============== stage 6: down proj matmul (INT8×INT8→INT32) ==============
    # h_i8[T,INTER] @ w2_i8[D,INTER]^T -> out_i32[T,D]
    # grid=(t_tiles,)，n 维内部循环，大 L0C [M_TILE, D] 列切片累加
    with T.task(
        "w2_proj_mm",
        grid=(t_tiles,),
        core_type="AIC",
    ) as (tc,):
        # pop h_i8 整块 [M_TILE, MOE_INTER]
        h_i8_token = h_i8_pipe.pop(
            token=tc, shape=(M_TILE, MOE_INTER), dtype="int8", mem_loc="GM",
        )
        h_i8_l1 = T.alloc.l1((M_TILE, MOE_INTER), "int8")
        T.copy(
            h_i8_token, h_i8_l1[0:M_TILE, 0:MOE_INTER],
            workspace="h_i8_ws", workspace_slot=tc % 4,
            pipeline_stage=5, pipeline_role="w2_mm_read_h_i8_ws",
        )

        # 大 L0C [M_TILE, D]，n_slice gemm 输出到对应列切片
        out_i32_l0c = T.alloc.l0c((M_TILE, D), "int32")
        a_l0a = T.alloc.l0a((M_TILE, W2_K_TILE), "int8")
        b_l1 = T.alloc.l1((W2_N_TILE, W2_K_TILE), "int8")
        b_l0b = T.alloc.l0b((W2_N_TILE, W2_K_TILE), "int8")
        for nb in T.serial(w2_n_tiles):
            n0 = nb * W2_N_TILE
            for kb in T.serial(w2_k_tiles):
                k_start = kb * W2_K_TILE
                k_end = k_start + W2_K_TILE
                T.copy(h_i8_l1[0:M_TILE, k_start:k_end], a_l0a[0:M_TILE, 0:W2_K_TILE])
                T.copy(w2_i8[n0:n0 + W2_N_TILE, k_start:k_end], b_l1[0:W2_N_TILE, 0:W2_K_TILE])
                T.copy(b_l1[0:W2_N_TILE, 0:W2_K_TILE], b_l0b[0:W2_N_TILE, 0:W2_K_TILE])
                T.compute.gemm(
                    a_l0a[0:M_TILE, 0:W2_K_TILE],
                    b_l0b[0:W2_N_TILE, 0:W2_K_TILE],
                    out_i32_l0c[0:M_TILE, n0:n0 + W2_N_TILE],
                    transpose_b=True,
                    init=(kb == 0),
                )
        T.copy(out_i32_l0c, out_i32_pipe)
        out_i32_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=5,
            pipeline_role="w2_mm_write_out_i32_ws",
        )

    # ============== stage 7: w2 dequant -> out BF16 ==============
    # out = out_i32 * h_scale * w2_scale -> BF16
    with T.task(
        "w2_dequant",
        grid=(t_tiles,),
        core_type="AIV",
    ) as (tc,):
        t0 = tc * M_TILE

        # pop out_i32 整块 [M_TILE, D]
        out_i32_token = out_i32_pipe.pop(
            token=tc, shape=(M_TILE, D), dtype="int32", mem_loc="GM",
        )
        i32_ub = T.alloc.ub((M_TILE, D), "int32")
        T.copy(
            out_i32_token, i32_ub[0:M_TILE, 0:D],
            workspace="out_i32_ws", workspace_slot=tc % 4,
            pipeline_stage=6, pipeline_role="w2_dq_read_out_i32_ws",
        )
        # pop h_scale [M_TILE, 1]
        h_scale_token = h_scale_pipe.pop(
            token=tc, shape=(M_TILE, 1), dtype="float32", mem_loc="GM",
        )
        row_scale_ub = T.alloc.ub((M_TILE, 1), "float32")
        T.copy(
            h_scale_token, row_scale_ub[0:M_TILE, 0:1],
            workspace="h_scale_ws", workspace_slot=tc % 4,
            pipeline_stage=6, pipeline_role="w2_dq_read_h_scale_ws",
        )

        w_scale_ub = T.alloc.ub((D,), "float32")
        T.copy(w2_scale[0:D], w_scale_ub[0:D])
        fp32 = T.compute.cast(i32_ub[0:M_TILE, 0:D], dtype="float32")
        row_bc = T.compute.broadcast(row_scale_ub[0:M_TILE, 0:1], axis=-1, shape=(M_TILE, D))
        col_bc = T.compute.broadcast(w_scale_ub[0:D], axis=0, shape=(M_TILE, D))
        dq = T.compute.mul(fp32[0:M_TILE, 0:D], row_bc[0:M_TILE, 0:D])
        dq = T.compute.mul(dq[0:M_TILE, 0:D], col_bc[0:M_TILE, 0:D])
        out_bf = T.compute.cast(dq[0:M_TILE, 0:D], dtype=DTYPE_OUT)
        T.copy(out_bf[0:M_TILE, 0:D], out[t0:t0 + M_TILE, 0:D])
