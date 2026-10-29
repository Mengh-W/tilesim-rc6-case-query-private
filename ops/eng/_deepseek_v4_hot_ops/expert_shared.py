# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""DeepSeek-V4 expert_shared 重点算子工程可达模型。

参考：pypto-lib/models/deepseek/v4/expert_shared.py

MoE 共享专家 SwiGLU FFN（W8A8 量化 + A8 requant），所有 token 都走共享专家：
  x[T,D] BF16 -> per-token INT8 量化 -> x_i8[T,D] + act_scale[T,1]
  gate: x_i8 @ w1_i8^T -> gate_i32[T,INTER] -> dequant(act_scale * w1_scale) -> BF16
  up:   x_i8 @ w3_i8^T -> up_i32[T,INTER]  -> dequant(act_scale * w3_scale) -> BF16
  SwiGLU: silu(gate) * up (含 SWIGLU_LIMIT clamp) -> h_fp32[T,INTER]
  h_fp32 -> per-token INT8 量化 (A8 requant) -> h_i8[T,INTER] + h_scale[T,1]
  down: h_i8 @ w2_i8^T -> out_i32[T,D] -> dequant(h_scale * w2_scale) -> out BF16

输入张量：
  x[T,D] BF16              - 所有 token（共享专家不路由，全部 token 都走）
  w1_i8[INTER,D] INT8      - gate proj 权重（per-channel symmetric INT8）
  w1_scale[INTER] FP32     - gate proj per-channel dequant scale
  w3_i8[INTER,D] INT8      - up proj 权重
  w3_scale[INTER] FP32     - up proj per-channel dequant scale
  w2_i8[D,INTER] INT8      - down proj 权重
  w2_scale[D] FP32         - down proj per-channel dequant scale

输出张量：
  out[T,D] BF16            - 共享专家 FFN 输出（与路由专家求和在 moe.py 中做）
  act_scale[T,1] FP32      - per-token INT8 scale（x 量化产生，供下游对齐/调试）

跨 task 数据流（pipe 只做同步，数据通过显式 T.copy 写入 GM workspace）：
  - x_i8_pipe       : Task1(AIV) --[token=tc, fanout=2]--> Task2(AIC, consumer=0) & Task3(AIC, consumer=1)
  - gate_i32_pipe   : Task2(AIC) --[token=tc]--> Task4(AIV)
  - up_i32_pipe     : Task3(AIC) --[token=tc]--> Task4(AIV)
  - h_fp32_pipe     : Task4(AIV) --[token=tc]--> Task5(AIV)
  - h_i8_pipe       : Task5(AIV) --[token=tc]--> Task6(AIC)
  - h_scale_pipe    : Task5(AIV) --[token=tc]--> Task7(AIV)
  - out_i32_pipe    : Task6(AIC) --[token=tc]--> Task7(AIV)
  x_i8 被 gate/up 两个 matmul 消费，用 BroadcastPipe fanout=2；其余一对一用 QueuePipe。
  所有 task grid=(t_tiles,)，n 维在 task 内部循环（参考 gate.py gate_matmul 模式）。

[近似说明]
- pl.matmul(b_trans=True) -> T.compute.gemm，K-tile 累加用 init=(kb==0)
- pl.pipeline(stage=2) 双缓冲不显式表达
- decode (T < SH_M_TILE) 时用 valid_shape=SH_VALID_M 标注有效行数，避免 costmodel 多算搬运
- SwiGLU_LIMIT clamp 用 HAS_SWIGLU_LIMIT 符号开关（HAS_SWIGLU_LIMIT != 0 时启用）
"""
from __future__ import annotations

from core.frontend.dsl import T

# ============ 符号定义（默认参考 FLASH 预设） ============
# 形状
T_TOKENS, D, MOE_INTER = T.define_symbol(3)
# tiling（参考 PyPTO：SH_M_TILE=16, SH_INTER_TILE=64, SH_DOUT_TILE=64, K_TILE=512）
SH_M_TILE, SH_INTER_TILE, SH_K_TILE, SH_DOUT_TILE, SH_DOUT_K_TILE, QUANT_TILE = T.define_symbol(6)
# decode 有效行数（T < SH_M_TILE 时为 T，否则为 SH_M_TILE）
SH_VALID_M = T.define_symbol(1)
# dtype
DTYPE_X, DTYPE_WI8, DTYPE_OUT = T.define_symbol(3)
# 常量
INT8_SCALE_MAX, INT8_AMAX_EPS, SWIGLU_LIMIT, HAS_SWIGLU_LIMIT = T.define_symbol(4)

@T.prim_func
def expert_shared(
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
    # x_i8: AIV(quant) -> AIC(gate_mm, consumer=0) & AIC(up_mm, consumer=1)，一对多 -> BroadcastPipe
    x_i8_pipe = T.BroadcastPipe(
        capacity=4, fanout=2, bind="same_cv_group",
        workspace="sh_x_i8_ws", stage_count=4,
    )
    # gate_i32: AIC(gate_mm) -> AIV(gate_up_act)，一对一 -> QueuePipe
    gate_i32_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="sh_gate_i32_ws", stage_count=4,
    )
    # up_i32: AIC(up_mm) -> AIV(gate_up_act)，一对一 -> QueuePipe
    up_i32_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="sh_up_i32_ws", stage_count=4,
    )
    # h_fp32: AIV(gate_up_act) -> AIV(h_quant)，一对一 -> QueuePipe
    h_fp32_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="sh_h_fp32_ws", stage_count=4,
    )
    # h_i8: AIV(h_quant) -> AIC(w2_mm)，一对一 -> QueuePipe
    h_i8_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="sh_h_i8_ws", stage_count=4,
    )
    # h_scale: AIV(h_quant) -> AIV(w2_dequant)，一对一 -> QueuePipe
    h_scale_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="sh_h_scale_ws", stage_count=4,
    )
    # out_i32: AIC(w2_mm) -> AIV(w2_dequant)，一对一 -> QueuePipe
    out_i32_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="sh_out_i32_ws", stage_count=4,
    )

    t_tiles = T.ceildiv(T_TOKENS, SH_M_TILE)
    inter_n_tiles = T.ceildiv(MOE_INTER, SH_INTER_TILE)
    gate_k_tiles = T.ceildiv(D, SH_K_TILE)
    dout_n_tiles = T.ceildiv(D, SH_DOUT_TILE)
    dout_k_tiles = T.ceildiv(MOE_INTER, SH_DOUT_K_TILE)
    x_quant_tiles = T.ceildiv(D, QUANT_TILE)
    h_quant_tiles = T.ceildiv(MOE_INTER, QUANT_TILE)

    # ============== stage 1: per-token INT8 量化 x -> x_i8 ==============
    # 两趟：pass1 算 amax；pass2 量化（参考 qkv_proj_rope.py::qr_rms_norm_quant）
    # decode 时 T < SH_M_TILE，用 valid_shape 标注有效行数
    with T.task(
        "sh_x_quant",
        grid=(t_tiles,),
        core_type="AIV",
    ) as (tc,):
        t0 = tc * SH_M_TILE

        # pass1: per-row amax across D
        amax_ub = T.alloc.ub((SH_M_TILE, 1), "float32")
        for nb in T.serial(x_quant_tiles):
            n0 = nb * QUANT_TILE
            chunk = T.alloc.ub((SH_M_TILE, QUANT_TILE), DTYPE_X)
            T.copy(
                x[t0:t0 + SH_M_TILE, n0:n0 + QUANT_TILE],
                chunk[0:SH_M_TILE, 0:QUANT_TILE],
                valid_shape=(SH_VALID_M, QUANT_TILE),
            )
            fp32 = T.compute.cast(chunk[0:SH_M_TILE, 0:QUANT_TILE], dtype="float32")
            abs_v = T.compute.abs(fp32[0:SH_M_TILE, 0:QUANT_TILE])
            row_max = T.compute.reduce_max(abs_v, axis=-1, shape=(SH_M_TILE, 1))
            amax_ub = T.compute.max(amax_ub[0:SH_M_TILE, 0:1], row_max[0:SH_M_TILE, 0:1])
        # scale = INT8_SCALE_MAX / max(amax, eps)
        eps_ub = T.alloc.ub((1,), "float32")
        scale_max_ub = T.alloc.ub((1,), "float32")
        amax_floor = T.compute.max(amax_ub[0:SH_M_TILE, 0:1], eps_ub[0:1])
        scale_q = T.compute.div(scale_max_ub[0:1], amax_floor[0:SH_M_TILE, 0:1])
        T.copy(scale_q[0:SH_M_TILE, 0:1], act_scale[t0:t0 + SH_M_TILE, 0:1])
        # pass2: 量化 x -> x_i8，累加到整块 x_i8_ub
        x_i8_ub = T.alloc.ub((SH_M_TILE, D), "int8")
        for nb in T.serial(x_quant_tiles):
            n0 = nb * QUANT_TILE
            chunk = T.alloc.ub((SH_M_TILE, QUANT_TILE), DTYPE_X)
            T.copy(
                x[t0:t0 + SH_M_TILE, n0:n0 + QUANT_TILE],
                chunk[0:SH_M_TILE, 0:QUANT_TILE],
                valid_shape=(SH_VALID_M, QUANT_TILE),
            )
            fp32 = T.compute.cast(chunk[0:SH_M_TILE, 0:QUANT_TILE], dtype="float32")
            scale_bc = T.compute.broadcast(scale_q[0:SH_M_TILE, 0:1], axis=-1, shape=(SH_M_TILE, QUANT_TILE))
            scaled = T.compute.mul(fp32[0:SH_M_TILE, 0:QUANT_TILE], scale_bc[0:SH_M_TILE, 0:QUANT_TILE])
            i32 = T.compute.cast(scaled[0:SH_M_TILE, 0:QUANT_TILE], dtype="int32")
            fp16 = T.compute.cast(i32[0:SH_M_TILE, 0:QUANT_TILE], dtype="float16")
            i8 = T.compute.cast(fp16[0:SH_M_TILE, 0:QUANT_TILE], dtype="int8")
            T.copy(i8[0:SH_M_TILE, 0:QUANT_TILE], x_i8_ub[0:SH_M_TILE, n0:n0 + QUANT_TILE])
        # push x_i8 整块 [SH_M_TILE, D] 到 pipe（token=tc，BroadcastPipe fanout=2）
        T.copy(x_i8_ub, x_i8_pipe)
        x_i8_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=0,
            pipeline_role="x_quant_write_x_i8_ws",
        )

    # ============== stage 2: gate proj matmul (INT8×INT8→INT32) ==============
    # x_i8[T,D] @ w1_i8[INTER,D]^T -> gate_i32[T,INTER]
    # grid=(t_tiles,)，n 维内部循环，gemm 输出到大 L0C 的不同列切片，最后 push 整行
    with T.task(
        "sh_gate_proj_mm",
        grid=(t_tiles,),
        core_type="AIC",
    ) as (tc,):
        # pop x_i8 整块 [SH_M_TILE, D]（consumer=0：gate_proj 消费者）
        x_i8_token = x_i8_pipe.pop(
            token=tc, consumer=0, shape=(SH_M_TILE, D), dtype="int8", mem_loc="GM",
        )
        x_i8_l1 = T.alloc.l1((SH_M_TILE, D), "int8")
        T.copy(
            x_i8_token, x_i8_l1[0:SH_M_TILE, 0:D],
            workspace="sh_x_i8_ws", workspace_slot=tc % 4,
            pipeline_stage=1, pipeline_role="gate_mm_read_x_i8_ws",
        )
        # 整行 L0C [SH_M_TILE, MOE_INTER]，n_slice gemm 输出到对应列切片
        gate_i32_l0c = T.alloc.l0c((SH_M_TILE, MOE_INTER), "int32")
        a_l0a = T.alloc.l0a((SH_M_TILE, SH_K_TILE), "int8")
        b_l1 = T.alloc.l1((SH_K_TILE, SH_INTER_TILE), "int8")
        b_l0b = T.alloc.l0b((SH_K_TILE, SH_INTER_TILE), "int8")
        for nb in T.serial(inter_n_tiles):
            n0 = nb * SH_INTER_TILE
            for kb in T.serial(gate_k_tiles):
                k0 = kb * SH_K_TILE
                # x_i8 作为 A 矩阵 [M, K]：从 L1 整块切片直接搬到 L0A（L1->L0A）
                T.copy(x_i8_l1[0:SH_M_TILE, k0:k0 + SH_K_TILE], a_l0a[0:SH_M_TILE, 0:SH_K_TILE])
                # w1_i8 作为 B 矩阵 [N, K]，搬到 b_l1 [K, N]（copy 时转置），gemm 不带 transpose_b
                T.copy(w1_i8[n0:n0 + SH_INTER_TILE, k0:k0 + SH_K_TILE], b_l1[0:SH_K_TILE, 0:SH_INTER_TILE])
                T.copy(b_l1[0:SH_K_TILE, 0:SH_INTER_TILE], b_l0b[0:SH_K_TILE, 0:SH_INTER_TILE])
                T.compute.gemm(
                    a_l0a[0:SH_M_TILE, 0:SH_K_TILE],
                    b_l0b[0:SH_K_TILE, 0:SH_INTER_TILE],
                    gate_i32_l0c[0:SH_M_TILE, n0:n0 + SH_INTER_TILE],
                    init=(kb == 0),
                )
        # push gate_i32 整行 [SH_M_TILE, MOE_INTER]（AIC push value 必须是 L0C）
        T.copy(gate_i32_l0c, gate_i32_pipe)
        gate_i32_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=1,
            pipeline_role="gate_mm_write_gate_i32_ws",
        )

    # ============== stage 3: up proj matmul (INT8×INT8→INT32) ==============
    # x_i8[T,D] @ w3_i8[INTER,D]^T -> up_i32[T,INTER]
    with T.task(
        "sh_up_proj_mm",
        grid=(t_tiles,),
        core_type="AIC",
    ) as (tc,):
        # pop x_i8 整块 [SH_M_TILE, D]（consumer=1：up_proj 消费者）
        x_i8_token = x_i8_pipe.pop(
            token=tc, consumer=1, shape=(SH_M_TILE, D), dtype="int8", mem_loc="GM",
        )
        x_i8_l1 = T.alloc.l1((SH_M_TILE, D), "int8")
        T.copy(
            x_i8_token, x_i8_l1[0:SH_M_TILE, 0:D],
            workspace="sh_x_i8_ws", workspace_slot=tc % 4,
            pipeline_stage=2, pipeline_role="up_mm_read_x_i8_ws",
        )
        up_i32_l0c = T.alloc.l0c((SH_M_TILE, MOE_INTER), "int32")
        a_l0a = T.alloc.l0a((SH_M_TILE, SH_K_TILE), "int8")
        b_l1 = T.alloc.l1((SH_K_TILE, SH_INTER_TILE), "int8")
        b_l0b = T.alloc.l0b((SH_K_TILE, SH_INTER_TILE), "int8")
        for nb in T.serial(inter_n_tiles):
            n0 = nb * SH_INTER_TILE
            for kb in T.serial(gate_k_tiles):
                k0 = kb * SH_K_TILE
                T.copy(x_i8_l1[0:SH_M_TILE, k0:k0 + SH_K_TILE], a_l0a[0:SH_M_TILE, 0:SH_K_TILE])
                T.copy(w3_i8[n0:n0 + SH_INTER_TILE, k0:k0 + SH_K_TILE], b_l1[0:SH_K_TILE, 0:SH_INTER_TILE])
                T.copy(b_l1[0:SH_K_TILE, 0:SH_INTER_TILE], b_l0b[0:SH_K_TILE, 0:SH_INTER_TILE])
                T.compute.gemm(
                    a_l0a[0:SH_M_TILE, 0:SH_K_TILE],
                    b_l0b[0:SH_K_TILE, 0:SH_INTER_TILE],
                    up_i32_l0c[0:SH_M_TILE, n0:n0 + SH_INTER_TILE],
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
    # grid=(t_tiles,)，n 维内部循环，h_fp32 累加到整块后 push
    with T.task(
        "sh_gate_up_act",
        grid=(t_tiles,),
        core_type="AIV",
    ) as (tc,):
        t0 = tc * SH_M_TILE

        # pop gate_i32 整块 [SH_M_TILE, MOE_INTER]
        gate_i32_token = gate_i32_pipe.pop(
            token=tc, shape=(SH_M_TILE, MOE_INTER), dtype="int32", mem_loc="GM",
        )
        gate_i32_ub = T.alloc.ub((SH_M_TILE, MOE_INTER), "int32")
        T.copy(
            gate_i32_token, gate_i32_ub[0:SH_M_TILE, 0:MOE_INTER],
            workspace="sh_gate_i32_ws", workspace_slot=tc % 4,
            pipeline_stage=3, pipeline_role="act_read_gate_i32_ws",
        )
        # pop up_i32 整块 [SH_M_TILE, MOE_INTER]
        up_i32_token = up_i32_pipe.pop(
            token=tc, shape=(SH_M_TILE, MOE_INTER), dtype="int32", mem_loc="GM",
        )
        up_i32_ub = T.alloc.ub((SH_M_TILE, MOE_INTER), "int32")
        T.copy(
            up_i32_token, up_i32_ub[0:SH_M_TILE, 0:MOE_INTER],
            workspace="sh_up_i32_ws", workspace_slot=tc % 4,
            pipeline_stage=3, pipeline_role="act_read_up_i32_ws",
        )
        # act_scale 由 stage1 写入 GM 输出张量，stage1->stage4 经 pipe 链 happens-before
        row_scale_ub = T.alloc.ub((SH_M_TILE, 1), "float32")
        T.copy(act_scale[t0:t0 + SH_M_TILE, 0:1], row_scale_ub[0:SH_M_TILE, 0:1])

        # h_fp32 整块累加
        h_fp32_ub = T.alloc.ub((SH_M_TILE, MOE_INTER), "float32")
        for nb in T.serial(inter_n_tiles):
            n0 = nb * SH_INTER_TILE
            w1_scale_ub = T.alloc.ub((SH_INTER_TILE,), "float32")
            w3_scale_ub = T.alloc.ub((SH_INTER_TILE,), "float32")
            T.copy(w1_scale[n0:n0 + SH_INTER_TILE], w1_scale_ub[0:SH_INTER_TILE])
            T.copy(w3_scale[n0:n0 + SH_INTER_TILE], w3_scale_ub[0:SH_INTER_TILE])

            # dequant gate
            gate_fp32 = T.compute.cast(gate_i32_ub[0:SH_M_TILE, n0:n0 + SH_INTER_TILE], dtype="float32")
            row_bc = T.compute.broadcast(row_scale_ub[0:SH_M_TILE, 0:1], axis=-1, shape=(SH_M_TILE, SH_INTER_TILE))
            col_bc = T.compute.broadcast(w1_scale_ub[0:SH_INTER_TILE], axis=0, shape=(SH_M_TILE, SH_INTER_TILE))
            gate_fp32 = T.compute.mul(gate_fp32[0:SH_M_TILE, 0:SH_INTER_TILE], row_bc[0:SH_M_TILE, 0:SH_INTER_TILE])
            gate_fp32 = T.compute.mul(gate_fp32[0:SH_M_TILE, 0:SH_INTER_TILE], col_bc[0:SH_M_TILE, 0:SH_INTER_TILE])

            # dequant up
            up_fp32 = T.compute.cast(up_i32_ub[0:SH_M_TILE, n0:n0 + SH_INTER_TILE], dtype="float32")
            col3_bc = T.compute.broadcast(w3_scale_ub[0:SH_INTER_TILE], axis=0, shape=(SH_M_TILE, SH_INTER_TILE))
            up_fp32 = T.compute.mul(up_fp32[0:SH_M_TILE, 0:SH_INTER_TILE], row_bc[0:SH_M_TILE, 0:SH_INTER_TILE])
            up_fp32 = T.compute.mul(up_fp32[0:SH_M_TILE, 0:SH_INTER_TILE], col3_bc[0:SH_M_TILE, 0:SH_INTER_TILE])

            # SwiGLU_LIMIT clamp（PyPTO: gate 上限 LIMIT，up 双向 ±LIMIT）
            # 注意：HAS_SWIGLU_LIMIT 是字符串 symbol，用 `!= 0` 让 AST lowering 正确求值
            if HAS_SWIGLU_LIMIT != 0:
                limit_ub = T.alloc.ub((SH_M_TILE, SH_INTER_TILE), "float32")
                neg_limit_ub = T.alloc.ub((SH_M_TILE, SH_INTER_TILE), "float32")
                gate_fp32 = T.compute.min(gate_fp32[0:SH_M_TILE, 0:SH_INTER_TILE], limit_ub[0:SH_M_TILE, 0:SH_INTER_TILE])
                up_fp32 = T.compute.min(up_fp32[0:SH_M_TILE, 0:SH_INTER_TILE], limit_ub[0:SH_M_TILE, 0:SH_INTER_TILE])
                up_fp32 = T.compute.max(up_fp32[0:SH_M_TILE, 0:SH_INTER_TILE], neg_limit_ub[0:SH_M_TILE, 0:SH_INTER_TILE])

            # silu(gate) = gate * exp(gate) / (1 + exp(gate))，避免显式 neg
            one_ub = T.alloc.ub((SH_M_TILE, SH_INTER_TILE), "float32")
            exp_gate = T.compute.exp(gate_fp32[0:SH_M_TILE, 0:SH_INTER_TILE])
            denom = T.compute.add(exp_gate[0:SH_M_TILE, 0:SH_INTER_TILE], one_ub[0:SH_M_TILE, 0:SH_INTER_TILE])
            sig = T.compute.div(exp_gate[0:SH_M_TILE, 0:SH_INTER_TILE], denom[0:SH_M_TILE, 0:SH_INTER_TILE])
            silu = T.compute.mul(gate_fp32[0:SH_M_TILE, 0:SH_INTER_TILE], sig[0:SH_M_TILE, 0:SH_INTER_TILE])
            gated = T.compute.mul(silu[0:SH_M_TILE, 0:SH_INTER_TILE], up_fp32[0:SH_M_TILE, 0:SH_INTER_TILE])
            T.copy(gated[0:SH_M_TILE, 0:SH_INTER_TILE], h_fp32_ub[0:SH_M_TILE, n0:n0 + SH_INTER_TILE])
        # push h_fp32 整块 [SH_M_TILE, MOE_INTER]
        T.copy(h_fp32_ub, h_fp32_pipe)
        h_fp32_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=3,
            pipeline_role="act_write_h_fp32_ws",
        )

    # ============== stage 5: per-token INT8 量化 h -> h_i8 (A8 requant) ==============
    # grid=(t_tiles,)，pop h_fp32 整块，h_i8 累加到整块后 push，同时 push h_scale
    with T.task(
        "sh_h_quant",
        grid=(t_tiles,),
        core_type="AIV",
    ) as (tc,):
        t0 = tc * SH_M_TILE

        # pop h_fp32 整块 [SH_M_TILE, MOE_INTER]
        h_fp32_token = h_fp32_pipe.pop(
            token=tc, shape=(SH_M_TILE, MOE_INTER), dtype="float32", mem_loc="GM",
        )
        h_fp32_ub = T.alloc.ub((SH_M_TILE, MOE_INTER), "float32")
        T.copy(
            h_fp32_token, h_fp32_ub[0:SH_M_TILE, 0:MOE_INTER],
            workspace="sh_h_fp32_ws", workspace_slot=tc % 4,
            pipeline_stage=4, pipeline_role="h_quant_read_h_fp32_ws",
        )

        # pass1: per-row amax across MOE_INTER
        amax_ub = T.alloc.ub((SH_M_TILE, 1), "float32")
        for nb in T.serial(h_quant_tiles):
            n0 = nb * QUANT_TILE
            chunk = T.alloc.ub((SH_M_TILE, QUANT_TILE), "float32")
            T.copy(h_fp32_ub[0:SH_M_TILE, n0:n0 + QUANT_TILE], chunk[0:SH_M_TILE, 0:QUANT_TILE])
            abs_v = T.compute.abs(chunk[0:SH_M_TILE, 0:QUANT_TILE])
            row_max = T.compute.reduce_max(abs_v, axis=-1, shape=(SH_M_TILE, 1))
            amax_ub = T.compute.max(amax_ub[0:SH_M_TILE, 0:1], row_max[0:SH_M_TILE, 0:1])
        # h_scale = 1 / scale_q (dequant scale)
        eps_ub = T.alloc.ub((1,), "float32")
        scale_max_ub = T.alloc.ub((1,), "float32")
        amax_floor = T.compute.max(amax_ub[0:SH_M_TILE, 0:1], eps_ub[0:1])
        scale_q = T.compute.div(scale_max_ub[0:1], amax_floor[0:SH_M_TILE, 0:1])
        h_scale = T.compute.div(eps_ub[0:1], scale_q[0:SH_M_TILE, 0:1])
        # push h_scale 整块 [SH_M_TILE, 1]
        T.copy(h_scale, h_scale_pipe)
        h_scale_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=4,
            pipeline_role="h_quant_write_h_scale_ws",
        )
        # pass2: 量化 h -> h_i8，累加到整块
        h_i8_ub = T.alloc.ub((SH_M_TILE, MOE_INTER), "int8")
        for nb in T.serial(h_quant_tiles):
            n0 = nb * QUANT_TILE
            chunk = T.alloc.ub((SH_M_TILE, QUANT_TILE), "float32")
            T.copy(h_fp32_ub[0:SH_M_TILE, n0:n0 + QUANT_TILE], chunk[0:SH_M_TILE, 0:QUANT_TILE])
            scale_bc = T.compute.broadcast(scale_q[0:SH_M_TILE, 0:1], axis=-1, shape=(SH_M_TILE, QUANT_TILE))
            scaled = T.compute.mul(chunk[0:SH_M_TILE, 0:QUANT_TILE], scale_bc[0:SH_M_TILE, 0:QUANT_TILE])
            i32 = T.compute.cast(scaled[0:SH_M_TILE, 0:QUANT_TILE], dtype="int32")
            fp16 = T.compute.cast(i32[0:SH_M_TILE, 0:QUANT_TILE], dtype="float16")
            i8 = T.compute.cast(fp16[0:SH_M_TILE, 0:QUANT_TILE], dtype="int8")
            T.copy(i8[0:SH_M_TILE, 0:QUANT_TILE], h_i8_ub[0:SH_M_TILE, n0:n0 + QUANT_TILE])
        # push h_i8 整块 [SH_M_TILE, MOE_INTER]
        T.copy(h_i8_ub, h_i8_pipe)
        h_i8_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=4,
            pipeline_role="h_quant_write_h_i8_ws",
        )

    # ============== stage 6: down proj matmul (INT8×INT8→INT32) ==============
    # h_i8[T,INTER] @ w2_i8[D,INTER]^T -> out_i32[T,D]
    # grid=(t_tiles,)，n 维内部循环，gemm 输出到大 L0C 列切片，最后 push 整行
    with T.task(
        "sh_w2_proj_mm",
        grid=(t_tiles,),
        core_type="AIC",
    ) as (tc,):
        # pop h_i8 整块 [SH_M_TILE, MOE_INTER]
        h_i8_token = h_i8_pipe.pop(
            token=tc, shape=(SH_M_TILE, MOE_INTER), dtype="int8", mem_loc="GM",
        )
        h_i8_l1 = T.alloc.l1((SH_M_TILE, MOE_INTER), "int8")
        T.copy(
            h_i8_token, h_i8_l1[0:SH_M_TILE, 0:MOE_INTER],
            workspace="sh_h_i8_ws", workspace_slot=tc % 4,
            pipeline_stage=5, pipeline_role="w2_mm_read_h_i8_ws",
        )
        # 整行 L0C [SH_M_TILE, D]，n_slice gemm 输出到对应列切片
        out_i32_l0c = T.alloc.l0c((SH_M_TILE, D), "int32")
        a_l0a = T.alloc.l0a((SH_M_TILE, SH_DOUT_K_TILE), "int8")
        b_l1 = T.alloc.l1((SH_DOUT_K_TILE, SH_DOUT_TILE), "int8")
        b_l0b = T.alloc.l0b((SH_DOUT_K_TILE, SH_DOUT_TILE), "int8")
        for nb in T.serial(dout_n_tiles):
            n0 = nb * SH_DOUT_TILE
            for kb in T.serial(dout_k_tiles):
                k0 = kb * SH_DOUT_K_TILE
                # h_i8 作为 A 矩阵 [M, K]：从 L1 整块切片搬到 L0A
                T.copy(h_i8_l1[0:SH_M_TILE, k0:k0 + SH_DOUT_K_TILE], a_l0a[0:SH_M_TILE, 0:SH_DOUT_K_TILE])
                # w2_i8 作为 B 矩阵 [N, K]，搬到 b_l1 [K, N]（copy 时转置），gemm 不带 transpose_b
                T.copy(w2_i8[n0:n0 + SH_DOUT_TILE, k0:k0 + SH_DOUT_K_TILE], b_l1[0:SH_DOUT_K_TILE, 0:SH_DOUT_TILE])
                T.copy(b_l1[0:SH_DOUT_K_TILE, 0:SH_DOUT_TILE], b_l0b[0:SH_DOUT_K_TILE, 0:SH_DOUT_TILE])
                T.compute.gemm(
                    a_l0a[0:SH_M_TILE, 0:SH_DOUT_K_TILE],
                    b_l0b[0:SH_DOUT_K_TILE, 0:SH_DOUT_TILE],
                    out_i32_l0c[0:SH_M_TILE, n0:n0 + SH_DOUT_TILE],
                    init=(kb == 0),
                )
        # push out_i32 整行 [SH_M_TILE, D]（AIC push value 必须是 L0C）
        T.copy(out_i32_l0c, out_i32_pipe)
        out_i32_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=5,
            pipeline_role="w2_mm_write_out_i32_ws",
        )

    # ============== stage 7: w2 dequant -> out BF16 ==============
    # out = out_i32 * h_scale * w2_scale -> BF16
    # grid=(t_tiles,)，n 维内部循环，直接写 out 输出张量
    with T.task(
        "sh_w2_dequant",
        grid=(t_tiles,),
        core_type="AIV",
    ) as (tc,):
        t0 = tc * SH_M_TILE

        # pop out_i32 整块 [SH_M_TILE, D]
        out_i32_token = out_i32_pipe.pop(
            token=tc, shape=(SH_M_TILE, D), dtype="int32", mem_loc="GM",
        )
        i32_ub = T.alloc.ub((SH_M_TILE, D), "int32")
        T.copy(
            out_i32_token, i32_ub[0:SH_M_TILE, 0:D],
            workspace="sh_out_i32_ws", workspace_slot=tc % 4,
            pipeline_stage=6, pipeline_role="w2_dq_read_out_i32_ws",
        )
        # pop h_scale 整块 [SH_M_TILE, 1]
        h_scale_token = h_scale_pipe.pop(
            token=tc, shape=(SH_M_TILE, 1), dtype="float32", mem_loc="GM",
        )
        row_scale_ub = T.alloc.ub((SH_M_TILE, 1), "float32")
        T.copy(
            h_scale_token, row_scale_ub[0:SH_M_TILE, 0:1],
            workspace="sh_h_scale_ws", workspace_slot=tc % 4,
            pipeline_stage=6, pipeline_role="w2_dq_read_h_scale_ws",
        )

        for nb in T.serial(dout_n_tiles):
            n0 = nb * SH_DOUT_TILE
            w_scale_ub = T.alloc.ub((SH_DOUT_TILE,), "float32")
            T.copy(w2_scale[n0:n0 + SH_DOUT_TILE], w_scale_ub[0:SH_DOUT_TILE])
            fp32 = T.compute.cast(i32_ub[0:SH_M_TILE, n0:n0 + SH_DOUT_TILE], dtype="float32")
            row_bc = T.compute.broadcast(row_scale_ub[0:SH_M_TILE, 0:1], axis=-1, shape=(SH_M_TILE, SH_DOUT_TILE))
            col_bc = T.compute.broadcast(w_scale_ub[0:SH_DOUT_TILE], axis=0, shape=(SH_M_TILE, SH_DOUT_TILE))
            dq = T.compute.mul(fp32[0:SH_M_TILE, 0:SH_DOUT_TILE], row_bc[0:SH_M_TILE, 0:SH_DOUT_TILE])
            dq = T.compute.mul(dq[0:SH_M_TILE, 0:SH_DOUT_TILE], col_bc[0:SH_M_TILE, 0:SH_DOUT_TILE])
            out_bf = T.compute.cast(dq[0:SH_M_TILE, 0:SH_DOUT_TILE], dtype=DTYPE_OUT)
            T.copy(
                out_bf[0:SH_M_TILE, 0:SH_DOUT_TILE],
                out[t0:t0 + SH_M_TILE, n0:n0 + SH_DOUT_TILE],
                valid_shape=(SH_VALID_M, SH_DOUT_TILE),
            )
