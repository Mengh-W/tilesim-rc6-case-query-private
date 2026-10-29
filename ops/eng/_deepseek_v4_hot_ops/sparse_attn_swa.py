# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""DeepSeek-V4 sparse_attn_swa 重点算子工程可达模型。

参考：pypto-lib/models/deepseek/v4/decode_sparse_attn_swa.py
      pypto-lib/models/deepseek/v4/prefill_sparse_attn.py（prefill 路径同结构）

SWA 窗口注意力 + grouped output projection（W8A8C16）：
  Q[T,H,HEAD_DIM] + KV[2,ATTN_K_TILE,HEAD_DIM]   # 2 个 block：ring page + mtp overlay
    -> per (t, head_tile, block) online softmax: qk -> scale -> bias -> softmax -> pv
    -> mi/li/oi per block 写 GM
  merge_norm[t, head_tile]: 2-block online merge + sink_norm + inverse RoPE -> o_packed
  grouped o_proj (per-group back-to-back)：
    proj_a[g]:  o_packed[T, O_GROUP_IN] @ wo_a[g, O_LORA, O_GROUP_IN]^T -> o_r[T, O_LORA]
    quant[g]:   per-group amax + INT8 量化 -> o_r_i8[T, O_LORA] + act_scale_dq[g, T]
    proj_b_mm:  o_r_i8 @ wo_b (INT8) -> partials[T, D] (INT32, 每 group 一份)
    proj_b_act: sum O_GROUPS partials × act_scale × wo_b_scale -> attn_out[T, D] BF16

跨 task 数据流（pipe 只做同步，数据通过显式 T.copy 写入 GM workspace）：
  - qk_fp32_pipe     : Task1(AIC) --[token=tc]--> Task2(AIV)
  - softmax_pipe     : Task2(AIV) --[token=tc]--> Task3(AIC)  (传 exp_bf)
  - oi_pipe          : Task3(AIC) --[token=tc]--> Task4(AIV)
  - o_packed_pipe    : Task4(AIV) --[token=tc]--> Task5(AIC)
  - o_r_pipe         : Task5(AIC) --[token=tc]--> Task6(AIV)
  - o_r_i8_pipe      : Task6(AIV) --[token=tc]--> Task7(AIC)
  - act_scale_pipe   : Task6(AIV) --[token=tc]--> Task8(AIV)
  - partials_pipe    : Task7(AIC) --[token=tc]--> Task8(AIV)
  所有 task grid=(t_tiles,)，h/sb/g/n 等维度在 task 内部 T.serial 循环。
  Task6 产 o_r_i8 与 act_scale_dq 两个输出，分别给 Task7/Task8。Task8 同时 pop
  partials_pipe 和 act_scale_pipe。

[近似模型]
- SPARSE_BLOCKS=1 时无 merge，统一读 ori_kv（block 0）
- sink_norm 在 SPARSE_BLOCKS=1 时用 row-sum 近似（mi/li 未跨 task pipe）
- inverse RoPE interleaved A3 用 cos*x + sin*x 近似（一次 vec mul+add）
- win_bias 直接作为 additive mask 进入 softmax
- per-token decode：t_tiles = T_TOKENS，每 task 处理 1 token
"""
from __future__ import annotations

from core.frontend.dsl import T


# ============ 符号定义（默认参考 FLASH 预设） ============
# 形状
T_TOKENS, H, HEAD_DIM, NOPE_DIM, ROPE_DIM, D, O_LORA, O_GROUPS = T.define_symbol(8)
# 派生量声明为独立 symbol，由算子入口 _dynamic_shape_assign() 注入真实 int 值
# （不能在模块顶层写 H // O_GROUPS 等，因为 define_symbol 返回的是字符串）
HEADS_PER_GROUP, O_GROUP_IN = T.define_symbol(2)

# attention tiling
ATTN_K_TILE, H_TILE, QK_M_TILE = T.define_symbol(3)   # 128, 16, 32
SPARSE_BLOCKS = T.define_symbol(1)                     # ring page + mtp overlay

# o_proj tiling
PROJ_A_MM_N_TILE, A_K_TILE, MM_T_TILE = T.define_symbol(3)   # 128, 256, 16
PROJ_B_MM_N_TILE, PROJ_B_D_CHUNK, B_K_TILE = T.define_symbol(3)  # 256, 1024, 256
PROJ_B_ACT_N_TILE, PROJ_B_ACT_T_TILE, PROJ_B_ACT_TBLK = T.define_symbol(3)  # 512, 8, 8
QUANT_TOKEN_TILE = T.define_symbol(1)                  # 8
T_PAD = T.define_symbol(1)                             # pad 到 MM_T_TILE 倍数（由 _dynamic_shape_assign 注入）

# dtype
DTYPE_QKV, DTYPE_BF16, DTYPE_I8, DTYPE_I32, DTYPE_FP32 = T.define_symbol(5)

# softmax 常量
SOFTMAX_SCALE, NEG_INF, INT8_SCALE_MAX, INT8_AMAX_EPS = T.define_symbol(4)


@T.prim_func
def sparse_attn_swa(
    q: T.Tensor((T_TOKENS, H, HEAD_DIM), DTYPE_QKV),                     # BF16
    ori_kv: T.Tensor((T_TOKENS, ATTN_K_TILE, HEAD_DIM), DTYPE_QKV),      # ring page (block 0)
    mtp_kv_overlay: T.Tensor((T_TOKENS, ATTN_K_TILE, HEAD_DIM), DTYPE_QKV),  # overlay (block 1)
    win_bias: T.Tensor((T_TOKENS, SPARSE_BLOCKS * ATTN_K_TILE), DTYPE_FP32),
    attn_sink: T.Tensor((H,), DTYPE_FP32),
    freqs_cos: T.Tensor((T_TOKENS, ROPE_DIM), DTYPE_FP32),
    freqs_sin: T.Tensor((T_TOKENS, ROPE_DIM), DTYPE_FP32),
    wo_a: T.Tensor((O_GROUPS, O_LORA, O_GROUP_IN), DTYPE_BF16),
    wo_b: T.Tensor((D, O_GROUPS * O_LORA), DTYPE_I8),
    wo_b_scale: T.Tensor((D,), DTYPE_FP32),
    attn_out: T.Tensor((T_TOKENS, D), DTYPE_BF16),
):
    # ============== 跨 task 数据流 pipe ==============
    qk_fp32_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="qk_fp32_ws", stage_count=8,
    )
    softmax_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="softmax_exp_ws", stage_count=8,
    )
    oi_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="oi_ws", stage_count=8,
    )
    o_packed_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="o_packed_ws", stage_count=8,
    )
    o_r_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="o_r_pad_ws", stage_count=8,
    )
    o_r_i8_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="o_r_i8_ws", stage_count=8,
    )
    act_scale_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="act_scale_dq_ws", stage_count=8,
    )
    partials_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="partials_ws", stage_count=8,
    )

    t_tiles = T_TOKENS                                  # per-token（decode T=8）
    hb_tiles = T.ceildiv(H, QK_M_TILE)                  # head batch（QK_M_TILE=32 一批）
    ht_tiles = T.ceildiv(H, H_TILE)

    # ============== Stage 1: qk_pv（AIC） ==============
    # per (t, head_batch, block): QK matmul -> qk_fp32
    # 大 L0C [QK_M_TILE, SPARSE_BLOCKS*ATTN_K_TILE] 列切片累加（参考 gate.py gate_matmul）
    with T.task(
        "qk_pv",
        grid=(t_tiles,),
        core_type="AIC",
    ) as (tc,):
        t0 = tc

        qk_l0c_full = T.alloc.l0c((QK_M_TILE, SPARSE_BLOCKS * ATTN_K_TILE), DTYPE_FP32)
        q_l1 = T.alloc.l1((QK_M_TILE, HEAD_DIM), DTYPE_QKV)
        kv_l1 = T.alloc.l1((ATTN_K_TILE, HEAD_DIM), DTYPE_QKV)
        q_l0a = T.alloc.l0a((QK_M_TILE, HEAD_DIM), DTYPE_QKV)
        k_l0b = T.alloc.l0b((ATTN_K_TILE, HEAD_DIM), DTYPE_QKV)

        for hbc in T.serial(hb_tiles):
            h0 = hbc * QK_M_TILE
            T.copy(q[t0:t0 + 1, h0:h0 + QK_M_TILE, 0:HEAD_DIM], q_l1[0:QK_M_TILE, 0:HEAD_DIM])
            T.copy(q_l1[0:QK_M_TILE, 0:HEAD_DIM], q_l0a[0:QK_M_TILE, 0:HEAD_DIM])
            for sb in T.serial(SPARSE_BLOCKS):
                # SPARSE_BLOCKS=1: 统一读 ori_kv（block 0），去掉 if sb == 0 分支
                T.copy(ori_kv[t0:t0 + 1, 0:ATTN_K_TILE, 0:HEAD_DIM], kv_l1[0:ATTN_K_TILE, 0:HEAD_DIM])
                T.copy(kv_l1[0:ATTN_K_TILE, 0:HEAD_DIM], k_l0b[0:ATTN_K_TILE, 0:HEAD_DIM])
                col_off = sb * ATTN_K_TILE
                T.compute.gemm(
                    q_l0a[0:QK_M_TILE, 0:HEAD_DIM],
                    k_l0b[0:ATTN_K_TILE, 0:HEAD_DIM],
                    qk_l0c_full[0:QK_M_TILE, col_off:col_off + ATTN_K_TILE],
                    transpose_b=True,
                    init=True,
                )
        T.copy(qk_l0c_full, qk_fp32_pipe)
        qk_fp32_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=0,
            pipeline_role="qk_pv_write_qk_fp32_ws",
        )

    # ============== Stage 2: softmax_blk（AIV） ==============
    # pop qk_fp32，softmax -> exp_bf，push 到 softmax_pipe
    with T.task(
        "softmax_blk",
        grid=(t_tiles,),
        core_type="AIV",
    ) as (tc,):
        t0 = tc

        qk_token = qk_fp32_pipe.pop(
            token=tc, shape=(QK_M_TILE, SPARSE_BLOCKS * ATTN_K_TILE), dtype=DTYPE_FP32, mem_loc="GM",
        )
        qk_ub_full = T.alloc.ub((QK_M_TILE, SPARSE_BLOCKS * ATTN_K_TILE), DTYPE_FP32)
        T.copy(
            qk_token, qk_ub_full[0:QK_M_TILE, 0:SPARSE_BLOCKS * ATTN_K_TILE],
            workspace="qk_fp32_ws", workspace_slot=tc % 4,
            pipeline_stage=1, pipeline_role="softmax_read_qk_fp32_ws",
        )
        exp_ub_full = T.alloc.ub((QK_M_TILE, SPARSE_BLOCKS * ATTN_K_TILE), DTYPE_BF16)

        for hbc in T.serial(hb_tiles):
            for sb in T.serial(SPARSE_BLOCKS):
                col_off = sb * ATTN_K_TILE
                bias_base = sb * ATTN_K_TILE

                qk_ub = T.alloc.ub((QK_M_TILE, ATTN_K_TILE), DTYPE_FP32)
                bias_ub = T.alloc.ub((ATTN_K_TILE,), DTYPE_FP32)
                T.copy(qk_ub_full[0:QK_M_TILE, col_off:col_off + ATTN_K_TILE],
                       qk_ub[0:QK_M_TILE, 0:ATTN_K_TILE])
                T.copy(win_bias[t0:t0 + 1, bias_base:bias_base + ATTN_K_TILE],
                       bias_ub[0:ATTN_K_TILE])

                # scale + bias
                scaled = T.compute.muls(qk_ub[0:QK_M_TILE, 0:ATTN_K_TILE], SOFTMAX_SCALE)
                bias_bc = T.compute.broadcast(bias_ub[0:ATTN_K_TILE], axis=0,
                                              shape=(QK_M_TILE, ATTN_K_TILE))
                scores = T.compute.add(scaled[0:QK_M_TILE, 0:ATTN_K_TILE],
                                       bias_bc[0:QK_M_TILE, 0:ATTN_K_TILE])

                # row max
                mi = T.compute.reduce_max(scores[0:QK_M_TILE, 0:ATTN_K_TILE],
                                          axis=-1, shape=(QK_M_TILE, 1))
                mi_bc = T.compute.broadcast(mi[0:QK_M_TILE, 0:1], axis=-1,
                                            shape=(QK_M_TILE, ATTN_K_TILE))
                # exp(scores - mi)
                sub = T.compute.sub(scores[0:QK_M_TILE, 0:ATTN_K_TILE],
                                    mi_bc[0:QK_M_TILE, 0:ATTN_K_TILE])
                exp_s = T.compute.exp(sub[0:QK_M_TILE, 0:ATTN_K_TILE])
                # exp -> BF16 for PV
                exp_bf = T.compute.cast(exp_s[0:QK_M_TILE, 0:ATTN_K_TILE], dtype=DTYPE_BF16)
                T.copy(exp_bf[0:QK_M_TILE, 0:ATTN_K_TILE],
                       exp_ub_full[0:QK_M_TILE, col_off:col_off + ATTN_K_TILE])

        T.copy(exp_ub_full, softmax_pipe)
        softmax_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=1,
            pipeline_role="softmax_write_exp_ws",
        )

    # ============== Stage 3: pv_blk（AIC） ==============
    # pop exp_bf，exp @ KV -> oi，push 到 oi_pipe
    with T.task(
        "pv_blk",
        grid=(t_tiles,),
        core_type="AIC",
    ) as (tc,):
        t0 = tc

        exp_token = softmax_pipe.pop(
            token=tc, shape=(QK_M_TILE, SPARSE_BLOCKS * ATTN_K_TILE), dtype=DTYPE_BF16, mem_loc="GM",
        )
        exp_l1_full = T.alloc.l1((QK_M_TILE, SPARSE_BLOCKS * ATTN_K_TILE), DTYPE_BF16)
        T.copy(
            exp_token, exp_l1_full[0:QK_M_TILE, 0:SPARSE_BLOCKS * ATTN_K_TILE],
            workspace="softmax_exp_ws", workspace_slot=tc % 4,
            pipeline_stage=2, pipeline_role="pv_read_exp_ws",
        )
        # 大 L0C [QK_M_TILE, SPARSE_BLOCKS*HEAD_DIM] 列切片累加
        oi_l0c_full = T.alloc.l0c((QK_M_TILE, SPARSE_BLOCKS * HEAD_DIM), DTYPE_FP32)
        # [踩坑] L1->L1 切片拷贝无带宽条目；改为 L1->L0A 直通
        exp_l0a = T.alloc.l0a((QK_M_TILE, ATTN_K_TILE), DTYPE_BF16)
        kv_l1 = T.alloc.l1((ATTN_K_TILE, HEAD_DIM), DTYPE_QKV)
        kv_l0b = T.alloc.l0b((ATTN_K_TILE, HEAD_DIM), DTYPE_QKV)

        for hbc in T.serial(hb_tiles):
            for sb in T.serial(SPARSE_BLOCKS):
                col_off = sb * ATTN_K_TILE
                out_col_off = sb * HEAD_DIM
                T.copy(exp_l1_full[0:QK_M_TILE, col_off:col_off + ATTN_K_TILE],
                       exp_l0a[0:QK_M_TILE, 0:ATTN_K_TILE])
                # SPARSE_BLOCKS=1: 统一读 ori_kv
                T.copy(ori_kv[t0:t0 + 1, 0:ATTN_K_TILE, 0:HEAD_DIM],
                       kv_l1[0:ATTN_K_TILE, 0:HEAD_DIM])
                T.copy(kv_l1[0:ATTN_K_TILE, 0:HEAD_DIM], kv_l0b[0:ATTN_K_TILE, 0:HEAD_DIM])
                T.compute.gemm(
                    exp_l0a[0:QK_M_TILE, 0:ATTN_K_TILE],
                    kv_l0b[0:ATTN_K_TILE, 0:HEAD_DIM],
                    oi_l0c_full[0:QK_M_TILE, out_col_off:out_col_off + HEAD_DIM],
                    init=True,
                )
        T.copy(oi_l0c_full, oi_pipe)
        oi_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=2,
            pipeline_role="pv_write_oi_ws",
        )

    # ============== Stage 4: merge_norm + inverse RoPE（AIV） ==============
    # SPARSE_BLOCKS=1: no merge, sink_norm 用 row-sum 近似, inv RoPE, pack -> o_packed
    with T.task(
        "merge_norm_rope",
        grid=(t_tiles,),
        core_type="AIV",
    ) as (tc,):
        t0 = tc

        oi_token = oi_pipe.pop(
            token=tc, shape=(QK_M_TILE, SPARSE_BLOCKS * HEAD_DIM), dtype=DTYPE_FP32, mem_loc="GM",
        )
        oi_ub_full = T.alloc.ub((QK_M_TILE, SPARSE_BLOCKS * HEAD_DIM), DTYPE_FP32)
        T.copy(
            oi_token, oi_ub_full[0:QK_M_TILE, 0:SPARSE_BLOCKS * HEAD_DIM],
            workspace="oi_ws", workspace_slot=tc % 4,
            pipeline_stage=3, pipeline_role="merge_read_oi_ws",
        )
        # 大 UB [O_GROUPS, O_GROUP_IN] BF16 — per-token packed output
        o_packed_ub = T.alloc.ub((O_GROUPS, O_GROUP_IN), DTYPE_BF16)

        for htc in T.serial(ht_tiles):
            h0 = htc * H_TILE

            # SPARSE_BLOCKS=1: 直接用 block 0 的 oi（无 merge）
            oi_a = T.alloc.ub((H_TILE, HEAD_DIM), DTYPE_FP32)
            T.copy(oi_ub_full[0:H_TILE, 0:HEAD_DIM], oi_a[0:H_TILE, 0:HEAD_DIM])

            # sink_norm 近似：denom = row_sum(oi) + exp(sink - row_max(oi))
            # [近似] mi/li 未跨 task pipe，用 row-sum/row-max of oi 近似
            oi_max = T.compute.reduce_max(oi_a[0:H_TILE, 0:HEAD_DIM],
                                          axis=-1, shape=(H_TILE, 1))
            oi_sum = T.compute.reduce_sum(oi_a[0:H_TILE, 0:HEAD_DIM],
                                          axis=-1, shape=(H_TILE, 1))
            sink_ub = T.alloc.ub((H_TILE, 1), DTYPE_FP32)
            T.copy(attn_sink[h0:h0 + H_TILE], sink_ub[0:H_TILE, 0:1])
            sink_sub = T.compute.sub(sink_ub[0:H_TILE, 0:1], oi_max[0:H_TILE, 0:1])
            sink_exp = T.compute.exp(sink_sub[0:H_TILE, 0:1])
            denom = T.compute.add(oi_sum[0:H_TILE, 0:1], sink_exp[0:H_TILE, 0:1])
            denom_bc = T.compute.broadcast(denom[0:H_TILE, 0:1], axis=-1,
                                           shape=(H_TILE, HEAD_DIM))
            o_full = T.compute.div(oi_a[0:H_TILE, 0:HEAD_DIM],
                                   denom_bc[0:H_TILE, 0:HEAD_DIM])

            # inverse RoPE on rope segment [NOPE_DIM:HEAD_DIM]
            # [近似] interleaved A3 用 cos*x + sin*x 表达（一次 mul + add）
            cos_ub = T.alloc.ub((ROPE_DIM,), DTYPE_FP32)
            sin_ub = T.alloc.ub((ROPE_DIM,), DTYPE_FP32)
            T.copy(freqs_cos[t0:t0 + 1, 0:ROPE_DIM], cos_ub[0:ROPE_DIM])
            T.copy(freqs_sin[t0:t0 + 1, 0:ROPE_DIM], sin_ub[0:ROPE_DIM])

            rope_seg = T.alloc.ub((H_TILE, ROPE_DIM), DTYPE_FP32)
            T.copy(o_full[0:H_TILE, NOPE_DIM:HEAD_DIM], rope_seg[0:H_TILE, 0:ROPE_DIM])
            cos_bc = T.compute.broadcast(cos_ub[0:ROPE_DIM], axis=0, shape=(H_TILE, ROPE_DIM))
            sin_bc = T.compute.broadcast(sin_ub[0:ROPE_DIM], axis=0, shape=(H_TILE, ROPE_DIM))
            cos_part = T.compute.mul(rope_seg[0:H_TILE, 0:ROPE_DIM], cos_bc[0:H_TILE, 0:ROPE_DIM])
            sin_part = T.compute.mul(rope_seg[0:H_TILE, 0:ROPE_DIM], sin_bc[0:H_TILE, 0:ROPE_DIM])
            rope_rot = T.compute.add(cos_part[0:H_TILE, 0:ROPE_DIM], sin_part[0:H_TILE, 0:ROPE_DIM])

            # 组装 o_packed [O_GROUPS, O_GROUP_IN]：每个 head 写到 group 的对应列
            # head h: group = h // HEADS_PER_GROUP; in-group offset = (h % HEADS_PER_GROUP) * HEAD_DIM
            nope_bf = T.compute.cast(o_full[0:H_TILE, 0:NOPE_DIM], dtype=DTYPE_BF16)
            rope_bf = T.compute.cast(rope_rot[0:H_TILE, 0:ROPE_DIM], dtype=DTYPE_BF16)
            o_bf = T.alloc.ub((H_TILE, HEAD_DIM), DTYPE_BF16)
            T.copy(nope_bf[0:H_TILE, 0:NOPE_DIM], o_bf[0:H_TILE, 0:NOPE_DIM])
            T.copy(rope_bf[0:H_TILE, 0:ROPE_DIM], o_bf[0:H_TILE, NOPE_DIM:HEAD_DIM])
            for hi in T.serial(H_TILE):
                gh = h0 + hi
                grp = gh // HEADS_PER_GROUP
                hh = gh - grp * HEADS_PER_GROUP
                pack_col = hh * HEAD_DIM
                T.copy(o_bf[hi:hi + 1, 0:HEAD_DIM],
                       o_packed_ub[grp:grp + 1, pack_col:pack_col + HEAD_DIM])

        T.copy(o_packed_ub, o_packed_pipe)
        o_packed_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=3,
            pipeline_role="merge_write_o_packed_ws",
        )

    # ============== Stage 5: proj_a_mm（BF16 GEMM，AIC） ==============
    # o_packed[g, :] @ wo_a[g, :, :]^T -> o_r_pad[g, :]
    # per-token M=1，大 L0C [1, O_GROUPS*O_LORA] 列切片累加
    with T.task(
        "proj_a_mm",
        grid=(t_tiles,),
        core_type="AIC",
    ) as (tc,):
        t0 = tc

        o_packed_token = o_packed_pipe.pop(
            token=tc, shape=(O_GROUPS, O_GROUP_IN), dtype=DTYPE_BF16, mem_loc="GM",
        )
        x_l1_full = T.alloc.l1((O_GROUPS, O_GROUP_IN), DTYPE_BF16)
        T.copy(
            o_packed_token, x_l1_full[0:O_GROUPS, 0:O_GROUP_IN],
            workspace="o_packed_ws", workspace_slot=tc % 4,
            pipeline_stage=4, pipeline_role="proj_a_read_o_packed_ws",
        )

        pa_nfrags = T.ceildiv(O_LORA, PROJ_A_MM_N_TILE)
        a_k_tiles = T.ceildiv(O_GROUP_IN, A_K_TILE)
        # 大 L0C [1, O_GROUPS*O_LORA] 列切片
        acc_l0c_full = T.alloc.l0c((1, O_GROUPS * O_LORA), DTYPE_FP32)
        x_l0a = T.alloc.l0a((1, A_K_TILE), DTYPE_BF16)
        w_l1 = T.alloc.l1((PROJ_A_MM_N_TILE, A_K_TILE), DTYPE_BF16)
        w_l0b = T.alloc.l0b((PROJ_A_MM_N_TILE, A_K_TILE), DTYPE_BF16)

        for gc in T.serial(O_GROUPS):
            out_col_g = gc * O_LORA
            for nfc in T.serial(pa_nfrags):
                n0 = nfc * PROJ_A_MM_N_TILE
                for kb in T.serial(a_k_tiles):
                    k0 = kb * A_K_TILE
                    T.copy(x_l1_full[gc:gc + 1, k0:k0 + A_K_TILE], x_l0a[0:1, 0:A_K_TILE])
                    T.copy(wo_a[gc:gc + 1, n0:n0 + PROJ_A_MM_N_TILE, k0:k0 + A_K_TILE],
                           w_l1[0:PROJ_A_MM_N_TILE, 0:A_K_TILE])
                    T.copy(w_l1[0:PROJ_A_MM_N_TILE, 0:A_K_TILE],
                           w_l0b[0:PROJ_A_MM_N_TILE, 0:A_K_TILE])
                    T.compute.gemm(
                        x_l0a[0:1, 0:A_K_TILE],
                        w_l0b[0:PROJ_A_MM_N_TILE, 0:A_K_TILE],
                        acc_l0c_full[0:1, out_col_g + n0:out_col_g + n0 + PROJ_A_MM_N_TILE],
                        transpose_b=True,
                        init=(kb == 0),
                    )
        T.copy(acc_l0c_full, o_r_pipe)
        o_r_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=4,
            pipeline_role="proj_a_write_o_r_pad_ws",
        )

    # ============== Stage 6: per-group amax + INT8 量化（AIV） ==============
    # pop o_r_pad, quantize -> o_r_i8 + act_scale_dq, push 到两个 pipe
    with T.task(
        "quant_per_group",
        grid=(t_tiles,),
        core_type="AIV",
    ) as (tc,):
        o_r_token = o_r_pipe.pop(
            token=tc, shape=(1, O_GROUPS * O_LORA), dtype=DTYPE_FP32, mem_loc="GM",
        )
        o_r_ub_full = T.alloc.ub((1, O_GROUPS * O_LORA), DTYPE_FP32)
        T.copy(
            o_r_token, o_r_ub_full[0:1, 0:O_GROUPS * O_LORA],
            workspace="o_r_pad_ws", workspace_slot=tc % 4,
            pipeline_stage=5, pipeline_role="quant_read_o_r_pad_ws",
        )

        # per-token: 1 row，无 QUANT_TOKEN_TILE tiling
        o_r_i8_ub_full = T.alloc.ub((1, O_GROUPS * O_LORA), DTYPE_I8)
        act_scale_ub_full = T.alloc.ub((O_GROUPS, 1), DTYPE_FP32)

        for gc in T.serial(O_GROUPS):
            col_g = gc * O_LORA
            # amax pass
            chunk = T.alloc.ub((1, O_LORA), DTYPE_FP32)
            T.copy(o_r_ub_full[0:1, col_g:col_g + O_LORA], chunk[0:1, 0:O_LORA])
            chunk_abs = T.compute.abs(chunk[0:1, 0:O_LORA])
            amax_row = T.compute.reduce_max(chunk_abs[0:1, 0:O_LORA],
                                            axis=-1, shape=(1, 1))
            eps_ub = T.alloc.ub((1,), DTYPE_FP32)
            amax_floor = T.compute.max(amax_row[0:1, 0:1], eps_ub[0:1])
            scale_max_ub = T.alloc.ub((1,), DTYPE_FP32)
            scale_q = T.compute.div(scale_max_ub[0:1], amax_floor[0:1, 0:1])
            # scale_dequant = 1 / scale_q
            one_ub = T.alloc.ub((1,), DTYPE_FP32)
            scale_dq = T.compute.div(one_ub[0:1], scale_q[0:1, 0:1])
            T.copy(scale_dq[0:1, 0:1], act_scale_ub_full[gc:gc + 1, 0:1])
            # quant pass: re-read o_r, multiply scale_q, cast to INT8
            scale_q_bc = T.compute.broadcast(scale_q[0:1, 0:1], axis=-1, shape=(1, O_LORA))
            scaled = T.compute.mul(chunk[0:1, 0:O_LORA], scale_q_bc[0:1, 0:O_LORA])
            i32 = T.compute.cast(scaled[0:1, 0:O_LORA], dtype=DTYPE_I32)
            fp16 = T.compute.cast(i32[0:1, 0:O_LORA], dtype="float16")
            i8 = T.compute.cast(fp16[0:1, 0:O_LORA], dtype=DTYPE_I8)
            T.copy(i8[0:1, 0:O_LORA], o_r_i8_ub_full[0:1, col_g:col_g + O_LORA])

        T.copy(o_r_i8_ub_full, o_r_i8_pipe)
        o_r_i8_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=5,
            pipeline_role="quant_write_o_r_i8_ws",
        )
        T.copy(act_scale_ub_full, act_scale_pipe)
        act_scale_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=5,
            pipeline_role="quant_write_act_scale_ws",
        )

    # ============== Stage 7: proj_b_mm（INT8 GEMM，AIC） ==============
    # o_r_i8 @ wo_b^T -> partials, per-token M=1
    # 大 L0C [1, O_GROUPS*D] INT32 列切片累加
    with T.task(
        "proj_b_mm",
        grid=(t_tiles,),
        core_type="AIC",
    ) as (tc,):
        o_r_i8_token = o_r_i8_pipe.pop(
            token=tc, shape=(1, O_GROUPS * O_LORA), dtype=DTYPE_I8, mem_loc="GM",
        )
        a_l1_full = T.alloc.l1((1, O_GROUPS * O_LORA), DTYPE_I8)
        T.copy(
            o_r_i8_token, a_l1_full[0:1, 0:O_GROUPS * O_LORA],
            workspace="o_r_i8_ws", workspace_slot=tc % 4,
            pipeline_stage=6, pipeline_role="proj_b_read_o_r_i8_ws",
        )

        pb_dchunks = T.ceildiv(D, PROJ_B_D_CHUNK)
        pb_inner_nfrags = PROJ_B_D_CHUNK // PROJ_B_MM_N_TILE
        b_k_tiles = T.ceildiv(O_LORA, B_K_TILE)
        # 大 L0C [1, O_GROUPS*D] INT32 列切片
        acc_l0c_full = T.alloc.l0c((1, O_GROUPS * D), DTYPE_I32)
        a_l0a = T.alloc.l0a((1, B_K_TILE), DTYPE_I8)
        b_l1 = T.alloc.l1((PROJ_B_MM_N_TILE, B_K_TILE), DTYPE_I8)
        b_l0b = T.alloc.l0b((PROJ_B_MM_N_TILE, B_K_TILE), DTYPE_I8)

        for dcc in T.serial(pb_dchunks):
            d0 = dcc * PROJ_B_D_CHUNK
            for gc in T.serial(O_GROUPS):
                col_g = gc * O_LORA
                for nf in T.serial(pb_inner_nfrags):
                    n0 = d0 + nf * PROJ_B_MM_N_TILE
                    for kb in T.serial(b_k_tiles):
                        k0 = col_g + kb * B_K_TILE
                        T.copy(a_l1_full[0:1, k0:k0 + B_K_TILE], a_l0a[0:1, 0:B_K_TILE])
                        T.copy(wo_b[n0:n0 + PROJ_B_MM_N_TILE, col_g:col_g + O_LORA],
                               b_l1[0:PROJ_B_MM_N_TILE, 0:B_K_TILE],
                               valid_shape=(PROJ_B_MM_N_TILE, B_K_TILE))
                        T.copy(b_l1[0:PROJ_B_MM_N_TILE, 0:B_K_TILE],
                               b_l0b[0:PROJ_B_MM_N_TILE, 0:B_K_TILE])
                        T.compute.gemm(
                            a_l0a[0:1, 0:B_K_TILE],
                            b_l0b[0:PROJ_B_MM_N_TILE, 0:B_K_TILE],
                            acc_l0c_full[0:1, gc * D + n0:gc * D + n0 + PROJ_B_MM_N_TILE],
                            transpose_b=True,
                            init=(kb == 0),
                        )
        T.copy(acc_l0c_full, partials_pipe)
        partials_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=6,
            pipeline_role="proj_b_write_partials_ws",
        )

    # ============== Stage 8: proj_b_act（dequant + sum，AIV） ==============
    # attn_out[t, n] = (sum_g partials[t, g*D+n] * act_scale_dq[g, t]) * wo_b_scale[n]
    # per-token: 无 for tt 外层循环（PROJ_B_ACT_TBLK // PROJ_B_ACT_T_TILE = 1）
    # zero-init acc + add 模式，去掉 if g > 0 else scaled
    with T.task(
        "proj_b_act",
        grid=(t_tiles,),
        core_type="AIV",
    ) as (tc,):
        t0 = tc

        partials_token = partials_pipe.pop(
            token=tc, shape=(1, O_GROUPS * D), dtype=DTYPE_I32, mem_loc="GM",
        )
        p_ub_full = T.alloc.ub((1, O_GROUPS * D), DTYPE_I32)
        T.copy(
            partials_token, p_ub_full[0:1, 0:O_GROUPS * D],
            workspace="partials_ws", workspace_slot=tc % 4,
            pipeline_stage=7, pipeline_role="proj_b_act_read_partials_ws",
        )
        act_scale_token = act_scale_pipe.pop(
            token=tc, shape=(O_GROUPS, 1), dtype=DTYPE_FP32, mem_loc="GM",
        )
        act_scale_ub_full = T.alloc.ub((O_GROUPS, 1), DTYPE_FP32)
        T.copy(
            act_scale_token, act_scale_ub_full[0:O_GROUPS, 0:1],
            workspace="act_scale_dq_ws", workspace_slot=tc % 4,
            pipeline_stage=6, pipeline_role="proj_b_act_read_act_scale_ws",
        )

        pb_act_nreg = T.ceildiv(D, PROJ_B_ACT_N_TILE)

        for nrc in T.serial(pb_act_nreg):
            n0 = nrc * PROJ_B_ACT_N_TILE

            wb_scale_ub = T.alloc.ub((PROJ_B_ACT_N_TILE,), DTYPE_FP32)
            T.copy(wo_b_scale[n0:n0 + PROJ_B_ACT_N_TILE], wb_scale_ub[0:PROJ_B_ACT_N_TILE])

            # zero-init acc + add 模式（去掉 if g > 0 else scaled）
            acc = T.alloc.ub((1, PROJ_B_ACT_N_TILE), DTYPE_FP32)
            for g in T.serial(O_GROUPS):
                p_ub = T.alloc.ub((1, PROJ_B_ACT_N_TILE), DTYPE_I32)
                T.copy(p_ub_full[0:1, g * D + n0:g * D + n0 + PROJ_B_ACT_N_TILE],
                       p_ub[0:1, 0:PROJ_B_ACT_N_TILE])
                p_fp32 = T.compute.cast(p_ub[0:1, 0:PROJ_B_ACT_N_TILE], dtype=DTYPE_FP32)
                g_scale = T.alloc.ub((1, 1), DTYPE_FP32)
                T.copy(act_scale_ub_full[g:g + 1, 0:1], g_scale[0:1, 0:1])
                g_scale_bc = T.compute.broadcast(g_scale[0:1, 0:1], axis=-1,
                                                 shape=(1, PROJ_B_ACT_N_TILE))
                scaled = T.compute.mul(p_fp32[0:1, 0:PROJ_B_ACT_N_TILE],
                                       g_scale_bc[0:1, 0:PROJ_B_ACT_N_TILE])
                acc = T.compute.add(acc[0:1, 0:PROJ_B_ACT_N_TILE],
                                    scaled[0:1, 0:PROJ_B_ACT_N_TILE])
            # × per-channel weight scale -> BF16
            wb_bc = T.compute.broadcast(wb_scale_ub[0:PROJ_B_ACT_N_TILE],
                                        axis=0, shape=(1, PROJ_B_ACT_N_TILE))
            out_fp32 = T.compute.mul(acc[0:1, 0:PROJ_B_ACT_N_TILE],
                                     wb_bc[0:1, 0:PROJ_B_ACT_N_TILE])
            out_bf = T.compute.cast(out_fp32[0:1, 0:PROJ_B_ACT_N_TILE], dtype=DTYPE_BF16)
            T.copy(out_bf[0:1, 0:PROJ_B_ACT_N_TILE],
                   attn_out[t0:t0 + 1, n0:n0 + PROJ_B_ACT_N_TILE])
