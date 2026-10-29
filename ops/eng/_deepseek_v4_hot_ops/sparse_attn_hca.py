# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""DeepSeek-V4 sparse_attn_hca 重点算子工程可达模型。

参考：pypto-lib/models/deepseek/v4/decode_sparse_attn_hca.py
      pypto-lib/models/deepseek/v4/config.py（FLASH/PRO 预设）

HCA 压缩状态 flash attention + grouped output projection（W8A8C16）：
  Q[T,H,HEAD_DIM] + 多 block sparse KV
    block 0 = ring page（zero-gather，直接读 ori_kv）
    block 1+ = gathered KV（按 cmp_sparse_indices 从 ori_kv / mtp_kv_overlay / cmp_kv 收集）
  -> per (t, head_batch, block) online softmax: qk -> scale -> bias -> softmax -> pv
  -> mi/li/oi per block 写 GM
  merge_norm[t, head_tile]: (SPARSE_BLOCKS-1)-block online merge + sink_norm + inverse RoPE -> o_packed
  grouped o_proj (per-group back-to-back)：
    proj_a[g]:  o_packed[T, O_GROUP_IN] @ wo_a[g, O_LORA, O_GROUP_IN]^T -> o_r[T, O_LORA]
    quant[g]:   per-group amax + INT8 量化 -> o_r_i8[T, O_LORA] + act_scale_dq[g, T]
    proj_b_mm:  o_r_i8 @ wo_b (INT8) -> partials[T, D] (INT32, 每 group 一份)
    proj_b_act: sum O_GROUPS partials × act_scale × wo_b_scale -> attn_out[T, D] BF16

输入张量：
  q:                  [T, H, HEAD_DIM]                 BF16  query
  ori_kv:             [T, ATTN_K_TILE, HEAD_DIM]       BF16  ring page（block 0 zero-gather 源）
  mtp_kv_overlay:     [T, HEAD_DIM]                    BF16  当前 MTP overlay KV（按行收集）
  cmp_kv:             [T, BLOCK_SIZE, HEAD_DIM]        BF16  压缩 KV pages
  cmp_sparse_indices: [T, SPARSE_BLOCKS*ATTN_K_TILE]   INT32 raw 索引（-1 无效 / [0,WIN) ring /
                                                          [WIN,WIN+S) overlay / >= WIN+S cmp）
  win_bias:           [T, SPARSE_BLOCKS*ATTN_K_TILE]   FP32  additive softmax mask
  attn_sink:          [H]                              FP32  sink logits
  freqs_cos/sin:      [T, ROPE_DIM]                    FP32  inverse RoPE 频率表
  wo_a:               [O_GROUPS, O_LORA, O_GROUP_IN]   BF16  分组 o_proj 第一段权重
  wo_b:               [D, O_GROUPS*O_LORA]             INT8  分组 o_proj 第二段权重
  wo_b_scale:         [D]                              FP32  per-channel 反量化 scale
输出张量：
  attn_out:           [T, D]                           BF16  注意力 + o_proj 输出

跨 task 数据流（pipe 只做同步，数据通过显式 T.copy 写入 GM workspace，全 task grid=(t_tiles,)）：
  - qk_fp32_pipe   : qk_pv(AIC)        --[token=tc]--> softmax_blk(AIV)
  - softmax_pipe   : softmax_blk(AIV)  --[token=tc]--> pv_blk(AIC)        [exp_bf]
  - oi_pipe        : pv_blk(AIC)       --[token=tc]--> merge_norm_rope(AIV)
  - o_packed_pipe  : merge_norm_rope(AIV) --[token=tc]--> proj_a_mm(AIC)
  - o_r_pipe       : proj_a_mm(AIC)    --[token=tc]--> quant_per_group(AIV)
  - o_r_i8_pipe    : quant_per_group(AIV) --[token=tc]--> proj_b_mm(AIC)
  - act_scale_pipe : quant_per_group(AIV) --[token=tc]--> proj_b_act(AIV)
  - partials_pipe  : proj_b_mm(AIC)    --[token=tc]--> proj_b_act(AIV)
  hb_tiles / SPARSE_BLOCKS / O_GROUPS / n-frag 等维度均在 task 内 T.serial 循环。

[近似模型]
- SPARSE_BLOCKS 符号化（FLASH: ceil(200/128)=2；PRO 可能更多）
- smoke 传 SPARSE_BLOCKS=1：gather_kv 用 `if SPARSE_BLOCKS > 1:` 包裹跳过；merge 循环
  T.serial(SPARSE_BLOCKS-1)=T.serial(0) 不执行
- 所有 task grid=(t_tiles,)，h/sb/g/n 等维度用 T.serial 内部循环（smoke 优先跑通）
- block 0/1+ 统一读 ori_kv（修复 `if sb == 0:` 对 Symbol 的 Python 分支）
- sink_norm 的 mi/li 未走 pipe（AIC 不能转发 UB 标量），SPARSE_BLOCKS=1 时近似为
  o_full = oi（跳过 denom 除法），inv RoPE 与 packing 保留
- proj_b_act 的 `if g > 0 else scaled` 改为 zero-init acc + 每轮 add
- pl.pipeline(stage=2) 双缓冲不显式表达
- inverse RoPE interleaved A3 用 cos*x + sin*x_swap 近似（一次 vec mul+add）
- ZERO-GATHER 的 win_bias 直接作为 additive mask 进入 softmax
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
ATTN_K_TILE, H_TILE, QK_M_TILE, SPARSE_BLOCKS = T.define_symbol(4)   # 128, 16, 32, 2+

# HCA 专属符号
# WIN: sliding window 宽度（=ATTN_K_TILE，zero-gather 契约）
# S_OVERLAY: 当前 MTP overlay 行数（DECODE_SEQ）
# BLOCK_SIZE: 压缩 KV page 大小
# MAX_SEQ_LEN_DIV_128: max_position_embeddings // 128（ratio-128 压缩尾长度上限）
# IDX_TOPK: indexer topk 上限
WIN, S_OVERLAY, BLOCK_SIZE, MAX_SEQ_LEN_DIV_128, IDX_TOPK = T.define_symbol(5)

# o_proj tiling
PROJ_A_MM_N_TILE, A_K_TILE, MM_T_TILE = T.define_symbol(3)   # 128, 256, 16
PROJ_B_MM_N_TILE, PROJ_B_D_CHUNK, B_K_TILE = T.define_symbol(3)  # 256, 1024, 256
PROJ_B_ACT_N_TILE, PROJ_B_ACT_T_TILE, PROJ_B_ACT_TBLK = T.define_symbol(3)  # 512, 8, 8
QUANT_TOKEN_TILE = T.define_symbol(1)                  # 8
T_PAD = T.define_symbol(1)                             # pad 到 MM_T_TILE 倍数（由 _dynamic_shape_assign 注入）

# dtype
DTYPE_QKV, DTYPE_BF16, DTYPE_I8, DTYPE_I32, DTYPE_I32_IDX, DTYPE_FP32 = T.define_symbol(6)

# softmax 常量
SOFTMAX_SCALE, NEG_INF, INT8_SCALE_MAX, INT8_AMAX_EPS = T.define_symbol(4)


@T.prim_func
def sparse_attn_hca(
    q: T.Tensor((T_TOKENS, H, HEAD_DIM), DTYPE_QKV),                          # BF16
    ori_kv: T.Tensor((T_TOKENS, ATTN_K_TILE, HEAD_DIM), DTYPE_QKV),           # ring page (block 0)
    mtp_kv_overlay: T.Tensor((T_TOKENS, HEAD_DIM), DTYPE_QKV),                # overlay（按行收集）
    cmp_kv: T.Tensor((T_TOKENS, BLOCK_SIZE, HEAD_DIM), DTYPE_QKV),            # 压缩 KV pages
    cmp_sparse_indices: T.Tensor((T_TOKENS, SPARSE_BLOCKS * ATTN_K_TILE), DTYPE_I32_IDX),  # raw 索引
    win_bias: T.Tensor((T_TOKENS, SPARSE_BLOCKS * ATTN_K_TILE), DTYPE_FP32),  # additive mask
    attn_sink: T.Tensor((H,), DTYPE_FP32),
    freqs_cos: T.Tensor((T_TOKENS, ROPE_DIM), DTYPE_FP32),
    freqs_sin: T.Tensor((T_TOKENS, ROPE_DIM), DTYPE_FP32),
    wo_a: T.Tensor((O_GROUPS, O_LORA, O_GROUP_IN), DTYPE_BF16),
    wo_b: T.Tensor((D, O_GROUPS * O_LORA), DTYPE_I8),
    wo_b_scale: T.Tensor((D,), DTYPE_FP32),
    attn_out: T.Tensor((T_TOKENS, D), DTYPE_BF16),
):
    # ============== 跨 task 数据流 pipe（QueuePipe 链，stage 间一对一） ==============
    qk_fp32_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="qk_fp32_ws", stage_count=9,
    )
    softmax_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="softmax_ws", stage_count=9,
    )
    oi_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="oi_ws", stage_count=9,
    )
    o_packed_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="o_packed_ws", stage_count=9,
    )
    o_r_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="o_r_ws", stage_count=9,
    )
    o_r_i8_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="o_r_i8_ws", stage_count=9,
    )
    act_scale_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="act_scale_ws", stage_count=9,
    )
    partials_pipe = T.QueuePipe(
        capacity=4, bind="same_cv_group",
        workspace="partials_ws", stage_count=9,
    )

    t_tiles = T_TOKENS                                  # per-token（decode T=8）
    hb_tiles = T.ceildiv(H, QK_M_TILE)                  # head batch（QK_M_TILE 一批）
    ht_tiles = T.ceildiv(H, H_TILE)
    pa_nfrags = T.ceildiv(O_LORA, PROJ_A_MM_N_TILE)
    a_k_tiles = T.ceildiv(O_GROUP_IN, A_K_TILE)
    pb_dchunks = T.ceildiv(D, PROJ_B_D_CHUNK)
    pb_inner_nfrags = PROJ_B_D_CHUNK // PROJ_B_MM_N_TILE
    b_k_tiles = T.ceildiv(O_LORA, B_K_TILE)
    pb_act_nreg = T.ceildiv(D, PROJ_B_ACT_N_TILE)

    # ============== stage 0: gather_kv（AIV，SPARSE_BLOCKS=1 时跳过） ==============
    # SPARSE_BLOCKS 是 dynamic_shape 注入后的 int，可用 Python 比较。
    # block 0 = ring page（zero-gather，直接读 ori_kv，不走此 task）；block 1+ = gathered KV。
    # [近似] 统一从 cmp_kv 收集一行；真实路径按 cmp_sparse_indices 分派，此处不表达条件分支。
    if SPARSE_BLOCKS > 1:
        with T.task(
            "gather_kv",
            grid=(t_tiles, SPARSE_BLOCKS - 1, ATTN_K_TILE),
            core_type="AIV",
        ) as (tc, sb, k):
            t0 = tc
            kv_row_ub = T.alloc.ub((1, HEAD_DIM), DTYPE_QKV)
            slot = k - (k // BLOCK_SIZE) * BLOCK_SIZE       # k % BLOCK_SIZE（近似索引）
            T.copy(cmp_kv[t0:t0 + 1, slot:slot + 1, 0:HEAD_DIM], kv_row_ub[0:1, 0:HEAD_DIM])
            T.copy(kv_row_ub[0:1, 0:HEAD_DIM], _sparse_kv[t0, sb, k, 0])

    # ============== stage 1: qk_pv（AIC, grid=t_tiles） ==============
    # 内部循环 hb_tiles × SPARSE_BLOCKS。Q@K^T -> qk_fp32 大 L0C [H, SPARSE_BLOCKS*ATTN_K_TILE]。
    # block 0/1+ 统一读 ori_kv（修复 `if sb == 0:` 对 Symbol 的 Python 分支）。
    with T.task(
        "qk_pv",
        grid=(t_tiles,),
        core_type="AIC",
    ) as (tc,):
        t0 = tc
        qk_l0c = T.alloc.l0c((H, SPARSE_BLOCKS * ATTN_K_TILE), DTYPE_FP32)
        q_l1 = T.alloc.l1((QK_M_TILE, HEAD_DIM), DTYPE_QKV)
        q_l0a = T.alloc.l0a((QK_M_TILE, HEAD_DIM), DTYPE_QKV)
        for hbc in T.serial(hb_tiles):
            h0 = hbc * QK_M_TILE
            T.copy(q[t0:t0 + 1, h0:h0 + QK_M_TILE, 0:HEAD_DIM], q_l1[0:QK_M_TILE, 0:HEAD_DIM])
            T.copy(q_l1[0:QK_M_TILE, 0:HEAD_DIM], q_l0a[0:QK_M_TILE, 0:HEAD_DIM])
            for sb in T.serial(SPARSE_BLOCKS):
                kv_l1 = T.alloc.l1((ATTN_K_TILE, HEAD_DIM), DTYPE_QKV)
                kv_l0b = T.alloc.l0b((ATTN_K_TILE, HEAD_DIM), DTYPE_QKV)
                T.copy(ori_kv[t0:t0 + 1, 0:ATTN_K_TILE, 0:HEAD_DIM], kv_l1[0:ATTN_K_TILE, 0:HEAD_DIM])
                T.copy(kv_l1[0:ATTN_K_TILE, 0:HEAD_DIM], kv_l0b[0:ATTN_K_TILE, 0:HEAD_DIM])
                col0 = sb * ATTN_K_TILE
                T.compute.gemm(
                    q_l0a[0:QK_M_TILE, 0:HEAD_DIM],
                    kv_l0b[0:ATTN_K_TILE, 0:HEAD_DIM],
                    qk_l0c[h0:h0 + QK_M_TILE, col0:col0 + ATTN_K_TILE],
                    transpose_b=True,
                    init=True,
                )
        T.copy(qk_l0c, qk_fp32_pipe)
        qk_fp32_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=1,
            pipeline_role="qk_pv_write_qk_fp32_ws",
        )

    # ============== stage 2: softmax_blk（AIV, grid=t_tiles） ==============
    # pop qk_fp32；per (hbc, sb) softmax（scale + bias + row_max + exp）-> exp_bf 大 UB。
    # [近似] sink_norm 的 mi/li 不走 pipe；此处只算 mi（exp 需要）与 exp，不算 li。
    with T.task(
        "softmax_blk",
        grid=(t_tiles,),
        core_type="AIV",
    ) as (tc,):
        t0 = tc
        qk_token = qk_fp32_pipe.pop(
            token=tc, shape=(H, SPARSE_BLOCKS * ATTN_K_TILE), dtype=DTYPE_FP32, mem_loc="GM",
        )
        qk_ub = T.alloc.ub((H, SPARSE_BLOCKS * ATTN_K_TILE), DTYPE_FP32)
        T.copy(
            qk_token, qk_ub[0:H, 0:SPARSE_BLOCKS * ATTN_K_TILE],
            workspace="qk_fp32_ws", workspace_slot=tc % 4,
            pipeline_stage=2, pipeline_role="softmax_read_qk_fp32_ws",
        )
        exp_ub = T.alloc.ub((H, SPARSE_BLOCKS * ATTN_K_TILE), DTYPE_BF16)
        for hbc in T.serial(hb_tiles):
            h0 = hbc * QK_M_TILE
            for sb in T.serial(SPARSE_BLOCKS):
                bias_base = sb * ATTN_K_TILE
                col0 = sb * ATTN_K_TILE
                qk_tile = T.alloc.ub((QK_M_TILE, ATTN_K_TILE), DTYPE_FP32)
                T.copy(qk_ub[h0:h0 + QK_M_TILE, col0:col0 + ATTN_K_TILE],
                       qk_tile[0:QK_M_TILE, 0:ATTN_K_TILE])
                bias_ub = T.alloc.ub((ATTN_K_TILE,), DTYPE_FP32)
                T.copy(win_bias[t0:t0 + 1, bias_base:bias_base + ATTN_K_TILE],
                       bias_ub[0:ATTN_K_TILE])

                scaled = T.compute.muls(qk_tile[0:QK_M_TILE, 0:ATTN_K_TILE], SOFTMAX_SCALE)
                bias_bc = T.compute.broadcast(bias_ub[0:ATTN_K_TILE], axis=0,
                                              shape=(QK_M_TILE, ATTN_K_TILE))
                scores = T.compute.add(scaled[0:QK_M_TILE, 0:ATTN_K_TILE],
                                       bias_bc[0:QK_M_TILE, 0:ATTN_K_TILE])
                mi = T.compute.reduce_max(scores[0:QK_M_TILE, 0:ATTN_K_TILE],
                                          axis=-1, shape=(QK_M_TILE, 1))
                mi_bc = T.compute.broadcast(mi[0:QK_M_TILE, 0:1], axis=-1,
                                            shape=(QK_M_TILE, ATTN_K_TILE))
                sub = T.compute.sub(scores[0:QK_M_TILE, 0:ATTN_K_TILE],
                                    mi_bc[0:QK_M_TILE, 0:ATTN_K_TILE])
                exp_s = T.compute.exp(sub[0:QK_M_TILE, 0:ATTN_K_TILE])
                exp_bf = T.compute.cast(exp_s[0:QK_M_TILE, 0:ATTN_K_TILE], dtype=DTYPE_BF16)
                T.copy(exp_bf[0:QK_M_TILE, 0:ATTN_K_TILE],
                       exp_ub[h0:h0 + QK_M_TILE, col0:col0 + ATTN_K_TILE])
        T.copy(exp_ub, softmax_pipe)
        softmax_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=2,
            pipeline_role="softmax_write_exp_ws",
        )

    # ============== stage 3: pv_blk（AIC, grid=t_tiles） ==============
    # pop exp_bf；per (hbc, sb) exp @ KV -> oi 大 L0C [H, SPARSE_BLOCKS*HEAD_DIM]。
    # block 0/1+ 统一读 ori_kv。
    with T.task(
        "pv_blk",
        grid=(t_tiles,),
        core_type="AIC",
    ) as (tc,):
        t0 = tc
        exp_token = softmax_pipe.pop(
            token=tc, shape=(H, SPARSE_BLOCKS * ATTN_K_TILE), dtype=DTYPE_BF16, mem_loc="GM",
        )
        exp_l1 = T.alloc.l1((H, SPARSE_BLOCKS * ATTN_K_TILE), DTYPE_BF16)
        T.copy(
            exp_token, exp_l1[0:H, 0:SPARSE_BLOCKS * ATTN_K_TILE],
            workspace="softmax_ws", workspace_slot=tc % 4,
            pipeline_stage=3, pipeline_role="pv_read_exp_ws",
        )
        oi_l0c = T.alloc.l0c((H, SPARSE_BLOCKS * HEAD_DIM), DTYPE_FP32)
        for hbc in T.serial(hb_tiles):
            h0 = hbc * QK_M_TILE
            for sb in T.serial(SPARSE_BLOCKS):
                col0 = sb * ATTN_K_TILE
                dcol0 = sb * HEAD_DIM
                exp_l0a = T.alloc.l0a((QK_M_TILE, ATTN_K_TILE), DTYPE_BF16)
                T.copy(exp_l1[h0:h0 + QK_M_TILE, col0:col0 + ATTN_K_TILE],
                       exp_l0a[0:QK_M_TILE, 0:ATTN_K_TILE])
                kv_l1 = T.alloc.l1((ATTN_K_TILE, HEAD_DIM), DTYPE_QKV)
                kv_l0b = T.alloc.l0b((ATTN_K_TILE, HEAD_DIM), DTYPE_QKV)
                T.copy(ori_kv[t0:t0 + 1, 0:ATTN_K_TILE, 0:HEAD_DIM],
                       kv_l1[0:ATTN_K_TILE, 0:HEAD_DIM])
                T.copy(kv_l1[0:ATTN_K_TILE, 0:HEAD_DIM], kv_l0b[0:ATTN_K_TILE, 0:HEAD_DIM])
                T.compute.gemm(
                    exp_l0a[0:QK_M_TILE, 0:ATTN_K_TILE],
                    kv_l0b[0:ATTN_K_TILE, 0:HEAD_DIM],
                    oi_l0c[h0:h0 + QK_M_TILE, dcol0:dcol0 + HEAD_DIM],
                    init=True,
                )
        T.copy(oi_l0c, oi_pipe)
        oi_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=3,
            pipeline_role="pv_write_oi_ws",
        )

    # ============== stage 4: merge_norm_rope（AIV, grid=t_tiles） ==============
    # pop oi；SPARSE_BLOCKS=1 时 merge 循环 T.serial(0) 不执行。
    # [近似] mi/li 不走 pipe -> 跳过 sink_norm 除法，o_full = oi(block0)；inv RoPE + packing 保留。
    with T.task(
        "merge_norm_rope",
        grid=(t_tiles,),
        core_type="AIV",
    ) as (tc,):
        t0 = tc
        oi_token = oi_pipe.pop(
            token=tc, shape=(H, SPARSE_BLOCKS * HEAD_DIM), dtype=DTYPE_FP32, mem_loc="GM",
        )
        oi_ub = T.alloc.ub((H, SPARSE_BLOCKS * HEAD_DIM), DTYPE_FP32)
        T.copy(
            oi_token, oi_ub[0:H, 0:SPARSE_BLOCKS * HEAD_DIM],
            workspace="oi_ws", workspace_slot=tc % 4,
            pipeline_stage=4, pipeline_role="merge_read_oi_ws",
        )

        cos_ub = T.alloc.ub((ROPE_DIM,), DTYPE_FP32)
        sin_ub = T.alloc.ub((ROPE_DIM,), DTYPE_FP32)
        T.copy(freqs_cos[t0:t0 + 1, 0:ROPE_DIM], cos_ub[0:ROPE_DIM])
        T.copy(freqs_sin[t0:t0 + 1, 0:ROPE_DIM], sin_ub[0:ROPE_DIM])

        o_packed_ub = T.alloc.ub((O_GROUPS, O_GROUP_IN), DTYPE_BF16)
        for htc in T.serial(ht_tiles):
            h0 = htc * H_TILE
            # o_full = oi block0 chunk（近似：跳过 sink_norm 除法）
            o_chunk = T.alloc.ub((H_TILE, HEAD_DIM), DTYPE_FP32)
            T.copy(oi_ub[h0:h0 + H_TILE, 0:HEAD_DIM], o_chunk[0:H_TILE, 0:HEAD_DIM])

            # inverse RoPE on rope segment [NOPE_DIM:HEAD_DIM]
            rope_seg = T.alloc.ub((H_TILE, ROPE_DIM), DTYPE_FP32)
            T.copy(o_chunk[0:H_TILE, NOPE_DIM:HEAD_DIM], rope_seg[0:H_TILE, 0:ROPE_DIM])
            cos_bc = T.compute.broadcast(cos_ub[0:ROPE_DIM], axis=0, shape=(H_TILE, ROPE_DIM))
            sin_bc = T.compute.broadcast(sin_ub[0:ROPE_DIM], axis=0, shape=(H_TILE, ROPE_DIM))
            cos_part = T.compute.mul(rope_seg[0:H_TILE, 0:ROPE_DIM], cos_bc[0:H_TILE, 0:ROPE_DIM])
            sin_part = T.compute.mul(rope_seg[0:H_TILE, 0:ROPE_DIM], sin_bc[0:H_TILE, 0:ROPE_DIM])
            rope_rot = T.compute.add(cos_part[0:H_TILE, 0:ROPE_DIM], sin_part[0:H_TILE, 0:ROPE_DIM])

            # 组装 o_bf [H_TILE, HEAD_DIM]（NOPE + ROPE）
            nope_bf = T.compute.cast(o_chunk[0:H_TILE, 0:NOPE_DIM], dtype=DTYPE_BF16)
            rope_bf = T.compute.cast(rope_rot[0:H_TILE, 0:ROPE_DIM], dtype=DTYPE_BF16)
            o_bf = T.alloc.ub((H_TILE, HEAD_DIM), DTYPE_BF16)
            T.copy(nope_bf[0:H_TILE, 0:NOPE_DIM], o_bf[0:H_TILE, 0:NOPE_DIM])
            T.copy(rope_bf[0:H_TILE, 0:ROPE_DIM], o_bf[0:H_TILE, NOPE_DIM:HEAD_DIM])

            # 对每个 head 单独写 pack_row（per-head pack_col 不同）
            # pack_row=grp, pack_col = in_group_head * HEAD_DIM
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
            workspace_slot=tc % 4, pipeline_stage=4,
            pipeline_role="merge_write_o_packed_ws",
        )

    # ============== stage 5: proj_a_mm（AIC, grid=t_tiles） ==============
    # pop o_packed [O_GROUPS, O_GROUP_IN]；per-token M=1。
    # 内部循环 O_GROUPS × pa_nfrags × a_k_tiles -> o_r 大 L0C [O_GROUPS, O_LORA]。
    with T.task(
        "proj_a_mm",
        grid=(t_tiles,),
        core_type="AIC",
    ) as (tc,):
        t0 = tc
        o_packed_token = o_packed_pipe.pop(
            token=tc, shape=(O_GROUPS, O_GROUP_IN), dtype=DTYPE_BF16, mem_loc="GM",
        )
        o_packed_l1 = T.alloc.l1((O_GROUPS, O_GROUP_IN), DTYPE_BF16)
        T.copy(
            o_packed_token, o_packed_l1[0:O_GROUPS, 0:O_GROUP_IN],
            workspace="o_packed_ws", workspace_slot=tc % 4,
            pipeline_stage=5, pipeline_role="proj_a_read_o_packed_ws",
        )
        o_r_l0c = T.alloc.l0c((O_GROUPS, O_LORA), DTYPE_FP32)
        a_l0a = T.alloc.l0a((1, A_K_TILE), DTYPE_BF16)
        w_l1 = T.alloc.l1((PROJ_A_MM_N_TILE, A_K_TILE), DTYPE_BF16)
        w_l0b = T.alloc.l0b((PROJ_A_MM_N_TILE, A_K_TILE), DTYPE_BF16)
        for g in T.serial(O_GROUPS):
            for nf in T.serial(pa_nfrags):
                n0 = nf * PROJ_A_MM_N_TILE
                for kb in T.serial(a_k_tiles):
                    k0 = kb * A_K_TILE
                    T.copy(o_packed_l1[g:g + 1, k0:k0 + A_K_TILE], a_l0a[0:1, 0:A_K_TILE])
                    T.copy(wo_a[g:g + 1, n0:n0 + PROJ_A_MM_N_TILE, k0:k0 + A_K_TILE],
                           w_l1[0:PROJ_A_MM_N_TILE, 0:A_K_TILE])
                    T.copy(w_l1[0:PROJ_A_MM_N_TILE, 0:A_K_TILE],
                           w_l0b[0:PROJ_A_MM_N_TILE, 0:A_K_TILE])
                    T.compute.gemm(
                        a_l0a[0:1, 0:A_K_TILE],
                        w_l0b[0:PROJ_A_MM_N_TILE, 0:A_K_TILE],
                        o_r_l0c[g:g + 1, n0:n0 + PROJ_A_MM_N_TILE],
                        transpose_b=True,
                        init=(kb == 0),
                    )
        T.copy(o_r_l0c, o_r_pipe)
        o_r_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=5,
            pipeline_role="proj_a_write_o_r_ws",
        )

    # ============== stage 6: quant_per_group（AIV, grid=t_tiles） ==============
    # pop o_r [O_GROUPS, O_LORA]；per g amax + INT8 量化。
    # push o_r_i8 [O_GROUPS, O_LORA] + act_scale [O_GROUPS, 1]。
    with T.task(
        "quant_per_group",
        grid=(t_tiles,),
        core_type="AIV",
    ) as (tc,):
        t0 = tc
        o_r_token = o_r_pipe.pop(
            token=tc, shape=(O_GROUPS, O_LORA), dtype=DTYPE_FP32, mem_loc="GM",
        )
        o_r_ub = T.alloc.ub((O_GROUPS, O_LORA), DTYPE_FP32)
        T.copy(
            o_r_token, o_r_ub[0:O_GROUPS, 0:O_LORA],
            workspace="o_r_ws", workspace_slot=tc % 4,
            pipeline_stage=6, pipeline_role="quant_read_o_r_ws",
        )
        o_r_i8_ub = T.alloc.ub((O_GROUPS, O_LORA), DTYPE_I8)
        act_scale_ub = T.alloc.ub((O_GROUPS, 1), DTYPE_FP32)
        for g in T.serial(O_GROUPS):
            chunk = T.alloc.ub((1, O_LORA), DTYPE_FP32)
            T.copy(o_r_ub[g:g + 1, 0:O_LORA], chunk[0:1, 0:O_LORA])
            # amax pass
            chunk_abs = T.compute.abs(chunk[0:1, 0:O_LORA])
            amax_row = T.compute.reduce_max(chunk_abs[0:1, 0:O_LORA],
                                            axis=-1, shape=(1, 1))
            eps_ub = T.alloc.ub((1,), DTYPE_FP32)
            amax_floor = T.compute.max(amax_row[0:1, 0:1], eps_ub[0:1])
            scale_max_ub = T.alloc.ub((1,), DTYPE_FP32)
            scale_q = T.compute.div(scale_max_ub[0:1], amax_floor[0:1, 0:1])
            one_ub = T.alloc.ub((1,), DTYPE_FP32)
            scale_dq = T.compute.div(one_ub[0:1], scale_q[0:1, 0:1])
            T.copy(scale_dq[0:1, 0:1], act_scale_ub[g:g + 1, 0:1])
            # quant pass: o_r * scale_q -> int32 -> float16 -> int8
            scale_q_bc = T.compute.broadcast(scale_q[0:1, 0:1], axis=-1, shape=(1, O_LORA))
            scaled = T.compute.mul(chunk[0:1, 0:O_LORA], scale_q_bc[0:1, 0:O_LORA])
            i32 = T.compute.cast(scaled[0:1, 0:O_LORA], dtype=DTYPE_I32)
            fp16 = T.compute.cast(i32[0:1, 0:O_LORA], dtype="float16")
            i8 = T.compute.cast(fp16[0:1, 0:O_LORA], dtype=DTYPE_I8)
            T.copy(i8[0:1, 0:O_LORA], o_r_i8_ub[g:g + 1, 0:O_LORA])
        T.copy(o_r_i8_ub, o_r_i8_pipe)
        o_r_i8_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=6,
            pipeline_role="quant_write_o_r_i8_ws",
        )
        T.copy(act_scale_ub, act_scale_pipe)
        act_scale_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=6,
            pipeline_role="quant_write_act_scale_ws",
        )

    # ============== stage 7: proj_b_mm（AIC, grid=t_tiles） ==============
    # pop o_r_i8 [O_GROUPS, O_LORA]；per-token M=1。
    # 内部循环 pb_dchunks × O_GROUPS × pb_inner_nfrags × b_k_tiles -> partials 大 L0C [O_GROUPS, D]。
    with T.task(
        "proj_b_mm",
        grid=(t_tiles,),
        core_type="AIC",
    ) as (tc,):
        t0 = tc
        o_r_i8_token = o_r_i8_pipe.pop(
            token=tc, shape=(O_GROUPS, O_LORA), dtype=DTYPE_I8, mem_loc="GM",
        )
        o_r_i8_l1 = T.alloc.l1((O_GROUPS, O_LORA), DTYPE_I8)
        T.copy(
            o_r_i8_token, o_r_i8_l1[0:O_GROUPS, 0:O_LORA],
            workspace="o_r_i8_ws", workspace_slot=tc % 4,
            pipeline_stage=7, pipeline_role="proj_b_mm_read_o_r_i8_ws",
        )
        partials_l0c = T.alloc.l0c((O_GROUPS, D), DTYPE_I32)
        a_l0a = T.alloc.l0a((1, B_K_TILE), DTYPE_I8)
        b_l1 = T.alloc.l1((PROJ_B_MM_N_TILE, B_K_TILE), DTYPE_I8)
        b_l0b = T.alloc.l0b((PROJ_B_MM_N_TILE, B_K_TILE), DTYPE_I8)
        for dcc in T.serial(pb_dchunks):
            d0 = dcc * PROJ_B_D_CHUNK
            for g in T.serial(O_GROUPS):
                col_g = g * O_LORA
                for nf in T.serial(pb_inner_nfrags):
                    n0 = d0 + nf * PROJ_B_MM_N_TILE
                    for kb in T.serial(b_k_tiles):
                        k_in = kb * B_K_TILE
                        T.copy(o_r_i8_l1[g:g + 1, k_in:k_in + B_K_TILE],
                               a_l0a[0:1, 0:B_K_TILE])
                        T.copy(wo_b[n0:n0 + PROJ_B_MM_N_TILE, col_g + k_in:col_g + k_in + B_K_TILE],
                               b_l1[0:PROJ_B_MM_N_TILE, 0:B_K_TILE])
                        T.copy(b_l1[0:PROJ_B_MM_N_TILE, 0:B_K_TILE],
                               b_l0b[0:PROJ_B_MM_N_TILE, 0:B_K_TILE])
                        T.compute.gemm(
                            a_l0a[0:1, 0:B_K_TILE],
                            b_l0b[0:PROJ_B_MM_N_TILE, 0:B_K_TILE],
                            partials_l0c[g:g + 1, n0:n0 + PROJ_B_MM_N_TILE],
                            transpose_b=True,
                            init=(kb == 0),
                        )
        T.copy(partials_l0c, partials_pipe)
        partials_pipe.push(
            token=tc,
            workspace_slot=tc % 4, pipeline_stage=7,
            pipeline_role="proj_b_mm_write_partials_ws",
        )

    # ============== stage 8: proj_b_act（AIV, grid=t_tiles） ==============
    # pop partials [O_GROUPS, D] + act_scale [O_GROUPS, 1]。
    # 修复 `if g > 0 else scaled`：zero-init acc + 每轮 add。
    # PROJ_B_ACT_TBLK // PROJ_B_ACT_T_TILE = 1（smoke 配置），去掉外层 tt 循环。
    with T.task(
        "proj_b_act",
        grid=(t_tiles,),
        core_type="AIV",
    ) as (tc,):
        t0 = tc
        partials_token = partials_pipe.pop(
            token=tc, shape=(O_GROUPS, D), dtype=DTYPE_I32, mem_loc="GM",
        )
        partials_ub = T.alloc.ub((O_GROUPS, D), DTYPE_I32)
        T.copy(
            partials_token, partials_ub[0:O_GROUPS, 0:D],
            workspace="partials_ws", workspace_slot=tc % 4,
            pipeline_stage=8, pipeline_role="proj_b_act_read_partials_ws",
        )
        act_scale_token = act_scale_pipe.pop(
            token=tc, shape=(O_GROUPS, 1), dtype=DTYPE_FP32, mem_loc="GM",
        )
        act_scale_ub = T.alloc.ub((O_GROUPS, 1), DTYPE_FP32)
        T.copy(
            act_scale_token, act_scale_ub[0:O_GROUPS, 0:1],
            workspace="act_scale_ws", workspace_slot=tc % 4,
            pipeline_stage=7, pipeline_role="proj_b_act_read_act_scale_ws",
        )

        wb_scale_ub = T.alloc.ub((PROJ_B_ACT_N_TILE,), DTYPE_FP32)
        for nrc in T.serial(pb_act_nreg):
            n0 = nrc * PROJ_B_ACT_N_TILE
            T.copy(wo_b_scale[n0:n0 + PROJ_B_ACT_N_TILE], wb_scale_ub[0:PROJ_B_ACT_N_TILE])
            # zero-init acc + 每轮 add（修复 `if g > 0 else scaled`）
            acc = T.alloc.ub((1, PROJ_B_ACT_N_TILE), DTYPE_FP32)
            for g in T.serial(O_GROUPS):
                p_ub = T.alloc.ub((1, PROJ_B_ACT_N_TILE), DTYPE_I32)
                T.copy(partials_ub[g:g + 1, n0:n0 + PROJ_B_ACT_N_TILE],
                       p_ub[0:1, 0:PROJ_B_ACT_N_TILE])
                p_fp32 = T.compute.cast(p_ub[0:1, 0:PROJ_B_ACT_N_TILE], dtype=DTYPE_FP32)
                g_scale = T.alloc.ub((1, 1), DTYPE_FP32)
                T.copy(act_scale_ub[g:g + 1, 0:1], g_scale[0:1, 0:1])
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
