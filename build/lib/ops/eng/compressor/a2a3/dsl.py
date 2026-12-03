# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


TOKEN, HIDDEN, HEAD_DIM, COFF, CMP_RATIO, OUT_TC = T.define_symbol(6)
COFF_HEAD, REDUCE_SIZE, ROPE_HEAD_DIM = T.define_symbol(3)
M_BASE, D_BASE, CUBE_H_L1, CUBE_K_L0, LOOP_M_BASE = T.define_symbol(5)
VEC1_D_BASE, VEC1_TC_BASE, VEC2_M_BASE = T.define_symbol(3)
STATE_BLOCK_NUM, STATE_BLOCK_SIZE, STATE_COPY_ROWS = T.define_symbol(3)
X_TYPE, STATE_TYPE, OUT_TYPE = T.define_symbol(3)

# Engineering-reachable Compressor model following the AscendC perf kernel.
# The source kernel is a MIX kernel: AIC computes two MM1 paths (wkv and
# wgate), AIV performs grouped softmax/reduce, then RMSNorm/Rope/writeback.


@T.prim_func
def compressor_eng(
    x: T.Tensor((TOKEN, HIDDEN), X_TYPE),
    wkv: T.Tensor((COFF_HEAD, HIDDEN), X_TYPE),
    wgate: T.Tensor((COFF_HEAD, HIDDEN), X_TYPE),
    state_cache: T.Tensor((STATE_BLOCK_NUM, STATE_BLOCK_SIZE, COFF_HEAD), STATE_TYPE),
    state_cache_out: T.Tensor((STATE_BLOCK_NUM, STATE_BLOCK_SIZE, COFF_HEAD), STATE_TYPE),
    ape: T.Tensor((CMP_RATIO, COFF_HEAD), STATE_TYPE),
    norm_weight: T.Tensor((HEAD_DIM,), STATE_TYPE),
    rope_sin: T.Tensor((OUT_TC, ROPE_HEAD_DIM), X_TYPE),
    rope_cos: T.Tensor((OUT_TC, ROPE_HEAD_DIM), X_TYPE),
    state_block_table: T.Tensor((1, 1), "int32"),
    cu_seqlens: T.Tensor((1, 1), "int32"),
    seq_used: T.Tensor((1,), "int32"),
    start_pos: T.Tensor((), "int32"),
    cache_mode: T.Tensor((1,), "int32"),
    cmp_kv_out: T.Tensor((OUT_TC, HEAD_DIM), OUT_TYPE),
    state_cache_gm_out: T.Tensor((STATE_BLOCK_NUM, STATE_BLOCK_SIZE, COFF_HEAD), STATE_TYPE),
    state_cache_out_gm_out: T.Tensor((STATE_BLOCK_NUM, STATE_BLOCK_SIZE, COFF_HEAD), STATE_TYPE),
    mm1_kv: T.Tensor((TOKEN, COFF_HEAD), "float32"),
    mm1_score: T.Tensor((TOKEN, COFF_HEAD), "float32"),
    mm1_score_pack: T.Tensor((OUT_TC, HEAD_DIM, REDUCE_SIZE), "float32"),
    mm1_kv_pack: T.Tensor((OUT_TC, HEAD_DIM, REDUCE_SIZE), "float32"),
):
    # vec1_res is a cross-task GM workspace: vec1 (softmax/reduce) drains each
    # d-block into it, vec2 (RMSNorm/Rope) reads full head rows. The pipe is
    # both the workspace tensor (pipe[...] slices) and a task-level sync channel
    # (push/pop tokens), mirroring the flash_attention_ascend_c workspace pipes.
    v1_tc_tiles = T.ceildiv(OUT_TC, VEC1_TC_BASE)
    v1_d_tiles = T.ceildiv(HEAD_DIM, VEC1_D_BASE)
    producers = v1_tc_tiles * v1_d_tiles
    v2_tiles = T.ceildiv(OUT_TC, VEC2_M_BASE)
    if v2_tiles == 1:
        vec1_res_pipe = T.QueuePipe("compressor_vec1_res_ws", shape=(OUT_TC, HEAD_DIM), dtype="float32",
                                    capacity=producers, producers=producers, bind="global")
    else:
        vec1_res_pipe = T.BroadcastPipe("compressor_vec1_res_ws", shape=(OUT_TC, HEAD_DIM), dtype="float32",
                                        capacity=producers, producers=producers, fanout=v2_tiles, bind="global")

    mm1_loop_tiles = T.ceildiv(TOKEN, LOOP_M_BASE)
    with T.task("compressor_mm1", grid=(mm1_loop_tiles,), core_type="AIC") as (m_i,):
        m_start = m_i * LOOP_M_BASE
        m_end = T.min((m_i + 1) * LOOP_M_BASE, TOKEN)
        m_size = m_end - m_start

        x_l1 = T.alloc.l1((LOOP_M_BASE, HIDDEN), X_TYPE)
        wkv_l1 = T.alloc.l1((COFF_HEAD, HIDDEN), X_TYPE)
        wgate_l1 = T.alloc.l1((COFF_HEAD, HIDDEN), X_TYPE)
        kv_l0c = T.alloc.l0c((LOOP_M_BASE, COFF_HEAD), "float32")
        score_l0c = T.alloc.l0c((LOOP_M_BASE, COFF_HEAD), "float32")

        T.copy(x[m_start:m_end, 0:HIDDEN], x_l1[0:m_size, 0:HIDDEN])
        T.copy(wkv[0:COFF_HEAD, 0:HIDDEN], wkv_l1[0:COFF_HEAD, 0:HIDDEN])
        T.copy(wgate[0:COFF_HEAD, 0:HIDDEN], wgate_l1[0:COFF_HEAD, 0:HIDDEN])
        T.compute.gemm(x_l1[0:m_size, 0:HIDDEN], wkv_l1[0:COFF_HEAD, 0:HIDDEN],
                       kv_l0c[0:m_size, 0:COFF_HEAD], transpose_b=True, init=True)
        T.compute.gemm(x_l1[0:m_size, 0:HIDDEN], wgate_l1[0:COFF_HEAD, 0:HIDDEN],
                       score_l0c[0:m_size, 0:COFF_HEAD], transpose_b=True, init=True)
        T.copy(kv_l0c[0:m_size, 0:COFF_HEAD], mm1_kv[m_start:m_end, 0:COFF_HEAD])
        T.copy(score_l0c[0:m_size, 0:COFF_HEAD], mm1_score[m_start:m_end, 0:COFF_HEAD])

    with T.task("compressor_vec1", grid=(v1_tc_tiles, v1_d_tiles), core_type="AIV") as (tc_i, d_i):
        tc_start = tc_i * VEC1_TC_BASE
        tc_end = T.min((tc_i + 1) * VEC1_TC_BASE, OUT_TC)
        d_start = d_i * VEC1_D_BASE
        d_end = T.min((d_i + 1) * VEC1_D_BASE, HEAD_DIM)
        tc_size = tc_end - tc_start
        d_size = d_end - d_start

        score = T.alloc.ub((VEC1_TC_BASE, VEC1_D_BASE, REDUCE_SIZE), "float32")
        kv = T.alloc.ub((VEC1_TC_BASE, VEC1_D_BASE, REDUCE_SIZE), "float32")

        # The GM layout is token-major while ColumnSoftMax reduces coff*cmpRatio
        # values for each output column. The view represents the source
        # block after the kernel's workspace-to-UB overlap packing.
        T.copy(mm1_score_pack[tc_start:tc_end, d_start:d_end, 0:REDUCE_SIZE],
               score[0:tc_size, 0:d_size, 0:REDUCE_SIZE])
        T.copy(mm1_kv_pack[tc_start:tc_end, d_start:d_end, 0:REDUCE_SIZE],
               kv[0:tc_size, 0:d_size, 0:REDUCE_SIZE])
        score2 = T.compute.add(score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                               score[0:tc_size, 0:d_size, 0:REDUCE_SIZE])
        softmax_max = T.compute.reduce_max(score2, axis=-1, shape=(tc_size, d_size, 1))
        softmax_bc = T.compute.broadcast(softmax_max, axis=-1, shape=(tc_size, d_size, REDUCE_SIZE))
        score3 = T.compute.sub(score2, softmax_bc)
        score4 = T.compute.exp(score3)
        softmax_sum = T.compute.reduce_sum(score4, axis=-1, shape=(tc_size, d_size, 1))
        softmax_bc2 = T.compute.broadcast(softmax_sum, axis=-1, shape=(tc_size, d_size, REDUCE_SIZE))
        score5 = T.compute.div(score4, softmax_bc2)
        kv2 = T.compute.mul(kv[0:tc_size, 0:d_size, 0:REDUCE_SIZE], score5)
        reduced = T.compute.reduce_sum(kv2, axis=-1, shape=(tc_size, d_size))
        T.copy(reduced, vec1_res_pipe[tc_start:tc_end, d_start:d_end])
        vec1_res_pipe.push(token=0)

    with T.task("compressor_vec2", grid=(v2_tiles,), core_type="AIV") as (tc_i,):
        tc_start = tc_i * VEC2_M_BASE
        tc_end = T.min((tc_i + 1) * VEC2_M_BASE, OUT_TC)
        tc_size = tc_end - tc_start

        if v2_tiles == 1:
            vec1_res_pipe.pop(token=0)
        else:
            vec1_res_pipe.pop(token=0, consumer=tc_i)
        vec2_ub = T.alloc.ub((VEC2_M_BASE, HEAD_DIM), "float32")
        T.copy(vec1_res_pipe[tc_start:tc_end, 0:HEAD_DIM], vec2_ub[0:tc_size, 0:HEAD_DIM])
        norm2 = T.compute.mul(vec2_ub[0:tc_size, 0:HEAD_DIM], vec2_ub[0:tc_size, 0:HEAD_DIM])
        row_reduce = T.compute.reduce_sum(norm2, axis=-1, shape=(tc_size, 1))
        row_bc = T.compute.broadcast(row_reduce, axis=-1, shape=(tc_size, HEAD_DIM))
        row_bc_sqrt = T.compute.sqrt(row_bc)
        norm_div = T.compute.div(vec2_ub[0:tc_size, 0:HEAD_DIM], row_bc_sqrt)
        norm_w = T.compute.mul(norm_div, norm_weight[0:HEAD_DIM])

        rope_cos_mul = T.compute.mul(norm_w[0:tc_size, 0:ROPE_HEAD_DIM],
                                     rope_cos[tc_start:tc_end, 0:ROPE_HEAD_DIM])
        rope_sin_mul = T.compute.mul(norm_w[0:tc_size, 0:ROPE_HEAD_DIM],
                                     rope_sin[tc_start:tc_end, 0:ROPE_HEAD_DIM])
        rope_combined = T.compute.add(rope_sin_mul, rope_cos_mul)
        out_prefix = T.compute.cast(rope_combined, dtype=OUT_TYPE)
        if HEAD_DIM > ROPE_HEAD_DIM:
            T.copy(out_prefix, cmp_kv_out[tc_start:tc_end, 0:ROPE_HEAD_DIM])
            out_tail = T.compute.cast(norm_w[0:tc_size, ROPE_HEAD_DIM:HEAD_DIM], dtype=OUT_TYPE)
            T.copy(out_tail, cmp_kv_out[tc_start:tc_end, ROPE_HEAD_DIM:HEAD_DIM])
        else:
            T.copy(out_prefix, cmp_kv_out[tc_start:tc_end, 0:HEAD_DIM])

    state_row_tiles = T.ceildiv(STATE_BLOCK_SIZE, STATE_COPY_ROWS)
    with T.task("compressor_state_cache_writeback", grid=(STATE_BLOCK_NUM, state_row_tiles),
                core_type="AIV") as (b_i, r_i):
        row_start = r_i * STATE_COPY_ROWS
        row_end = T.min((r_i + 1) * STATE_COPY_ROWS, STATE_BLOCK_SIZE)
        row_size = row_end - row_start
        cache_ub = T.alloc.ub((1, STATE_COPY_ROWS, COFF_HEAD), STATE_TYPE)
        cache_out_ub = T.alloc.ub((1, STATE_COPY_ROWS, COFF_HEAD), STATE_TYPE)

        T.copy(state_cache[b_i:b_i + 1, row_start:row_end, 0:COFF_HEAD],
               cache_ub[0:1, 0:row_size, 0:COFF_HEAD])
        T.copy(cache_ub[0:1, 0:row_size, 0:COFF_HEAD],
               state_cache_gm_out[b_i:b_i + 1, row_start:row_end, 0:COFF_HEAD])
        T.copy(state_cache_out[b_i:b_i + 1, row_start:row_end, 0:COFF_HEAD],
               cache_out_ub[0:1, 0:row_size, 0:COFF_HEAD])
        T.copy(cache_out_ub[0:1, 0:row_size, 0:COFF_HEAD],
               state_cache_out_gm_out[b_i:b_i + 1, row_start:row_end, 0:COFF_HEAD])


@T.prim_func
def compressor_eng_vllm(
    x: T.Tensor((TOKEN, HIDDEN), X_TYPE),
    wkv: T.Tensor((COFF_HEAD, HIDDEN), X_TYPE),
    wgate: T.Tensor((COFF_HEAD, HIDDEN), X_TYPE),
    state_cache: T.Tensor((STATE_BLOCK_NUM, STATE_BLOCK_SIZE, COFF_HEAD), STATE_TYPE),
    ape: T.Tensor((CMP_RATIO, COFF_HEAD), STATE_TYPE),
    norm_weight: T.Tensor((HEAD_DIM,), STATE_TYPE),
    rope_sin: T.Tensor((OUT_TC, ROPE_HEAD_DIM), X_TYPE),
    rope_cos: T.Tensor((OUT_TC, ROPE_HEAD_DIM), X_TYPE),
    state_block_table: T.Tensor((1, 1), "int32"),
    cu_seqlens: T.Tensor((1, 1), "int32"),
    seq_used: T.Tensor((1,), "int32"),
    start_pos: T.Tensor((1,), "int32"),
    cmp_kv_out: T.Tensor((OUT_TC, HEAD_DIM), OUT_TYPE),
    state_cache_gm_out: T.Tensor((STATE_BLOCK_NUM, STATE_BLOCK_SIZE, COFF_HEAD), STATE_TYPE),
    mm1_kv: T.Tensor((TOKEN, COFF_HEAD), "float32"),
    mm1_score: T.Tensor((TOKEN, COFF_HEAD), "float32"),
    mm1_score_pack: T.Tensor((OUT_TC, HEAD_DIM, REDUCE_SIZE), "float32"),
    mm1_kv_pack: T.Tensor((OUT_TC, HEAD_DIM, REDUCE_SIZE), "float32"),
):
    # Compressor arch35/vLLM TH-layout path: state_cache_gm_out exposes the
    # whole paged cache tensor while the kernel only updates rows selected by
    # block table/start position; the model keeps the compute and current-token
    # output path explicit and avoids expanding a full-cache copy.
    v1_tc_tiles = T.ceildiv(OUT_TC, VEC1_TC_BASE)
    v1_d_tiles = T.ceildiv(HEAD_DIM, VEC1_D_BASE)
    producers = v1_tc_tiles * v1_d_tiles
    v2_tiles = T.ceildiv(OUT_TC, VEC2_M_BASE)
    if v2_tiles == 1:
        vec1_res_pipe = T.QueuePipe("compressor_vec1_res_ws", shape=(OUT_TC, HEAD_DIM), dtype="float32",
                                    capacity=producers, producers=producers, bind="global")
    else:
        vec1_res_pipe = T.BroadcastPipe("compressor_vec1_res_ws", shape=(OUT_TC, HEAD_DIM), dtype="float32",
                                        capacity=producers, producers=producers, fanout=v2_tiles, bind="global")

    mm1_loop_tiles = T.ceildiv(TOKEN, LOOP_M_BASE)
    with T.task("compressor_mm1", grid=(mm1_loop_tiles,), core_type="AIC") as (m_i,):
        m_start = m_i * LOOP_M_BASE
        m_end = T.min((m_i + 1) * LOOP_M_BASE, TOKEN)
        m_size = m_end - m_start

        x_l1 = T.alloc.l1((LOOP_M_BASE, HIDDEN), X_TYPE)
        wkv_l1 = T.alloc.l1((COFF_HEAD, HIDDEN), X_TYPE)
        wgate_l1 = T.alloc.l1((COFF_HEAD, HIDDEN), X_TYPE)
        kv_l0c = T.alloc.l0c((LOOP_M_BASE, COFF_HEAD), "float32")
        score_l0c = T.alloc.l0c((LOOP_M_BASE, COFF_HEAD), "float32")

        T.copy(x[m_start:m_end, 0:HIDDEN], x_l1[0:m_size, 0:HIDDEN])
        T.copy(wkv[0:COFF_HEAD, 0:HIDDEN], wkv_l1[0:COFF_HEAD, 0:HIDDEN])
        T.copy(wgate[0:COFF_HEAD, 0:HIDDEN], wgate_l1[0:COFF_HEAD, 0:HIDDEN])
        T.compute.gemm(x_l1[0:m_size, 0:HIDDEN], wkv_l1[0:COFF_HEAD, 0:HIDDEN],
                       kv_l0c[0:m_size, 0:COFF_HEAD], transpose_b=True, init=True)
        T.compute.gemm(x_l1[0:m_size, 0:HIDDEN], wgate_l1[0:COFF_HEAD, 0:HIDDEN],
                       score_l0c[0:m_size, 0:COFF_HEAD], transpose_b=True, init=True)
        T.copy(kv_l0c[0:m_size, 0:COFF_HEAD], mm1_kv[m_start:m_end, 0:COFF_HEAD])
        T.copy(score_l0c[0:m_size, 0:COFF_HEAD], mm1_score[m_start:m_end, 0:COFF_HEAD])

    with T.task("compressor_vec1", grid=(v1_tc_tiles, v1_d_tiles), core_type="AIV") as (tc_i, d_i):
        tc_start = tc_i * VEC1_TC_BASE
        tc_end = T.min((tc_i + 1) * VEC1_TC_BASE, OUT_TC)
        d_start = d_i * VEC1_D_BASE
        d_end = T.min((d_i + 1) * VEC1_D_BASE, HEAD_DIM)
        tc_size = tc_end - tc_start
        d_size = d_end - d_start

        score = T.alloc.ub((VEC1_TC_BASE, VEC1_D_BASE, REDUCE_SIZE), "float32")
        kv = T.alloc.ub((VEC1_TC_BASE, VEC1_D_BASE, REDUCE_SIZE), "float32")

        T.copy(mm1_score_pack[tc_start:tc_end, d_start:d_end, 0:REDUCE_SIZE],
               score[0:tc_size, 0:d_size, 0:REDUCE_SIZE])
        T.copy(mm1_kv_pack[tc_start:tc_end, d_start:d_end, 0:REDUCE_SIZE],
               kv[0:tc_size, 0:d_size, 0:REDUCE_SIZE])
        score2 = T.compute.add(score[0:tc_size, 0:d_size, 0:REDUCE_SIZE],
                               score[0:tc_size, 0:d_size, 0:REDUCE_SIZE])
        softmax_max = T.compute.reduce_max(score2, axis=-1, shape=(tc_size, d_size, 1))
        softmax_bc = T.compute.broadcast(softmax_max, axis=-1, shape=(tc_size, d_size, REDUCE_SIZE))
        score3 = T.compute.sub(score2, softmax_bc)
        score4 = T.compute.exp(score3)
        softmax_sum = T.compute.reduce_sum(score4, axis=-1, shape=(tc_size, d_size, 1))
        softmax_bc2 = T.compute.broadcast(softmax_sum, axis=-1, shape=(tc_size, d_size, REDUCE_SIZE))
        score5 = T.compute.div(score4, softmax_bc2)
        kv2 = T.compute.mul(kv[0:tc_size, 0:d_size, 0:REDUCE_SIZE], score5)
        reduced = T.compute.reduce_sum(kv2, axis=-1, shape=(tc_size, d_size))
        T.copy(reduced, vec1_res_pipe[tc_start:tc_end, d_start:d_end])
        vec1_res_pipe.push(token=0)

    with T.task("compressor_vec2", grid=(v2_tiles,), core_type="AIV") as (tc_i,):
        tc_start = tc_i * VEC2_M_BASE
        tc_end = T.min((tc_i + 1) * VEC2_M_BASE, OUT_TC)
        tc_size = tc_end - tc_start

        if v2_tiles == 1:
            vec1_res_pipe.pop(token=0)
        else:
            vec1_res_pipe.pop(token=0, consumer=tc_i)
        vec2_ub = T.alloc.ub((VEC2_M_BASE, HEAD_DIM), "float32")
        T.copy(vec1_res_pipe[tc_start:tc_end, 0:HEAD_DIM], vec2_ub[0:tc_size, 0:HEAD_DIM])
        norm2 = T.compute.mul(vec2_ub[0:tc_size, 0:HEAD_DIM], vec2_ub[0:tc_size, 0:HEAD_DIM])
        row_reduce = T.compute.reduce_sum(norm2, axis=-1, shape=(tc_size, 1))
        row_bc = T.compute.broadcast(row_reduce, axis=-1, shape=(tc_size, HEAD_DIM))
        row_bc_sqrt = T.compute.sqrt(row_bc)
        norm_div = T.compute.div(vec2_ub[0:tc_size, 0:HEAD_DIM], row_bc_sqrt)
        norm_w = T.compute.mul(norm_div, norm_weight[0:HEAD_DIM])

        rope_cos_mul = T.compute.mul(norm_w[0:tc_size, 0:ROPE_HEAD_DIM],
                                     rope_cos[tc_start:tc_end, 0:ROPE_HEAD_DIM])
        rope_sin_mul = T.compute.mul(norm_w[0:tc_size, 0:ROPE_HEAD_DIM],
                                     rope_sin[tc_start:tc_end, 0:ROPE_HEAD_DIM])
        rope_combined = T.compute.add(rope_sin_mul, rope_cos_mul)
        out_prefix = T.compute.cast(rope_combined, dtype=OUT_TYPE)
        if HEAD_DIM > ROPE_HEAD_DIM:
            T.copy(out_prefix, cmp_kv_out[tc_start:tc_end, 0:ROPE_HEAD_DIM])
            out_tail = T.compute.cast(norm_w[0:tc_size, ROPE_HEAD_DIM:HEAD_DIM], dtype=OUT_TYPE)
            T.copy(out_tail, cmp_kv_out[tc_start:tc_end, ROPE_HEAD_DIM:HEAD_DIM])
        else:
            T.copy(out_prefix, cmp_kv_out[tc_start:tc_end, 0:HEAD_DIM])
