# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""FlashAttentionScore (arch22 s1s2_bn2gs1) engineering DSL kernel.

Source-faithful model of the AscendC FlashAttentionScore forward training
operator on arch22 (Ascend 910B / A2), branch ``s1s2_bn2gs1``.

Resource model (matches `flash_attention_score_s1s2_bn2gs1.h:378-382`): a CV group
is 1 AIC + 2 AIV; the two AIV lanes each process a COMPLETE logical q-block
(AIV0->qb even, AIV1->qb odd). There is NO half-row lane split. The wrapper's
core_mapping follows contiguous CV spans and paired lanes within each head.

Per-kv-tile staging: Q/P are loaded for each query block. K/V share one L1
load across the paired AIV requests in the dense EnableL1Reuse template.

4-stage CV pipeline per q-block, chained across kv tiles:
  bmm1 Q@K^T (CUBE) -> vec1 online softmax (AIV) -> bmm2 P@V (CUBE) ->
  vec2 accumulate + div + cast (AIV). FP16 GM I/O, FP32 accumulation; outputs are
attentionOut (FP16) + softmaxMax/softmaxSum (FP32, last-dim 8 = softmaxReduceSize).

Performance simulation only (op inventory, memory paths, dependency topology);
softmax arithmetic values are connected (SSA-correct) but not numerically executed.
"""
from __future__ import annotations

from core.frontend.dsl import T


# Symbol names MUST match EngFlashAttentionAscendC._dynamic_shape_assign.
B, S1, S2, N, D, C_TYPE, V_TYPE, BLOCK_M, KV_TILE, PIPE_CAP, SCALE, SM_DIM, BMM1_BASE_N, BMM2_BASE_K, VEC1_S1_BLOCK, VEC2_S1_BLOCK, CAST_MODE, CORE_SPAN, L1_REUSE, GM_ROW_STRIDE = T.define_symbol(20)
GM_Q_HEAD_STRIDE, GM_KV_HEAD_STRIDE = T.define_symbol(2)


@T.prim_func
def flash_attention_ascend_c(
    Q: T.Tensor((B, S1, N, D), C_TYPE, strides=(S1*N*D, GM_ROW_STRIDE, GM_Q_HEAD_STRIDE, 1)),
    K: T.Tensor((B, S2, N, D), C_TYPE, strides=(S2*N*D, GM_ROW_STRIDE, GM_KV_HEAD_STRIDE, 1)),
    V: T.Tensor((B, S2, N, D), C_TYPE, strides=(S2*N*D, GM_ROW_STRIDE, GM_KV_HEAD_STRIDE, 1)),
    O: T.Tensor((B, S1, N, D), C_TYPE, strides=(S1*N*D, GM_ROW_STRIDE, GM_Q_HEAD_STRIDE, 1)),
    SoftmaxMax: T.Tensor((B, N, S1, SM_DIM), V_TYPE),
    SoftmaxSum: T.Tensor((B, N, S1, SM_DIM), V_TYPE),
):
    q_tiles = T.ceildiv(S1, BLOCK_M)
    kv_tiles = T.ceildiv(S2, KV_TILE)

    # Pipe is both a workspace tensor and a task-level sync channel. Tensor slices
    # (pipe[...]) describe the workspace address; push/pop(token) describe readiness.
    qk_pipe = T.Pipe("workspace_1", shape=(BLOCK_M, KV_TILE), dtype=V_TYPE,
                     capacity=PIPE_CAP, bind="same_cv_group")
    p_pipe = T.Pipe("workspace_2", shape=(BLOCK_M, KV_TILE), dtype=C_TYPE,
                    capacity=PIPE_CAP, bind="same_cv_group")
    pv_pipe = T.Pipe("workspace_3", shape=(BLOCK_M, D), dtype=V_TYPE,
                     capacity=PIPE_CAP, bind="same_cv_group")
    # online softmax recurrence state; pipe only carries readiness tokens.
    m_state_pipe = T.QueuePipe(shape=(BLOCK_M, SM_DIM), dtype=V_TYPE, mem_loc="UB", capacity=PIPE_CAP * 2, bind="same_cv_group")
    sum_state_pipe = T.QueuePipe(shape=(BLOCK_M, SM_DIM), dtype=V_TYPE, mem_loc="UB", capacity=PIPE_CAP * 2, bind="same_cv_group")
    rescale_pipe = T.QueuePipe(shape=(BLOCK_M, SM_DIM), dtype=V_TYPE, mem_loc="UB", capacity=PIPE_CAP * 2, bind="same_cv_group")
    # vec2Res is a GM workspace in the AscendC source. push/pop are only task-level
    # sync tokens; explicit copies below model DataCopy(vec2Res<->UB).
    out_state_pipe = T.Pipe("workspace_4", shape=(BLOCK_M, D), dtype=V_TYPE,
                            capacity=PIPE_CAP, bind="same_cv_group")

    # Matmul's EnableL1Reuse shares the B matrix between paired AIV requests.
    # Typed L1 handles expose the shared storage; paired tokens add no copy.
    k_cache_pipe = T.QueuePipe(shape=(KV_TILE, D), dtype=C_TYPE, mem_loc="L1", capacity=PIPE_CAP * 2, bind="same_cv_group")
    v_cache_pipe = T.QueuePipe(shape=(KV_TILE, D), dtype=C_TYPE, mem_loc="L1", capacity=PIPE_CAP * 2, bind="same_cv_group")
    with T.task("load_k_pair", grid=(B, N, q_tiles, kv_tiles), core_type="AIC") as (b, n, qb, kb):
        logical_id = (b * N + n) * q_tiles + qb
        group_start = logical_id // CORE_SPAN * CORE_SPAN
        head_start = (b * N + n) * q_tiles
        relative_id = logical_id - T.max(group_start, head_start)
        if not L1_REUSE or relative_id % 2 == 0:
            k_start = kb * KV_TILE
            k_end = T.min(k_start + KV_TILE, S2)
            k_count = k_end - k_start

            T.compute.data_copy(K[b, k_start:k_end, n, 0:D], dst=k_cache_pipe[0:k_count, 0:D],
                                overload="nd2nz", nd_num=1, n_value=k_count, d_value=D, src_d_value=GM_ROW_STRIDE, dst_nz_c0_stride=T.ceildiv(k_count, 16) * 16, dst_nz_n_stride=1)
            k_cache_pipe.push(token=logical_id * kv_tiles + kb)
            if L1_REUSE and qb + 1 < q_tiles and logical_id + 1 < group_start + CORE_SPAN:
                k_cache_pipe.push(token=(logical_id + 1) * kv_tiles + kb)

    with T.task("load_v_pair", grid=(B, N, q_tiles, kv_tiles), core_type="AIC") as (b, n, qb, kb):
        logical_id = (b * N + n) * q_tiles + qb
        group_start = logical_id // CORE_SPAN * CORE_SPAN
        head_start = (b * N + n) * q_tiles
        relative_id = logical_id - T.max(group_start, head_start)
        if not L1_REUSE or relative_id % 2 == 0:
            k_start = kb * KV_TILE
            k_end = T.min(k_start + KV_TILE, S2)
            k_count = k_end - k_start

            T.compute.data_copy(V[b, k_start:k_end, n, 0:D], dst=v_cache_pipe[0:k_count, 0:D],
                                overload="nd2nz", nd_num=1, n_value=k_count, d_value=D, src_d_value=GM_ROW_STRIDE, dst_nz_c0_stride=T.ceildiv(k_count, 16) * 16, dst_nz_n_stride=1)
            v_cache_pipe.push(token=logical_id * kv_tiles + kb)
            if L1_REUSE and qb + 1 < q_tiles and logical_id + 1 < group_start + CORE_SPAN:
                v_cache_pipe.push(token=(logical_id + 1) * kv_tiles + kb)

    # ---- Cube1: bmm1 Q@K^T -> FP32 L0C -> workspace_1 ----
    # Q is staged for each query block; the K cache task supplies paired L1 reuse.
    with T.task("bmm1_qk", grid=(B, N, q_tiles, kv_tiles), core_type="AIC") as (b, n, qb, kb):
        q_start = qb * BLOCK_M
        q_end = T.min(q_start + BLOCK_M, S1)
        q_count = q_end - q_start
        k_start = kb * KV_TILE
        k_end = T.min(k_start + KV_TILE, S2)
        k_count = k_end - k_start
        token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb)
        # Physical lane allocation and taskId%2 double buffer, independent of tokens.
        gm_query_id = (b * N + n) * q_tiles + qb
        gm_group_first = gm_query_id // CORE_SPAN * CORE_SPAN
        gm_head_first = (b * N + n) * q_tiles
        gm_relative = gm_query_id - T.max(gm_group_first, gm_head_first)
        if L1_REUSE:
            gm_prior_heads = (gm_head_first - gm_group_first - 1) // q_tiles
            gm_prior_pairs = T.ceildiv(q_tiles - gm_group_first % q_tiles, 2) + gm_prior_heads * T.ceildiv(q_tiles, 2) if gm_head_first > gm_group_first else 0
            gm_lane = gm_relative % 2
            gm_query = gm_prior_pairs + gm_relative // 2
        else:
            gm_lane = (gm_query_id % CORE_SPAN) // (CORE_SPAN // 2)
            gm_query = (gm_query_id % CORE_SPAN) % (CORE_SPAN // 2)
        gm_slot = gm_lane * 2 + (gm_query * kv_tiles + kb) % 2
        gm_state_slot = gm_lane * 2 + gm_query % 2

        Q_L1 = T.alloc.l1((BLOCK_M, D), C_TYPE)
        K_L1 = k_cache_pipe.pop(token=token, shape=(k_count, D), dtype=C_TYPE, mem_loc="L1")
        S_L0 = T.alloc.l0c((BLOCK_M, BMM1_BASE_N), V_TYPE)
        T.compute.data_copy(Q[b, q_start:q_end, n, 0:D], dst=Q_L1[0:q_count, 0:D],
                            overload="nd2nz", nd_num=1, n_value=q_count, d_value=D, src_d_value=GM_ROW_STRIDE, dst_nz_c0_stride=T.ceildiv(q_count, 16) * 16, dst_nz_n_stride=1)
        # Q→L0A staged ONCE (reused across all N-chunks, matching Matmul API behavior).
        Q_L0A = T.compute.load_data(Q_L1[0:q_count, 0:D], shape=(q_count, D), mem_loc="L0A",
                                      repeat_time=T.ceildiv(q_count, 16) * T.ceildiv(D, 16))
        # N-split: source SetFixSplit(baseM, BMM1_BASE_N, D) splits N=KV_TILE into chunks.
        # Dynamic tail: last kv tile may have k_count < KV_TILE.
        bmm1_chunks = T.ceildiv(k_count, BMM1_BASE_N)
        for nr in T.serial(bmm1_chunks):
            chunk_start = nr * BMM1_BASE_N
            chunk_end = T.min(chunk_start + BMM1_BASE_N, k_count)
            chunk_size = chunk_end - chunk_start
            K_L0B = T.compute.load_data(K_L1[chunk_start:chunk_end, 0:D], shape=(chunk_size, D), mem_loc="L0B",
                                          repeat_time=T.ceildiv(chunk_size, 16) * T.ceildiv(D, 16))
            T.compute.gemm(
                Q_L0A[0:q_count, 0:D],
                K_L0B[0:chunk_size, 0:D],
                S_L0[0:q_count, 0:chunk_size],
                transpose_b=True,
                init=True,
            )
            # GetC/Fixpipe drains each baseN result before reusing L0C.
            T.compute.fixpipe(S_L0[0:q_count, 0:chunk_size], dst=qk_pipe[0:q_count, chunk_start:chunk_end], gm_strides=(k_count, 1), gm_allocation="fa_mm1_stage1", gm_slot=gm_slot,
                                format="ROW_MAJOR", m_size=q_count, n_size=chunk_size, src_stride=T.ceildiv(q_count, 16) * 16, dst_stride=k_count, nd_num=1, src_nd_stride=0, dst_nd_stride=0)
        qk_pipe.push(token=token)

    # ---- Vector1: online softmax, first kv tile (SoftmaxFlashV2 isUpdate=false) ----
    # No recurrence: first tile has no prior softmax state. Source does NOT do prev-init,
    # rescale_exp, or prev_sum*rescale here -- only scale, reduce_max, exp(s-max), reduce_sum.
    # Per-sub-block pipeline (§115): copy workspace_1 8-row chunk -> UB, compute, cast,
    # write workspace_2 8-row chunk. p_pipe.push AFTER the loop publishes the whole P tile.
    with T.task("vec1_first", grid=(B, N, q_tiles), core_type="AIV") as (b, n, qb):
        kb = 0
        q_start = qb * BLOCK_M
        q_end = T.min(q_start + BLOCK_M, S1)
        q_count = q_end - q_start
        k_count = T.min(KV_TILE, S2)
        token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb)
        # Physical lane allocation and taskId%2 double buffer, independent of tokens.
        gm_query_id = (b * N + n) * q_tiles + qb
        gm_group_first = gm_query_id // CORE_SPAN * CORE_SPAN
        gm_head_first = (b * N + n) * q_tiles
        gm_relative = gm_query_id - T.max(gm_group_first, gm_head_first)
        if L1_REUSE:
            gm_prior_heads = (gm_head_first - gm_group_first - 1) // q_tiles
            gm_prior_pairs = T.ceildiv(q_tiles - gm_group_first % q_tiles, 2) + gm_prior_heads * T.ceildiv(q_tiles, 2) if gm_head_first > gm_group_first else 0
            gm_lane = gm_relative % 2
            gm_query = gm_prior_pairs + gm_relative // 2
        else:
            gm_lane = (gm_query_id % CORE_SPAN) // (CORE_SPAN // 2)
            gm_query = (gm_query_id % CORE_SPAN) % (CORE_SPAN // 2)
        gm_slot = gm_lane * 2 + (gm_query * kv_tiles + kb) % 2
        gm_state_slot = gm_lane * 2 + gm_query % 2
        state_token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb)

        qk_pipe.pop(token=token)
        # Running row state: each sub-block's reduce result is written back into the
        # state buffer slice for ITS rows (rows partition across sub-blocks). These
        # tiny UB->UB write-back copies model the source's reduce-dst-into-state-buffer
        # store and give the state pipes below a real producer dependency.

        S_UB = T.alloc.ub((VEC1_S1_BLOCK, KV_TILE), V_TYPE)
        # §115: source processes vec1_s1_block (8 rows = 32KB fp32) chunks end to end;
        # UB=192KB cannot hold a full 128x1024 fp32 tile on 910B3.
        vec1_loops = T.ceildiv(q_count, VEC1_S1_BLOCK)
        for vi in T.serial(vec1_loops):
            row_start = vi * VEC1_S1_BLOCK
            row_end = T.min(row_start + VEC1_S1_BLOCK, q_count)
            row_count = row_end - row_start
            T.compute.data_copy(qk_pipe[row_start:row_end, 0:k_count], dst=S_UB[0:row_count, 0:k_count], gm_strides=(k_count, 1), gm_allocation="fa_mm1_stage1", gm_slot=gm_slot,
                                block_count=row_count, block_len=k_count * 4 // 32)
            scaled = T.compute.muls(S_UB[0:row_count, 0:k_count], SCALE)
            exp_s, row_sum, row_max = T.compute.softmax_flash_v2(
                scaled, stats_shape=(row_count, SM_DIM), stats_dtype=V_TYPE,
                is_basic_block=(row_count % 8 == 0 and k_count % 64 == 0),
                tiling={"splitM": row_count}, shape_info={"originalSrcM": row_count, "originalSrcK": k_count},
            )
            P_UB = T.compute.cast(exp_s, dtype=C_TYPE, round_mode=CAST_MODE)
            T.compute.data_copy(P_UB[0:row_count, 0:k_count], dst=p_pipe[row_start:row_end, 0:k_count], gm_strides=(k_count, 1), gm_allocation="fa_mm1_stage1", gm_slot=gm_slot,
                                overload="count", count=row_count * k_count)
            T.compute.data_copy(row_max, dst=m_state_pipe[row_start:row_end, 0:SM_DIM],
                                overload="count", count=row_count * SM_DIM)
            T.compute.data_copy(row_sum, dst=sum_state_pipe[row_start:row_end, 0:SM_DIM],
                                overload="count", count=row_count * SM_DIM)
        p_pipe.push(token=token)
        m_state_pipe.push(token=state_token)
        sum_state_pipe.push(token=state_token)

    # ---- Vector1: online softmax, mid kv tiles (SoftmaxFlashV2 isUpdate=true) ----
    # Per-sub-block online update: each 8-row chunk does scale/reduce_max/online_max/
    # exp/reduce_sum/rescale/online_sum against the prev-tile state slice for ITS rows
    # (rows partition across sub-blocks, so per-row state never mixes chunks).
    with T.task("vec1_mid", grid=(B, N, q_tiles, kv_tiles - 2), core_type="AIV") as (b, n, qb, kb_mid):
        kb = kb_mid + 1
        q_start = qb * BLOCK_M
        q_end = T.min(q_start + BLOCK_M, S1)
        q_count = q_end - q_start
        k_start = kb * KV_TILE
        k_end = T.min(k_start + KV_TILE, S2)
        k_count = k_end - k_start
        token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb)
        # Physical lane allocation and taskId%2 double buffer, independent of tokens.
        gm_query_id = (b * N + n) * q_tiles + qb
        gm_group_first = gm_query_id // CORE_SPAN * CORE_SPAN
        gm_head_first = (b * N + n) * q_tiles
        gm_relative = gm_query_id - T.max(gm_group_first, gm_head_first)
        if L1_REUSE:
            gm_prior_heads = (gm_head_first - gm_group_first - 1) // q_tiles
            gm_prior_pairs = T.ceildiv(q_tiles - gm_group_first % q_tiles, 2) + gm_prior_heads * T.ceildiv(q_tiles, 2) if gm_head_first > gm_group_first else 0
            gm_lane = gm_relative % 2
            gm_query = gm_prior_pairs + gm_relative // 2
        else:
            gm_lane = (gm_query_id % CORE_SPAN) // (CORE_SPAN // 2)
            gm_query = (gm_query_id % CORE_SPAN) % (CORE_SPAN // 2)
        gm_slot = gm_lane * 2 + (gm_query * kv_tiles + kb) % 2
        gm_state_slot = gm_lane * 2 + gm_query % 2
        prev_state_token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb - 1)
        state_token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb)

        prev_max = m_state_pipe.pop(token=prev_state_token, shape=(q_count, SM_DIM), dtype=V_TYPE, mem_loc="UB")
        prev_sum = sum_state_pipe.pop(token=prev_state_token, shape=(q_count, SM_DIM), dtype=V_TYPE, mem_loc="UB")
        qk_pipe.pop(token=token)

        S_UB = T.alloc.ub((VEC1_S1_BLOCK, KV_TILE), V_TYPE)
        vec1_loops = T.ceildiv(q_count, VEC1_S1_BLOCK)
        for vi in T.serial(vec1_loops):
            row_start = vi * VEC1_S1_BLOCK
            row_end = T.min(row_start + VEC1_S1_BLOCK, q_count)
            row_count = row_end - row_start
            T.compute.data_copy(qk_pipe[row_start:row_end, 0:k_count], dst=S_UB[0:row_count, 0:k_count], gm_strides=(k_count, 1), gm_allocation="fa_mm1_stage1", gm_slot=gm_slot,
                                block_count=row_count, block_len=k_count * 4 // 32)
            scaled = T.compute.muls(S_UB[0:row_count, 0:k_count], SCALE)
            exp_s, online_sum, online_max, rescale_exp = T.compute.softmax_flash_v2(
                scaled, prev_sum[row_start:row_end, 0:SM_DIM], prev_max[row_start:row_end, 0:SM_DIM],
                stats_shape=(row_count, SM_DIM), stats_dtype=V_TYPE,
                is_basic_block=(row_count % 8 == 0 and k_count % 64 == 0),
                tiling={"splitM": row_count}, shape_info={"originalSrcM": row_count, "originalSrcK": k_count},
            )
            P_UB = T.compute.cast(exp_s, dtype=C_TYPE, round_mode=CAST_MODE)
            T.compute.data_copy(P_UB[0:row_count, 0:k_count], dst=p_pipe[row_start:row_end, 0:k_count], gm_strides=(k_count, 1), gm_allocation="fa_mm1_stage1", gm_slot=gm_slot,
                                overload="count", count=row_count * k_count)
            T.compute.data_copy(online_max, dst=m_state_pipe[row_start:row_end, 0:SM_DIM],
                                overload="count", count=row_count * SM_DIM)
            T.compute.data_copy(online_sum, dst=sum_state_pipe[row_start:row_end, 0:SM_DIM],
                                overload="count", count=row_count * SM_DIM)
            T.compute.data_copy(rescale_exp, dst=rescale_pipe[row_start:row_end, 0:SM_DIM],
                                overload="count", count=row_count * SM_DIM)
        p_pipe.push(token=token)
        m_state_pipe.push(token=state_token)
        sum_state_pipe.push(token=state_token)
        rescale_pipe.push(token=state_token)

    # ---- Vector1: last kv tile (isUpdate=true) + write softmaxMax (source: final Vec1) ----
    with T.task("vec1_last", grid=(B, N, q_tiles), core_type="AIV") as (b, n, qb):
        kb = kv_tiles - 1
        q_start = qb * BLOCK_M
        q_end = T.min(q_start + BLOCK_M, S1)
        q_count = q_end - q_start
        k_start = kb * KV_TILE
        k_end = T.min(k_start + KV_TILE, S2)
        k_count = k_end - k_start
        token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb)
        # Physical lane allocation and taskId%2 double buffer, independent of tokens.
        gm_query_id = (b * N + n) * q_tiles + qb
        gm_group_first = gm_query_id // CORE_SPAN * CORE_SPAN
        gm_head_first = (b * N + n) * q_tiles
        gm_relative = gm_query_id - T.max(gm_group_first, gm_head_first)
        if L1_REUSE:
            gm_prior_heads = (gm_head_first - gm_group_first - 1) // q_tiles
            gm_prior_pairs = T.ceildiv(q_tiles - gm_group_first % q_tiles, 2) + gm_prior_heads * T.ceildiv(q_tiles, 2) if gm_head_first > gm_group_first else 0
            gm_lane = gm_relative % 2
            gm_query = gm_prior_pairs + gm_relative // 2
        else:
            gm_lane = (gm_query_id % CORE_SPAN) // (CORE_SPAN // 2)
            gm_query = (gm_query_id % CORE_SPAN) % (CORE_SPAN // 2)
        gm_slot = gm_lane * 2 + (gm_query * kv_tiles + kb) % 2
        gm_state_slot = gm_lane * 2 + gm_query % 2
        prev_state_token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb - 1)
        state_token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb)

        prev_max = m_state_pipe.pop(token=prev_state_token, shape=(q_count, SM_DIM), dtype=V_TYPE, mem_loc="UB")
        prev_sum = sum_state_pipe.pop(token=prev_state_token, shape=(q_count, SM_DIM), dtype=V_TYPE, mem_loc="UB")
        qk_pipe.pop(token=token)

        S_UB = T.alloc.ub((VEC1_S1_BLOCK, KV_TILE), V_TYPE)
        vec1_loops = T.ceildiv(q_count, VEC1_S1_BLOCK)
        for vi in T.serial(vec1_loops):
            row_start = vi * VEC1_S1_BLOCK
            row_end = T.min(row_start + VEC1_S1_BLOCK, q_count)
            row_count = row_end - row_start
            T.compute.data_copy(qk_pipe[row_start:row_end, 0:k_count], dst=S_UB[0:row_count, 0:k_count], gm_strides=(k_count, 1), gm_allocation="fa_mm1_stage1", gm_slot=gm_slot,
                                block_count=row_count, block_len=k_count * 4 // 32)
            scaled = T.compute.muls(S_UB[0:row_count, 0:k_count], SCALE)
            exp_s, online_sum, online_max, rescale_exp = T.compute.softmax_flash_v2(
                scaled, prev_sum[row_start:row_end, 0:SM_DIM], prev_max[row_start:row_end, 0:SM_DIM],
                stats_shape=(row_count, SM_DIM), stats_dtype=V_TYPE,
                is_basic_block=(row_count % 8 == 0 and k_count % 64 == 0),
                tiling={"splitM": row_count}, shape_info={"originalSrcM": row_count, "originalSrcK": k_count},
            )
            P_UB = T.compute.cast(exp_s, dtype=C_TYPE, round_mode=CAST_MODE)
            T.compute.data_copy(P_UB[0:row_count, 0:k_count], dst=p_pipe[row_start:row_end, 0:k_count], gm_strides=(k_count, 1), gm_allocation="fa_mm1_stage1", gm_slot=gm_slot,
                                overload="count", count=row_count * k_count)
            T.compute.data_copy(online_max, dst=m_state_pipe[row_start:row_end, 0:SM_DIM],
                                overload="count", count=row_count * SM_DIM)
            T.compute.data_copy(online_sum, dst=sum_state_pipe[row_start:row_end, 0:SM_DIM],
                                overload="count", count=row_count * SM_DIM)
            T.compute.data_copy(rescale_exp, dst=rescale_pipe[row_start:row_end, 0:SM_DIM],
                                overload="count", count=row_count * SM_DIM)
        # final Vec1: only sum_state is consumed downstream (by vec2_last div); m_state has
        # no further consumer (softmaxMax is written to GM here), so do not push it.
        p_pipe.push(token=token)
        sum_state_pipe.push(token=state_token)
        rescale_pipe.push(token=state_token)
        # softmaxMax written by the final Vec1 (source stage). Model the packed (..,8)
        # output bytes; the per-row value is replicated into the softmaxReduceSize lanes.
        T.compute.data_copy(m_state_pipe[0:q_count, 0:SM_DIM], dst=SoftmaxMax[b, n, q_start:q_end, 0:SM_DIM],
                            overload="count", count=q_count * SM_DIM)

    # ---- Cube2: bmm2 P@V -> FP32 L0C -> workspace_3 ----
    # pop waits for the WHOLE P tile (vec1 pushes once after its sub-block loop);
    # bmm2 then reads the full workspace_2 tile into L1 (Matmul SetTensorA behavior).
    with T.task("bmm2_pv", grid=(B, N, q_tiles, kv_tiles), core_type="AIC") as (b, n, qb, kb):
        q_start = qb * BLOCK_M
        q_end = T.min(q_start + BLOCK_M, S1)
        q_count = q_end - q_start
        k_start = kb * KV_TILE
        k_end = T.min(k_start + KV_TILE, S2)
        k_count = k_end - k_start
        token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb)
        # Physical lane allocation and taskId%2 double buffer, independent of tokens.
        gm_query_id = (b * N + n) * q_tiles + qb
        gm_group_first = gm_query_id // CORE_SPAN * CORE_SPAN
        gm_head_first = (b * N + n) * q_tiles
        gm_relative = gm_query_id - T.max(gm_group_first, gm_head_first)
        if L1_REUSE:
            gm_prior_heads = (gm_head_first - gm_group_first - 1) // q_tiles
            gm_prior_pairs = T.ceildiv(q_tiles - gm_group_first % q_tiles, 2) + gm_prior_heads * T.ceildiv(q_tiles, 2) if gm_head_first > gm_group_first else 0
            gm_lane = gm_relative % 2
            gm_query = gm_prior_pairs + gm_relative // 2
        else:
            gm_lane = (gm_query_id % CORE_SPAN) // (CORE_SPAN // 2)
            gm_query = (gm_query_id % CORE_SPAN) % (CORE_SPAN // 2)
        gm_slot = gm_lane * 2 + (gm_query * kv_tiles + kb) % 2
        gm_state_slot = gm_lane * 2 + gm_query % 2

        p_pipe.pop(token=token)
        P_L1 = T.alloc.l1((BLOCK_M, KV_TILE), C_TYPE)
        V_L1 = v_cache_pipe.pop(token=token, shape=(k_count, D), dtype=C_TYPE, mem_loc="L1")
        O_L0 = T.alloc.l0c((BLOCK_M, D), V_TYPE)
        T.compute.data_copy(p_pipe[0:q_count, 0:k_count], dst=P_L1[0:q_count, 0:k_count], gm_strides=(k_count, 1), gm_allocation="fa_mm1_stage1", gm_slot=gm_slot,
                            overload="nd2nz", nd_num=1, n_value=q_count, d_value=k_count, src_d_value=k_count, dst_nz_c0_stride=T.ceildiv(q_count, 16) * 16, dst_nz_n_stride=1)
        # K-split: bmm2 P@V accumulates across K-chunks (init chunk 0, accumulate rest).
        bmm2_chunks = T.ceildiv(k_count, BMM2_BASE_K)
        for nr in T.serial(bmm2_chunks):
            chunk_start = nr * BMM2_BASE_K
            chunk_end = T.min(chunk_start + BMM2_BASE_K, k_count)
            chunk_size = chunk_end - chunk_start
            P_L0A = T.compute.load_data(P_L1[0:q_count, chunk_start:chunk_end], shape=(q_count, chunk_size), mem_loc="L0A",
                                          repeat_time=T.ceildiv(q_count, 16) * T.ceildiv(chunk_size, 16))
            V_L0B = T.compute.load_data(V_L1[chunk_start:chunk_end, 0:D], shape=(chunk_size, D), mem_loc="L0B",
                                          repeat_time=T.ceildiv(chunk_size, 16) * T.ceildiv(D, 16))
            T.compute.gemm(
                P_L0A[0:q_count, 0:chunk_size],
                V_L0B[0:chunk_size, 0:D],
                O_L0[0:q_count, 0:D],
                init=(nr == 0),
            )
        # Explicit L0C->GM workspace write; push is the 0-cost task-level token.
        T.compute.fixpipe(O_L0[0:q_count, 0:D], dst=pv_pipe[0:q_count, 0:D], gm_allocation="fa_mm2", gm_slot=gm_slot,
                            format="ROW_MAJOR", m_size=q_count, n_size=D, src_stride=T.ceildiv(q_count, 16) * 16, dst_stride=D, nd_num=1, src_nd_stride=0, dst_nd_stride=0)
        pv_pipe.push(token=token)

    # ---- Vector2: first kv tile, seed accumulator (= bmm2_result; no zero/rescale) ----
    # Source ProcessVec2 still reads vec2Res before overwriting it; model this as
    # an explicit workspace state read for instruction/data alignment.
    with T.task("vec2_first", grid=(B, N, q_tiles), core_type="AIV") as (b, n, qb):
        kb = 0
        q_start = qb * BLOCK_M
        q_end = T.min(q_start + BLOCK_M, S1)
        q_count = q_end - q_start
        token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb)
        # Physical lane allocation and taskId%2 double buffer, independent of tokens.
        gm_query_id = (b * N + n) * q_tiles + qb
        gm_group_first = gm_query_id // CORE_SPAN * CORE_SPAN
        gm_head_first = (b * N + n) * q_tiles
        gm_relative = gm_query_id - T.max(gm_group_first, gm_head_first)
        if L1_REUSE:
            gm_prior_heads = (gm_head_first - gm_group_first - 1) // q_tiles
            gm_prior_pairs = T.ceildiv(q_tiles - gm_group_first % q_tiles, 2) + gm_prior_heads * T.ceildiv(q_tiles, 2) if gm_head_first > gm_group_first else 0
            gm_lane = gm_relative % 2
            gm_query = gm_prior_pairs + gm_relative // 2
        else:
            gm_lane = (gm_query_id % CORE_SPAN) // (CORE_SPAN // 2)
            gm_query = (gm_query_id % CORE_SPAN) % (CORE_SPAN // 2)
        gm_slot = gm_lane * 2 + (gm_query * kv_tiles + kb) % 2
        gm_state_slot = gm_lane * 2 + gm_query % 2
        state_token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb)

        pv_pipe.pop(token=token)
        ACC_UB = T.alloc.ub((BLOCK_M, D), V_TYPE)
        STATE_UB = T.alloc.ub((VEC2_S1_BLOCK, D), V_TYPE)
        vec2_loops = T.ceildiv(q_count, VEC2_S1_BLOCK)
        for vi in T.serial(vec2_loops):
            row_start = vi * VEC2_S1_BLOCK
            row_end = T.min(row_start + VEC2_S1_BLOCK, q_count)
            row_count = row_end - row_start
            T.compute.data_copy(out_state_pipe[row_start:row_end, 0:D], dst=STATE_UB[0:row_count, 0:D], gm_allocation="fa_vec2", gm_slot=gm_state_slot,
                                overload="count", count=row_count * D)
            T.compute.data_copy(pv_pipe[row_start:row_end, 0:D], dst=ACC_UB[row_start:row_end, 0:D], gm_allocation="fa_mm2", gm_slot=gm_slot,
                                overload="count", count=row_count * D)
            T.compute.data_copy(ACC_UB[row_start:row_end, 0:D], dst=out_state_pipe[row_start:row_end, 0:D], gm_allocation="fa_vec2", gm_slot=gm_state_slot,
                                overload="count", count=row_count * D)
        out_state_pipe.push(token=state_token)

    # ---- Vector2: mid kv tiles, accumulate (out = out*rescale + pv) ----
    # Per-sub-block: read pv chunk into a chunk-local UB ([0:row_count] indexing),
    # accumulate against the prev state slice, then write back into the state buffer.
    with T.task("vec2_mid", grid=(B, N, q_tiles, kv_tiles - 2), core_type="AIV") as (b, n, qb, kb_mid):
        kb = kb_mid + 1
        q_start = qb * BLOCK_M
        q_end = T.min(q_start + BLOCK_M, S1)
        q_count = q_end - q_start
        token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb)
        # Physical lane allocation and taskId%2 double buffer, independent of tokens.
        gm_query_id = (b * N + n) * q_tiles + qb
        gm_group_first = gm_query_id // CORE_SPAN * CORE_SPAN
        gm_head_first = (b * N + n) * q_tiles
        gm_relative = gm_query_id - T.max(gm_group_first, gm_head_first)
        if L1_REUSE:
            gm_prior_heads = (gm_head_first - gm_group_first - 1) // q_tiles
            gm_prior_pairs = T.ceildiv(q_tiles - gm_group_first % q_tiles, 2) + gm_prior_heads * T.ceildiv(q_tiles, 2) if gm_head_first > gm_group_first else 0
            gm_lane = gm_relative % 2
            gm_query = gm_prior_pairs + gm_relative // 2
        else:
            gm_lane = (gm_query_id % CORE_SPAN) // (CORE_SPAN // 2)
            gm_query = (gm_query_id % CORE_SPAN) % (CORE_SPAN // 2)
        gm_slot = gm_lane * 2 + (gm_query * kv_tiles + kb) % 2
        gm_state_slot = gm_lane * 2 + gm_query % 2
        prev_state_token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb - 1)
        state_token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb)

        out_state_pipe.pop(token=prev_state_token)
        rescale = rescale_pipe.pop(token=state_token, shape=(q_count, SM_DIM), dtype=V_TYPE, mem_loc="UB")
        pv_pipe.pop(token=token)
        PREV_UB = T.alloc.ub((VEC2_S1_BLOCK, D), V_TYPE)
        O_UB = T.alloc.ub((VEC2_S1_BLOCK, D), V_TYPE)
        vec2_loops = T.ceildiv(q_count, VEC2_S1_BLOCK)
        for vi in T.serial(vec2_loops):
            row_start = vi * VEC2_S1_BLOCK
            row_end = T.min(row_start + VEC2_S1_BLOCK, q_count)
            row_count = row_end - row_start
            T.compute.data_copy(out_state_pipe[row_start:row_end, 0:D], dst=PREV_UB[0:row_count, 0:D], gm_allocation="fa_vec2", gm_slot=gm_state_slot,
                                overload="count", count=row_count * D)
            T.compute.data_copy(pv_pipe[row_start:row_end, 0:D], dst=O_UB[0:row_count, 0:D], gm_allocation="fa_mm2", gm_slot=gm_slot,
                                overload="count", count=row_count * D)
            # chunk-local temporaries: shape= pins their region to [0:row_count];
            # otherwise target_value() inherits prev_o's [row_start:row_end] region
            # and the writeback could chain to the PREVIOUS chunk's compute.
            scaled_prev = T.compute.mul(PREV_UB[0:row_count, 0:D], rescale[row_start:row_end, 0:1],
                                        shape=(row_count, D))
            acc = T.compute.add(scaled_prev, O_UB[0:row_count, 0:D],
                                shape=(row_count, D))
            T.compute.data_copy(acc[0:row_count, 0:D], dst=out_state_pipe[row_start:row_end, 0:D], gm_allocation="fa_vec2", gm_slot=gm_state_slot,
                                overload="count", count=row_count * D)
        out_state_pipe.push(token=state_token)

    # ---- Vector2: last kv tile, div by sum, cast, write outputs ----
    with T.task("vec2_last", grid=(B, N, q_tiles), core_type="AIV") as (b, n, qb):
        kb = kv_tiles - 1
        q_start = qb * BLOCK_M
        q_end = T.min(q_start + BLOCK_M, S1)
        q_count = q_end - q_start
        token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb)
        # Physical lane allocation and taskId%2 double buffer, independent of tokens.
        gm_query_id = (b * N + n) * q_tiles + qb
        gm_group_first = gm_query_id // CORE_SPAN * CORE_SPAN
        gm_head_first = (b * N + n) * q_tiles
        gm_relative = gm_query_id - T.max(gm_group_first, gm_head_first)
        if L1_REUSE:
            gm_prior_heads = (gm_head_first - gm_group_first - 1) // q_tiles
            gm_prior_pairs = T.ceildiv(q_tiles - gm_group_first % q_tiles, 2) + gm_prior_heads * T.ceildiv(q_tiles, 2) if gm_head_first > gm_group_first else 0
            gm_lane = gm_relative % 2
            gm_query = gm_prior_pairs + gm_relative // 2
        else:
            gm_lane = (gm_query_id % CORE_SPAN) // (CORE_SPAN // 2)
            gm_query = (gm_query_id % CORE_SPAN) % (CORE_SPAN // 2)
        gm_slot = gm_lane * 2 + (gm_query * kv_tiles + kb) % 2
        gm_state_slot = gm_lane * 2 + gm_query % 2
        prev_state_token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb - 1)
        state_token = (((b * N + n) * q_tiles + qb) * kv_tiles + kb)

        final_sum = sum_state_pipe.pop(token=state_token, shape=(q_count, SM_DIM), dtype=V_TYPE, mem_loc="UB")
        rescale = rescale_pipe.pop(token=state_token, shape=(q_count, SM_DIM), dtype=V_TYPE, mem_loc="UB")
        out_state_pipe.pop(token=prev_state_token)
        pv_pipe.pop(token=token)
        PREV_UB = T.alloc.ub((VEC2_S1_BLOCK, D), V_TYPE)
        O_UB = T.alloc.ub((VEC2_S1_BLOCK, D), V_TYPE)
        vec2_loops = T.ceildiv(q_count, VEC2_S1_BLOCK)
        for vi in T.serial(vec2_loops):
            row_start = vi * VEC2_S1_BLOCK
            row_end = T.min(row_start + VEC2_S1_BLOCK, q_count)
            row_count = row_end - row_start
            T.compute.data_copy(out_state_pipe[row_start:row_end, 0:D], dst=PREV_UB[0:row_count, 0:D], gm_allocation="fa_vec2", gm_slot=gm_state_slot,
                                overload="count", count=row_count * D)
            T.compute.data_copy(pv_pipe[row_start:row_end, 0:D], dst=O_UB[0:row_count, 0:D], gm_allocation="fa_mm2", gm_slot=gm_slot,
                                overload="count", count=row_count * D)
            # chunk-local temporaries: shape= pins their region to [0:row_count] (see vec2_mid).
            scaled_prev = T.compute.mul(PREV_UB[0:row_count, 0:D], rescale[row_start:row_end, 0:1],
                                        shape=(row_count, D))
            Out_UB = T.compute.add(scaled_prev, O_UB[0:row_count, 0:D],
                                   shape=(row_count, D))
            # SSA: cast consumes the NORMALIZED output (Out / final_sum), not raw Out.
            norm_UB = T.compute.div(Out_UB[0:row_count, 0:D], final_sum[row_start:row_end, 0:1],
                                    shape=(row_count, D))
            Out_CAST = T.compute.cast(norm_UB[0:row_count, 0:D], dtype=C_TYPE, round_mode=CAST_MODE,
                                      shape=(row_count, D))
            # DataCopyPad uses byte strides on the GM side. The source falls
            # back to one call per row when its uint16 stride cannot encode it.
            if (GM_ROW_STRIDE - D) * 2 <= 65535:
                T.compute.data_copy_pad(Out_CAST[0:row_count, 0:D], dst=O[b, q_start + row_start:q_start + row_end, n, 0:D],
                                        block_count=row_count, block_len=D * 2, src_stride=0, dst_stride=(GM_ROW_STRIDE - D) * 2)
            else:
                for ri in T.serial(row_count):
                    T.compute.data_copy_pad(Out_CAST[ri:ri + 1, 0:D], dst=O[b, q_start + row_start + ri:q_start + row_start + ri + 1, n, 0:D],
                                            block_count=1, block_len=D * 2, src_stride=0, dst_stride=0)
        # softmaxSum written by the final Vec2 (source stage). softmaxMax is written by
        # vec1_last. Model the packed (..,8) output bytes from the per-row sum.
        T.compute.data_copy(final_sum[0:q_count, 0:SM_DIM], dst=SoftmaxSum[b, n, q_start:q_end, 0:SM_DIM],
                            overload="count", count=q_count * SM_DIM)
