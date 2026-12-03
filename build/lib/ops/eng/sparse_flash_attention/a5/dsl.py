# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""SparseFlashAttention functional DSL for reachable Ascend 950 branches.

The public BSND/TND and continuous/paged layouts are normalized by the wrapper
to flattened query and KV token dimensions.  This keeps one dataflow for the
four legal layout pairs while preserving their task counts and transfer sizes.

Supplied sparse/page-table values identify each gathered GM row for cache
modeling and DataCopyPad geometry. Unknown addresses remain symbolic so SDCM
uses its existing unsupported-address policy.
"""

from __future__ import annotations

from core.frontend.dsl import T


(
    Q_TOTAL,
    Q_ITEMS,
    G,
    G_PARTS,
    G_TILE,
    D,
    D_ROPE,
    D_KV,
    KV_TOKENS,
    N2,
    BATCHES,
    MAX_BLOCKS,
    SPARSE_SIZE,
    SELECTED_K,
    SEQ_ITEMS,
    BLOCK_N,
    PIPE_CAP,
    IS_PAGE_ATTENTION,
    SPARSE_MODE,
    SPARSE_START,
    RETURN_LSE,
    HAS_KV,
    SINGLE_TILE,
    MULTI_TILE,
    NEED_INIT,
    C_TYPE,
    V_TYPE,
    INDEX_TYPE,
    IS_FP16,
    SM_SCALE,
    WORKSPACE_GROUPS,
    SPARSE_PHYSICAL_ROWS,
    SPARSE_ROWS_KNOWN,
    ACTIVE_QUERY_ROWS,
    PADDING_QUERY_ROWS,
    UNKNOWN_KV_ROW,
) = T.define_symbol(36)


# pyright: reportInvalidTypeForm=false
@T.prim_func
def sparse_flash_attention(
    query: T.Tensor((Q_TOTAL, G, D), C_TYPE),
    key_cache: T.Tensor((KV_TOKENS, N2, D), C_TYPE),
    value_cache: T.Tensor((KV_TOKENS, N2, D), C_TYPE),
    sparse_indices: T.Tensor((Q_TOTAL, N2, SPARSE_SIZE), INDEX_TYPE),
    block_table: T.Tensor((BATCHES, MAX_BLOCKS), INDEX_TYPE),
    actual_seq_q: T.Tensor((SEQ_ITEMS,), INDEX_TYPE),
    actual_seq_kv: T.Tensor((SEQ_ITEMS,), INDEX_TYPE),
    query_rope: T.Tensor((Q_TOTAL, G, D_ROPE), C_TYPE),
    key_rope_cache: T.Tensor((KV_TOKENS, N2, D_ROPE), C_TYPE),
    attention_out: T.Tensor((Q_TOTAL, G, D), C_TYPE),
    softmax_max_out: T.Tensor((Q_TOTAL, G), V_TYPE),
    softmax_sum_out: T.Tensor((Q_TOTAL, G), V_TYPE),
):
    kv_tiles = T.ceildiv(SELECTED_K, BLOCK_N)
    half_g = T.ceildiv(G_TILE, 2)
    s2_lane_capacity = T.ceildiv(BLOCK_N, 2 * G_PARTS)
    cube_base = 128
    vec_len = 64

    # ProcessVec0 gathers sparse KV rows into UB and drains them to the
    # three-stage v0Res GM workspace.  BMM1 is the only GM consumer; BMM2
    # reuses the L1 copy retained by BMM1 instead of loading v0Res again.
    # With one query per workspace group, token order is its native S2 loop order.
    one_query_per_group = Q_ITEMS <= WORKSPACE_GROUPS
    if G_PARTS == 1:
        v0_res_pipe = T.QueuePipe(
            "sfa_v0_res_workspace",
            shape=(BLOCK_N, D_KV),
            dtype=C_TYPE,
            mem_loc="GM",
            capacity=PIPE_CAP * WORKSPACE_GROUPS,
            producers=2,
            bind="global",
            fixed_slots=True,
            ordered_tokens=one_query_per_group,
        )
    else:
        v0_res_pipe = T.BroadcastPipe(
            "sfa_v0_res_workspace",
            shape=(BLOCK_N, D_KV),
            dtype=C_TYPE,
            mem_loc="GM",
            capacity=PIPE_CAP * WORKSPACE_GROUPS,
            producers=4,
            fanout=2,
            bind="global",
            fixed_slots=True,
            ordered_tokens=one_query_per_group,
        )
    q_l1_pipe = T.QueuePipe(
        "sfa_query_l1",
        shape=(G_TILE, D_KV),
        dtype=C_TYPE,
        mem_loc="L1",
        capacity=1,
        bind="same_cv_group",
    )
    q_l1_multi_pipe = T.BroadcastPipe(
        "sfa_query_l1",
        shape=(G_TILE, D_KV),
        dtype=C_TYPE,
        mem_loc="L1",
        capacity=1,
        fanout=T.max(kv_tiles, 2),
        bind="same_cv_group",
    )
    selected_k_l1_pipe = T.QueuePipe(
        "sfa_selected_k_l1",
        shape=(BLOCK_N, D_KV),
        dtype=C_TYPE,
        mem_loc="L1",
        capacity=PIPE_CAP,
        bind="same_cv_group",
    )
    # Arch35 FIXPIPE writes BMM results directly from L0C to the two AIV UB
    # destinations.  These pipes model synchronization/fanout only; they must
    # not introduce an extra GM workspace.
    score_pipe = T.BroadcastPipe(
        "sfa_score_ub",
        shape=(G_TILE, BLOCK_N),
        dtype=V_TYPE,
        mem_loc="UB",
        capacity=PIPE_CAP,
        fanout=2,
        bind="same_cv_group",
    )
    max_state_pipe = T.QueuePipe(
        "sfa_max_state_ub",
        shape=(half_g, 1),
        dtype=V_TYPE,
        mem_loc="UB",
        capacity=PIPE_CAP * 4,
        bind="same_cv_group",
    )
    sum_state_pipe = T.QueuePipe(
        "sfa_sum_state_ub",
        shape=(half_g, 1),
        dtype=V_TYPE,
        mem_loc="UB",
        capacity=PIPE_CAP * 4,
        bind="same_cv_group",
    )
    rescale_pipe = T.QueuePipe(
        "sfa_rescale_ub",
        shape=(half_g, 1),
        dtype=V_TYPE,
        mem_loc="UB",
        capacity=PIPE_CAP * 4,
        bind="same_cv_group",
    )
    probability_pipe = T.QueuePipe(
        "sfa_probability_l1",
        shape=(G_TILE, BLOCK_N),
        dtype=C_TYPE,
        mem_loc="L1",
        capacity=PIPE_CAP,
        producers=2,
        bind="same_cv_group",
    )
    partial_out_pipe = T.BroadcastPipe(
        "sfa_partial_out_ub",
        shape=(G_TILE, D),
        dtype=V_TYPE,
        mem_loc="UB",
        capacity=PIPE_CAP,
        fanout=2,
        bind="same_cv_group",
    )
    out_state_pipe = T.QueuePipe(
        "sfa_out_state_ub",
        shape=(half_g, D),
        dtype=V_TYPE,
        mem_loc="UB",
        capacity=PIPE_CAP * 4,
        bind="same_cv_group",
    )
    init_output_pipe = T.QueuePipe(
        capacity=T.max(Q_ITEMS * G_PARTS * 2, 1),
        bind="same_cv_group",
    )

    # Clear the active prefix before the final update tasks overwrite it.
    with T.task("sfa_init_output", grid=(Q_ITEMS, G_PARTS, 2, NEED_INIT), core_type="AIV") as (q, gp, lane, init):
        g_start = gp * G_TILE
        g_end = T.min(g_start + G_TILE, G)
        g_count = g_end - g_start
        lane_start = lane * half_g
        lane_end = T.min(lane_start + half_g, g_count)
        lane_count = lane_end - lane_start
        global_start = g_start + lane_start
        global_end = g_start + lane_end
        zero_ub = T.alloc.ub((half_g, D), C_TYPE)
        zero_lse_ub = T.alloc.ub((half_g,), V_TYPE)
        T.compute.fill(zero_ub, 0.0)
        T.copy(zero_ub[0:lane_count, 0:D], attention_out[ACTIVE_QUERY_ROWS[q], global_start:global_end, 0:D])
        for lse in T.serial(RETURN_LSE):
            T.compute.fill(zero_lse_ub, 0.0)
            T.copy(zero_lse_ub[0:lane_count], softmax_max_out[ACTIVE_QUERY_ROWS[q], global_start:global_end])
            T.copy(zero_lse_ub[0:lane_count], softmax_sum_out[ACTIVE_QUERY_ROWS[q], global_start:global_end])
        init_token = (q * G_PARTS + gp) * 2 + lane
        init_output_pipe.push(token=init_token)

    # Invalid BSND query tails have no later writer and need no dependency token.
    with T.task(
        "sfa_init_tail_output",
        grid=(Q_TOTAL - Q_ITEMS, G_PARTS, 2, NEED_INIT),
        core_type="AIV",
    ) as (q_tail, gp, lane, init):
        g_start = gp * G_TILE
        g_end = T.min(g_start + G_TILE, G)
        g_count = g_end - g_start
        lane_start = lane * half_g
        lane_end = T.min(lane_start + half_g, g_count)
        lane_count = lane_end - lane_start
        global_start = g_start + lane_start
        global_end = g_start + lane_end
        zero_ub = T.alloc.ub((half_g, D), C_TYPE)
        zero_lse_ub = T.alloc.ub((half_g,), V_TYPE)
        T.compute.fill(zero_ub, 0.0)
        T.copy(zero_ub[0:lane_count, 0:D], attention_out[PADDING_QUERY_ROWS[q_tail], global_start:global_end, 0:D])
        for lse in T.serial(RETURN_LSE):
            T.compute.fill(zero_lse_ub, 0.0)
            T.copy(zero_lse_ub[0:lane_count], softmax_max_out[PADDING_QUERY_ROWS[q_tail], global_start:global_end])
            T.copy(zero_lse_ub[0:lane_count], softmax_sum_out[PADDING_QUERY_ROWS[q_tail], global_start:global_end])

    # V0: mode 0 starts at zero; mode 3 supplies the causal sparse-list start
    # through SPARSE_START.  PA adds one page-table read per selected token.
    with T.task("sfa_gather", grid=(Q_ITEMS, G_PARTS, kv_tiles, 2), core_type="AIV") as (q, gp, kb, lane):
        tile_start = kb * BLOCK_N
        tile_end = T.min(tile_start + BLOCK_N, SELECTED_K)
        tile_count = tile_end - tile_start
        # CalSparseCalSize first partitions S2 between the two split-G AICs,
        # then partitions each AIC slice between its two AIV sub-blocks.  For
        # n = 4q+r this yields worker counts with round-up offsets [3, 1, 2, 0].
        worker0_count = T.ceildiv(tile_count, 4)
        worker1_count = T.ceildiv(T.max(tile_count - 2, 0), 4)
        worker2_count = T.ceildiv(T.max(tile_count - 1, 0), 4)
        split_worker_count = T.ceildiv(T.max(tile_count - (2 * lane + gp), 0), 4)
        split_worker_start = (
            gp * (worker0_count + worker1_count)
            + lane * (worker0_count + gp * (worker2_count - worker0_count))
        )
        if G_PARTS == 1:
            lane_capacity = T.ceildiv(tile_count, 2)
            candidate_start = tile_start + lane * lane_capacity
            candidate_count = T.min(lane_capacity, T.max(tile_count - lane * lane_capacity, 0))
        else:
            candidate_start = tile_start + split_worker_start
            candidate_count = split_worker_count
        token = q * kv_tiles + kb
        # Split-G peers share one three-stage GM workspace. Query groups are
        # placed round-robin; advance the ring by the local tile ordinal.
        gm_slot = (q % WORKSPACE_GROUPS) * PIPE_CAP + ((q // WORKSPACE_GROUPS) * kv_tiles + kb) % PIPE_CAP
        selected_ub = T.alloc.ub((s2_lane_capacity, D_KV), C_TYPE)

        # GetRealCmpS2Idx reads two sparse candidates per scalar iteration.
        # CopyInKvSparse then emits one Key and one RoPE MTE2 transfer for the
        # pair (or a one-row tail), instead of one transfer per token.
        for pair in T.serial(T.ceildiv(candidate_count, 2)):
            pair_start = pair * 2
            pair_end = T.min(pair_start + 2, candidate_count)
            pair_count = pair_end - pair_start
            T.compute.scalar_aiv()
            for page in T.serial(IS_PAGE_ATTENTION):
                T.compute.scalar_aiv()
            if SPARSE_ROWS_KNOWN:
                # arch35 CopyInKvSparse starts at the smaller physical row.
                # Its signed 32-bit Key stride is in bytes; duplicate rows and
                # strides >= INT32_MAX require two single-row instructions.
                first_row = T.min(SPARSE_PHYSICAL_ROWS[q][candidate_start + pair_start],
                                  SPARSE_PHYSICAL_ROWS[q][candidate_start + pair_end - 1])
                key_stride = (
                    T.max(SPARSE_PHYSICAL_ROWS[q][candidate_start + pair_start],
                          SPARSE_PHYSICAL_ROWS[q][candidate_start + pair_end - 1])
                    - T.min(SPARSE_PHYSICAL_ROWS[q][candidate_start + pair_start],
                            SPARSE_PHYSICAL_ROWS[q][candidate_start + pair_end - 1]) - 1
                ) * D * 2
                if pair_count == 2 and key_stride >= 0 and key_stride < 2147483647:
                    T.compute.data_copy_pad(
                        key_cache[first_row:first_row + 1, 0:1, 0:D],
                        dst=selected_ub[pair_start:pair_end, 0:D],
                        block_count=2, block_len=D * 2,
                        src_stride=key_stride,
                        dst_stride=D_ROPE * 2 // 32,
                    )
                    T.compute.data_copy_pad(
                        key_rope_cache[first_row:first_row + 1, 0:1, 0:D_ROPE],
                        dst=selected_ub[pair_start:pair_end, D:D_KV],
                        block_count=2, block_len=D_ROPE * 2,
                        src_stride=key_stride // D * D_ROPE,
                        dst_stride=D * 2 // 32,
                    )
                else:
                    for item in T.serial(pair_count):
                        T.compute.data_copy_pad(
                            key_cache[SPARSE_PHYSICAL_ROWS[q][candidate_start + pair_start + item]:SPARSE_PHYSICAL_ROWS[q][candidate_start + pair_start + item] + 1, 0:1, 0:D],
                            dst=selected_ub[pair_start + item:pair_start + item + 1, 0:D],
                            block_count=1, block_len=D * 2,
                        )
                        T.compute.data_copy_pad(
                            key_rope_cache[SPARSE_PHYSICAL_ROWS[q][candidate_start + pair_start + item]:SPARSE_PHYSICAL_ROWS[q][candidate_start + pair_start + item] + 1, 0:1, 0:D_ROPE],
                            dst=selected_ub[pair_start + item:pair_start + item + 1, D:D_KV],
                            block_count=1, block_len=D_ROPE * 2,
                        )
            else:
                T.copy(key_cache[UNKNOWN_KV_ROW:UNKNOWN_KV_ROW + pair_count, 0:1, 0:D],
                       selected_ub[pair_start:pair_end, 0:D])
                T.copy(key_rope_cache[UNKNOWN_KV_ROW:UNKNOWN_KV_ROW + pair_count, 0:1, 0:D_ROPE],
                       selected_ub[pair_start:pair_end, D:D_KV])

        # ProcessSparseKv waits for GM->UB before draining the assembled rows
        # through MTE3 to v0Res GM.
        T.sync.barrier_all()
        if G_PARTS == 1:
            if candidate_count > 0:
                candidate_offset = candidate_start - tile_start
                T.copy(
                    selected_ub[0:candidate_count, 0:D_KV],
                    v0_res_pipe[candidate_offset:candidate_offset + candidate_count, 0:D_KV],
                )
            # An idle AIV still participates in the cross-core handshake, but
            # ProcessSparseKv returns before issuing an MTE3 transfer.
            v0_res_pipe.push(token=token, slot=gm_slot)
        else:
            if candidate_count > 0:
                T.copy(
                    selected_ub[0:candidate_count, 0:D_KV],
                    v0_res_pipe[split_worker_start:split_worker_start + candidate_count, 0:D_KV],
                )
            v0_res_pipe.push(token=token, slot=gm_slot)

    # C1 keeps the left matrix in L1 across all S2 loops.  The source loads Q
    # only when s2LoopCount == 0, then reuses l1QBuffers.GetPre().
    with T.task("sfa_load_query", grid=(Q_ITEMS, G_PARTS), core_type="AIC") as (q, gp):
        g_start = gp * G_TILE
        g_end = T.min(g_start + G_TILE, G)
        g_count = g_end - g_start
        q_token = q * G_PARTS + gp
        if kv_tiles == 1:
            q_l1 = q_l1_pipe[0:G_TILE, 0:D_KV]
            T.copy(query[ACTIVE_QUERY_ROWS[q], g_start:g_end, 0:D], q_l1[0:g_count, 0:D])
            T.copy(query_rope[ACTIVE_QUERY_ROWS[q], g_start:g_end, 0:D_ROPE], q_l1[0:g_count, D:D_KV])
            q_l1_pipe.push(token=q_token)
        else:
            q_l1 = q_l1_multi_pipe[0:G_TILE, 0:D_KV]
            T.copy(query[ACTIVE_QUERY_ROWS[q], g_start:g_end, 0:D], q_l1[0:g_count, 0:D])
            T.copy(query_rope[ACTIVE_QUERY_ROWS[q], g_start:g_end, 0:D_ROPE], q_l1[0:g_count, D:D_KV])
            q_l1_multi_pipe.push(token=q_token)

    # One Cube group per <=64-head G partition.
    with T.task("sfa_bmm1", grid=(Q_ITEMS, G_PARTS, kv_tiles), core_type="AIC") as (q, gp, kb):
        g_start = gp * G_TILE
        g_end = T.min(g_start + G_TILE, G)
        g_count = g_end - g_start
        k_start = kb * BLOCK_N
        k_end = T.min(k_start + BLOCK_N, SELECTED_K)
        k_count = k_end - k_start
        token = (q * G_PARTS + gp) * kv_tiles + kb
        v0_token = q * kv_tiles + kb
        gm_slot = (q % WORKSPACE_GROUPS) * PIPE_CAP + ((q // WORKSPACE_GROUPS) * kv_tiles + kb) % PIPE_CAP
        q_token = q * G_PARTS + gp
        if G_PARTS == 1:
            v0_res_pipe.pop(token=v0_token)
        else:
            v0_res_pipe.pop(token=v0_token, consumer=gp)
        if kv_tiles == 1:
            q_l1_pipe.pop(token=q_token)
            q_l1 = q_l1_pipe[0:G_TILE, 0:D_KV]
        else:
            q_l1_multi_pipe.pop(token=q_token, consumer=kb)
            q_l1 = q_l1_multi_pipe[0:G_TILE, 0:D_KV]
        k_l1 = selected_k_l1_pipe[0:BLOCK_N, 0:D_KV]
        q_l0a = T.alloc.l0a((G_TILE, cube_base), C_TYPE)
        k_l0b = T.alloc.l0b((BLOCK_N, cube_base), C_TYPE)
        score_l0c = T.alloc.l0c((G_TILE, BLOCK_N), V_TYPE)
        score_ub = score_pipe[0:G_TILE, 0:BLOCK_N]

        T.copy(
            v0_res_pipe[0:k_count, 0:D_KV],
            k_l1[0:k_count, 0:D_KV],
        )
        for dk in T.serial(T.ceildiv(D_KV, cube_base)):
            d_start = dk * cube_base
            d_end = T.min(d_start + cube_base, D_KV)
            d_count = d_end - d_start
            T.copy(q_l1[0:g_count, d_start:d_end], q_l0a[0:g_count, 0:d_count])
            T.copy(k_l1[0:k_count, d_start:d_end], k_l0b[0:k_count, 0:d_count])
            T.compute.gemm(
                q_l0a[0:g_count, 0:d_count],
                k_l0b[0:k_count, 0:d_count],
                score_l0c[0:g_count, 0:k_count],
                transpose_b=True,
                init=(dk == 0),
            )
        for fix_lane in T.serial(2):
            fix_start = fix_lane * half_g
            fix_end = T.min(fix_start + half_g, g_count)
            if fix_start < fix_end:
                T.copy(
                    score_l0c[fix_start:fix_end, 0:k_count],
                    score_ub[fix_start:fix_end, 0:k_count],
                )
        score_pipe.push(token=token)
        selected_k_l1_pipe.push(token=token)

    # V1 first block.
    with T.task("sfa_softmax_first", grid=(Q_ITEMS, G_PARTS, 2, HAS_KV), core_type="AIV") as (q, gp, lane, active):
        g_start = gp * G_TILE
        g_end = T.min(g_start + G_TILE, G)
        g_count = g_end - g_start
        lane_start = lane * half_g
        lane_end = T.min(lane_start + half_g, g_count)
        lane_count = lane_end - lane_start
        k_count = T.min(BLOCK_N, SELECTED_K)
        token = (q * G_PARTS + gp) * kv_tiles
        state_token = ((q * G_PARTS + gp) * 2 + lane) * kv_tiles
        score_pipe.pop(
            token=token,
            consumer=lane,
        )
        score_shared_ub = score_pipe[0:G_TILE, 0:BLOCK_N]
        score_ub = T.compute.view(
            score_shared_ub,
            offsets=(lane_start, 0),
            shape=(lane_count, k_count),
            dtype=V_TYPE,
        )
        max_ub = max_state_pipe[0:half_g, 0:1]
        sum_ub = sum_state_pipe[0:half_g, 0:1]
        probability_ub = T.alloc.ub((half_g, BLOCK_N), C_TYPE)
        probability_l1 = probability_pipe[0:G_TILE, 0:BLOCK_N]
        sum_reg = T.alloc.reg((vec_len,), V_TYPE)

        sx0 = T.alloc.reg((64,), "float32")
        sx1 = T.alloc.reg((64,), "float32")
        smax = T.alloc.reg((64,), "float32")
        sbrc = T.alloc.reg((64,), "float32")
        se0 = T.alloc.reg((64,), "float32")
        se1 = T.alloc.reg((64,), "float32")
        ssum = T.alloc.reg((64,), "float32")
        sneg = T.alloc.reg((64,), "float32")
        sc0 = T.alloc.reg((128,), C_TYPE)
        sc1 = T.alloc.reg((128,), C_TYPE)
        spack = T.alloc.reg((128,), C_TYPE)
        sdiscard = T.alloc.reg((128,), C_TYPE)
        sall = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        sorig = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        stail = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        sb16 = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        shalf = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        # The 64/128-lane helpers share one compiled __simd_vf__ boundary.
        if k_count == 128:
            with T.vf(vf_id='ProcessVec1Vf', source_branch='no_update', has_barrier=True):
                T.vinst.pset_b32(sall, pattern='PAT_ALL')
                T.vinst.pset_b16(sb16, pattern='PAT_ALL')
                for row in T.serial(lane_count):
                    T.vinst.vlds(sx0, score_ub[row, 0:64])
                    T.vinst.vlds(sx1, score_ub[row, 64:64 + 64])
                    T.vinst.vmuls(sx0, sx0, predicate=sall, scalar=SM_SCALE)
                    T.vinst.vmuls(sx1, sx1, predicate=sall, scalar=SM_SCALE)
                    T.vinst.vsts(score_ub[row, 0:64], sx0, sall)
                    T.vinst.vsts(score_ub[row, 64:64 + 64], sx1, sall)
                    T.vinst.vmax(sx0, sx0, sx1, sall)
                    T.vinst.vcmax(smax, sx0, sall)
                    T.vinst.vstui(max_state_pipe[row:row + 1, 0:1], smax, count=1, form='fp32', align_state_id='max_append', align_state_operation='append')
                T.vinst.vstai(max_ub, form='fp32', align_state_id='max_append', align_state_operation='consume')
                T.membar('VST_VLD')
                for row in T.serial(lane_count):
                    T.vinst.vlds(sbrc, max_state_pipe[row:row + 1, 0:1], catalog_mode='BRC_B32')
                    T.vinst.vlds((sx0, sx1), score_ub[row, 0:128], catalog_mode='DINTLV_B32')
                    T.vinst.vexpdif(se0, sx0, sbrc, sall)
                    T.vinst.vexpdif(se1, sx1, sbrc, sall)
                    T.vinst.vadd(ssum, se0, se1, sall)
                    T.vinst.vcadd(ssum, ssum, sall)
                    if IS_FP16 == 1:
                        T.vinst.vcvt_f32_to_f16(sc0, se0, sall, part=0, round_mode='RINT')
                        T.vinst.vcvt_f32_to_f16(sc1, se1, sall, part=1, round_mode='RINT')
                    else:
                        T.vinst.vcvt_f32_to_bf16(sc0, se0, sall, part=0, round_mode='RINT')
                        T.vinst.vcvt_f32_to_bf16(sc1, se1, sall, part=1, round_mode='RINT')
                    T.vinst.vor(spack, sc0, sc1, sb16, form='uint16')
                    T.vinst.vstui(sum_state_pipe[row:row + 1, 0:1], ssum, count=1, form='fp32', align_state_id='sum_append', align_state_operation='append')
                    T.vinst.vsstb(probability_ub[row:row + 1, 0:BLOCK_N], spack, sb16, form='b16', config=(G_TILE // 2 + 1) * 65536 + 1)
                T.vinst.vstai(sum_ub, form='fp32', align_state_id='sum_append', align_state_operation='consume')
        else:
            with T.vf(vf_id="ProcessVec1Vf", source_branch="no_update", has_barrier=True):
                T.vinst.pset_b32(sall, pattern="PAT_ALL")
                T.vinst.pset_b16(sb16, pattern="PAT_ALL")
                T.vinst.pset_b16(shalf, pattern="PAT_H")
                src_count = T.scalar(k_count, dtype="uint32")
                T.vinst.plt((sorig, src_count), src_count, form="b32")
                tail_count = T.scalar(T.max(k_count - 64, 0), dtype="uint32")
                T.vinst.plt((stail, tail_count), tail_count, form="b32")
                for tail_case in T.serial(((k_count > 64) * (k_count < 128)) * 1):
                    T.vinst.vdup(sneg, scalar=-3.4028234663852886e38, predicate=sall)
                for row in T.serial(lane_count):
                    T.vinst.vlds(sx0, score_ub[row, 0:64])
                    T.vinst.vmuls(sx0, sx0, predicate=sorig, scalar=SM_SCALE)
                    T.vinst.vsts(score_ub[row, 0:64], sx0, sorig)
                    for wide in T.serial((k_count > 64) * 1):
                        T.vinst.vlds(sx1, score_ub[row, 64:64 + 64])
                        T.vinst.vmuls(sx1, sx1, predicate=stail, scalar=SM_SCALE)
                        for tail_case in T.serial((k_count < 128) * 1):
                            T.vinst.vsel(sx1, sx1, sneg, stail)
                        T.vinst.vsts(score_ub[row, 64:64 + 64], sx1, sall)
                        T.vinst.vmax(sx0, sx0, sx1, sall)
                    T.vinst.vcmax(smax, sx0, sorig)
                    T.vinst.vstui(max_state_pipe[row:row + 1, 0:1], smax, count=1, form="fp32", align_state_id="max_append", align_state_operation="append")
                T.vinst.vstai(max_ub, form="fp32", align_state_id="max_append", align_state_operation="consume")
                T.membar("VST_VLD")
                for row in T.serial(lane_count):
                    T.vinst.vlds(sbrc, max_state_pipe[row:row + 1, 0:1], catalog_mode="BRC_B32")
                    for narrow in T.serial((k_count <= 64) * 1):
                        T.vinst.vlds(sx0, score_ub[row, 0:64])
                        T.vinst.vexpdif(se0, sx0, sbrc, sorig)
                        T.vinst.vcadd(ssum, se0, sorig)
                        if IS_FP16 == 1:
                            T.vinst.vcvt_f32_to_f16(sc0, se0, sb16, part=0, round_mode="RINT")
                        else:
                            T.vinst.vcvt_f32_to_bf16(sc0, se0, sb16, part=0, round_mode="RINT")
                        T.vinst.vdintlv((spack, sdiscard), sc0, sc0, form="uint16")
                    for wide in T.serial((k_count > 64) * 1):
                        T.vinst.vlds((sx0, sx1), score_ub[row, 0:128], catalog_mode="DINTLV_B32")
                        T.vinst.vexpdif(se0, sx0, sbrc, sall)
                        T.vinst.vexpdif(se1, sx1, sbrc, sall)
                        T.vinst.vadd(ssum, se0, se1, sall)
                        T.vinst.vcadd(ssum, ssum, sall)
                        if IS_FP16 == 1:
                            T.vinst.vcvt_f32_to_f16(sc0, se0, sall, part=0, round_mode="RINT")
                            T.vinst.vcvt_f32_to_f16(sc1, se1, sall, part=1, round_mode="RINT")
                        else:
                            T.vinst.vcvt_f32_to_bf16(sc0, se0, sall, part=0, round_mode="RINT")
                            T.vinst.vcvt_f32_to_bf16(sc1, se1, sall, part=1, round_mode="RINT")
                        T.vinst.vor(spack, sc0, sc1, sb16, form="uint16")
                    T.vinst.vstui(sum_state_pipe[row:row + 1, 0:1], ssum, count=1, form="fp32", align_state_id="sum_append", align_state_operation="append")
                    # Compiled DATA_BLOCK_COPY is VSSTB: high 16 bits block stride, low 16 bits repeat stride.
                    for narrow_store in T.serial((k_count <= 64) * 1):
                        T.vinst.vsstb(probability_ub[row:row + 1, 0:BLOCK_N], spack, shalf, form="b16", config=(G_TILE // 2 + 1) * 65536 + 1)
                    for wide_store in T.serial((k_count > 64) * 1):
                        T.vinst.vsstb(probability_ub[row:row + 1, 0:BLOCK_N], spack, sb16, form="b16", config=(G_TILE // 2 + 1) * 65536 + 1)
                T.vinst.vstai(sum_ub, form="fp32", align_state_id="sum_append", align_state_operation="consume")

        # ProcessVec1 writes each AIV half directly into the shared BMM2 A
        # matrix in L1.  The join pipe waits for both lane producers.
        T.copy(
            probability_ub[0:lane_count, 0:k_count],
            probability_l1[lane_start:lane_end, 0:k_count],
        )
        max_state_pipe.push(token=state_token)
        sum_state_pipe.push(token=state_token)
        probability_pipe.push(token=token)

    # V1 remaining blocks: online max/sum update.
    with T.task(
        "sfa_softmax_next", grid=(Q_ITEMS, G_PARTS, T.max(kv_tiles - 1, 0), 2), core_type="AIV"
    ) as (q, gp, kb_tail, lane):
        kb = kb_tail + 1
        g_start = gp * G_TILE
        g_end = T.min(g_start + G_TILE, G)
        g_count = g_end - g_start
        lane_start = lane * half_g
        lane_end = T.min(lane_start + half_g, g_count)
        lane_count = lane_end - lane_start
        k_start = kb * BLOCK_N
        k_end = T.min(k_start + BLOCK_N, SELECTED_K)
        k_count = k_end - k_start
        token = (q * G_PARTS + gp) * kv_tiles + kb
        prev_state_token = ((q * G_PARTS + gp) * 2 + lane) * kv_tiles + kb - 1
        state_token = prev_state_token + 1
        max_state_pipe.pop(token=prev_state_token)
        sum_state_pipe.pop(token=prev_state_token)
        score_pipe.pop(
            token=token,
            consumer=lane,
        )
        prev_max = max_state_pipe[0:half_g, 0:1]
        prev_sum = sum_state_pipe[0:half_g, 0:1]
        score_shared_ub = score_pipe[0:G_TILE, 0:BLOCK_N]
        score_ub = T.compute.view(
            score_shared_ub,
            offsets=(lane_start, 0),
            shape=(lane_count, k_count),
            dtype=V_TYPE,
        )
        max_ub = max_state_pipe[0:half_g, 0:1]
        sum_ub = sum_state_pipe[0:half_g, 0:1]
        rescale_ub = rescale_pipe[0:half_g, 0:1]
        block_max_ub = T.alloc.ub((half_g, 1), V_TYPE)
        block_sum_ub = T.alloc.ub((half_g, 1), V_TYPE)
        probability_ub = T.alloc.ub((half_g, BLOCK_N), C_TYPE)
        probability_l1 = probability_pipe[0:G_TILE, 0:BLOCK_N]
        prev_max_reg = T.alloc.reg((64,), V_TYPE)
        online_max_reg = T.alloc.reg((64,), V_TYPE)
        rescale_reg = T.alloc.reg((64,), V_TYPE)
        block_sum_reg = T.alloc.reg((64,), V_TYPE)
        prev_sum_reg = T.alloc.reg((64,), V_TYPE)
        online_sum_reg = T.alloc.reg((64,), V_TYPE)

        sx0 = T.alloc.reg((64,), "float32")
        sx1 = T.alloc.reg((64,), "float32")
        smax = T.alloc.reg((64,), "float32")
        sbrc = T.alloc.reg((64,), "float32")
        se0 = T.alloc.reg((64,), "float32")
        se1 = T.alloc.reg((64,), "float32")
        ssum = T.alloc.reg((64,), "float32")
        sneg = T.alloc.reg((64,), "float32")
        sc0 = T.alloc.reg((128,), C_TYPE)
        sc1 = T.alloc.reg((128,), C_TYPE)
        spack = T.alloc.reg((128,), C_TYPE)
        sdiscard = T.alloc.reg((128,), C_TYPE)
        sall = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        sorig = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        stail = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        sb16 = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        shalf = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        # The 64/128-lane helpers share one compiled __simd_vf__ boundary.
        if k_count == 128:
            with T.vf(vf_id='ProcessVec1Vf', source_branch='update', has_barrier=True):
                T.vinst.pset_b32(sall, pattern='PAT_ALL')
                T.vinst.pset_b16(sb16, pattern='PAT_ALL')
                for row in T.serial(lane_count):
                    T.vinst.vlds(sx0, score_ub[row, 0:64])
                    T.vinst.vlds(sx1, score_ub[row, 64:64 + 64])
                    T.vinst.vmuls(sx0, sx0, predicate=sall, scalar=SM_SCALE)
                    T.vinst.vmuls(sx1, sx1, predicate=sall, scalar=SM_SCALE)
                    T.vinst.vsts(score_ub[row, 0:64], sx0, sall)
                    T.vinst.vsts(score_ub[row, 64:64 + 64], sx1, sall)
                    T.vinst.vmax(sx0, sx0, sx1, sall)
                    T.vinst.vcmax(smax, sx0, sall)
                    T.vinst.vstui(block_max_ub[row:row + 1, 0:1], smax, count=1, form='fp32', align_state_id='max_append', align_state_operation='append')
                T.vinst.vstai(block_max_ub, form='fp32', align_state_id='max_append', align_state_operation='consume')
                T.vinst.vlds(prev_max_reg, prev_max)
                T.membar('VST_VLD')
                T.vinst.vlds(smax, block_max_ub)
                T.vinst.vmax(online_max_reg, smax, prev_max_reg, sall)
                T.vinst.vsts(block_max_ub, online_max_reg, sall)
                T.membar('VST_VLD')
                for row in T.serial(lane_count):
                    T.vinst.vlds(sbrc, block_max_ub[row:row + 1, 0:1], catalog_mode='BRC_B32')
                    T.vinst.vlds((sx0, sx1), score_ub[row, 0:128], catalog_mode='DINTLV_B32')
                    T.vinst.vexpdif(se0, sx0, sbrc, sall)
                    T.vinst.vexpdif(se1, sx1, sbrc, sall)
                    T.vinst.vadd(ssum, se0, se1, sall)
                    T.vinst.vcadd(ssum, ssum, sall)
                    if IS_FP16 == 1:
                        T.vinst.vcvt_f32_to_f16(sc0, se0, sall, part=0, round_mode='RINT')
                        T.vinst.vcvt_f32_to_f16(sc1, se1, sall, part=1, round_mode='RINT')
                    else:
                        T.vinst.vcvt_f32_to_bf16(sc0, se0, sall, part=0, round_mode='RINT')
                        T.vinst.vcvt_f32_to_bf16(sc1, se1, sall, part=1, round_mode='RINT')
                    T.vinst.vor(spack, sc0, sc1, sb16, form='uint16')
                    T.vinst.vstui(block_sum_ub[row:row + 1, 0:1], ssum, count=1, form='fp32', align_state_id='sum_append', align_state_operation='append')
                    T.vinst.vsstb(probability_ub[row:row + 1, 0:BLOCK_N], spack, sb16, form='b16', config=(G_TILE // 2 + 1) * 65536 + 1)
                T.vinst.vstai(block_sum_ub, form='fp32', align_state_id='sum_append', align_state_operation='consume')
        else:
            with T.vf(vf_id="ProcessVec1Vf", source_branch="update", has_barrier=True):
                T.vinst.pset_b32(sall, pattern="PAT_ALL")
                T.vinst.pset_b16(sb16, pattern="PAT_ALL")
                T.vinst.pset_b16(shalf, pattern="PAT_H")
                src_count = T.scalar(k_count, dtype="uint32")
                T.vinst.plt((sorig, src_count), src_count, form="b32")
                tail_count = T.scalar(T.max(k_count - 64, 0), dtype="uint32")
                T.vinst.plt((stail, tail_count), tail_count, form="b32")
                for tail_case in T.serial(((k_count > 64) * (k_count < 128)) * 1):
                    T.vinst.vdup(sneg, scalar=-3.4028234663852886e38, predicate=sall)
                for row in T.serial(lane_count):
                    T.vinst.vlds(sx0, score_ub[row, 0:64])
                    T.vinst.vmuls(sx0, sx0, predicate=sorig, scalar=SM_SCALE)
                    T.vinst.vsts(score_ub[row, 0:64], sx0, sorig)
                    for wide in T.serial((k_count > 64) * 1):
                        T.vinst.vlds(sx1, score_ub[row, 64:64 + 64])
                        T.vinst.vmuls(sx1, sx1, predicate=stail, scalar=SM_SCALE)
                        for tail_case in T.serial((k_count < 128) * 1):
                            T.vinst.vsel(sx1, sx1, sneg, stail)
                        T.vinst.vsts(score_ub[row, 64:64 + 64], sx1, sall)
                        T.vinst.vmax(sx0, sx0, sx1, sall)
                    T.vinst.vcmax(smax, sx0, sorig)
                    T.vinst.vstui(block_max_ub[row:row + 1, 0:1], smax, count=1, form="fp32", align_state_id="max_append", align_state_operation="append")
                T.vinst.vstai(block_max_ub, form="fp32", align_state_id="max_append", align_state_operation="consume")
                T.vinst.vlds(prev_max_reg, prev_max)
                T.membar("VST_VLD")
                T.vinst.vlds(smax, block_max_ub)
                T.vinst.vmax(online_max_reg, smax, prev_max_reg, sall)
                T.vinst.vsts(block_max_ub, online_max_reg, sall)
                T.membar("VST_VLD")
                for row in T.serial(lane_count):
                    T.vinst.vlds(sbrc, block_max_ub[row:row + 1, 0:1], catalog_mode="BRC_B32")
                    for narrow in T.serial((k_count <= 64) * 1):
                        T.vinst.vlds(sx0, score_ub[row, 0:64])
                        T.vinst.vexpdif(se0, sx0, sbrc, sorig)
                        T.vinst.vcadd(ssum, se0, sorig)
                        if IS_FP16 == 1:
                            T.vinst.vcvt_f32_to_f16(sc0, se0, sb16, part=0, round_mode="RINT")
                        else:
                            T.vinst.vcvt_f32_to_bf16(sc0, se0, sb16, part=0, round_mode="RINT")
                        T.vinst.vdintlv((spack, sdiscard), sc0, sc0, form="uint16")
                    for wide in T.serial((k_count > 64) * 1):
                        T.vinst.vlds((sx0, sx1), score_ub[row, 0:128], catalog_mode="DINTLV_B32")
                        T.vinst.vexpdif(se0, sx0, sbrc, sall)
                        T.vinst.vexpdif(se1, sx1, sbrc, sall)
                        T.vinst.vadd(ssum, se0, se1, sall)
                        T.vinst.vcadd(ssum, ssum, sall)
                        if IS_FP16 == 1:
                            T.vinst.vcvt_f32_to_f16(sc0, se0, sall, part=0, round_mode="RINT")
                            T.vinst.vcvt_f32_to_f16(sc1, se1, sall, part=1, round_mode="RINT")
                        else:
                            T.vinst.vcvt_f32_to_bf16(sc0, se0, sall, part=0, round_mode="RINT")
                            T.vinst.vcvt_f32_to_bf16(sc1, se1, sall, part=1, round_mode="RINT")
                        T.vinst.vor(spack, sc0, sc1, sb16, form="uint16")
                    T.vinst.vstui(block_sum_ub[row:row + 1, 0:1], ssum, count=1, form="fp32", align_state_id="sum_append", align_state_operation="append")
                    # Compiled DATA_BLOCK_COPY is VSSTB: high 16 bits block stride, low 16 bits repeat stride.
                    for narrow_store in T.serial((k_count <= 64) * 1):
                        T.vinst.vsstb(probability_ub[row:row + 1, 0:BLOCK_N], spack, shalf, form="b16", config=(G_TILE // 2 + 1) * 65536 + 1)
                    for wide_store in T.serial((k_count > 64) * 1):
                        T.vinst.vsstb(probability_ub[row:row + 1, 0:BLOCK_N], spack, sb16, form="b16", config=(G_TILE // 2 + 1) * 65536 + 1)
                T.vinst.vstai(block_sum_ub, form="fp32", align_state_id="sum_append", align_state_operation="consume")

        with T.vf(vf_id="UpdateExpSumAndExpMaxVF", has_barrier=False):
            T.vinst.vlds(online_max_reg, block_max_ub)
            T.vinst.vlds(prev_max_reg, prev_max)
            T.vinst.vexpdif(rescale_reg, prev_max_reg, online_max_reg)
            T.vinst.vsts(rescale_ub, rescale_reg)
            T.vinst.vsts(max_ub, online_max_reg)
            T.vinst.vlds(prev_sum_reg, prev_sum)
            T.vinst.vlds(block_sum_reg, block_sum_ub)
            T.vinst.vmul(online_sum_reg, rescale_reg, prev_sum_reg)
            T.vinst.vadd(online_sum_reg, online_sum_reg, block_sum_reg)
            T.vinst.vsts(sum_ub, online_sum_reg)

        T.copy(
            probability_ub[0:lane_count, 0:k_count],
            probability_l1[lane_start:lane_end, 0:k_count],
        )
        max_state_pipe.push(token=state_token)
        sum_state_pipe.push(token=state_token)
        rescale_pipe.push(token=state_token)
        probability_pipe.push(token=token)

    # C2: selected K latent is reused as V by the MLA absorb branch.
    with T.task("sfa_bmm2", grid=(Q_ITEMS, G_PARTS, kv_tiles), core_type="AIC") as (q, gp, kb):
        g_start = gp * G_TILE
        g_end = T.min(g_start + G_TILE, G)
        g_count = g_end - g_start
        k_start = kb * BLOCK_N
        k_end = T.min(k_start + BLOCK_N, SELECTED_K)
        k_count = k_end - k_start
        token = (q * G_PARTS + gp) * kv_tiles + kb
        probability_pipe.pop(token=token)
        selected_k_l1_pipe.pop(token=token)
        probability_l1 = probability_pipe[0:G_TILE, 0:BLOCK_N]
        selected_k_l1 = selected_k_l1_pipe[0:BLOCK_N, 0:D_KV]
        probability_l0a = T.alloc.l0a((G_TILE, BLOCK_N), C_TYPE)
        value_l0b = T.alloc.l0b((BLOCK_N, cube_base), C_TYPE)
        partial_l0c = T.alloc.l0c((G_TILE, D), V_TYPE)
        partial_ub = partial_out_pipe[0:G_TILE, 0:D]
        # Probability and selected KV already reside in the reused l1Right
        # buffer populated by ProcessVec1 and BMM1 respectively.
        T.copy(probability_l1[0:g_count, 0:k_count], probability_l0a[0:g_count, 0:k_count])
        for dn in T.serial(T.ceildiv(D, cube_base)):
            d_start = dn * cube_base
            d_end = T.min(d_start + cube_base, D)
            d_count = d_end - d_start
            T.copy(selected_k_l1[0:k_count, d_start:d_end], value_l0b[0:k_count, 0:d_count])
            T.compute.gemm(
                probability_l0a[0:g_count, 0:k_count],
                value_l0b[0:k_count, 0:d_count],
                partial_l0c[0:g_count, d_start:d_end],
                init=True,
            )
        for fix_lane in T.serial(2):
            fix_start = fix_lane * half_g
            fix_end = T.min(fix_start + half_g, g_count)
            if fix_start < fix_end:
                T.copy(
                    partial_l0c[fix_start:fix_end, 0:D],
                    partial_ub[fix_start:fix_end, 0:D],
                )
        partial_out_pipe.push(token=token)

    # One-tile path: BMM2 output only needs DivCast, not FlashUpdate.
    with T.task(
        "sfa_update_single", grid=(Q_ITEMS, G_PARTS, 2, SINGLE_TILE), core_type="AIV"
    ) as (q, gp, lane, single):
        g_start = gp * G_TILE
        g_end = T.min(g_start + G_TILE, G)
        g_count = g_end - g_start
        lane_start = lane * half_g
        lane_end = T.min(lane_start + half_g, g_count)
        lane_count = lane_end - lane_start
        global_start = g_start + lane_start
        global_end = g_start + lane_end
        token = (q * G_PARTS + gp) * kv_tiles
        state_token = ((q * G_PARTS + gp) * 2 + lane) * kv_tiles
        init_token = (q * G_PARTS + gp) * 2 + lane
        if NEED_INIT == 1:
            init_output_pipe.pop(token=init_token)
        max_state_pipe.pop(token=state_token)
        sum_state_pipe.pop(token=state_token)
        partial_out_pipe.pop(
            token=token,
            consumer=lane,
        )
        final_max = max_state_pipe[0:half_g, 0:1]
        final_sum = sum_state_pipe[0:half_g, 0:1]
        partial_shared_ub = partial_out_pipe[0:G_TILE, 0:D]
        partial_ub = T.compute.view(
            partial_shared_ub,
            offsets=(lane_start, 0),
            shape=(lane_count, D),
            dtype=V_TYPE,
        )
        normalized_ub = T.alloc.ub((half_g, D), V_TYPE)
        output_ub = T.alloc.ub((half_g, D), C_TYPE)
        sum_reg = T.alloc.reg((64,), V_TYPE)
        cur_reg = T.alloc.reg((64,), V_TYPE)
        normalized_reg = T.alloc.reg((64,), V_TYPE)
        output_reg = T.alloc.reg((128,), C_TYPE)
        with T.vf(vf_id="LastDivNewVF", has_barrier=False):
            for row in T.serial(lane_count):
                T.vinst.vlds(sum_reg, sum_state_pipe[row:row + 1, 0:1], catalog_mode="BRC_B32")
                for col in T.serial(D // vec_len):
                    T.vinst.vlds(cur_reg, partial_ub[row, col * 64:col * 64 + 64])
                    T.vinst.vdiv(normalized_reg, cur_reg, sum_reg)
                    T.vinst.vsts(normalized_ub[row, col * 64:col * 64 + 64], normalized_reg)
        if IS_FP16 == 1:
            with T.vf(vf_id="Bmm2DataCopyOutCast", has_barrier=False):
                for row in T.serial(lane_count):
                    for col in T.serial(D // vec_len):
                        T.vinst.vlds(normalized_reg, normalized_ub[row, col * 64:col * 64 + 64])
                        T.vinst.vcvt_f32_to_f16(output_reg, normalized_reg)
                        T.vinst.vsts(output_ub[row, col * 64:col * 64 + 64], output_reg, catalog_mode="PK_B32")
        else:
            with T.vf(vf_id="Bmm2DataCopyOutCast", has_barrier=False):
                for row in T.serial(lane_count):
                    for col in T.serial(D // vec_len):
                        T.vinst.vlds(normalized_reg, normalized_ub[row, col * 64:col * 64 + 64])
                        T.vinst.vcvt_f32_to_bf16(output_reg, normalized_reg, round_mode="RINT")
                        T.vinst.vsts(output_ub[row, col * 64:col * 64 + 64], output_reg, catalog_mode="PK_B32")
        T.copy(output_ub[0:lane_count, 0:D], attention_out[ACTIVE_QUERY_ROWS[q], global_start:global_end, 0:D])
        for lse in T.serial(RETURN_LSE):
            T.copy(max_state_pipe[0:lane_count, 0:1], softmax_max_out[ACTIVE_QUERY_ROWS[q], global_start:global_end])
            T.copy(sum_state_pipe[0:lane_count, 0:1], softmax_sum_out[ACTIVE_QUERY_ROWS[q], global_start:global_end])
    # Multi-tile path: first block initializes the online output accumulator.
    with T.task("sfa_update_first", grid=(Q_ITEMS, G_PARTS, 2, MULTI_TILE), core_type="AIV") as (q, gp, lane, multi):
        g_start = gp * G_TILE
        g_end = T.min(g_start + G_TILE, G)
        g_count = g_end - g_start
        lane_start = lane * half_g
        lane_end = T.min(lane_start + half_g, g_count)
        lane_count = lane_end - lane_start
        token = (q * G_PARTS + gp) * kv_tiles
        state_token = ((q * G_PARTS + gp) * 2 + lane) * kv_tiles
        partial_out_pipe.pop(
            token=token,
            consumer=lane,
        )
        partial_shared_ub = partial_out_pipe[0:G_TILE, 0:D]
        partial_ub = T.compute.view(
            partial_shared_ub,
            offsets=(lane_start, 0),
            shape=(lane_count, D),
            dtype=V_TYPE,
        )
        out_state_ub = out_state_pipe[0:half_g, 0:D]
        T.copy(partial_ub, out_state_pipe[0:lane_count, 0:D])
        out_state_pipe.push(token=state_token)

    with T.task(
        "sfa_update_next", grid=(Q_ITEMS, G_PARTS, T.max(kv_tiles - 2, 0), 2), core_type="AIV"
    ) as (q, gp, kb_mid, lane):
        kb = kb_mid + 1
        g_start = gp * G_TILE
        g_end = T.min(g_start + G_TILE, G)
        g_count = g_end - g_start
        lane_start = lane * half_g
        lane_end = T.min(lane_start + half_g, g_count)
        lane_count = lane_end - lane_start
        token = (q * G_PARTS + gp) * kv_tiles + kb
        prev_state_token = ((q * G_PARTS + gp) * 2 + lane) * kv_tiles + kb - 1
        state_token = prev_state_token + 1
        out_state_pipe.pop(token=prev_state_token)
        rescale_pipe.pop(token=state_token)
        partial_out_pipe.pop(
            token=token,
            consumer=lane,
        )
        prev_out = out_state_pipe[0:half_g, 0:D]
        rescale = rescale_pipe[0:half_g, 0:1]
        partial_shared_ub = partial_out_pipe[0:G_TILE, 0:D]
        partial_ub = T.compute.view(
            partial_shared_ub,
            offsets=(lane_start, 0),
            shape=(lane_count, D),
            dtype=V_TYPE,
        )
        next_out_ub = out_state_pipe[0:half_g, 0:D]
        rescale_reg = T.alloc.reg((64,), V_TYPE)
        prev_reg = T.alloc.reg((64,), V_TYPE)
        cur_reg = T.alloc.reg((64,), V_TYPE)
        update_reg = T.alloc.reg((64,), V_TYPE)
        with T.vf(vf_id="FlashUpdateBasicVF", has_barrier=False):
            for row in T.serial(lane_count):
                T.vinst.vlds(rescale_reg, rescale_pipe[row:row + 1, 0:1], catalog_mode="BRC_B32")
                for col in T.serial(D // vec_len):
                    T.vinst.vlds(prev_reg, out_state_pipe[row, col * 64:col * 64 + 64])
                    T.vinst.vlds(cur_reg, partial_ub[row, col * 64:col * 64 + 64])
                    T.vinst.vmul(update_reg, prev_reg, rescale_reg)
                    T.vinst.vadd(update_reg, update_reg, cur_reg)
                    T.vinst.vsts(out_state_pipe[row, col * 64:col * 64 + 64], update_reg)
        out_state_pipe.push(token=state_token)

    with T.task("sfa_update_last", grid=(Q_ITEMS, G_PARTS, 2, MULTI_TILE), core_type="AIV") as (q, gp, lane, multi):
        kb = kv_tiles - 1
        g_start = gp * G_TILE
        g_end = T.min(g_start + G_TILE, G)
        g_count = g_end - g_start
        lane_start = lane * half_g
        lane_end = T.min(lane_start + half_g, g_count)
        lane_count = lane_end - lane_start
        global_start = g_start + lane_start
        global_end = g_start + lane_end
        token = (q * G_PARTS + gp) * kv_tiles + kb
        prev_state_token = ((q * G_PARTS + gp) * 2 + lane) * kv_tiles + kb - 1
        state_token = prev_state_token + 1
        init_token = (q * G_PARTS + gp) * 2 + lane
        if NEED_INIT == 1:
            init_output_pipe.pop(token=init_token)
        out_state_pipe.pop(token=prev_state_token)
        rescale_pipe.pop(token=state_token)
        max_state_pipe.pop(token=state_token)
        sum_state_pipe.pop(token=state_token)
        partial_out_pipe.pop(
            token=token,
            consumer=lane,
        )
        prev_out = out_state_pipe[0:half_g, 0:D]
        rescale = rescale_pipe[0:half_g, 0:1]
        final_max = max_state_pipe[0:half_g, 0:1]
        final_sum = sum_state_pipe[0:half_g, 0:1]
        partial_shared_ub = partial_out_pipe[0:G_TILE, 0:D]
        partial_ub = T.compute.view(
            partial_shared_ub,
            offsets=(lane_start, 0),
            shape=(lane_count, D),
            dtype=V_TYPE,
        )
        normalized_ub = T.alloc.ub((half_g, D), V_TYPE)
        output_ub = T.alloc.ub((half_g, D), C_TYPE)
        rescale_reg = T.alloc.reg((64,), V_TYPE)
        sum_reg = T.alloc.reg((64,), V_TYPE)
        prev_reg = T.alloc.reg((64,), V_TYPE)
        cur_reg = T.alloc.reg((64,), V_TYPE)
        update_reg = T.alloc.reg((64,), V_TYPE)
        normalized_reg = T.alloc.reg((64,), V_TYPE)
        output_reg = T.alloc.reg((128,), C_TYPE)
        with T.vf(vf_id="FlashUpdateLastBasicVF", has_barrier=False):
            for row in T.serial(lane_count):
                T.vinst.vlds(rescale_reg, rescale_pipe[row:row + 1, 0:1], catalog_mode="BRC_B32")
                T.vinst.vlds(sum_reg, sum_state_pipe[row:row + 1, 0:1], catalog_mode="BRC_B32")
                for col in T.serial(D // vec_len):
                    T.vinst.vlds(prev_reg, out_state_pipe[row, col * 64:col * 64 + 64])
                    T.vinst.vlds(cur_reg, partial_ub[row, col * 64:col * 64 + 64])
                    T.vinst.vmul(update_reg, prev_reg, rescale_reg)
                    T.vinst.vadd(update_reg, update_reg, cur_reg)
                    T.vinst.vdiv(normalized_reg, update_reg, sum_reg)
                    T.vinst.vsts(normalized_ub[row, col * 64:col * 64 + 64], normalized_reg)
        if IS_FP16 == 1:
            with T.vf(vf_id="Bmm2DataCopyOutCast", has_barrier=False):
                for row in T.serial(lane_count):
                    for col in T.serial(D // vec_len):
                        T.vinst.vlds(normalized_reg, normalized_ub[row, col * 64:col * 64 + 64])
                        T.vinst.vcvt_f32_to_f16(output_reg, normalized_reg)
                        T.vinst.vsts(output_ub[row, col * 64:col * 64 + 64], output_reg, catalog_mode="PK_B32")
        else:
            with T.vf(vf_id="Bmm2DataCopyOutCast", has_barrier=False):
                for row in T.serial(lane_count):
                    for col in T.serial(D // vec_len):
                        T.vinst.vlds(normalized_reg, normalized_ub[row, col * 64:col * 64 + 64])
                        T.vinst.vcvt_f32_to_bf16(output_reg, normalized_reg, round_mode="RINT")
                        T.vinst.vsts(output_ub[row, col * 64:col * 64 + 64], output_reg, catalog_mode="PK_B32")
        T.copy(output_ub[0:lane_count, 0:D], attention_out[ACTIVE_QUERY_ROWS[q], global_start:global_end, 0:D])
        for lse in T.serial(RETURN_LSE):
            T.copy(max_state_pipe[0:lane_count, 0:1], softmax_max_out[ACTIVE_QUERY_ROWS[q], global_start:global_end])
            T.copy(sum_state_pipe[0:lane_count, 0:1], softmax_sum_out[ACTIVE_QUERY_ROWS[q], global_start:global_end])


@T.prim_func
def sparse_flash_attention_empty(
    attention_out: T.Tensor((Q_TOTAL, G, D), C_TYPE),
    softmax_max_out: T.Tensor((Q_TOTAL, G), V_TYPE),
    softmax_sum_out: T.Tensor((Q_TOTAL, G), V_TYPE),
):
    half_g = T.ceildiv(G_TILE, 2)
    with T.task("sfa_init_output", grid=(Q_TOTAL, G_PARTS, 2), core_type="AIV") as (q, gp, lane):
        g_start = gp * G_TILE
        g_end = T.min(g_start + G_TILE, G)
        g_count = g_end - g_start
        lane_start = lane * half_g
        lane_end = T.min(lane_start + half_g, g_count)
        lane_count = lane_end - lane_start
        global_start = g_start + lane_start
        global_end = g_start + lane_end
        zero_ub = T.alloc.ub((half_g, D), C_TYPE)
        zero_lse_ub = T.alloc.ub((half_g,), V_TYPE)
        T.compute.fill(zero_ub, 0.0)
        T.copy(zero_ub[0:lane_count, 0:D], attention_out[q, global_start:global_end, 0:D])
        for lse in T.serial(RETURN_LSE):
            T.compute.fill(zero_lse_ub, 0.0)
            T.copy(zero_lse_ub[0:lane_count], softmax_max_out[q, global_start:global_end])
            T.copy(zero_lse_ub[0:lane_count], softmax_sum_out[q, global_start:global_end])
