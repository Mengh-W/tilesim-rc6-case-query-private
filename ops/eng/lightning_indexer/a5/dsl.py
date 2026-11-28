# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""A5 arch35 LightningIndexer task/channel/VF model."""
from __future__ import annotations

from core.frontend.dsl import T


(
    B,
    Q_SEQ,
    K_SEQ,
    K_SEQ_ALIGN,
    G,
    Q_TYPE,
    W_TYPE,
    IS_FP16,
    S1_BASE,
    M_BASE,
    SPARSE_COUNT,
    SPARSE_ALIGN,
    QUERY_GROUPS_PER_BATCH,
    KEY_TILES,
    TRUNK_LEN,
    SINGLE_PASS_LIMIT,
    LARGE_K,
    RETURN_VALUES,
    IS_PAGE,
    CAUSAL,
    SPLIT_M,
    MAX_BLOCKS,
    BLOCK_SIZE,
) = T.define_symbol(23)


@T.prim_func
def lightning_indexer(
    Query: T.Tensor((B, Q_SEQ, G, 128), Q_TYPE),
    Key: T.Tensor((B, K_SEQ, 1, 128), Q_TYPE),
    Weights: T.Tensor((B, Q_SEQ, G), W_TYPE),
    ActualSeqQ: T.Tensor((B,), "int32"),
    ActualSeqK: T.Tensor((B,), "int32"),
    BlockTable: T.Tensor((B, MAX_BLOCKS), "int32"),
    ScoreWorkspace: T.Tensor((B, Q_SEQ, K_SEQ_ALIGN), "int32"),
    SparseIndices: T.Tensor((B, Q_SEQ, 1, SPARSE_COUNT), "int32"),
    SparseValues: T.Tensor((B, Q_SEQ, 1, SPARSE_COUNT), Q_TYPE),
):
    score_pipe = T.BroadcastPipe(
        "li_score_ub",
        shape=(M_BASE, K_SEQ_ALIGN),
        dtype="float32",
        mem_loc="UB",
        capacity=2,
        fanout=2,
        bind="same_cv_group",
    )
    full_groups = Q_SEQ // S1_BASE
    tail_rows = Q_SEQ % S1_BASE
    if full_groups > 0:
        workspace_ready_pipe = T.BroadcastPipe(
            capacity=B * full_groups, fanout=S1_BASE, producers=2, bind="same_cv_group",
        )
    if tail_rows == 1:
        tail_ready_pipe = T.QueuePipe(capacity=B, producers=2, bind="same_cv_group")
    elif tail_rows > 1:
        tail_ready_pipe = T.BroadcastPipe(capacity=B, fanout=tail_rows, producers=2, bind="same_cv_group")
    lane_rows = T.ceildiv(S1_BASE, 2)

    with T.task("li_cube", grid=(B, QUERY_GROUPS_PER_BATCH), core_type="AIC") as (b, qg):
        q_start = qg * S1_BASE
        q_end = T.min(q_start + S1_BASE, Q_SEQ)
        q_count = q_end - q_start
        group_key_end = T.min(K_SEQ, T.max(0, K_SEQ - CAUSAL * (Q_SEQ - q_end)))
        group_key_tiles = T.ceildiv(group_key_end, 128)
        query_l1 = T.alloc.l1((M_BASE, 128), Q_TYPE)
        query_l0a = T.alloc.l0a((M_BASE, 128), Q_TYPE)
        key_l1 = T.alloc.l1((3, 128, 128), Q_TYPE)
        key_l0b = T.alloc.l0b((128, 128), Q_TYPE)
        score_l0c = T.alloc.l0c((2, 128, 128), "float32")
        score_token = b * QUERY_GROUPS_PER_BATCH + qg
        score_ub = score_pipe[0:M_BASE, 0:T.max(group_key_end, 1)]
        # CANN reads actual sequence lengths through scalar GetValue calls.
        # TileSim has no AIC scalar event, so do not report these as MTE copies.
        T.copy(Query[b, q_start:q_end, 0:G, 0:128], query_l1[0:q_count * G, 0:128])

        for kt in T.serial(group_key_tiles):
            k_start = kt * 128
            k_end = T.min(k_start + 128, group_key_end)
            k_count = k_end - k_start
            key_stage = kt % 3
            result_stage = kt % 2
            if IS_PAGE:
                first_page_offset = k_start % BLOCK_SIZE
                page_fragments = T.ceildiv(first_page_offset + k_count, BLOCK_SIZE)
                # KeyNd2NzForPA obtains each block id with scalar GetValue.
                # Physical PA fragments are normalized to the same logical 128-token tile.
                for frag in T.serial(page_fragments):
                    frag_count = T.ceildiv(k_count, page_fragments)
                    frag_start = k_start + frag * frag_count
                    frag_end = T.min(frag_start + frag_count, k_end)
                    T.copy(Key[b, frag_start:frag_end, 0:1, 0:128], key_l1[key_stage, frag * frag_count:(frag + 1) * frag_count, 0:128])
            else:
                T.copy(Key[b, k_start:k_end, 0:1, 0:128], key_l1[key_stage, 0:k_count, 0:128])

            T.copy(query_l1[0:q_count * G, 0:128], query_l0a[0:q_count * G, 0:128])
            T.copy(key_l1[key_stage, 0:k_count, 0:128], key_l0b[0:k_count, 0:128])
            if SPLIT_M:
                T.compute.gemm(query_l0a[0:128, 0:128], key_l0b[0:k_count, 0:128], score_l0c[result_stage, 0:128, 0:k_count], transpose_b=True, init=True)
                T.copy(
                    score_l0c[result_stage, 0:128, 0:k_count],
                    score_ub[0:128, k_start:k_end],
                )
                T.compute.gemm(query_l0a[128:256, 0:128], key_l0b[0:k_count, 0:128], score_l0c[result_stage, 0:128, 0:k_count], transpose_b=True, init=True)
                T.copy(
                    score_l0c[result_stage, 0:128, 0:k_count],
                    score_ub[128:256, k_start:k_end],
                )
            else:
                T.compute.gemm(query_l0a[0:q_count * G, 0:128], key_l0b[0:k_count, 0:128], score_l0c[result_stage, 0:q_count * G, 0:k_count], transpose_b=True, init=True)
                # FIXPIPE L0C -> the dual-destination UB consumed by both AIV lanes.
                T.copy(
                    score_l0c[result_stage, 0:q_count * G, 0:k_count],
                    score_ub[0:q_count * G, k_start:k_end],
                )
        # FIXPIPE writes the shared UB region above.  The broadcast pipe only
        # tells both AIV lanes that this query group's scores are ready.
        score_pipe.push(token=score_token)

    # ProcessVec1 runs once per AIV lane for every S2 base block.
    with T.task("li_vector_reduce", grid=(B, QUERY_GROUPS_PER_BATCH, 2), core_type="AIV") as (b, qg, lane):
        group_row_start = qg * S1_BASE
        group_query_end = T.min(group_row_start + S1_BASE, Q_SEQ)
        rows_per_lane = T.ceildiv(group_query_end - group_row_start, 2)
        row_start = group_row_start + lane * rows_per_lane
        row_end = T.min(row_start + rows_per_lane, group_query_end)
        row_count = row_end - row_start
        group_key_end = T.min(K_SEQ, T.max(0, K_SEQ - CAUSAL * (Q_SEQ - group_query_end)))
        # Both lanes signal readiness; ProcessVec1 skips data movement on an empty lane.
        group_key_tiles = T.ceildiv(group_key_end, 128) * (row_count > 0)
        weights_ub = T.alloc.ub((lane_rows, G), W_TYPE)
        score_tile_ub = T.alloc.ub((lane_rows, 128), "int32")
        qk_reg = T.alloc.reg((64,), "float32")
        qk1 = T.alloc.reg((64,), "float32")
        weight_native = T.alloc.reg((128,), W_TYPE)
        weight_brc = T.alloc.reg((64,), "float32")
        weight_reg = T.alloc.reg((64,), "float32")
        acc_reg = T.alloc.reg((64,), "float32")
        acc1 = T.alloc.reg((64,), "float32")
        li_float0 = T.alloc.reg((64,), "float32")
        li_float1 = T.alloc.reg((64,), "float32")
        li_cast0 = T.alloc.reg((128,), Q_TYPE)
        li_cast1 = T.alloc.reg((128,), Q_TYPE)
        li_packed = T.alloc.reg((128,), Q_TYPE)
        li_discard = T.alloc.reg((128,), Q_TYPE)
        key_reg = T.alloc.reg((64,), "uint32")
        li_all = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        li_b16 = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        li_b8 = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        li_eq = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        li_eq1 = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        li_eq2 = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        li_mask = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        li_signp = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        li_zero = T.alloc.reg((64,), "uint32")
        li_one = T.alloc.reg((64,), "uint32")
        li_sign = T.alloc.reg((64,), "uint32")
        li_nan = T.alloc.reg((64,), "uint32")
        li_tmp = T.alloc.reg((64,), "uint32")
        li_xmask = T.alloc.reg((64,), "uint32")
        li_idx = T.alloc.reg((64,), "uint32")
        li_k = T.alloc.reg((64,), "uint32")
        li_h = T.alloc.reg((64,), "uint32")
        li_sqz = T.alloc.reg((64,), "uint32")
        li_prev = T.alloc.reg((64,), "uint32")
        li_next = T.alloc.reg((64,), "uint32")
        li_b0 = T.alloc.reg((64,), "uint32")
        li_b1 = T.alloc.reg((64,), "uint32")
        li_b2 = T.alloc.reg((64,), "uint32")
        li_b3 = T.alloc.reg((64,), "uint32")
        li_u0 = T.alloc.reg((256,), "uint8")
        li_u1 = T.alloc.reg((256,), "uint8")
        li_u2 = T.alloc.reg((256,), "uint8")
        li_u3 = T.alloc.reg((256,), "uint8")
        li_e0 = T.alloc.reg((64,), "uint32")
        li_o0 = T.alloc.reg((64,), "uint32")
        li_e1 = T.alloc.reg((64,), "uint32")
        li_o1 = T.alloc.reg((64,), "uint32")
        histogram_zero = T.scalar(0, dtype="uint32")
        li_c0 = T.alloc.reg((128,), "uint16")
        li_c1 = T.alloc.reg((128,), "uint16")
        li_byte0 = T.alloc.reg((256,), "uint8")
        li_byte1 = T.alloc.reg((256,), "uint8")
        li_byte2 = T.alloc.reg((256,), "uint8")
        li_byte3 = T.alloc.reg((256,), "uint8")

        score_token = b * QUERY_GROUPS_PER_BATCH + qg
        score_pipe.pop(
            token=score_token,
            consumer=lane,
        )
        score_ub = score_pipe[0:M_BASE, 0:T.max(group_key_end, 1)]

        for kt in T.serial(group_key_tiles):
            k_start = kt * 128
            k_end = T.min(k_start + 128, group_key_end)
            k_count = k_end - k_start
            T.copy(Weights[b, row_start:row_end, 0:G], weights_ub[0:row_count, 0:G])
            cube_score = T.compute.view(
                score_ub,
                offsets=(lane * rows_per_lane * G, k_start),
                shape=(row_count * G, k_count),
                dtype="float32",
            )
            for row in T.serial(row_count):
                with T.vf(vf_id="MulWeightAndReduceSum", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.pset_b32(li_all, pattern="PAT_ALL")
                    T.vinst.pset_b16(li_b16, pattern="PAT_ALL")
                    T.vinst.vdup(li_zero, scalar=0, form="uint32", predicate=li_all)
                    T.vinst.vdup(li_one, scalar=4294967295, form="uint32", predicate=li_all)
                    T.vinst.vdup(li_sign, scalar=2147483648, form="uint32", predicate=li_all)
                    T.vinst.vdup(li_nan, scalar=2143289344, form="uint32", predicate=li_all)
                    T.vinst.vlds(weight_native, weights_ub[row, 0:G], catalog_mode="UNPK_B16")
                    if IS_FP16 == 1:
                        T.vinst.vcvt_f16_to_f32(weight_reg, weight_native, li_b16)
                    else:
                        T.vinst.vcvt_bf16_to_f32(weight_reg, weight_native, li_b16)
                    T.vinst.vdup(acc_reg, scalar=0.0, predicate=li_all)
                    T.vinst.vdup(acc1, scalar=0.0, predicate=li_all)
                    for head in T.serial(G):
                        T.vinst.vdup(li_idx, scalar=head, form="uint32", predicate=li_all)
                        T.vinst.vlds(qk_reg, cube_score[row * G + head, 0:64])
                        T.vinst.vlds(qk1, cube_score[row * G + head, 64:64 + 64])
                        T.vinst.vselr(weight_brc, weight_reg, li_idx, form="uint32")
                        T.vinst.vrelu(qk_reg, qk_reg, li_all)
                        T.vinst.vrelu(qk1, qk1, li_all)
                        T.vinst.vmula(acc_reg, acc_reg, qk_reg, weight_brc, li_all)
                        T.vinst.vmula(acc1, acc1, qk1, weight_brc, li_all)
                    T.vinst.vcmp_eq(li_eq, acc_reg, li_nan, li_all, form="uint32")
                    T.vinst.vsel(key_reg, li_one, acc_reg, li_eq, form="uint32")
                    T.vinst.vand(li_tmp, key_reg, li_sign, li_all, form="uint32")
                    T.vinst.vcmp_gt(li_signp, li_tmp, li_zero, li_all, form="uint32")
                    T.vinst.vsel(li_xmask, li_one, li_sign, li_signp, form="uint32")
                    T.vinst.vxor(key_reg, key_reg, li_xmask, li_all, form="uint32")
                    T.vinst.vcmp_eq(li_eq, acc1, li_nan, li_all, form="uint32")
                    T.vinst.vsel(li_h, li_one, acc1, li_eq, form="uint32")
                    T.vinst.vand(li_tmp, li_h, li_sign, li_all, form="uint32")
                    T.vinst.vcmp_gt(li_signp, li_tmp, li_zero, li_all, form="uint32")
                    T.vinst.vsel(li_xmask, li_one, li_sign, li_signp, form="uint32")
                    T.vinst.vxor(li_h, li_h, li_xmask, li_all, form="uint32")
                    T.vinst.vsts(score_tile_ub[row, 0:64], key_reg, li_all)
                    T.vinst.vsts(score_tile_ub[row, 64:64 + 64], li_h, li_all)
            # ProcessVec1 always writes one complete 128-score base block,
            # including the aligned tail of the final K tile.
            T.copy(
                score_tile_ub[0:row_count, 0:128],
                ScoreWorkspace[b, row_start:row_end, k_start:k_start + 128],
            )

        ready_token = b * QUERY_GROUPS_PER_BATCH + qg
        if full_groups > 0:
            if qg < full_groups:
                workspace_ready_pipe.push(token=ready_token)
        if tail_rows > 0:
            if qg == full_groups:
                tail_ready_pipe.push(token=ready_token)

    # ProcessTopK loops over curAivS1ProcNum in CANN.  One TileSim subtask per
    # real query row preserves that loop multiplicity while core_mapping keeps
    # the rows on the same two physical AIV lanes.
    with T.task("li_vector_topk", grid=(B, Q_SEQ), core_type="AIV") as (b, row):
        qg = row // S1_BASE
        row_in_group = row % S1_BASE
        row_start = row
        row_end = row + 1
        row_count = 1
        group_key_end = T.min(K_SEQ, T.max(0, K_SEQ - CAUSAL * (Q_SEQ - row_end)))
        score_trunk_ub = T.alloc.ub((1, TRUNK_LEN + SPARSE_ALIGN), "int32")
        histogram_ub = T.alloc.ub((256,), "int32")
        bins_ub = T.alloc.ub((4, 256), "int32")
        kth_ub = T.alloc.ub((64,), "int32")
        gathered_values = T.alloc.ub((1, SPARSE_ALIGN), "int32")
        previous_indices = T.alloc.ub((1, SPARSE_ALIGN), "int32")
        indices_ub = T.alloc.ub((1, SPARSE_ALIGN), "int32")
        values_ub = T.alloc.ub((1, SPARSE_ALIGN), Q_TYPE)
        acc_reg = T.alloc.reg((64,), "float32")
        acc1 = T.alloc.reg((64,), "float32")
        li_float0 = T.alloc.reg((64,), "float32")
        li_float1 = T.alloc.reg((64,), "float32")
        li_cast0 = T.alloc.reg((128,), Q_TYPE)
        li_cast1 = T.alloc.reg((128,), Q_TYPE)
        li_packed = T.alloc.reg((128,), Q_TYPE)
        li_discard = T.alloc.reg((128,), Q_TYPE)
        key_reg = T.alloc.reg((64,), "uint32")
        li_all = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        li_b16 = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        li_b8 = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        li_eq = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        li_eq1 = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        li_eq2 = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        li_mask = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        li_signp = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        li_zero = T.alloc.reg((64,), "uint32")
        li_one = T.alloc.reg((64,), "uint32")
        li_sign = T.alloc.reg((64,), "uint32")
        li_nan = T.alloc.reg((64,), "uint32")
        li_tmp = T.alloc.reg((64,), "uint32")
        li_xmask = T.alloc.reg((64,), "uint32")
        li_idx = T.alloc.reg((64,), "uint32")
        li_k = T.alloc.reg((64,), "uint32")
        li_h = T.alloc.reg((64,), "uint32")
        li_sqz = T.alloc.reg((64,), "uint32")
        li_prev = T.alloc.reg((64,), "uint32")
        li_next = T.alloc.reg((64,), "uint32")
        li_b0 = T.alloc.reg((64,), "uint32")
        li_b1 = T.alloc.reg((64,), "uint32")
        li_b2 = T.alloc.reg((64,), "uint32")
        li_b3 = T.alloc.reg((64,), "uint32")
        li_u0 = T.alloc.reg((256,), "uint8")
        li_u1 = T.alloc.reg((256,), "uint8")
        li_u2 = T.alloc.reg((256,), "uint8")
        li_u3 = T.alloc.reg((256,), "uint8")
        li_e0 = T.alloc.reg((64,), "uint32")
        li_o0 = T.alloc.reg((64,), "uint32")
        li_e1 = T.alloc.reg((64,), "uint32")
        li_o1 = T.alloc.reg((64,), "uint32")
        histogram_zero = T.scalar(0, dtype="uint32")
        li_c0 = T.alloc.reg((128,), "uint16")
        li_c1 = T.alloc.reg((128,), "uint16")
        li_byte0 = T.alloc.reg((256,), "uint8")
        li_byte1 = T.alloc.reg((256,), "uint8")
        li_byte2 = T.alloc.reg((256,), "uint8")
        li_byte3 = T.alloc.reg((256,), "uint8")

        ready_token = b * QUERY_GROUPS_PER_BATCH + qg
        if full_groups > 0:
            if qg < full_groups:
                workspace_ready_pipe.pop(token=ready_token, consumer=row_in_group)
        if tail_rows == 1:
            if qg == full_groups:
                tail_ready_pipe.pop(token=ready_token)
        elif tail_rows > 1:
            if qg == full_groups:
                tail_ready_pipe.pop(token=ready_token, consumer=row_in_group % tail_rows)

        # Radix topK scans one 8K/4K/2K trunk at a time and merges later trunks.
        # Causal mode derives validS2Len separately for every query row.
        if group_key_end >= SPARSE_COUNT:
            large_multi = LARGE_K * (group_key_end > SPARSE_ALIGN)
            large_single = LARGE_K * (group_key_end <= SPARSE_ALIGN)
            if LARGE_K and group_key_end > SPARSE_ALIGN:
                T.copy(ScoreWorkspace[b, row_start:row_end, 0:SPARSE_ALIGN], score_trunk_ub[0:row_count, 0:SPARSE_ALIGN])
                with T.vf(vf_id="LargeKInitialIndices", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    count = T.scalar(SPARSE_ALIGN, dtype="uint32")
                    for index_loop in T.serial(T.ceildiv(SPARSE_ALIGN, 64)):
                        index_base = T.scalar(index_loop * 64, dtype="int32")
                        T.vinst.plt((li_mask, count), count, form="b32")
                        T.vinst.vci(li_idx, index_base, form="int32")
                        T.vinst.vsts(indices_ub[0, index_loop * 64:index_loop * 64 + 64], li_idx, li_mask)
            topk_loops = large_single + large_multi * T.ceildiv(group_key_end - SPARSE_ALIGN, TRUNK_LEN) + (1 - LARGE_K) * T.ceildiv(group_key_end, TRUNK_LEN)
            topk_span = TRUNK_LEN + large_single * (SPARSE_ALIGN - TRUNK_LEN)
            for topk_loop in T.serial(topk_loops):
                trunk_start = large_multi * SPARSE_ALIGN + topk_loop * TRUNK_LEN
                trunk_end = T.min(trunk_start + topk_span, group_key_end)
                prefix_count = SPARSE_ALIGN * ((large_multi > 0) or (topk_loop > 0))
                radix_valid = prefix_count + trunk_end - trunk_start
                radix_count = T.ceildiv(radix_valid, 256) * 256
                if topk_loop > 0:
                    T.copy(gathered_values[0:1, 0:SPARSE_ALIGN], score_trunk_ub[0:1, 0:SPARSE_ALIGN])
                T.copy(indices_ub[0:1, 0:SPARSE_ALIGN], previous_indices[0:1, 0:SPARSE_ALIGN])
                T.copy(ScoreWorkspace[b, row_start:row_end, trunk_start:trunk_end], score_trunk_ub[0:row_count, prefix_count:radix_valid])
                if radix_valid < radix_count:
                    with T.vf(vf_id="PadRadixInput", has_barrier=True):
                        T.vinst.pset_b32(li_all, pattern="PAT_ALL")
                        T.vinst.vdup(li_zero, scalar=0, predicate=li_all, form="uint32")
                        pad_count = T.scalar(radix_count - radix_valid, dtype="uint32")
                        for pad_loop in T.serial(T.ceildiv(radix_count - radix_valid, 64)):
                            T.vinst.plt((li_mask, pad_count), pad_count, form="b32")
                            T.vinst.vsts(score_trunk_ub[0, radix_valid + pad_loop * 64:radix_valid + pad_loop * 64 + 64], li_zero, li_mask)
                with T.vf(vf_id="HistogramsFirstVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.pset_b32(li_all, pattern="PAT_ALL")
                    T.vinst.pset_b16(li_b16, pattern="PAT_ALL")
                    T.vinst.pset_b8(li_b8, pattern="PAT_ALL")
                    T.vinst.vbr(li_c0, histogram_zero, form="b16")
                    T.vinst.vmov(li_c1, li_c0)
                    for hist_loop in T.serial(T.ceildiv(radix_count, 256)):
                        T.vinst.vlds((li_u1, li_u0), score_trunk_ub[0, hist_loop * 256:hist_loop * 256 + 128], catalog_mode="DINTLV_B16", form="uint32")
                        T.vinst.vlds((li_u3, li_u2), score_trunk_ub[0, hist_loop * 256 + 128:hist_loop * 256 + 128 + 128], catalog_mode="DINTLV_B16", form="uint32")
                        T.vinst.vdintlv((li_byte1, li_byte0), li_u0, li_u2, form="uint8")
                        T.vinst.chistv2(li_c0, li_c0, li_byte0, li_b8, bin="Bin_N0", form="uint16")
                        T.vinst.chistv2(li_c1, li_c1, li_byte0, li_b8, bin="Bin_N1", form="uint16")
                    T.vinst.vcvt_u16_to_u32(li_e0, li_c0, li_b16, part=0)
                    T.vinst.vcvt_u16_to_u32(li_o0, li_c0, li_b16, part=1)
                    T.vinst.vcvt_u16_to_u32(li_e1, li_c1, li_b16, part=0)
                    T.vinst.vcvt_u16_to_u32(li_o1, li_c1, li_b16, part=1)
                    T.vinst.vsts(histogram_ub[0:128], li_e0, li_o0, catalog_mode="INTLV_B32")
                    T.vinst.vsts(histogram_ub[128:128 + 128], li_e1, li_o1, catalog_mode="INTLV_B32")
                with T.vf(vf_id="FindFirstTargetBinVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.pset_b32(li_all, pattern="PAT_ALL")
                    T.vinst.vplaceholder(li_sqz, source_op="CLEAR_SPR_AR", source_api="ClearSpr<AR>", reason="vfsim_0_4_0_has_no_AR_state_dependency")
                    T.vinst.vdup(li_k, scalar=radix_count - SPARSE_COUNT + 1, form="uint32", predicate=li_all)
                    for bin_loop in T.serial(4):
                        bin_base = T.scalar(bin_loop * 64, dtype="int32")
                        T.vinst.vci(li_idx, bin_base, form="int32")
                        T.vinst.vlds(li_h, histogram_ub[bin_loop * 64:bin_loop * 64 + 64])
                        T.vinst.vcmp_ge(li_eq, li_h, li_k, li_all, form="uint32")
                        T.vinst.vsqz(li_sqz, li_idx, li_eq, store="MODE_STORED", form="uint32")
                        T.vinst.vstur(bins_ub[0, 0:256], li_sqz, form="uint32", align_state_id="bin_append", align_state_operation="append")
                    T.vinst.vstar(bins_ub[0, 0:256], form="uint32", align_state_id="bin_append", align_state_operation="consume")
                    T.membar("VST_VLD")
                    T.vinst.vlds(li_idx, bins_ub[0, 0:1], catalog_mode="BRC_B8")
                    T.vinst.vdup(li_byte0, scalar=1, form="uint8", predicate=li_all)
                    T.vinst.vdup(li_zero, scalar=0, form="uint32", predicate=li_all)
                    T.vinst.vcmp_eq(li_eq, li_idx, li_zero, li_all, form="uint32")
                    T.vinst.vsub(li_prev, li_idx, li_byte0, li_all, form="uint32")
                    T.vinst.vshrs(li_prev, li_prev, shift=24, predicate=li_all, form="uint32")
                    T.vinst.vgather2(li_h, histogram_ub, li_prev, li_all, form="uint32")
                    T.vinst.vsel(li_h, li_zero, li_h, li_eq, form="uint32")
                    T.vinst.vsub(li_next, li_k, li_h, li_all, form="uint32")
                    T.vinst.vsts(kth_ub, li_next, li_all)
                with T.vf(vf_id="HistogramsSecondVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.pset_b32(li_all, pattern="PAT_ALL")
                    T.vinst.pset_b16(li_b16, pattern="PAT_ALL")
                    T.vinst.pset_b8(li_b8, pattern="PAT_ALL")
                    T.vinst.vbr(li_c0, histogram_zero, form="b16")
                    T.vinst.vmov(li_c1, li_c0)
                    T.vinst.vlds(li_b0, bins_ub[0, 0:1], catalog_mode="BRC_B8")
                    for hist_loop in T.serial(T.ceildiv(radix_count, 256)):
                        T.vinst.vlds((li_u1, li_u0), score_trunk_ub[0, hist_loop * 256:hist_loop * 256 + 128], catalog_mode="DINTLV_B16", form="uint32")
                        T.vinst.vlds((li_u3, li_u2), score_trunk_ub[0, hist_loop * 256 + 128:hist_loop * 256 + 128 + 128], catalog_mode="DINTLV_B16", form="uint32")
                        T.vinst.vdintlv((li_byte1, li_byte0), li_u0, li_u2, form="uint8")
                        T.vinst.vcmp_eq(li_eq, li_byte0, li_b0, li_b8, form="uint8")
                        T.vinst.chistv2(li_c0, li_c0, li_byte1, li_eq, bin="Bin_N0", form="uint16")
                        T.vinst.chistv2(li_c1, li_c1, li_byte1, li_eq, bin="Bin_N1", form="uint16")
                    T.vinst.vcvt_u16_to_u32(li_e0, li_c0, li_b16, part=0)
                    T.vinst.vcvt_u16_to_u32(li_o0, li_c0, li_b16, part=1)
                    T.vinst.vcvt_u16_to_u32(li_e1, li_c1, li_b16, part=0)
                    T.vinst.vcvt_u16_to_u32(li_o1, li_c1, li_b16, part=1)
                    T.vinst.vsts(histogram_ub[0:128], li_e0, li_o0, catalog_mode="INTLV_B32")
                    T.vinst.vsts(histogram_ub[128:128 + 128], li_e1, li_o1, catalog_mode="INTLV_B32")
                with T.vf(vf_id="FindSecondTargetBinVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.pset_b32(li_all, pattern="PAT_ALL")
                    T.vinst.vplaceholder(li_sqz, source_op="CLEAR_SPR_AR", source_api="ClearSpr<AR>", reason="vfsim_0_4_0_has_no_AR_state_dependency")
                    T.vinst.vlds(li_k, kth_ub)
                    for bin_loop in T.serial(4):
                        bin_base = T.scalar(bin_loop * 64, dtype="int32")
                        T.vinst.vci(li_idx, bin_base, form="int32")
                        T.vinst.vlds(li_h, histogram_ub[bin_loop * 64:bin_loop * 64 + 64])
                        T.vinst.vcmp_ge(li_eq, li_h, li_k, li_all, form="uint32")
                        T.vinst.vsqz(li_sqz, li_idx, li_eq, store="MODE_STORED", form="uint32")
                        T.vinst.vstur(bins_ub[1, 0:256], li_sqz, form="uint32", align_state_id="bin_append", align_state_operation="append")
                    T.vinst.vstar(bins_ub[1, 0:256], form="uint32", align_state_id="bin_append", align_state_operation="consume")
                    T.membar("VST_VLD")
                    T.vinst.vlds(li_idx, bins_ub[1, 0:1], catalog_mode="BRC_B8")
                    T.vinst.vdup(li_byte0, scalar=1, form="uint8", predicate=li_all)
                    T.vinst.vdup(li_zero, scalar=0, form="uint32", predicate=li_all)
                    T.vinst.vcmp_eq(li_eq, li_idx, li_zero, li_all, form="uint32")
                    T.vinst.vsub(li_prev, li_idx, li_byte0, li_all, form="uint32")
                    T.vinst.vshrs(li_prev, li_prev, shift=24, predicate=li_all, form="uint32")
                    T.vinst.vgather2(li_h, histogram_ub, li_prev, li_all, form="uint32")
                    T.vinst.vsel(li_h, li_zero, li_h, li_eq, form="uint32")
                    T.vinst.vsub(li_next, li_k, li_h, li_all, form="uint32")
                    T.vinst.vsts(kth_ub, li_next, li_all)
                with T.vf(vf_id="HistogramsThirdVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.pset_b32(li_all, pattern="PAT_ALL")
                    T.vinst.pset_b16(li_b16, pattern="PAT_ALL")
                    T.vinst.pset_b8(li_b8, pattern="PAT_ALL")
                    T.vinst.vbr(li_c0, histogram_zero, form="b16")
                    T.vinst.vmov(li_c1, li_c0)
                    T.vinst.vlds(li_b0, bins_ub[0, 0:1], catalog_mode="BRC_B8")
                    T.vinst.vlds(li_b1, bins_ub[1, 0:1], catalog_mode="BRC_B8")
                    for hist_loop in T.serial(T.ceildiv(radix_count, 256)):
                        T.vinst.vlds((li_u1, li_u0), score_trunk_ub[0, hist_loop * 256:hist_loop * 256 + 128], catalog_mode="DINTLV_B16", form="uint32")
                        T.vinst.vlds((li_u3, li_u2), score_trunk_ub[0, hist_loop * 256 + 128:hist_loop * 256 + 128 + 128], catalog_mode="DINTLV_B16", form="uint32")
                        T.vinst.vdintlv((li_byte1, li_byte0), li_u0, li_u2, form="uint8")
                        T.vinst.vdintlv((li_byte3, li_byte2), li_u1, li_u3, form="uint8")
                        T.vinst.vcmp_eq(li_eq, li_byte0, li_b0, li_b8, form="uint8")
                        T.vinst.vcmp_eq(li_eq1, li_byte1, li_b1, li_b8, form="uint8")
                        T.vinst.pand(li_eq, li_eq, li_eq1, li_b8)
                        T.vinst.chistv2(li_c0, li_c0, li_byte2, li_eq, bin="Bin_N0", form="uint16")
                        T.vinst.chistv2(li_c1, li_c1, li_byte2, li_eq, bin="Bin_N1", form="uint16")
                    T.vinst.vcvt_u16_to_u32(li_e0, li_c0, li_b16, part=0)
                    T.vinst.vcvt_u16_to_u32(li_o0, li_c0, li_b16, part=1)
                    T.vinst.vcvt_u16_to_u32(li_e1, li_c1, li_b16, part=0)
                    T.vinst.vcvt_u16_to_u32(li_o1, li_c1, li_b16, part=1)
                    T.vinst.vsts(histogram_ub[0:128], li_e0, li_o0, catalog_mode="INTLV_B32")
                    T.vinst.vsts(histogram_ub[128:128 + 128], li_e1, li_o1, catalog_mode="INTLV_B32")
                with T.vf(vf_id="FindThirdTargetBinVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.pset_b32(li_all, pattern="PAT_ALL")
                    T.vinst.vplaceholder(li_sqz, source_op="CLEAR_SPR_AR", source_api="ClearSpr<AR>", reason="vfsim_0_4_0_has_no_AR_state_dependency")
                    T.vinst.vlds(li_k, kth_ub)
                    for bin_loop in T.serial(4):
                        bin_base = T.scalar(bin_loop * 64, dtype="int32")
                        T.vinst.vci(li_idx, bin_base, form="int32")
                        T.vinst.vlds(li_h, histogram_ub[bin_loop * 64:bin_loop * 64 + 64])
                        T.vinst.vcmp_ge(li_eq, li_h, li_k, li_all, form="uint32")
                        T.vinst.vsqz(li_sqz, li_idx, li_eq, store="MODE_STORED", form="uint32")
                        T.vinst.vstur(bins_ub[2, 0:256], li_sqz, form="uint32", align_state_id="bin_append", align_state_operation="append")
                    T.vinst.vstar(bins_ub[2, 0:256], form="uint32", align_state_id="bin_append", align_state_operation="consume")
                    T.membar("VST_VLD")
                    T.vinst.vlds(li_idx, bins_ub[2, 0:1], catalog_mode="BRC_B8")
                    T.vinst.vdup(li_byte0, scalar=1, form="uint8", predicate=li_all)
                    T.vinst.vdup(li_zero, scalar=0, form="uint32", predicate=li_all)
                    T.vinst.vcmp_eq(li_eq, li_idx, li_zero, li_all, form="uint32")
                    T.vinst.vsub(li_prev, li_idx, li_byte0, li_all, form="uint32")
                    T.vinst.vshrs(li_prev, li_prev, shift=24, predicate=li_all, form="uint32")
                    T.vinst.vgather2(li_h, histogram_ub, li_prev, li_all, form="uint32")
                    T.vinst.vsel(li_h, li_zero, li_h, li_eq, form="uint32")
                    T.vinst.vsub(li_next, li_k, li_h, li_all, form="uint32")
                    T.vinst.vsts(kth_ub, li_next, li_all)
                with T.vf(vf_id="HistogramsLastVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.pset_b32(li_all, pattern="PAT_ALL")
                    T.vinst.pset_b16(li_b16, pattern="PAT_ALL")
                    T.vinst.pset_b8(li_b8, pattern="PAT_ALL")
                    T.vinst.vbr(li_c0, histogram_zero, form="b16")
                    T.vinst.vmov(li_c1, li_c0)
                    T.vinst.vlds(li_b0, bins_ub[0, 0:1], catalog_mode="BRC_B8")
                    T.vinst.vlds(li_b1, bins_ub[1, 0:1], catalog_mode="BRC_B8")
                    T.vinst.vlds(li_b2, bins_ub[2, 0:1], catalog_mode="BRC_B8")
                    for hist_loop in T.serial(T.ceildiv(radix_count, 256)):
                        T.vinst.vlds((li_u1, li_u0), score_trunk_ub[0, hist_loop * 256:hist_loop * 256 + 128], catalog_mode="DINTLV_B16", form="uint32")
                        T.vinst.vlds((li_u3, li_u2), score_trunk_ub[0, hist_loop * 256 + 128:hist_loop * 256 + 128 + 128], catalog_mode="DINTLV_B16", form="uint32")
                        T.vinst.vdintlv((li_byte1, li_byte0), li_u0, li_u2, form="uint8")
                        T.vinst.vdintlv((li_byte3, li_byte2), li_u1, li_u3, form="uint8")
                        T.vinst.vcmp_eq(li_eq, li_byte0, li_b0, li_b8, form="uint8")
                        T.vinst.vcmp_eq(li_eq1, li_byte1, li_b1, li_b8, form="uint8")
                        T.vinst.vcmp_eq(li_eq2, li_byte2, li_b2, li_b8, form="uint8")
                        T.vinst.pand(li_eq, li_eq, li_eq1, li_b8)
                        T.vinst.pand(li_eq, li_eq, li_eq2, li_b8)
                        T.vinst.chistv2(li_c0, li_c0, li_byte3, li_eq, bin="Bin_N0", form="uint16")
                        T.vinst.chistv2(li_c1, li_c1, li_byte3, li_eq, bin="Bin_N1", form="uint16")
                    T.vinst.vcvt_u16_to_u32(li_e0, li_c0, li_b16, part=0)
                    T.vinst.vcvt_u16_to_u32(li_o0, li_c0, li_b16, part=1)
                    T.vinst.vcvt_u16_to_u32(li_e1, li_c1, li_b16, part=0)
                    T.vinst.vcvt_u16_to_u32(li_o1, li_c1, li_b16, part=1)
                    T.vinst.vsts(histogram_ub[0:128], li_e0, li_o0, catalog_mode="INTLV_B32")
                    T.vinst.vsts(histogram_ub[128:128 + 128], li_e1, li_o1, catalog_mode="INTLV_B32")
                with T.vf(vf_id="FindKthVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.pset_b32(li_all, pattern="PAT_ALL")
                    T.vinst.vplaceholder(li_sqz, source_op="CLEAR_SPR_AR", source_api="ClearSpr<AR>", reason="vfsim_0_4_0_has_no_AR_state_dependency")
                    T.vinst.vlds(li_k, kth_ub)
                    for bin_loop in T.serial(4):
                        bin_base = T.scalar(bin_loop * 64, dtype="int32")
                        T.vinst.vci(li_idx, bin_base, form="int32")
                        T.vinst.vlds(li_h, histogram_ub[bin_loop * 64:bin_loop * 64 + 64])
                        T.vinst.vcmp_ge(li_eq, li_h, li_k, li_all, form="uint32")
                        T.vinst.vsqz(li_sqz, li_idx, li_eq, store="MODE_STORED", form="uint32")
                        T.vinst.vstur(bins_ub[3, 0:256], li_sqz, form="uint32", align_state_id="bin_append", align_state_operation="append")
                    T.vinst.vstar(bins_ub[3, 0:256], form="uint32", align_state_id="bin_append", align_state_operation="consume")
                    T.membar("VST_VLD")
                    T.vinst.vlds(li_b0, bins_ub[0, 0:1], catalog_mode="BRC_B32")
                    T.vinst.vlds(li_b1, bins_ub[1, 0:1], catalog_mode="BRC_B32")
                    T.vinst.vlds(li_b2, bins_ub[2, 0:1], catalog_mode="BRC_B32")
                    T.vinst.vlds(li_b3, bins_ub[3, 0:1], catalog_mode="BRC_B32")
                    T.vinst.vshls(li_b0, li_b0, shift=24, predicate=li_all, form="uint32")
                    T.vinst.vshls(li_b1, li_b1, shift=16, predicate=li_all, form="uint32")
                    T.vinst.vshls(li_b2, li_b2, shift=8, predicate=li_all, form="uint32")
                    T.vinst.vadd(li_b0, li_b0, li_b1, li_all, form="uint32")
                    T.vinst.vadd(li_b0, li_b0, li_b2, li_all, form="uint32")
                    T.vinst.vadd(li_b0, li_b0, li_b3, li_all, form="uint32")
                    T.vinst.vsts(kth_ub, li_b0, li_all)
                with T.vf(vf_id="FindIdxGTOutputVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.pset_b32(li_all, pattern="PAT_ALL")
                    T.vinst.vplaceholder(li_sqz, source_op="CLEAR_SPR_AR", source_api="ClearSpr<AR>", reason="vfsim_0_4_0_has_no_AR_state_dependency")
                    T.vinst.vlds(li_k, kth_ub)
                    for index_loop in T.serial(T.ceildiv(radix_count, 64)):
                        index_base = T.scalar(index_loop * 64, dtype="int32")
                        T.vinst.vci(li_idx, index_base, form="int32")
                        T.vinst.vlds(key_reg, score_trunk_ub[0, index_loop * 64:index_loop * 64 + 64])
                        T.vinst.vcmp_gt(li_eq, key_reg, li_k, li_all, form="uint32")
                        T.vinst.vsqz(li_sqz, li_idx, li_eq, store="MODE_STORED", form="uint32")
                        T.vinst.vstur(indices_ub, li_sqz, form="uint32", align_state_id="index_append", align_state_operation="append")
                    T.vinst.vstar(indices_ub, form="uint32", align_state_id="index_append", align_state_operation="consume")
                with T.vf(vf_id="FindIdxEQOutputVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.pset_b32(li_all, pattern="PAT_ALL")
                    T.vinst.vlds(li_k, kth_ub)
                    for index_loop in T.serial(T.ceildiv(radix_count, 64)):
                        index_base = T.scalar(index_loop * 64, dtype="int32")
                        T.vinst.vci(li_idx, index_base, form="int32")
                        T.vinst.vlds(key_reg, score_trunk_ub[0, index_loop * 64:index_loop * 64 + 64])
                        T.vinst.vcmp_eq(li_eq, key_reg, li_k, li_all, form="uint32")
                        T.vinst.vsqz(li_sqz, li_idx, li_eq, store="MODE_STORED", form="uint32")
                        T.vinst.vstur(indices_ub, li_sqz, form="uint32", align_state_id="index_append", align_state_operation="append")
                    T.vinst.vstar(indices_ub, form="uint32", align_state_id="index_append", align_state_operation="consume")
                if RETURN_VALUES or topk_loops > 1 or large_multi:
                    with T.vf(vf_id="FindValueOutputVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                        T.vinst.pset_b32(li_all, pattern="PAT_ALL")
                        for value_loop in T.serial(T.ceildiv(SPARSE_COUNT, 64)):
                            T.vinst.vlds(li_idx, indices_ub[0, value_loop * 64:value_loop * 64 + 64])
                            T.vinst.vgather2(key_reg, score_trunk_ub, li_idx, li_all, form="uint32")
                            T.vinst.vsts(gathered_values[0, value_loop * 64:value_loop * 64 + 64], key_reg, li_all)
                if large_multi or topk_loop > 0:
                    with T.vf(vf_id="FindRealIndexVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                        T.vinst.pset_b32(li_all, pattern="PAT_ALL")
                        T.vinst.vdup(li_k, scalar=SPARSE_COUNT - 1, form="uint32", predicate=li_all)
                        for index_loop in T.serial(T.ceildiv(SPARSE_COUNT, 64)):
                            T.vinst.vlds(li_idx, indices_ub[0, index_loop * 64:index_loop * 64 + 64])
                            T.vinst.vcmp_gt(li_eq, li_idx, li_k, li_all, form="uint32")
                            T.vinst.pxor(li_mask, li_eq, li_all, li_all)
                            T.vinst.vgather2(li_h, previous_indices, li_idx, li_mask, form="uint32")
                            T.vinst.vadds(li_next, li_idx, scalar=trunk_start - SPARSE_ALIGN, predicate=li_eq, form="uint32")
                            T.vinst.vadd(li_h, li_h, li_next, li_all, form="uint32")
                            T.vinst.vsts(indices_ub[0, index_loop * 64:index_loop * 64 + 64], li_h, li_all)
        else:
            if RETURN_VALUES:
                T.copy(ScoreWorkspace[b, row_start:row_end, 0:group_key_end], gathered_values[0:row_count, 0:group_key_end])
            with T.vf(vf_id="NoRadixSequentialIndices", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                count = T.scalar(group_key_end, dtype="uint32")
                for index_loop in T.serial(T.ceildiv(group_key_end, 64)):
                    index_base = T.scalar(index_loop * 64, dtype="int32")
                    T.vinst.plt((li_mask, count), count, form="b32")
                    T.vinst.vci(li_idx, index_base, form="int32")
                    T.vinst.vsts(indices_ub[0, index_loop * 64:index_loop * 64 + 64], li_idx, li_mask)

        if group_key_end < SPARSE_COUNT:
            with T.vf(vf_id="PadInvalidIndices", has_barrier=True):
                T.vinst.pset_b32(li_all, pattern="PAT_ALL")
                T.vinst.vdup(li_idx, scalar=-1, form="int32", predicate=li_all)
                invalid_count = T.scalar(SPARSE_COUNT - group_key_end, dtype="uint32")
                for invalid_loop in T.serial(T.ceildiv(SPARSE_COUNT - group_key_end, 64)):
                    T.vinst.plt((li_mask, invalid_count), invalid_count, form="b32")
                    T.vinst.vsts(indices_ub[0, group_key_end + invalid_loop * 64:group_key_end + invalid_loop * 64 + 64], li_idx, li_mask)

        T.copy(indices_ub[0:row_count, 0:SPARSE_COUNT], SparseIndices[b, row_start:row_end, 0:1, 0:SPARSE_COUNT])
        if RETURN_VALUES:
            with T.vf(vf_id="UIntToFloatReturnValue", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                T.vinst.pset_b32(li_all, pattern="PAT_ALL")
                T.vinst.pset_b16(li_b16, pattern="PAT_ALL")
                T.vinst.vdup(li_zero, scalar=0, form="uint32", predicate=li_all)
                T.vinst.vdup(li_one, scalar=4294967295, form="uint32", predicate=li_all)
                T.vinst.vdup(li_sign, scalar=2147483648, form="uint32", predicate=li_all)
                T.vinst.vdup(li_nan, scalar=4290772992, form="uint32", predicate=li_all)
                for value_loop in T.serial(T.ceildiv(SPARSE_ALIGN, 128)):
                    T.vinst.vlds(key_reg, gathered_values[0, value_loop * 128:value_loop * 128 + 64])
                    T.vinst.vlds(li_h, gathered_values[0, value_loop * 128 + 64:value_loop * 128 + 64 + 64])
                    T.vinst.vcmp_eq(li_eq, key_reg, li_zero, li_all, form="uint32")
                    T.vinst.vsel(li_float0, li_nan, key_reg, li_eq, form="uint32")
                    T.vinst.vand(li_tmp, li_float0, li_sign, li_all, form="uint32")
                    T.vinst.vcmp_gt(li_signp, li_tmp, li_zero, li_all, form="uint32")
                    T.vinst.vsel(li_xmask, li_sign, li_one, li_signp, form="uint32")
                    T.vinst.vxor(li_float0, li_float0, li_xmask, li_all, form="uint32")
                    T.vinst.vcmp_eq(li_eq, li_h, li_zero, li_all, form="uint32")
                    T.vinst.vsel(li_float1, li_nan, li_h, li_eq, form="uint32")
                    T.vinst.vand(li_tmp, li_float1, li_sign, li_all, form="uint32")
                    T.vinst.vcmp_gt(li_signp, li_tmp, li_zero, li_all, form="uint32")
                    T.vinst.vsel(li_xmask, li_sign, li_one, li_signp, form="uint32")
                    T.vinst.vxor(li_float1, li_float1, li_xmask, li_all, form="uint32")
                    if IS_FP16 == 1:
                        T.vinst.vcvt_f32_to_f16(li_cast0, li_float0, li_all, round_mode="RINT")
                        T.vinst.vcvt_f32_to_f16(li_cast1, li_float1, li_all, round_mode="RINT")
                    else:
                        T.vinst.vcvt_f32_to_bf16(li_cast0, li_float0, li_all, round_mode="RINT")
                        T.vinst.vcvt_f32_to_bf16(li_cast1, li_float1, li_all, round_mode="RINT")
                    T.vinst.vdintlv((li_packed, li_discard), li_cast0, li_cast1, form="uint16")
                    T.vinst.vsts(values_ub[0, value_loop * 128:value_loop * 128 + 128], li_packed, li_b16)
            # Source ProcessTopK pads a masked first 64-element block, then
            # a separate contiguous Duplicate for the remaining invalid values.
            if group_key_end < SPARSE_COUNT:
                with T.vf(vf_id="PadInvalidValuesHead", has_barrier=True):
                    T.vinst.pset_b16(li_b16, pattern="PAT_ALL")
                    if IS_FP16 == 1:
                        T.vinst.vdup(li_c0, scalar=64512, form="uint16", predicate=li_b16)
                    else:
                        T.vinst.vdup(li_c0, scalar=65408, form="uint16", predicate=li_b16)
                    invalid_head = T.scalar(T.min(SPARSE_COUNT - group_key_end, 64 - group_key_end % 16), dtype="uint32")
                    T.vinst.plt((li_b16, invalid_head), invalid_head, form="b16")
                    T.vinst.vsts(values_ub[0, group_key_end:group_key_end + 128], li_c0, li_b16)
            if group_key_end // 16 * 16 + 64 < SPARSE_COUNT:
                invalid_start = group_key_end // 16 * 16 + 64
                with T.vf(vf_id="PadInvalidValuesRest", has_barrier=True):
                    T.vinst.pset_b16(li_b16, pattern="PAT_ALL")
                    if IS_FP16 == 1:
                        T.vinst.vdup(li_c0, scalar=64512, form="uint16", predicate=li_b16)
                    else:
                        T.vinst.vdup(li_c0, scalar=65408, form="uint16", predicate=li_b16)
                    invalid_rest = T.scalar(SPARSE_COUNT - invalid_start, dtype="uint32")
                    for invalid_loop in T.serial(T.ceildiv(SPARSE_COUNT - invalid_start, 128)):
                        T.vinst.plt((li_b16, invalid_rest), invalid_rest, form="b16")
                        T.vinst.vsts(values_ub[0, invalid_start + invalid_loop * 128:invalid_start + invalid_loop * 128 + 128], li_c0, li_b16)
            T.copy(values_ub[0:row_count, 0:SPARSE_COUNT], SparseValues[b, row_start:row_end, 0:1, 0:SPARSE_COUNT])


@T.prim_func
def lightning_indexer_empty(
    Query: T.Tensor((B, Q_SEQ, G, 128), Q_TYPE),
    Key: T.Tensor((B, K_SEQ, 1, 128), Q_TYPE),
    Weights: T.Tensor((B, Q_SEQ, G), W_TYPE),
    ActualSeqQ: T.Tensor((B,), "int32"),
    ActualSeqK: T.Tensor((B,), "int32"),
    BlockTable: T.Tensor((B, MAX_BLOCKS), "int32"),
    ScoreWorkspace: T.Tensor((B, Q_SEQ, K_SEQ_ALIGN), "int32"),
    SparseIndices: T.Tensor((B, Q_SEQ, 1, SPARSE_COUNT), "int32"),
    SparseValues: T.Tensor((B, Q_SEQ, 1, SPARSE_COUNT), Q_TYPE),
):
    lane_rows = T.ceildiv(S1_BASE, 2)
    with T.task("li_init_invalid", grid=(B, QUERY_GROUPS_PER_BATCH, 2), core_type="AIV") as (b, qg, lane):
        row_start = qg * S1_BASE + lane * lane_rows
        row_end = T.min(row_start + lane_rows, Q_SEQ)
        row_count = row_end - row_start
        seq_ub = T.alloc.ub((1,), "int32")
        indices_ub = T.alloc.ub((lane_rows * SPARSE_ALIGN,), "int32")
        values_ub = T.alloc.ub((lane_rows * SPARSE_ALIGN,), Q_TYPE)
        index_reg = T.alloc.reg((128,), "int32")
        value_reg = T.alloc.reg((128,), "uint16")
        empty_mask = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        T.copy(ActualSeqK[b:b + 1], seq_ub[0:1])
        with T.vf(vf_id="InitInvalidIndices", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
            count = T.scalar(row_count * SPARSE_COUNT, dtype="uint32")
            T.vinst.pset_b32(empty_mask, pattern="PAT_ALL")
            T.vinst.vdup(index_reg, scalar=-1, form="int32", predicate=empty_mask)
            for fill_loop in T.serial(T.ceildiv(row_count * SPARSE_COUNT, 64)):
                T.vinst.plt((empty_mask, count), count, form="b32")
                T.vinst.vsts(indices_ub[fill_loop * 64:fill_loop * 64 + 64], index_reg, empty_mask)
        T.copy(indices_ub[0:row_count * SPARSE_COUNT], SparseIndices[b, row_start:row_end, 0:1, 0:SPARSE_COUNT])
        if RETURN_VALUES:
            with T.vf(vf_id="InitInvalidValues", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                count = T.scalar(row_count * SPARSE_COUNT, dtype="uint32")
                if IS_FP16 == 1:
                    T.vinst.vdup(value_reg, scalar=64512, form="uint16", predicate=empty_mask)
                else:
                    T.vinst.vdup(value_reg, scalar=65408, form="uint16", predicate=empty_mask)
                for fill_loop in T.serial(T.ceildiv(row_count * SPARSE_COUNT, 128)):
                    T.vinst.plt((empty_mask, count), count, form="b16")
                    T.vinst.vsts(values_ub[fill_loop * 128:fill_loop * 128 + 128], value_reg, empty_mask)
            T.copy(values_ub[0:row_count * SPARSE_COUNT], SparseValues[b, row_start:row_end, 0:1, 0:SPARSE_COUNT])
