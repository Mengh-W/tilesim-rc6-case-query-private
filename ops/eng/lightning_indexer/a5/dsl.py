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
) = T.define_symbol(22)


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
    workspace_ready_pipe = T.BroadcastPipe(
        capacity=B * QUERY_GROUPS_PER_BATCH,
        fanout=S1_BASE,
        producers=2,
        bind="same_cv_group",
    )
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
        row_start = qg * S1_BASE + lane * lane_rows
        row_end = T.min(row_start + lane_rows, Q_SEQ)
        row_count = row_end - row_start
        group_query_end = T.min((qg + 1) * S1_BASE, Q_SEQ)
        group_key_end = T.min(K_SEQ, T.max(0, K_SEQ - CAUSAL * (Q_SEQ - group_query_end)))
        group_key_tiles = T.ceildiv(group_key_end, 128)
        weights_ub = T.alloc.ub((lane_rows, G), W_TYPE)
        score_tile_ub = T.alloc.ub((lane_rows, 128), "int32")
        qk_reg = T.alloc.reg((128,), "float32")
        weight_reg = T.alloc.reg((128,), "float32")
        acc_reg = T.alloc.reg((128,), "float32")
        key_reg = T.alloc.reg((128,), "int32")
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
                offsets=(lane * lane_rows * G, k_start),
                shape=(row_count * G, k_count),
                dtype="float32",
            )
            for row in T.serial(row_count):
                with T.vf(vf_id="MulWeightAndReduceSum", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.vlds(acc_reg, cube_score)
                    for head in T.serial(G, unroll=1):
                        T.vinst.vlds(qk_reg, cube_score)
                        T.vinst.vlds(weight_reg, weights_ub)
                        T.vinst.vplaceholder(
                            weight_reg,
                            weights_ub,
                            source_op="LightningIndexer",
                            source_api="Gather/LoadDistBRC_B32",
                            reason="gather-broadcast load distribution is absent from vfsimulator isa.json",
                        )
                        T.vinst.vmaxs(qk_reg, qk_reg, scalar=0.0)
                        T.vinst.vmul(qk_reg, qk_reg, weight_reg)
                        T.vinst.vadd(acc_reg, acc_reg, qk_reg)
                    T.vinst.vcvt_f32_to_s32(key_reg, acc_reg)
                    T.vinst.vplaceholder(
                        key_reg,
                        acc_reg,
                        source_op="LightningIndexer",
                        source_api="ScoreToSortableUint32",
                        reason="sign-bit transform needs compare-lt, xor and deinterleave operations unavailable in vfsimulator",
                    )
                    T.vinst.vsts(score_tile_ub, key_reg)
            # ProcessVec1 always writes one complete 128-score base block,
            # including the aligned tail of the final K tile.
            T.copy(
                score_tile_ub[0:row_count, 0:128],
                ScoreWorkspace[b, row_start:row_end, k_start:k_start + 128],
            )

        ready_token = b * QUERY_GROUPS_PER_BATCH + qg
        workspace_ready_pipe.push(token=ready_token)

    # ProcessTopK loops over curAivS1ProcNum in CANN.  One TileSim subtask per
    # real query row preserves that loop multiplicity while core_mapping keeps
    # the rows on the same two physical AIV lanes.
    with T.task("li_vector_topk", grid=(B, Q_SEQ), core_type="AIV") as (b, row):
        qg = row // S1_BASE
        row_in_group = row % S1_BASE
        lane = row_in_group // lane_rows
        row_start = row
        row_end = row + 1
        row_count = 1
        group_key_end = T.min(K_SEQ, T.max(0, K_SEQ - CAUSAL * (Q_SEQ - row_end)))
        score_trunk_ub = T.alloc.ub((1, TRUNK_LEN), "int32")
        indices_ub = T.alloc.ub((1, SPARSE_ALIGN), "int32")
        values_ub = T.alloc.ub((1, SPARSE_ALIGN), Q_TYPE)
        acc_reg = T.alloc.reg((128,), "float32")
        key_reg = T.alloc.reg((128,), "int32")
        ready_token = b * QUERY_GROUPS_PER_BATCH + qg
        workspace_ready_pipe.pop(
            token=ready_token,
            consumer=row_in_group,
        )

        # Radix topK scans one 8K/4K/2K trunk at a time and merges later trunks.
        # Causal mode derives validS2Len separately for every query row.
        if group_key_end >= SPARSE_COUNT:
            large_multi = LARGE_K * (group_key_end > SPARSE_ALIGN)
            large_single = LARGE_K * (group_key_end <= SPARSE_ALIGN)
            if LARGE_K and group_key_end > SPARSE_ALIGN:
                T.copy(ScoreWorkspace[b, row_start:row_end, 0:SPARSE_ALIGN], score_trunk_ub[0:row_count, 0:SPARSE_ALIGN])
                with T.vf(vf_id="LargeKInitialIndices", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.vlds(key_reg, score_trunk_ub)
                    T.vinst.vadds(key_reg, key_reg, scalar=0)
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="LightningIndexer", source_api="ArangeInitialTopKIndices", reason="large-K initial arange and unaligned store are unavailable in vfsimulator")
                    T.vinst.vsts(indices_ub, key_reg)
            topk_loops = large_single + large_multi * T.ceildiv(group_key_end - SPARSE_ALIGN, TRUNK_LEN) + (1 - LARGE_K) * T.ceildiv(group_key_end, TRUNK_LEN)
            topk_span = TRUNK_LEN + large_single * (SPARSE_ALIGN - TRUNK_LEN)
            for topk_loop in T.serial(topk_loops):
                trunk_start = large_multi * SPARSE_ALIGN + topk_loop * TRUNK_LEN
                trunk_end = T.min(trunk_start + topk_span, group_key_end)
                T.copy(ScoreWorkspace[b, row_start:row_end, trunk_start:trunk_end], score_trunk_ub[0:row_count, 0:trunk_end - trunk_start])
                with T.vf(vf_id="HistogramsFirstVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.vlds(key_reg, score_trunk_ub)
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="VSHRS", source_api="HistogramsFirstVFImpl", reason="radix proxy has no explicit shift amount")
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="LightningIndexer", source_api="HistogramsFirstVFImpl", reason="histogram micro-API is unavailable in vfsimulator")
                    T.vinst.vsts(score_trunk_ub, key_reg)
                with T.vf(vf_id="FindFirstTargetBinVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.vlds(key_reg, score_trunk_ub)
                    T.vinst.vcadd(key_reg, key_reg)
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="LightningIndexer", source_api="FindFirstTargetBinVFImpl", reason="bin gather and scalar prefix selection are unavailable in vfsimulator")
                    T.vinst.vsts(score_trunk_ub, key_reg)
                with T.vf(vf_id="HistogramsSecondVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.vlds(key_reg, score_trunk_ub)
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="VSHRS", source_api="HistogramsSecondVFImpl", reason="radix proxy has no explicit shift amount")
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="LightningIndexer", source_api="HistogramsSecondVFImpl", reason="histogram micro-API is unavailable in vfsimulator")
                    T.vinst.vsts(score_trunk_ub, key_reg)
                with T.vf(vf_id="FindSecondTargetBinVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.vlds(key_reg, score_trunk_ub)
                    T.vinst.vcadd(key_reg, key_reg)
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="LightningIndexer", source_api="FindSecondTargetBinVFImpl", reason="bin gather and scalar prefix selection are unavailable in vfsimulator")
                    T.vinst.vsts(score_trunk_ub, key_reg)
                with T.vf(vf_id="HistogramsThirdVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.vlds(key_reg, score_trunk_ub)
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="VSHRS", source_api="HistogramsThirdVFImpl", reason="radix proxy has no explicit shift amount")
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="LightningIndexer", source_api="HistogramsThirdVFImpl", reason="histogram micro-API is unavailable in vfsimulator")
                    T.vinst.vsts(score_trunk_ub, key_reg)
                with T.vf(vf_id="FindThirdTargetBinVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.vlds(key_reg, score_trunk_ub)
                    T.vinst.vcadd(key_reg, key_reg)
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="LightningIndexer", source_api="FindThirdTargetBinVFImpl", reason="bin gather and scalar prefix selection are unavailable in vfsimulator")
                    T.vinst.vsts(score_trunk_ub, key_reg)
                with T.vf(vf_id="HistogramsLastVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.vlds(key_reg, score_trunk_ub)
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="VSHRS", source_api="HistogramsLastVFImpl", reason="radix proxy has no explicit shift amount")
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="LightningIndexer", source_api="HistogramsLastVFImpl", reason="histogram micro-API is unavailable in vfsimulator")
                    T.vinst.vsts(score_trunk_ub, key_reg)
                with T.vf(vf_id="FindKthVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.vlds(key_reg, score_trunk_ub)
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="VSHLS", source_api="FindKthVFImpl", reason="radix proxy has no explicit shift amount")
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="LightningIndexer", source_api="FindKthVFImpl", reason="scalar kth extraction is unavailable in vfsimulator")
                    T.vinst.vsts(score_trunk_ub, key_reg)
                with T.vf(vf_id="FindIdxGTOutputVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.vlds(key_reg, score_trunk_ub)
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="VSHRS", source_api="FindIdxGTOutputVFImpl", reason="radix proxy has no explicit shift amount")
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="LightningIndexer", source_api="FindIdxGTOutputVFImpl", reason="compare-gt, arange and unaligned store are unavailable in vfsimulator")
                    T.vinst.vsts(indices_ub, key_reg)
                with T.vf(vf_id="FindIdxEQOutputVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                    T.vinst.vlds(key_reg, score_trunk_ub)
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="VCMP_EQ", source_api="FindIdxEQOutputVFImpl", reason="radix proxy has no kth scalar threshold or predicate compaction chain")
                    T.vinst.vplaceholder(key_reg, key_reg, source_op="LightningIndexer", source_api="FindIdxEQOutputVFImpl", reason="masked equal-index compaction and unaligned store are unavailable in vfsimulator")
                    T.vinst.vsts(indices_ub, key_reg)
                if large_multi or topk_loop > 0:
                    with T.vf(vf_id="FindRealIndexVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                        T.vinst.vlds(key_reg, indices_ub)
                        T.vinst.vadds(key_reg, key_reg, scalar=trunk_start)
                        T.vinst.vplaceholder(key_reg, key_reg, source_op="LightningIndexer", source_api="FindRealIndexVFImpl", reason="multi-trunk real-index gather is unavailable in vfsimulator")
                        T.vinst.vsts(indices_ub, key_reg)
        else:
            if RETURN_VALUES:
                T.copy(ScoreWorkspace[b, row_start:row_end, 0:group_key_end], score_trunk_ub[0:row_count, 0:group_key_end])
            with T.vf(vf_id="NoRadixSequentialIndices", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                T.vinst.vdup(key_reg, scalar=0)
                T.vinst.vadds(key_reg, key_reg, scalar=0)
                T.vinst.vplaceholder(key_reg, key_reg, source_op="LightningIndexer", source_api="CreateSequentialIndicesAndPad", reason="arange and unaligned index store are unavailable in vfsimulator")
                T.vinst.vsts(indices_ub, key_reg)

        T.copy(indices_ub[0:row_count, 0:SPARSE_COUNT], SparseIndices[b, row_start:row_end, 0:1, 0:SPARSE_COUNT])
        if RETURN_VALUES:
            with T.vf(vf_id="FindValueOutputVFImpl", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                T.vinst.vlds(key_reg, score_trunk_ub)
                T.vinst.vplaceholder(key_reg, key_reg, source_op="VSHRS", source_api="FindValueOutputVFImpl", reason="radix proxy has no explicit shift amount")
                T.vinst.vplaceholder(key_reg, key_reg, source_op="LightningIndexer", source_api="FindValueOutputVFImpl", reason="selected-value gather is unavailable in vfsimulator")
                T.vinst.vsts(score_trunk_ub, key_reg)
            with T.vf(vf_id="UIntToFloatReturnValue", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                T.vinst.vlds(key_reg, score_trunk_ub)
                T.vinst.vcvt_s32_to_f32(acc_reg, key_reg)
                T.vinst.vplaceholder(acc_reg, key_reg, source_op="LightningIndexer", source_api="UIntToFloatReturnValue", reason="sortable-key inverse plus FP16/BF16 conversion is not one supported vfsimulator instruction")
                T.vinst.vsts(values_ub, acc_reg)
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
        indices_ub = T.alloc.ub((lane_rows, SPARSE_ALIGN), "int32")
        values_ub = T.alloc.ub((lane_rows, SPARSE_ALIGN), Q_TYPE)
        index_reg = T.alloc.reg((128,), "int32")
        value_reg = T.alloc.reg((128,), "float32")
        T.copy(ActualSeqK[b:b + 1], seq_ub[0:1])
        with T.vf(vf_id="InitInvalidIndices", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
            T.vinst.vlds(index_reg, seq_ub)
            T.vinst.vdup(index_reg, index_reg)
            T.vinst.vplaceholder(index_reg, index_reg, source_op="LightningIndexer", source_api="InitGlobalMemory<int32_t>(-1)", reason="global fill and scalar broadcast are unavailable in vfsimulator")
            T.vinst.vsts(indices_ub, index_reg)
        T.copy(indices_ub[0:row_count, 0:SPARSE_COUNT], SparseIndices[b, row_start:row_end, 0:1, 0:SPARSE_COUNT])
        if RETURN_VALUES:
            with T.vf(vf_id="InitInvalidValues", has_barrier=True, vfsim_out_dir="output/vfsimulator/lightning_indexer"):
                T.vinst.vlds(value_reg, seq_ub)
                T.vinst.vdup(value_reg, value_reg)
                T.vinst.vplaceholder(value_reg, value_reg, source_op="LightningIndexer", source_api="InitGlobalMemory<float>(-inf)", reason="global fill and dtype-specific negative infinity are unavailable in vfsimulator")
                T.vinst.vsts(values_ub, value_reg)
            T.copy(values_ub[0:row_count, 0:SPARSE_COUNT], SparseValues[b, row_start:row_end, 0:1, 0:SPARSE_COUNT])
