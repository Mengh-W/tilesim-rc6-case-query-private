"""Atlas A3 arch22 QuantLightningIndexer engineering DSL.

The modeled branch follows the source base-block ``SplitCore`` partition. AIV0
prepares ``weights * qScale``; AIC performs QK and weighted reduction; both AIV
lanes consume one half of the query rows and maintain TopK state across
2048-token S2 blocks. Two-fragment query groups finish through ``ProcessLD``.
"""
from __future__ import annotations

from core.frontend.dsl import T


(
    B,
    Q_SEQ,
    K_SEQ,
    Q_HEADS,
    SPARSE_COUNT,
    S1_BASE,
    QUERY_GROUPS_PER_BATCH,
    KEY_TILES,
    FRAGMENTS_PER_GROUP,
    TILES_PER_FRAGMENT,
    LD_ENABLED,
    MAX_BLOCKS,
    BLOCK_SIZE,
    PIPE_CAP,
    CAUSAL,
    M_BASE,
    S2_BASE,
    HEAD_DIM,
    L0_M,
    L0_N,
    BASE_TOPK,
    BLOCK_CUBE,
    SORT_FULL_MERGE_STAGES,
    SORT_FINAL_QUEUES,
    SORT_NEEDS_COPY,
    SORT_STAGE0_ENABLED,
    SORT_STAGE1_ENABLED,
    SORT_STAGE0_REPEAT,
    SORT_STAGE1_REPEAT,
    SORT_STAGE0_LENGTH,
    SORT_STAGE1_LENGTH,
) = T.define_symbol(31)


@T.prim_func
def quant_lightning_indexer(
    Query: T.Tensor((B, Q_SEQ, Q_HEADS, HEAD_DIM), "int8"),
    Key: T.Tensor((B, K_SEQ, 1, HEAD_DIM), "int8"),
    Weights: T.Tensor((B, Q_SEQ, Q_HEADS), "float16"),
    QueryScale: T.Tensor((B, Q_SEQ, Q_HEADS), "float16"),
    KeyScale: T.Tensor((B, K_SEQ, 1), "float16"),
    ActualSeqQ: T.Tensor((B,), "int32"),
    ActualSeqK: T.Tensor((B,), "int32"),
    BlockTable: T.Tensor((B, MAX_BLOCKS), "int32"),
    Metadata: T.Tensor((1024,), "int32"),
    SparseIndices: T.Tensor((B, Q_SEQ, 1, SPARSE_COUNT), "int32"),
):
    # Both source workspaces are double-buffered.  The pipe markers replace the
    # CrossCoreSetFlag/CrossCoreWaitFlag handshakes, while all data movement is
    # still emitted explicitly below.
    weight_pipe = T.QueuePipe(
        "qli_weight_workspace",
        shape=(M_BASE, BLOCK_CUBE),
        dtype="float16",
        mem_loc="GM",
        capacity=PIPE_CAP, fixed_slots=True,
        bind="same_cv_group",
    )
    # Query and scaled weights stay in L1 for all S2 tiles of this fragment.
    if TILES_PER_FRAGMENT == 1:
        query_l1_pipe = T.QueuePipe(shape=(M_BASE, HEAD_DIM), dtype="int8", mem_loc="L1", capacity=1)
        weight_l1_pipe = T.QueuePipe(shape=(M_BASE, BLOCK_CUBE), dtype="float16", mem_loc="L1", capacity=1)
    else:
        query_l1_pipe = T.BroadcastPipe(shape=(M_BASE, HEAD_DIM), dtype="int8", mem_loc="L1",
                                        capacity=1, fanout=TILES_PER_FRAGMENT)
        weight_l1_pipe = T.BroadcastPipe(shape=(M_BASE, BLOCK_CUBE), dtype="float16", mem_loc="L1",
                                         capacity=1, fanout=TILES_PER_FRAGMENT)
    score_pipe = T.BroadcastPipe(
        "qli_mm1_workspace",
        shape=(S1_BASE, S2_BASE),
        dtype="float32",
        mem_loc="GM",
        capacity=2, fixed_slots=True, ordered_tokens=True,
        fanout=2,
        bind="same_cv_group",
    )
    # ProcessVec1 retains a sorted proposal list for each real query row in its lane.
    proposal_pipe = T.QueuePipe(shape=(T.ceildiv(S1_BASE, 2), 2 * BASE_TOPK),
                                dtype="float32", mem_loc="UB", capacity=2)
    partial_topk_pipe = T.QueuePipe(
        "qli_partial_topk_workspace",
        shape=(S1_BASE, 2 * BASE_TOPK),
        dtype="float32",
        mem_loc="GM",
        capacity=B * QUERY_GROUPS_PER_BATCH * 2 * FRAGMENTS_PER_GROUP,
        bind="global", fixed_slots=True,
    )

    # ProcessVec0: only AIV lane 0 executes this stage in arch22.
    with T.task(
        "qli_vec0_weight", grid=(B, QUERY_GROUPS_PER_BATCH, FRAGMENTS_PER_GROUP), core_type="AIV"
    ) as (b, qg, fragment):
        q_start = qg * S1_BASE
        q_end = T.min(q_start + S1_BASE, Q_SEQ)
        q_count = q_end - q_start
        element_count = q_count * Q_HEADS
        group_token = b * QUERY_GROUPS_PER_BATCH + qg
        fragment_token = group_token * FRAGMENTS_PER_GROUP + fragment

        weights_ub = T.compute.data_copy_pad(
            Weights[b, q_start:q_end, 0:Q_HEADS],
            overload="ext_params",
            block_count=1,
            block_len=M_BASE * 2,
            shape=(S1_BASE, Q_HEADS),
            dtype="float16",
            mem_loc="UB",
            pipeline_role="vec0_weights_gm_to_ub",
        )
        qscale_ub = T.compute.data_copy_pad(
            QueryScale[b, q_start:q_end, 0:Q_HEADS],
            overload="ext_params",
            block_count=1,
            block_len=M_BASE * 2,
            shape=(S1_BASE, Q_HEADS),
            dtype="float16",
            mem_loc="UB",
            pipeline_role="vec0_qscale_gm_to_ub",
        )
        scaled_weight = T.compute.mul(
            weights_ub,
            qscale_ub,
            shape=(S1_BASE, Q_HEADS),
        )
        broadcast_weight = T.compute.brcb(
            scaled_weight,
            repeat_time=M_BASE // 8,
            dst_block_stride=1,
            dst_repeat_stride=8,
            shape=(M_BASE, BLOCK_CUBE),
            dtype="float16",
        )
        T.compute.data_copy_pad(
            broadcast_weight, dst=weight_pipe[0:M_BASE, 0:BLOCK_CUBE],
            overload="params",
            block_count=1,
            block_len=M_BASE * BLOCK_CUBE * 2,
            pipeline_role="vec0_weight_ub_to_workspace",
        )
        # SplitCore assigns one fragment per modeled CV group; its first local iteration is zero.
        weight_pipe.push(token=fragment_token, slot=0)

    # ComputeMm1 loads Q and scaled weights once on the first S2 iteration.
    with T.task(
        "qli_cube_load_inputs", grid=(B, QUERY_GROUPS_PER_BATCH, FRAGMENTS_PER_GROUP), core_type="AIC"
    ) as (b, qg, fragment):
        q_start = qg * S1_BASE
        q_end = T.min(q_start + S1_BASE, Q_SEQ)
        group_token = b * QUERY_GROUPS_PER_BATCH + qg
        fragment_token = group_token * FRAGMENTS_PER_GROUP + fragment

        weight_pipe.pop(token=fragment_token)
        T.compute.data_copy(
            Query[b, q_start:q_end, 0:Q_HEADS, 0:HEAD_DIM],
            overload="nd2nz",
            nd_num=1,
            n_value=M_BASE,
            d_value=HEAD_DIM,
            src_d_value=HEAD_DIM,
            dst_nz_n_stride=1,
            dst=query_l1_pipe[0:M_BASE, 0:HEAD_DIM],
            pipeline_role="cube_query_nd2nz",
        )
        T.compute.data_copy(
            weight_pipe[0:M_BASE, 0:BLOCK_CUBE],
            overload="params",
            count=M_BASE * BLOCK_CUBE,
            dst=weight_l1_pipe[0:M_BASE, 0:BLOCK_CUBE],
            pipeline_role="cube_weight_workspace_to_l1",
        )

        query_l1_pipe.push(token=fragment_token)
        weight_l1_pipe.push(token=fragment_token)

    with T.task(
        "qli_cube_mm1", grid=(B, QUERY_GROUPS_PER_BATCH, FRAGMENTS_PER_GROUP, TILES_PER_FRAGMENT), core_type="AIC"
    ) as (b, qg, fragment, local_kt):
        q_start = qg * S1_BASE
        m_count = T.min(S1_BASE, Q_SEQ - q_start) * Q_HEADS
        fragment_token = (b * QUERY_GROUPS_PER_BATCH + qg) * FRAGMENTS_PER_GROUP + fragment
        if TILES_PER_FRAGMENT == 1:
            query_l1_pipe.pop(token=fragment_token)
            weight_l1_pipe.pop(token=fragment_token)
        else:
            query_l1_pipe.pop(token=fragment_token, consumer=local_kt)
            weight_l1_pipe.pop(token=fragment_token, consumer=local_kt)
        q_l0a = T.alloc.l0a((L0_M, HEAD_DIM), "int8")
        k_l0b = T.alloc.l0b((L0_N, HEAD_DIM), "int8")
        qk_l0c = T.alloc.l0c((L0_M, L0_N), "int32")
        w_l0a = T.alloc.l0a((BLOCK_CUBE, Q_HEADS), "float16")
        s_l0b = T.alloc.l0b((Q_HEADS, L0_N), "float16")
        result_l0c = T.alloc.l0c((BLOCK_CUBE, L0_N), "float32")

        kt = fragment * TILES_PER_FRAGMENT + local_kt
        k_start = kt * S2_BASE
        k_end = T.min(k_start + S2_BASE, K_SEQ)
        k_count = k_end - k_start
        key_l1 = T.compute.data_copy(
            Key[b, k_start:k_end, 0:1, 0:HEAD_DIM],
            overload="nd2nz",
            nd_num=1,
            n_value=S2_BASE,
            d_value=HEAD_DIM,
            src_d_value=HEAD_DIM,
            dst_nz_n_stride=1,
            shape=(S2_BASE, HEAD_DIM),
            dtype="int8",
            mem_loc="L1",
            pipeline_role="cube_key_nd2nz",
        )
        n_blocks = T.ceildiv(k_count, L0_N)
        m_blocks = M_BASE // L0_M

        for nb in T.serial(n_blocks):
            n_start = nb * L0_N
            n_end = T.min(n_start + L0_N, k_count)
            n_count = n_end - n_start
            # LoadData2D for key is not modeled yet; this generic L1->L0B
            # copy is the explicit, documented substitute.
            T.copy(
                key_l1[n_start:n_end, 0:HEAD_DIM],
                k_l0b[0:L0_N, 0:HEAD_DIM],
                pipeline_role="substitute_load_data_2d_key",
            )

            for mb in T.serial(m_blocks):
                m_start = mb * L0_M
                m_end = T.min(m_start + L0_M, m_count)
                q_l0a_block = T.compute.load_data(
                    query_l1_pipe[m_start:m_end, 0:HEAD_DIM],
                    overload="3d_v2",
                    repeat_time=1,
                    is_set_fmatrix=True,
                    l1_h=8,
                    l1_w=BLOCK_CUBE,
                    pad_list=[0, 0, 0, 255],
                    shape=(L0_M, HEAD_DIM),
                    dtype="int8",
                    mem_loc="L0A",
                    pipeline_role="cube_query_load3d",
                )
                T.compute.gemm(
                    q_l0a_block,
                    k_l0b,
                    qk_l0c,
                    transpose_b=True,
                    init=True,
                )
                qk_half = T.compute.fixpipe(
                    qk_l0c,
                    format="NZ",
                    n_size=L0_N,
                    m_size=L0_M,
                    src_stride=L0_M,
                    dst_stride=L0_M,
                    en_relu=True,
                    quant_pre="DEQF16",
                    deq_scalar=981467136,
                    shape=(L0_M, L0_N),
                    dtype="float16",
                    mem_loc="L1",
                    pipeline_role="cube_qk_fixpipe_to_l1",
                )

                # The source runs one 16xN weighted MMAD for every query row
                # covered by this 128-row QK block.
                rows_in_m_block = 2
                for qr_local in T.serial(rows_in_m_block):
                    q_row = mb * 2 + qr_local
                    T.copy(
                        weight_l1_pipe[q_row * Q_HEADS:(q_row + 1) * Q_HEADS, 0:BLOCK_CUBE],
                        w_l0a[0:BLOCK_CUBE, 0:Q_HEADS],
                        pipeline_role="substitute_load_data_2d_weight",
                    )
                    score_l0b = T.compute.load_data(
                        qk_half[qr_local * Q_HEADS:(qr_local + 1) * Q_HEADS, 0:n_count],
                        overload="3d_v2",
                        repeat_time=1,
                        is_set_fmatrix=True,
                        l1_h=8,
                        l1_w=BLOCK_CUBE,
                        pad_list=[0, 0, 0, 255],
                        shape=(Q_HEADS, L0_N),
                        dtype="float16",
                        mem_loc="L0B",
                        pipeline_role="cube_score_load3d",
                    )
                    T.compute.gemm(
                        w_l0a,
                        score_l0b,
                        result_l0c,
                        init=True,
                    )
                    T.compute.fixpipe(
                        result_l0c,
                        format="ROW_MAJOR",
                        n_size=L0_N,
                        m_size=1,
                        src_stride=BLOCK_CUBE,
                        dst_stride=S2_BASE,
                        nd_num=1,
                        src_nd_stride=BLOCK_CUBE,
                        dst_nd_stride=S2_BASE,
                        quant_pre="NoQuant",
                        dst=score_pipe[q_row:q_row + 1, n_start:n_end],
                        pipeline_role="cube_mm1_fixpipe_to_workspace",
                    )

        score_pipe.push(token=fragment_token * TILES_PER_FRAGMENT + local_kt, slot=local_kt % 2)

    # ProcessVec1: the two AIV lanes own the upper/lower half of S1_BASE.
    with T.task(
        "qli_vec1_topk", grid=(B, QUERY_GROUPS_PER_BATCH, 2, FRAGMENTS_PER_GROUP, TILES_PER_FRAGMENT), core_type="AIV"
    ) as (b, qg, lane, fragment, local_kt):
        q_start = qg * S1_BASE
        q_end = T.min(q_start + S1_BASE, Q_SEQ)
        q_count = q_end - q_start
        lane_rows = T.ceildiv(S1_BASE, 2)
        row_start = lane * lane_rows
        row_end = T.min(row_start + lane_rows, q_count)
        rows = row_end - row_start
        group_token = b * QUERY_GROUPS_PER_BATCH + qg
        fragment_token = group_token * FRAGMENTS_PER_GROUP + fragment

        state_token = (fragment_token * 2 + lane) * TILES_PER_FRAGMENT + local_kt
        if local_kt > 0:
            proposal_pipe.pop(token=T.max(0, state_token - 1))
        else:
            initial_proposals = T.compute.duplicate(
                -1.0, count=lane_rows * 2 * BASE_TOPK,
                shape=(lane_rows, 2 * BASE_TOPK), dtype="float32", mem_loc="UB",
            )
        kt = fragment * TILES_PER_FRAGMENT + local_kt
        k_start = kt * S2_BASE
        k_end = T.min(k_start + S2_BASE, K_SEQ)
        tile_k_count = k_end - k_start
        score_pipe.pop(token=fragment_token * TILES_PER_FRAGMENT + local_kt, consumer=lane)

        for row in T.serial(rows):
            # sparse_mode=3 is the lower-triangular branch.  The source
            # computes the valid sequence end independently for every
            # query row, while MM1 still materializes the complete S2
            # base block.  All supported comparison cases keep every row
            # in the same S2 tile domain, so this count is positive here.
            query_row = q_start + row_start + row
            row_valid_k = T.min(K_SEQ, K_SEQ - CAUSAL * (Q_SEQ - query_row - 1))
            k_count = T.min(tile_k_count, row_valid_k - k_start)
            score_ub = T.compute.data_copy_pad(
                score_pipe[row_start + row:row_start + row + 1, 0:k_count],
                overload="ext_params",
                block_count=1,
                shape=(1, k_count),
                dtype="float32",
                mem_loc="UB",
                pipeline_role="vec1_score_workspace_to_ub",
            )
            key_scale_half = T.compute.data_copy_pad(
                KeyScale[b, k_start:k_start + k_count, 0:1],
                overload="ext_params",
                block_count=1,
                shape=(1, k_count),
                dtype="float16",
                mem_loc="UB",
                pipeline_role="vec1_key_scale_gm_to_ub",
            )
            key_scale = T.compute.cast(
                key_scale_half,
                shape=(1, k_count),
                dtype="float32",
            )
            scaled_score = T.compute.mul(
                score_ub,
                key_scale,
                shape=(1, k_count),
            )

            # INT32 Duplicate/Adds and ArithProgression still reuse FP32
            # operations. Sort32 and MrgSort follow the arch22 proposal
            # sorting structure; ExtractIndex uses the dav_c220 GatherMask.
            padded_score = T.compute.duplicate(
                -3.4e38,
                count=S2_BASE,
                shape=(1, S2_BASE),
                dtype="float32",
                mem_loc="UB",
            )
            sortable_score = T.compute.adds(
                scaled_score,
                scalar=0.0,
                shape=(1, k_count),
            )
            index_seed = T.compute.duplicate(
                -1.0,
                count=S2_BASE,
                shape=(1, S2_BASE),
                dtype="float32",
                mem_loc="UB",
            )
            index_sequence = T.compute.adds(
                index_seed,
                scalar=k_start,
                shape=(1, k_count),
            )
            sorted_proposals = T.compute.sort32(
                sortable_score,
                index_sequence,
                repeat_time=S2_BASE // 32,
                shape=(1, 2 * S2_BASE),
                dtype="float32",
            )

            # SortAll repeatedly merges four ordered proposal queues. Each
            # full stage divides the queue count by four; the final stage
            # consumes two, three, or four queues according to valid_bit.
            for _ in T.serial(SORT_STAGE0_ENABLED):
                sorted_proposals = T.compute.mrg_sort(
                    sorted_proposals,
                    sorted_proposals,
                    sorted_proposals,
                    sorted_proposals,
                    element_lengths=(
                        SORT_STAGE0_LENGTH,
                        SORT_STAGE0_LENGTH,
                        SORT_STAGE0_LENGTH,
                        SORT_STAGE0_LENGTH,
                    ),
                    repeat_times=SORT_STAGE0_REPEAT,
                    valid_bit=15,
                    shape=(1, 2 * S2_BASE),
                    dtype="float32",
                )
            for _ in T.serial(SORT_STAGE1_ENABLED):
                sorted_proposals = T.compute.mrg_sort(
                    sorted_proposals,
                    sorted_proposals,
                    sorted_proposals,
                    sorted_proposals,
                    element_lengths=(
                        SORT_STAGE1_LENGTH,
                        SORT_STAGE1_LENGTH,
                        SORT_STAGE1_LENGTH,
                        SORT_STAGE1_LENGTH,
                    ),
                    repeat_times=SORT_STAGE1_REPEAT,
                    valid_bit=15,
                    shape=(1, 2 * S2_BASE),
                    dtype="float32",
                )
            final_element_count = 32 * (4 ** SORT_FULL_MERGE_STAGES)
            sorted_proposals = T.compute.mrg_sort(
                sorted_proposals,
                sorted_proposals,
                sorted_proposals,
                sorted_proposals,
                element_lengths=(
                    final_element_count,
                    final_element_count,
                    final_element_count,
                    final_element_count,
                ),
                repeat_times=1,
                valid_bit=(1 << SORT_FINAL_QUEUES) - 1,
                shape=(1, 2 * S2_BASE),
                dtype="float32",
            )
            for _ in T.serial(SORT_NEEDS_COPY):
                sorted_proposals = T.compute.data_copy_ub2ub(
                    sorted_proposals,
                    block_count=1,
                    block_len=S2_BASE // 4,
                    shape=(1, 2 * S2_BASE),
                    dtype="float32",
                )

            if local_kt == 0:
                merged_proposals = T.compute.mrg_sort(
                    initial_proposals[row:row + 1, 0:2 * BASE_TOPK],
                    sorted_proposals,
                    sorted_proposals,
                    sorted_proposals,
                    element_lengths=(BASE_TOPK, S2_BASE, 0, 0),
                    repeat_times=1,
                    valid_bit=3,
                    shape=(1, 2 * (BASE_TOPK + S2_BASE)),
                    dtype="float32",
                )
            else:
                merged_proposals = T.compute.mrg_sort(
                    proposal_pipe[row:row + 1, 0:2 * BASE_TOPK],
                    sorted_proposals,
                    sorted_proposals,
                    sorted_proposals,
                    element_lengths=(BASE_TOPK, S2_BASE, 0, 0),
                    repeat_times=1,
                    valid_bit=3,
                    shape=(1, 2 * (BASE_TOPK + S2_BASE)),
                    dtype="float32",
                )
            T.compute.data_copy(
                merged_proposals[0:1, 0:2 * BASE_TOPK],
                dst=proposal_pipe[row:row + 1, 0:2 * BASE_TOPK],
                overload="params", block_count=1, block_len=BASE_TOPK // 4,
            )

        if local_kt + 1 < TILES_PER_FRAGMENT:
            proposal_pipe.push(token=state_token)
        if LD_ENABLED == 1 and local_kt + 1 == TILES_PER_FRAGMENT:
            partial_token = fragment_token * 2 + lane
            for row in T.serial(rows):
                T.compute.data_copy_pad(
                    proposal_pipe[row:row + 1, 0:2 * BASE_TOPK],
                    overload="params",
                    block_count=1,
                    block_len=2 * BASE_TOPK * 4,
                    dst=partial_topk_pipe[row_start + row:row_start + row + 1, 0:2 * BASE_TOPK],
                    pipeline_role="vec1_partial_topk_to_workspace",
                )
            partial_topk_pipe.push(token=partial_token, slot=partial_token)

        if LD_ENABLED == 0 and local_kt + 1 == TILES_PER_FRAGMENT:
            for row in T.serial(rows):
                global_indices = T.compute.gather_mask(
                    proposal_pipe[row:row + 1, 0:2 * BASE_TOPK],
                    src1_pattern=2,
                    reduce_mode=False,
                    mask=0,
                    repeat_times=BASE_TOPK // 32,
                    src0_block_stride=1,
                    src0_repeat_stride=8,
                    src1_repeat_stride=0,
                    shape=(1, BASE_TOPK),
                    dtype="int32",
                    pipeline_role="vec1_extract_index",
                )

                output_row = q_start + row_start + row
                T.copy(
                    global_indices[0:1, 0:SPARSE_COUNT],
                    SparseIndices[b, output_row:output_row + 1, 0:1, 0:SPARSE_COUNT],
                    pipeline_role="substitute_output_data_copy_pad",
                )

    # ProcessDecode/ProcessLD: when SplitCore assigns the two S2 fragments of
    # one query group to different CV groups, the first group merges both
    # partial TopK lists after the kernel-wide synchronization point.
    with T.task(
        "qli_vec1_ld", grid=(B, QUERY_GROUPS_PER_BATCH, 2, LD_ENABLED), core_type="AIV"
    ) as (b, qg, lane, ld):
        q_start = qg * S1_BASE
        q_end = T.min(q_start + S1_BASE, Q_SEQ)
        q_count = q_end - q_start
        lane_rows = T.ceildiv(S1_BASE, 2)
        row_start = lane * lane_rows
        row_end = T.min(row_start + lane_rows, q_count)
        rows = row_end - row_start
        group_token = b * QUERY_GROUPS_PER_BATCH + qg
        T.compute.sync_all(is_aiv_only=True)
        first_fragment = group_token * FRAGMENTS_PER_GROUP
        first_token = first_fragment * 2 + lane
        second_token = (first_fragment + 1) * 2 + lane
        partial_topk_pipe.pop(token=first_token)
        first_partial = partial_topk_pipe[:, :]
        partial_topk_pipe.pop(token=second_token)
        second_partial = partial_topk_pipe[:, :]
        for row in T.serial(rows):
            merged_partial = T.compute.mrg_sort(
                first_partial[row_start + row:row_start + row + 1, 0:2 * BASE_TOPK],
                second_partial[row_start + row:row_start + row + 1, 0:2 * BASE_TOPK],
                second_partial[row_start + row:row_start + row + 1, 0:2 * BASE_TOPK],
                second_partial[row_start + row:row_start + row + 1, 0:2 * BASE_TOPK],
                element_lengths=(BASE_TOPK, BASE_TOPK, 0, 0),
                repeat_times=1,
                valid_bit=3,
                shape=(1, 4 * BASE_TOPK),
                dtype="float32",
                mem_loc="UB",
                pipeline_role="vec1_ld_merge",
            )
            merged_indices = T.compute.gather_mask(
                merged_partial,
                src1_pattern=2,
                reduce_mode=False,
                mask=0,
                repeat_times=BASE_TOPK // 32,
                src0_block_stride=1,
                src0_repeat_stride=8,
                src1_repeat_stride=0,
                shape=(1, BASE_TOPK),
                dtype="int32",
                pipeline_role="vec1_ld_extract_index",
            )
            T.copy(
                merged_indices[0:1, 0:SPARSE_COUNT],
                SparseIndices[b, q_start + row_start + row:q_start + row_start + row + 1, 0:1, 0:SPARSE_COUNT],
                pipeline_role="substitute_output_data_copy_pad",
            )


__all__ = ["quant_lightning_indexer"]
