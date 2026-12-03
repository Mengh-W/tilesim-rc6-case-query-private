# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Ascend 950 KvQuantSparseAttnSharedkv structural DSL."""
from core.frontend.dsl import T


(
    Q_ITEMS,
    N1,
    G_PARTS,
    G_TILE,
    D_Q,
    D_PACK,
    D_KV,
    ORI_BLOCK_NUM,
    ORI_BLOCK_SIZE,
    CMP_BLOCK_NUM,
    CMP_BLOCK_SIZE,
    ORI_MAX_BLOCKS,
    CMP_MAX_BLOCKS,
    SPARSE_COUNT,
    ORI_TOKENS,
    CMP_TOKENS,
    ORI_TILES,
    CMP_TILES,
    TOTAL_TILES,
    HAS_CMP,
    HAS_SPARSE,
    SPLIT_G,
    IS_VECTOR_ADDR,
    SINGLE_TILE,
    MULTI_TILE,
    MIDDLE_TILES,
    S1_BASE,
    S2_BASE,
    SM_SCALE,
    KV_TYPE,
    CV_GROUPS,
) = T.define_symbol(31)


@T.prim_func
def kv_quant_sparse_attn_sharedkv(
    query: T.Tensor((Q_ITEMS, N1, D_Q), "bfloat16"),
    ori_kv: T.Tensor((ORI_BLOCK_NUM, ORI_BLOCK_SIZE, 1, D_PACK), KV_TYPE),
    cmp_kv: T.Tensor((CMP_BLOCK_NUM, CMP_BLOCK_SIZE, 1, D_PACK), KV_TYPE),
    cmp_sparse_indices: T.Tensor((Q_ITEMS, 1, SPARSE_COUNT), "int32"),
    ori_block_table: T.Tensor((1, ORI_MAX_BLOCKS), "int32"),
    cmp_block_table: T.Tensor((1, CMP_MAX_BLOCKS), "int32"),
    sinks: T.Tensor((N1,), "float32"),
    metadata: T.Tensor((1024,), "int32"),
    attention_out: T.Tensor((Q_ITEMS, N1, D_Q), "bfloat16"),
):
    workspace_groups = CV_GROUPS // G_PARTS
    # Metadata assigns query ranges to cores. Within a query, vec0 visits S2 in order.
    one_query_per_group = Q_ITEMS <= workspace_groups
    # v0Res has one NZ tile per stage. Split-G peers read the same GM tile.
    if G_PARTS == 1:
        kv_workspace = T.QueuePipe(
            "kvqsa_v0_workspace", shape=(D_KV // 16, S2_BASE, 16), dtype="bfloat16",
            mem_loc="GM", capacity=3, producers=2, bind="same_cv_group", fixed_slots=True,
            ordered_tokens=one_query_per_group,
        )
    else:
        kv_workspace = T.BroadcastPipe(
            "kvqsa_v0_workspace", shape=(D_KV // 16, S2_BASE, 16), dtype="bfloat16",
            mem_loc="GM", capacity=3 * workspace_groups, producers=4, fanout=2, bind="global", fixed_slots=True,
            ordered_tokens=one_query_per_group,
        )
    # Each AIC keeps three NZ tiles. LoadQK and both BMMs share each tile.
    kv_l1_pipe = T.BroadcastPipe(
        "kvqsa_l1_kv", shape=(S2_BASE * D_KV,), dtype="bfloat16", mem_loc="L1",
        capacity=3, fanout=2, bind="same_cv_group", fixed_slots=True,
    )
    score_pipe = T.BroadcastPipe(
        "kvqsa_bmm1_ub",
        shape=(G_TILE, S2_BASE),
        dtype="float32",
        mem_loc="UB",
        capacity=2,
        fanout=2,
        bind="same_cv_group",
    )
    probability_pipe = T.QueuePipe(
        "kvqsa_probability_l1",
        shape=(G_TILE, S2_BASE),
        dtype="bfloat16",
        mem_loc="L1",
        capacity=2,
        producers=2,
        bind="same_cv_group",
    )
    partial_out_pipe = T.BroadcastPipe(
        "kvqsa_bmm2_ub",
        shape=(G_TILE, D_Q),
        dtype="float32",
        mem_loc="UB",
        capacity=2,
        fanout=2,
        bind="same_cv_group",
    )
    max_state_pipe = T.QueuePipe(
        "kvqsa_max_state", shape=(T.ceildiv(G_TILE, 2), 1), dtype="float32",
        mem_loc="UB", capacity=2, bind="same_cv_group",
    )
    sum_state_pipe = T.QueuePipe(
        "kvqsa_sum_state", shape=(T.ceildiv(G_TILE, 2), 1), dtype="float32",
        mem_loc="UB", capacity=2, bind="same_cv_group",
    )
    rescale_pipe = T.QueuePipe(
        "kvqsa_rescale", shape=(T.ceildiv(G_TILE, 2), 1), dtype="float32",
        mem_loc="UB", capacity=2, bind="same_cv_group",
    )
    out_state_pipe = T.QueuePipe(
        "kvqsa_out_state", shape=(T.ceildiv(G_TILE, 2), D_Q), dtype="float32",
        mem_loc="UB", capacity=2, bind="same_cv_group",
    )

    # ProcessVec0, SWA window.  Two AIV lanes dequantize disjoint rows.
    with T.task(
        "kvqsa_dequant_ori", grid=(Q_ITEMS, G_PARTS, ORI_TILES, 2), core_type="AIV"
    ) as (q, gp, kb, lane):
        k_start = kb * S2_BASE
        k_count = T.min(S2_BASE, ORI_TOKENS - kb * S2_BASE)
        if G_PARTS == 1:
            # CalProcSize rounds the first AIV's share up to two rows.
            lane_rows = T.ceildiv(T.ceildiv(k_count, 2), 2) * 2
            lane_start = T.min(lane * lane_rows, k_count)
            lane_end = T.min(lane_start + lane_rows, k_count)
        else:
            # Split-G: divide S2 between the AIC pair, then its AIV lanes.
            part_rows = T.min(T.ceildiv(k_count, 2), k_count - gp * T.ceildiv(k_count, 2))
            part_start = gp * T.ceildiv(k_count, 2)
            lane_rows = T.ceildiv(part_rows, 2)
            lane_start = part_start + lane * lane_rows
            lane_end = T.min(lane_start + lane_rows, part_start + part_rows)
        row_count = lane_end - lane_start
        token = q * TOTAL_TILES + kb
        # Split-G peers share one allocation and stage. Four AIV producers
        # write disjoint row ranges consumed by both AICs.
        tile_ordinal = (q // workspace_groups) * TOTAL_TILES + kb
        gm_slot = (q % workspace_groups) * 3 + tile_ordinal % 3
        if row_count > 0:
            packed_ub = T.compute.data_copy_pad(
                ori_kv[0:1, k_start + lane_start:k_start + lane_end, 0:1, 0:D_PACK],
                overload="ext_params", block_count=row_count, block_len=D_PACK,
                shape=(lane_rows, D_PACK), dtype="int8", mem_loc="UB",
                pipeline_role="vec0_ori_pa_gm_to_ub",
            )
            dequant_ub = T.alloc.ub((lane_rows, D_KV), "bfloat16")
            packed_reg = T.alloc.reg((128,), "float16")
            scale_reg = T.alloc.reg((64,), "float32")
            value_reg = T.alloc.reg((64,), "float32")
            output_reg = T.alloc.reg((64,), "float32")
            output_b16_reg = T.alloc.reg((128,), "bfloat16")
            with T.vf(vf_id="AntiquantVFImplFp8D448", source_branch="ori", has_barrier=False):
                for row in T.serial(row_count):
                    for d_block in T.serial(4):
                        T.vinst.vlds(packed_reg, packed_ub)
                        T.vinst.vcvt_f16_to_f32(value_reg, packed_reg)
                        T.vinst.vlds(scale_reg, packed_ub)
                        T.vinst.vmul(output_reg, value_reg, scale_reg)
                        T.vinst.vcvt_f32_to_f16(output_b16_reg, output_reg)
                        T.vinst.vsts(dequant_ub, output_b16_reg)
            aligned_rows = T.ceildiv(k_count, 16) * 16
            # CopyOutKvUb2Gm emits at most 16 rows per feature block.
            # DataCopyPad preserves that DMA geometry and expresses the GM
            # gap in bytes (one NZ bf16 row is 32 B); UB gaps use 32 B blocks.
            for chunk in T.serial(T.ceildiv(row_count, 16)):
                chunk_start = chunk * 16
                chunk_rows = T.min(16, row_count - chunk_start)
                gm_row = lane_start + chunk_start
                T.compute.data_copy_pad(
                    dequant_ub[chunk_start:chunk_start + chunk_rows, 0:D_KV],
                    dst=kv_workspace[0:D_KV // 16, gm_row:gm_row + chunk_rows, 0:16],
                    overload="ext_params", block_count=D_KV // 16, block_len=chunk_rows * 32,
                    src_stride=17 - chunk_rows, dst_stride=(aligned_rows - chunk_rows) * 32,
                    gm_strides=(aligned_rows * 16, 16, 1),
                    pipeline_role="vec0_ori_ub_to_v0_workspace",
                )
        kv_workspace.push(token=token, slot=gm_slot)

    # ProcessVec0, compressed/sparse cache.  Sparse address calculation remains
    # visible as a separate VF before the same packed-KV dequantization stage.
    with T.task(
        "kvqsa_dequant_cmp", grid=(Q_ITEMS, G_PARTS, CMP_TILES, 2), core_type="AIV"
    ) as (q, gp, cb, lane):
        k_start = cb * S2_BASE
        k_count = T.min(S2_BASE, CMP_TOKENS - cb * S2_BASE)
        if G_PARTS == 1:
            # CalProcSize rounds the first AIV's share up to two rows.
            lane_rows = T.ceildiv(T.ceildiv(k_count, 2), 2) * 2
            lane_start = T.min(lane * lane_rows, k_count)
            lane_end = T.min(lane_start + lane_rows, k_count)
        else:
            # Split-G: divide S2 between the AIC pair, then its AIV lanes.
            part_rows = T.min(T.ceildiv(k_count, 2), k_count - gp * T.ceildiv(k_count, 2))
            part_start = gp * T.ceildiv(k_count, 2)
            lane_rows = T.ceildiv(part_rows, 2)
            lane_start = part_start + lane * lane_rows
            lane_end = T.min(lane_start + lane_rows, part_start + part_rows)
        row_count = lane_end - lane_start
        kb = ORI_TILES + cb
        token = q * TOTAL_TILES + kb
        tile_ordinal = (q // workspace_groups) * TOTAL_TILES + kb
        gm_slot = (q % workspace_groups) * 3 + tile_ordinal % 3
        if row_count > 0:
            sparse_ub = T.compute.data_copy_pad(
                cmp_sparse_indices[q:q + 1, 0:1, k_start + lane_start:k_start + lane_end],
                overload="ext_params", block_count=1, block_len=row_count * 4,
                shape=(lane_rows,), dtype="int32", mem_loc="UB",
                pipeline_role="vec0_sparse_indices_gm_to_ub",
            )
            table_ub = T.compute.data_copy_pad(
                cmp_block_table[0:1, 0:CMP_MAX_BLOCKS],
                overload="ext_params", block_count=1, block_len=CMP_MAX_BLOCKS * 4,
                shape=(CMP_MAX_BLOCKS,), dtype="int32", mem_loc="UB",
                pipeline_role="vec0_cmp_block_table_gm_to_ub",
            )
            addr_reg = T.alloc.reg((64,), "int32")
            with T.vf(vf_id="GetKVPhyAddrVFImpl", has_barrier=False):
                T.vinst.vlds(addr_reg, sparse_ub)
                T.vinst.vlds(addr_reg, table_ub)
                T.vinst.vadds(addr_reg, addr_reg, scalar=0)
            packed_ub = T.compute.data_copy_pad(
                cmp_kv[0:1, k_start + lane_start:k_start + lane_end, 0:1, 0:D_PACK],
                overload="ext_params", block_count=row_count, block_len=D_PACK,
                shape=(lane_rows, D_PACK), dtype="int8", mem_loc="UB",
                pipeline_role="vec0_cmp_pa_gather_gm_to_ub",
            )
            dequant_ub = T.alloc.ub((lane_rows, D_KV), "bfloat16")
            packed_reg = T.alloc.reg((128,), "float16")
            scale_reg = T.alloc.reg((64,), "float32")
            value_reg = T.alloc.reg((64,), "float32")
            output_reg = T.alloc.reg((64,), "float32")
            output_b16_reg = T.alloc.reg((128,), "bfloat16")
            with T.vf(vf_id="AntiquantVFImplFp8D448", source_branch="cmp", has_barrier=False):
                for row in T.serial(row_count):
                    for d_block in T.serial(4):
                        T.vinst.vlds(packed_reg, packed_ub)
                        T.vinst.vcvt_f16_to_f32(value_reg, packed_reg)
                        T.vinst.vlds(scale_reg, packed_ub)
                        T.vinst.vmul(output_reg, value_reg, scale_reg)
                        T.vinst.vcvt_f32_to_f16(output_b16_reg, output_reg)
                        T.vinst.vsts(dequant_ub, output_b16_reg)
            aligned_rows = T.ceildiv(k_count, 16) * 16
            # CopyOutKvUb2Gm emits at most 16 rows per feature block.
            # DataCopyPad preserves that DMA geometry and expresses the GM
            # gap in bytes (one NZ bf16 row is 32 B); UB gaps use 32 B blocks.
            for chunk in T.serial(T.ceildiv(row_count, 16)):
                chunk_start = chunk * 16
                chunk_rows = T.min(16, row_count - chunk_start)
                gm_row = lane_start + chunk_start
                T.compute.data_copy_pad(
                    dequant_ub[chunk_start:chunk_start + chunk_rows, 0:D_KV],
                    dst=kv_workspace[0:D_KV // 16, gm_row:gm_row + chunk_rows, 0:16],
                    overload="ext_params", block_count=D_KV // 16, block_len=chunk_rows * 32,
                    src_stride=17 - chunk_rows, dst_stride=(aligned_rows - chunk_rows) * 32,
                    gm_strides=(aligned_rows * 16, 16, 1),
                    pipeline_role="vec0_cmp_ub_to_v0_workspace",
                )
        kv_workspace.push(token=token, slot=gm_slot)

    # Each AIC loads one KV tile; both BMMs use its local copy.
    with T.task("kvqsa_load_qk", grid=(Q_ITEMS, G_PARTS, TOTAL_TILES), core_type="AIC") as (q, gp, kb):
        token = (q * G_PARTS + gp) * TOTAL_TILES + kb
        tile_ordinal = (q // workspace_groups) * TOTAL_TILES + kb
        l1_slot = tile_ordinal % 3
        k_count = (T.min(S2_BASE, ORI_TOKENS - kb * S2_BASE) if kb < ORI_TILES
                   else T.min(S2_BASE, CMP_TOKENS - (kb - ORI_TILES) * S2_BASE))
        aligned_rows = T.ceildiv(k_count, 16) * 16
        if G_PARTS == 1:
            kv_workspace.pop(token=q * TOTAL_TILES + kb)
        else:
            kv_workspace.pop(token=q * TOTAL_TILES + kb, consumer=gp)
        half_elems = aligned_rows * (D_KV // 2)
        for half in T.serial(2):
            d_block = half * (D_KV // 32)
            T.compute.data_copy(
                kv_workspace[d_block:d_block + D_KV // 32, 0:aligned_rows, 0:16],
                dst=kv_l1_pipe[half * half_elems:(half + 1) * half_elems],
                overload="params", count=half_elems,
                gm_strides=(aligned_rows * 16, 16, 1), pipeline_role="cube_v0_workspace_to_l1",
            )
        kv_l1_pipe.push(token=token, slot=l1_slot)

    # Cube BMM1: Q @ dequantized shared K.  The source splits K=512 into two
    # 256-wide halves and lowers each half through LoadData + MMAD.
    with T.task("kvqsa_bmm1", grid=(Q_ITEMS, G_PARTS, TOTAL_TILES), core_type="AIC") as (q, gp, kb):
        g_start = gp * G_TILE
        g_end = T.min(g_start + G_TILE, N1)
        g_count = g_end - g_start
        token = (q * G_PARTS + gp) * TOTAL_TILES + kb
        k_count = (T.min(S2_BASE, ORI_TOKENS - kb * S2_BASE) if kb < ORI_TILES
                   else T.min(S2_BASE, CMP_TOKENS - (kb - ORI_TILES) * S2_BASE))
        aligned_rows = T.ceildiv(k_count, 16) * 16
        kv_l1_pipe.pop(token=token, consumer=0)
        q_l1 = T.compute.data_copy(
            query[q:q + 1, g_start:g_end, 0:D_Q], overload="nd2nz",
            nd_num=1, n_value=G_TILE, d_value=D_Q, src_d_value=D_Q,
            dst_nz_n_stride=1, shape=(G_TILE, D_Q), dtype="bfloat16", mem_loc="L1",
            pipeline_role="cube_query_nd2nz",
        )
        score_l0c = T.alloc.l0c((G_TILE, S2_BASE), "float32")
        for half in T.serial(2):
            d_start = half * 256
            q_half = T.compute.load_data(
                q_l1[0:g_count, d_start:d_start + 256], overload="3d_v2",
                repeat_time=1, shape=(G_TILE, 256), dtype="bfloat16", mem_loc="L0A",
                pipeline_role="substitute_cube_q_load_data_2d",
            )
            k_half = T.compute.load_data_with_transpose(
                kv_l1_pipe[d_start * aligned_rows:(d_start + 256) * aligned_rows], overload="v1",
                repeat_time=1, shape=(S2_BASE, 256), dtype="bfloat16", mem_loc="L0B",
                pipeline_role="cube_k_load_data_transpose",
            )
            T.compute.gemm(q_half, k_half, score_l0c, transpose_b=True, init=(half == 0))
        T.compute.fixpipe(
            score_l0c, format="ROW_MAJOR", is_to_ub=True,
            n_size=S2_BASE, m_size=G_TILE, src_stride=G_TILE, dst_stride=S2_BASE,
            shape=(G_TILE, S2_BASE), dtype="float32", mem_loc="UB",
            workspace="kvqsa_bmm1_ub", pipeline_role="cube_bmm1_fixpipe_to_ub",
        )
        score_pipe.push(token=token)

    # First online-softmax tile.
    with T.task(
        "kvqsa_vec1_first", grid=(Q_ITEMS, G_PARTS, 2), core_type="AIV"
    ) as (q, gp, lane):
        token = (q * G_PARTS + gp) * TOTAL_TILES
        state_token = ((q * G_PARTS + gp) * 2 + lane) * TOTAL_TILES
        score_pipe.pop(token=token, consumer=lane)
        lane_rows = T.ceildiv(G_TILE, 2)
        lane_start = lane * lane_rows
        lane_end = T.min(lane_start + lane_rows, G_TILE)
        rows = lane_end - lane_start
        score_ub = T.compute.view(
            score_pipe[0:G_TILE, 0:S2_BASE], offsets=(lane_start, 0),
            shape=(rows, S2_BASE), dtype="float32",
        )
        probability_ub = T.alloc.ub((T.ceildiv(G_TILE, 2), S2_BASE), "bfloat16")
        max_ub = max_state_pipe[0:lane_rows, 0:1]
        sum_ub = sum_state_pipe[0:lane_rows, 0:1]
        score_reg = T.alloc.reg((64,), "float32")
        max_reg = T.alloc.reg((64,), "float32")
        exp_reg = T.alloc.reg((64,), "float32")
        sum_reg = T.alloc.reg((64,), "float32")
        prob_reg = T.alloc.reg((64,), "bfloat16")
        with T.vf(vf_id="ProcessVec1NoUpdate", has_barrier=True):
            for row in T.serial(G_TILE // 2):
                for col in T.serial(2):
                    T.vinst.vlds(score_reg, score_ub)
                    T.vinst.vmuls(score_reg, score_reg, scalar=SM_SCALE)
                    T.vinst.vcmax(max_reg, score_reg)
                    T.vinst.vsub(exp_reg, score_reg, max_reg)
                    T.vinst.vexp(exp_reg, exp_reg)
                    T.vinst.vcadd(sum_reg, exp_reg)
                    T.vinst.vcvt_f32_to_f16(prob_reg, exp_reg)
                    T.vinst.vsts(probability_ub, prob_reg)
                T.vinst.vsts(max_ub, max_reg)
                T.vinst.vsts(sum_ub, sum_reg)
        T.compute.data_copy(
            probability_ub[0:rows, 0:S2_BASE], overload="params",
            count=T.ceildiv(G_TILE, 2) * S2_BASE, shape=(T.ceildiv(G_TILE, 2), S2_BASE),
            dtype="bfloat16", mem_loc="L1", kfc_c310_ssbuf=True,
            workspace="kvqsa_probability_l1", workspace_slot=token * 2 + lane,
            pipeline_role="vec1_probability_ub_to_l1",
        )
        max_state_pipe.push(token=state_token)
        sum_state_pipe.push(token=state_token)
        probability_pipe.push(token=token)

    # Remaining online-softmax tiles.  One pop and push per state channel keeps
    # the cross-tile RAW chain explicit without channel operations in loops.
    with T.task(
        "kvqsa_vec1_update",
        grid=(Q_ITEMS, G_PARTS, TOTAL_TILES - 1, 2),
        core_type="AIV",
    ) as (q, gp, update, lane):
        kb = update + 1
        token = (q * G_PARTS + gp) * TOTAL_TILES + kb
        prev_state = ((q * G_PARTS + gp) * 2 + lane) * TOTAL_TILES + kb - 1
        state_token = prev_state + 1
        score_pipe.pop(token=token, consumer=lane)
        max_state_pipe.pop(token=prev_state)
        sum_state_pipe.pop(token=prev_state)
        lane_rows = T.ceildiv(G_TILE, 2)
        lane_start = lane * lane_rows
        lane_end = T.min(lane_start + lane_rows, G_TILE)
        rows = lane_end - lane_start
        score_ub = T.compute.view(
            score_pipe[0:G_TILE, 0:S2_BASE], offsets=(lane_start, 0),
            shape=(rows, S2_BASE), dtype="float32",
        )
        probability_ub = T.alloc.ub((T.ceildiv(G_TILE, 2), S2_BASE), "bfloat16")
        prev_max = max_state_pipe[0:lane_rows, 0:1]
        prev_sum = sum_state_pipe[0:lane_rows, 0:1]
        next_max = max_state_pipe[0:lane_rows, 0:1]
        next_sum = sum_state_pipe[0:lane_rows, 0:1]
        rescale = rescale_pipe[0:lane_rows, 0:1]
        score_reg = T.alloc.reg((64,), "float32")
        max_reg = T.alloc.reg((64,), "float32")
        prev_max_reg = T.alloc.reg((64,), "float32")
        prev_sum_reg = T.alloc.reg((64,), "float32")
        exp_reg = T.alloc.reg((64,), "float32")
        sum_reg = T.alloc.reg((64,), "float32")
        rescale_reg = T.alloc.reg((64,), "float32")
        prob_reg = T.alloc.reg((64,), "bfloat16")
        with T.vf(vf_id="ProcessVec1Update", has_barrier=True):
            for row in T.serial(G_TILE // 2):
                T.vinst.vlds(prev_max_reg, prev_max)
                T.vinst.vlds(prev_sum_reg, prev_sum)
                for col in T.serial(2):
                    T.vinst.vlds(score_reg, score_ub)
                    T.vinst.vmuls(score_reg, score_reg, scalar=SM_SCALE)
                    T.vinst.vcmax(max_reg, score_reg)
                    T.vinst.vmax(max_reg, max_reg, prev_max_reg)
                    T.vinst.vsub(exp_reg, score_reg, max_reg)
                    T.vinst.vexp(exp_reg, exp_reg)
                    T.vinst.vcadd(sum_reg, exp_reg)
                    T.vinst.vcvt_f32_to_f16(prob_reg, exp_reg)
                    T.vinst.vsts(probability_ub, prob_reg)
                T.vinst.vsts(next_max, max_reg)
                T.vinst.vsub(rescale_reg, prev_max_reg, max_reg)
                T.vinst.vexp(rescale_reg, rescale_reg)
                T.vinst.vmul(prev_sum_reg, prev_sum_reg, rescale_reg)
                T.vinst.vadd(sum_reg, sum_reg, prev_sum_reg)
                T.vinst.vsts(next_sum, sum_reg)
                T.vinst.vsts(rescale, rescale_reg)
        T.compute.data_copy(
            probability_ub[0:rows, 0:S2_BASE], overload="params",
            count=T.ceildiv(G_TILE, 2) * S2_BASE, shape=(T.ceildiv(G_TILE, 2), S2_BASE),
            dtype="bfloat16", mem_loc="L1", kfc_c310_ssbuf=True,
            workspace="kvqsa_probability_l1", workspace_slot=token * 2 + lane,
            pipeline_role="vec1_probability_ub_to_l1",
        )
        max_state_pipe.push(token=state_token)
        sum_state_pipe.push(token=state_token)
        rescale_pipe.push(token=state_token)
        probability_pipe.push(token=token)

    # Cube BMM2: P @ V, where the shared dequantized K is also V.
    with T.task("kvqsa_bmm2", grid=(Q_ITEMS, G_PARTS, TOTAL_TILES), core_type="AIC") as (q, gp, kb):
        token = (q * G_PARTS + gp) * TOTAL_TILES + kb
        k_count = (T.min(S2_BASE, ORI_TOKENS - kb * S2_BASE) if kb < ORI_TILES
                   else T.min(S2_BASE, CMP_TOKENS - (kb - ORI_TILES) * S2_BASE))
        aligned_rows = T.ceildiv(k_count, 16) * 16
        probability_pipe.pop(token=token)
        kv_l1_pipe.pop(token=token, consumer=1)
        p_l0a = T.compute.load_data(
            probability_pipe[0:G_TILE, 0:S2_BASE], overload="3d_v2", repeat_time=1,
            shape=(G_TILE, S2_BASE), dtype="bfloat16", mem_loc="L0A",
            pipeline_role="substitute_cube_probability_load_data_2d",
        )
        v_l0b = T.compute.load_data(
            kv_l1_pipe[0:aligned_rows * D_KV], overload="3d_v2", repeat_time=1,
            shape=(S2_BASE, D_KV), dtype="bfloat16", mem_loc="L0B",
            pipeline_role="substitute_cube_value_load_data_2d",
        )
        out_l0c = T.alloc.l0c((G_TILE, D_Q), "float32")
        T.compute.gemm(p_l0a, v_l0b, out_l0c, init=True)
        T.compute.fixpipe(
            out_l0c, format="ROW_MAJOR", is_to_ub=True,
            n_size=D_Q, m_size=G_TILE, src_stride=G_TILE, dst_stride=D_Q,
            shape=(G_TILE, D_Q), dtype="float32", mem_loc="UB",
            workspace="kvqsa_bmm2_ub", pipeline_role="cube_bmm2_fixpipe_to_ub",
        )
        partial_out_pipe.push(token=token)

    with T.task(
        "kvqsa_vec2_single", grid=(Q_ITEMS, G_PARTS, 2, SINGLE_TILE),
        core_type="AIV",
    ) as (q, gp, lane, single):
        token = (q * G_PARTS + gp) * TOTAL_TILES
        state_token = ((q * G_PARTS + gp) * 2 + lane) * TOTAL_TILES
        partial_out_pipe.pop(token=token, consumer=lane)
        sum_state_pipe.pop(token=state_token)
        max_state_pipe.pop(token=state_token)
        rows = T.ceildiv(G_TILE, 2)
        lane_start = lane * rows
        lane_end = T.min(lane_start + rows, G_TILE)
        row_count = lane_end - lane_start
        partial = T.compute.view(
            partial_out_pipe[0:G_TILE, 0:D_Q], offsets=(lane_start, 0),
            shape=(row_count, D_Q), dtype="float32",
        )
        output_ub = T.alloc.ub((rows, D_Q), "bfloat16")
        value_reg = T.alloc.reg((64,), "float32")
        sum_reg = T.alloc.reg((64,), "float32")
        out_reg = T.alloc.reg((64,), "bfloat16")
        with T.vf(vf_id="LastDivNewVF", has_barrier=False):
            for row in T.serial(G_TILE // 2):
                T.vinst.vlds(sum_reg, sum_state_pipe)
                for col in T.serial(D_Q // 64):
                    T.vinst.vlds(value_reg, partial)
                    T.vinst.vdiv(value_reg, value_reg, sum_reg)
                    T.vinst.vcvt_f32_to_f16(out_reg, value_reg)
                    T.vinst.vsts(output_ub, out_reg)
        T.compute.data_copy_pad(
            output_ub[0:row_count, 0:D_Q], overload="ext_params",
            block_count=T.ceildiv(G_TILE, 2), block_len=D_Q * 2,
            shape=(T.ceildiv(G_TILE, 2), D_Q), dtype="bfloat16", mem_loc="GM",
            workspace="attention_out", workspace_slot=(q * G_PARTS + gp) * 2 + lane,
            pipeline_role="vec2_attention_out_ub_to_gm",
        )

    with T.task(
        "kvqsa_vec2_first", grid=(Q_ITEMS, G_PARTS, 2, MULTI_TILE),
        core_type="AIV",
    ) as (q, gp, lane, multi):
        token = (q * G_PARTS + gp) * TOTAL_TILES
        state_token = ((q * G_PARTS + gp) * 2 + lane) * TOTAL_TILES
        partial_out_pipe.pop(token=token, consumer=lane)
        partial = T.compute.view(
            partial_out_pipe[0:G_TILE, 0:D_Q],
            offsets=(lane * T.ceildiv(G_TILE, 2), 0),
            shape=(T.ceildiv(G_TILE, 2), D_Q), dtype="float32",
        )
        T.compute.data_copy(
            partial,
            overload="params",
            count=T.ceildiv(G_TILE, 2) * D_Q,
            shape=(T.ceildiv(G_TILE, 2), D_Q),
            dtype="float32",
            mem_loc="UB",
            workspace="kvqsa_out_state",
            workspace_slot=state_token,
            pipeline_role="vec2_first_data_copy_ub_to_ub",
        )
        out_state_pipe.push(token=state_token)

    with T.task(
        "kvqsa_vec2_middle", grid=(Q_ITEMS, G_PARTS, MIDDLE_TILES, 2),
        core_type="AIV",
    ) as (q, gp, middle, lane):
        kb = middle + 1
        token = (q * G_PARTS + gp) * TOTAL_TILES + kb
        prev_state = ((q * G_PARTS + gp) * 2 + lane) * TOTAL_TILES + kb - 1
        state_token = prev_state + 1
        partial_out_pipe.pop(token=token, consumer=lane)
        out_state_pipe.pop(token=prev_state)
        rescale_pipe.pop(token=state_token)
        rows = T.ceildiv(G_TILE, 2)
        partial = partial_out_pipe[0:rows, 0:D_Q]
        previous = out_state_pipe[0:rows, 0:D_Q]
        rescale = rescale_pipe[0:rows, 0:1]
        value_reg = T.alloc.reg((64,), "float32")
        prev_reg = T.alloc.reg((64,), "float32")
        scale_reg = T.alloc.reg((64,), "float32")
        with T.vf(vf_id="FlashUpdateBasicVF", has_barrier=False):
            for row in T.serial(G_TILE // 2):
                T.vinst.vlds(scale_reg, rescale)
                for col in T.serial(D_Q // 64):
                    T.vinst.vlds(prev_reg, previous)
                    T.vinst.vlds(value_reg, partial)
                    T.vinst.vmul(prev_reg, prev_reg, scale_reg)
                    T.vinst.vadd(value_reg, value_reg, prev_reg)
                    T.vinst.vsts(out_state_pipe, value_reg)
        out_state_pipe.push(token=state_token)

    with T.task(
        "kvqsa_vec2_last", grid=(Q_ITEMS, G_PARTS, 2, MULTI_TILE),
        core_type="AIV",
    ) as (q, gp, lane, multi):
        kb = TOTAL_TILES - 1
        token = (q * G_PARTS + gp) * TOTAL_TILES + kb
        prev_state = ((q * G_PARTS + gp) * 2 + lane) * TOTAL_TILES + kb - 1
        state_token = prev_state + 1
        partial_out_pipe.pop(token=token, consumer=lane)
        out_state_pipe.pop(token=prev_state)
        rescale_pipe.pop(token=state_token)
        sum_state_pipe.pop(token=state_token)
        max_state_pipe.pop(token=state_token)
        rows = T.ceildiv(G_TILE, 2)
        lane_start = lane * rows
        lane_end = T.min(lane_start + rows, G_TILE)
        row_count = lane_end - lane_start
        partial = T.compute.view(
            partial_out_pipe[0:G_TILE, 0:D_Q], offsets=(lane_start, 0),
            shape=(row_count, D_Q), dtype="float32",
        )
        previous = out_state_pipe[0:rows, 0:D_Q]
        rescale = rescale_pipe[0:rows, 0:1]
        output_ub = T.alloc.ub((rows, D_Q), "bfloat16")
        prev_reg = T.alloc.reg((64,), "float32")
        value_reg = T.alloc.reg((64,), "float32")
        scale_reg = T.alloc.reg((64,), "float32")
        sum_reg = T.alloc.reg((64,), "float32")
        out_reg = T.alloc.reg((64,), "bfloat16")
        with T.vf(vf_id="FlashUpdateLastBasicVF", has_barrier=False):
            for row in T.serial(G_TILE // 2):
                T.vinst.vlds(scale_reg, rescale)
                T.vinst.vlds(sum_reg, sum_state_pipe)
                for col in T.serial(D_Q // 64):
                    T.vinst.vlds(prev_reg, previous)
                    T.vinst.vlds(value_reg, partial)
                    T.vinst.vmul(prev_reg, prev_reg, scale_reg)
                    T.vinst.vadd(value_reg, value_reg, prev_reg)
                    T.vinst.vdiv(value_reg, value_reg, sum_reg)
                    T.vinst.vcvt_f32_to_f16(out_reg, value_reg)
                    T.vinst.vsts(output_ub, out_reg)
        T.compute.data_copy_pad(
            output_ub[0:row_count, 0:D_Q], overload="ext_params",
            block_count=T.ceildiv(G_TILE, 2), block_len=D_Q * 2,
            shape=(T.ceildiv(G_TILE, 2), D_Q), dtype="bfloat16", mem_loc="GM",
            workspace="attention_out", workspace_slot=(q * G_PARTS + gp) * 2 + lane,
            pipeline_role="vec2_attention_out_ub_to_gm",
        )
