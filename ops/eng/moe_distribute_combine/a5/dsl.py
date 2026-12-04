"""V2 LowLatency Combine A5 source-derived StageDAG DSL.

The uploaded V2 bundle contains the A5 device implementation but not Host
Tiling. This DSL follows the device-side rank-major send / AsyncCombine path;
Host branch reachability and the missing common helper bodies remain explicit.
"""
from core.frontend.dsl import T
from ops.eng._moe_distribute_fusion.a5.symbols import (
    P, B, H, K, E, AIV_COUNT, BK, DX_BYTES, DP_BYTES, PAYLOAD_BYTES,
    MAX_SEND_PER_AIV, E_PER_RANK, WINDOW_SLOT_STRIDE_ELEMENTS, BATCH_SRC_INFO_CNT,
    QUANT_MODE, DTYPE_X, DTYPE_PAYLOAD, EXPAND_ROWS, BUFFER_NUM,
)


@T.prim_func
def v2_low_latency_combine_a5(
    expand_x: T.Tensor((EXPAND_ROWS, H), DTYPE_X),
    expert_ids: T.Tensor((B, K), "int32"),
    expand_idx: T.Tensor((EXPAND_ROWS * 3,), "int32"),
    ep_send_count: T.Tensor((E,), "int32"),
    expert_scales: T.Tensor((B, K), "float32"),
    output: T.Tensor((B, H), DTYPE_X),
):
    with T.task("v2_combine_rank_major_send_and_async_receive", grid=(AIV_COUNT,), core_type="AIV") as core_id:
        # The V2 low-latency kernel resolves Window pointers from its workspace;
        # keep them as internal GM regions rather than fake public inputs.
        window_send = T.alloc.gm((P, B, K, WINDOW_SLOT_STRIDE_ELEMENTS), DTYPE_PAYLOAD)
        status_window_send = T.alloc.gm((P, B, K, 32), "uint8")
        status_window_recv = T.alloc.gm((B, K, 32), "uint8")
        window_recv = T.alloc.gm((B, K, WINDOW_SLOT_STRIDE_ELEMENTS), DTYPE_PAYLOAD)
        count_ub = T.alloc.ub((E,), "int32")
        send_range_offset_ub = T.alloc.ub((E_PER_RANK,), "int32")
        send_range_count_ub = T.alloc.ub((E_PER_RANK,), "int32")
        send_range_num_ub = T.alloc.ub((1,), "int32")
        expand_idx_batch_ub = T.alloc.ub((BATCH_SRC_INFO_CNT, 3), "int32")
        payload_ub = T.alloc.ub((BUFFER_NUM, H), DTYPE_X)
        payload_fp32_ub = T.alloc.ub((H,), "float32")
        weighted_fp32_ub = T.alloc.ub((H,), "float32")
        status_ub = T.alloc.ub((8,), "float32")
        status_sum_ub = T.alloc.ub((1,), "float32")
        zero_status_flag_ub = T.alloc.ub((1,), "float32")
        scale_ub = T.alloc.ub((BUFFER_NUM, 1), "float32")

        T.compute.source_event(
            event_kind="v2_combine_tque_buffer_count",
            source_location="V2/moe_distribute_combine_v2_a5.h:BUFFER_NUM/TQueBind",
            scope="AIV_local_queue",
            repeat_count=1,
            buffer_num=BUFFER_NUM,
            details="The unquantized BF16 A5 device branch uses two queue buffers; Host Tiling is absent from the uploaded V2 bundle.",
        )

        # SetStatus publishes an eight-float completion record; WaitFlag clears
        # the first float after observing the complete record.
        T.compute.duplicate(
            1.0, dst=status_ub[0:8], count=8, shape=(8,), dtype="float32",
        )
        T.compute.duplicate(
            0.0, dst=zero_status_flag_ub[0:1], count=1, shape=(1,), dtype="float32",
        )
        status_ub_bytes = T.compute.reinterpret_cast(
            status_ub[0:8], shape=(32,), dtype="uint8",
        )
        zero_status_flag_bytes = T.compute.reinterpret_cast(
            zero_status_flag_ub[0:1], shape=(4,), dtype="uint8",
        )

        # AsyncCombine initializes the whole local output before rank-major sends.
        zero_ub = T.compute.duplicate(0, count=H, shape=(H,), dtype=DTYPE_X, mem_loc="UB")
        T.compute.pipe_barrier(pipe="PIPE_V", core_type="AIV")
        zero_base = B // AIV_COUNT
        zero_rem = B % AIV_COUNT
        zero_count = zero_base + (core_id < zero_rem)
        zero_start = core_id * zero_base + T.min(core_id, zero_rem)
        for zi in T.serial(T.ceildiv(B, AIV_COUNT)):
            if zi < zero_count:
                token = zero_start + zi
                T.compute.data_copy_pad(
                    zero_ub[0:H], dst=output[token, 0:H],
                    overload="ext_params", block_count=1, block_len=H * DX_BYTES,
                )
        T.compute.sync_all(is_aiv_only=True, trigger_pipe="PIPE_ALL", wait_pipe="PIPE_ALL")
        T.compute.source_event(
            event_kind="v2_combine_async_branch_selected",
            source_location="V2/moe_distribute_combine_v2_a5.h:AsyncCombine/InitAsyncOutputEarly",
            scope="local_rank",
            repeat_count=1,
            details="Selected for the RC6 no-shared/no-reduce-scatter contract; output is zeroed before any XType atomic update.",
        )

        # InitRankMajorSendRange: copy the cumulative epSendCount table, then
        # reconstruct the exact rank-local expert subranges from its differences.
        T.compute.data_copy_pad(
            ep_send_count[0:E], dst=count_ub[0:E],
            overload="ext_params", block_count=1, block_len=E * 4,
        )
        per_rank_core = AIV_COUNT // P
        rem_rank_core = AIV_COUNT % P
        if core_id < (per_rank_core + 1) * rem_rank_core:
            my_rank = core_id // (per_rank_core + 1)
            group_size = per_rank_core + 1
            group_start = my_rank * (per_rank_core + 1)
        else:
            my_rank = rem_rank_core + (core_id - (per_rank_core + 1) * rem_rank_core) // per_rank_core
            group_size = per_rank_core
            group_start = rem_rank_core * (per_rank_core + 1) + (my_rank - rem_rank_core) * per_rank_core
        local_group_aiv = core_id - group_start

        rank_total = 0
        for rank_expert_i in T.serial(E_PER_RANK):
            block_idx = rank_expert_i * P + my_rank
            if block_idx == 0:
                rank_total = rank_total + count_ub[block_idx]
            else:
                rank_total = rank_total + count_ub[block_idx] - count_ub[block_idx - 1]
        per_core_token = rank_total // group_size
        rem_token = rank_total % group_size
        t_start = per_core_token * local_group_aiv + T.min(local_group_aiv, rem_token)
        t_end = t_start + per_core_token + (local_group_aiv < rem_token)

        T.compute.source_event(
            event_kind="v2_combine_rank_major_range_scalar_mapping",
            source_location="V2/moe_distribute_combine_v2_a5.h:InitRankMajorSendRange:1011-1087",
            scope="one_AIV",
            repeat_count=E_PER_RANK,
            details=(
                "Scalar mapping is expanded from source: rankTotal is the sum of cumulative-count "
                "differences for blockIdx=e*P+myRank; [tStart,tEnd) is quotient/remainder split "
                "within the rank group; each range is mapped back to its expert block."
            ),
        )
        consumed = 0
        range_num = 0
        for rank_expert_i in T.serial(E_PER_RANK):
            block_idx = rank_expert_i * P + my_rank
            if block_idx == 0:
                expert_count = count_ub[block_idx] + 0
                if consumed < t_end and consumed + expert_count > t_start:
                    if consumed < t_start:
                        sub_lo = t_start - consumed
                    else:
                        sub_lo = 0
                    if consumed + expert_count > t_end:
                        sub_hi = t_end - consumed
                    else:
                        sub_hi = count_ub[block_idx] + 0
                    if sub_hi > sub_lo:
                        T.compute.set_value(
                            sub_lo,
                            dst=send_range_offset_ub[range_num:range_num + 1],
                            dependency_source="scalar_ub",
                        )
                        T.compute.set_value(
                            sub_hi - sub_lo,
                            dst=send_range_count_ub[range_num:range_num + 1],
                            dependency_source="scalar_ub",
                        )
                        range_num = range_num + 1
            else:
                expert_count = count_ub[block_idx] - count_ub[block_idx - 1]
                if consumed < t_end and consumed + expert_count > t_start:
                    if consumed < t_start:
                        sub_lo = count_ub[block_idx - 1] + (t_start - consumed)
                    else:
                        sub_lo = count_ub[block_idx - 1] + 0
                    if consumed + expert_count > t_end:
                        sub_hi = count_ub[block_idx - 1] + (t_end - consumed)
                    else:
                        sub_hi = count_ub[block_idx] + 0
                    if sub_hi > sub_lo:
                        T.compute.set_value(
                            sub_lo,
                            dst=send_range_offset_ub[range_num:range_num + 1],
                            dependency_source="scalar_ub",
                        )
                        T.compute.set_value(
                            sub_hi - sub_lo,
                            dst=send_range_count_ub[range_num:range_num + 1],
                            dependency_source="scalar_ub",
                        )
                        range_num = range_num + 1
            consumed = consumed + expert_count
        T.compute.set_value(
            range_num, dst=send_range_num_ub[0:1], dependency_source="scalar_ub",
        )

        # ProcessSendRange batches ExpandIdxInfo records exactly as the source.
        for range_i in T.serial(E_PER_RANK):
            if range_i < send_range_num_ub[0]:
                for batch_i in T.serial(T.ceildiv(EXPAND_ROWS, BATCH_SRC_INFO_CNT)):
                    batch_start = batch_i * BATCH_SRC_INFO_CNT
                    batch_count = T.min(
                        BATCH_SRC_INFO_CNT,
                        send_range_count_ub[range_i] - batch_start,
                    )
                    if batch_count > 0:
                        batch_route_start = send_range_offset_ub[range_i] + batch_start
                        T.compute.data_copy_pad(
                        expand_idx[3 * batch_route_start:3 * (batch_route_start + batch_count)],
                            dst=expand_idx_batch_ub[0:batch_count, 0:3],
                            overload="ext_params", block_count=1,
                            block_len=batch_count * 12,
                        )
                        for send_i in T.serial(BATCH_SRC_INFO_CNT):
                            if send_i < batch_count:
                                route_id = batch_route_start + send_i
                                buffer_slot = send_i % BUFFER_NUM
                                T.compute.data_copy_pad(
                                    expand_x[route_id, 0:H], dst=payload_ub[buffer_slot, 0:H],
                                    overload="ext_params", block_count=1,
                                    block_len=H * DX_BYTES,
                                )
                                if QUANT_MODE == 0:
                                    T.compute.data_copy_pad(
                                        payload_ub[buffer_slot, 0:H],
                                        dst=window_send[
                                            expand_idx_batch_ub[send_i, 0],
                                            expand_idx_batch_ub[send_i, 1],
                                            expand_idx_batch_ub[send_i, 2],
                                            0:H,
                                        ],
                                        overload="ext_params", block_count=1,
                                        block_len=PAYLOAD_BYTES, transport="remote_window",
                                    )
                                else:
                                    T.compute.source_event(
                                        event_kind="v2_combine_mxfp8_quantize_and_packet_size_unexpanded",
                                        source_location="V2/moe_distribute_combine_v2_a5.h:ExpertAlltoAllDispatchInnerCopyAdd/Mxfp8QuantProcess",
                                        scope="one_token_topk",
                                        repeat_count=1,
                                        runtime_dependent=True,
                                        details="MXFP8 helper body and mxPacketBytes are absent from the uploaded V2 bundle; payload transfer bytes are not guessed.",
                                    )
                                T.compute.data_copy(
                                    status_ub_bytes[0:32],
                                    dst=status_window_send[
                                        expand_idx_batch_ub[send_i, 0],
                                        expand_idx_batch_ub[send_i, 1],
                                        expand_idx_batch_ub[send_i, 2],
                                        0:32,
                                    ],
                                    overload="params", block_count=1, block_len=32,
                                    transport="remote_window",
                                )
        T.compute.source_event(
            event_kind="v2_combine_send_mte3_drain",
            source_location="V2/moe_distribute_combine_v2_a5.h:ExpertAlltoAllDispatchCopyAdd/ProcessSendRange",
            scope="AIV",
            repeat_count=1,
            details="Source drains sender-side MTE3 before the receive phase; SyncFunc helper body is not in the uploaded V2 bundle.",
        )
        T.compute.pipe_barrier(pipe="PIPE_ALL", core_type="AIV")

        # AsyncCombine receive: one task per (token, top-k) slot.
        task_count = B * K
        task_iterations = T.ceildiv(task_count, AIV_COUNT)
        for task_i in T.serial(task_iterations):
            task_id = core_id + task_i * AIV_COUNT
            if task_id < task_count:
                token_id = task_id // K
                topk_id = task_id % K
                buffer_slot = task_id % BUFFER_NUM
                T.compute.data_copy(
                    status_window_recv[token_id, topk_id, 0:32],
                    dst=status_ub_bytes[0:32],
                    overload="params", block_count=1, block_len=32,
                    transport="local",
                )
                T.compute.sum(
                    status_ub[0:8], dst=status_sum_ub[0:1],
                    axis=0, shape=(1,), dtype="float32",
                )
                T.compute.scalar_expr(
                    operation="LocalTensor.GetValue; compare statusSum with STATE_SUM_COMPLETE",
                    scalar=8,
                )
                T.compute.source_event(
                    event_kind="v2_combine_wait_one_topk_status",
                    source_location="V2/moe_distribute_combine_v2_a5.h:WaitFlag/AsyncCombine",
                    scope="one_token_topk_slot",
                    repeat_count=1,
                    request_bytes=32,
                    runtime_dependent=True,
                    details="One minimum 32B status check is represented; the source polling loop terminates on remote completion and its iteration count is runtime-dependent.",
                )
                T.compute.data_copy_pad(
                    zero_status_flag_bytes[0:4],
                    dst=status_window_recv[token_id, topk_id, 0:4],
                    overload="ext_params", block_count=1, block_len=4,
                    transport="local",
                )
                T.compute.data_cache_clean_and_invalid(
                    status_window_recv[token_id, topk_id, 0:32],
                    cache_line="SINGLE_CACHE_LINE",
                    dst="CACHELINE_OUT",
                )
                if QUANT_MODE == 0:
                    T.compute.data_copy_pad(
                        window_recv[token_id, topk_id, 0:H],
                        dst=payload_ub[buffer_slot, 0:H],
                        overload="ext_params", block_count=1,
                        block_len=PAYLOAD_BYTES, transport="local",
                    )
                    T.compute.data_copy_pad(
                        expert_scales[token_id, topk_id], dst=scale_ub[buffer_slot, 0:1],
                        overload="ext_params", block_count=1, block_len=4,
                    )
                    payload_fp32 = T.compute.cast(
                        payload_ub[buffer_slot, 0:H], shape=(H,), dtype="float32",
                    )
                    weighted_fp32 = T.compute.muls(
                        payload_fp32[0:H], scale_ub[buffer_slot, 0], shape=(H,), dtype="float32",
                    )
                    output_x = T.compute.cast(
                        weighted_fp32[0:H], shape=(H,), dtype=DTYPE_X,
                    )
                    T.compute.pipe_barrier(pipe="PIPE_V", core_type="AIV")
                    T.compute.set_atomic_add()
                    T.compute.data_copy_pad(
                        output_x[0:H], dst=output[token_id, 0:H],
                        overload="ext_params", block_count=1,
                        block_len=H * DX_BYTES, atomic=True,
                    )
                    T.compute.pipe_barrier(pipe="PIPE_MTE3", core_type="AIV")
                    T.compute.set_atomic_none()
                else:
                    T.compute.source_event(
                        event_kind="v2_combine_mxfp8_dequantize_and_accumulate_unexpanded",
                        source_location="V2/moe_distribute_combine_v2_a5.h:Mxfp8DequantizeAndAccumulate",
                        scope="one_token_topk_slot",
                        repeat_count=1,
                        details="MXFP8 dequantization, packet scale parsing and scratch aliasing are explicit unpriced helper events; no payload duration is fabricated.",
                    )
                T.compute.source_event(
                    event_kind="v2_combine_xdtype_atomic_update",
                    source_location="V2/moe_distribute_combine_v2_a5.h:AsyncCombine/SetAtomicAdd",
                    scope="(token,H) output address",
                    repeat_count=H,
                    payload_bytes=H * DX_BYTES,
                    runtime_dependent=True,
                    details="SetAtomicAdd<XType> protects the output DataCopy; same-token TopK updates may contend. Atomic service/conflict cost is not calibrated in TileSim.",
                )
