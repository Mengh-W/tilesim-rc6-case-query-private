"""CANN V3 Combine A5 MTE source-derived StageDAG DSL.

Certified source branch: default ``comm_alg=''``, ``comm_quant_mode=0``,
``shared_expert_num=1/shared_expert_rank_num=0``, and
``HasAddRmsNorm=false``.  Remote Window link/visibility service and the exact
runtime poll count remain explicit unpriced source events; RC6 remains the
only official E2E latency predictor.
"""
from core.frontend.dsl import T
from ops.eng._moe_distribute_fusion.a5.symbols import (
    P, B, H, K, E, AIV_COUNT, BK, E_PER_RANK, DX_BYTES, DP_BYTES,
    COMM_BLOCKS, COMM_PAYLOAD_BYTES, COMM_PACKET_BYTES, COMM_FLAG_BYTES,
    DTYPE_X, DTYPE_PAYLOAD, EXPAND_ROWS, BUFFER_NUM, DISPATCH_BUFFER_NUM,
    RECV_AIV_NUM, SEND_AIV_NUM, EARLY_TOKEN_NUM, MAX_SEND_PER_AIV,
)


@T.prim_func
def cann_v3_combine_a5_mte(
    expand_x: T.Tensor((EXPAND_ROWS, H), DTYPE_PAYLOAD),
    expert_ids: T.Tensor((B, K), "int32"),
    expand_idx: T.Tensor((EXPAND_ROWS * 3,), "int32"),
    ep_send_counts: T.Tensor((E,), "int32"),
    expert_scales: T.Tensor((B, K), "float32"),
    x_out: T.Tensor((B, H), DTYPE_X),
):
    with T.task("cann_v3_combine_a5_mte", grid=(AIV_COUNT,), core_type="AIV") as core_id:
        # CCL Window addresses are obtained from context/workspace by the source
        # kernel.  Keep these as internal GM aliases, not fake public inputs.
        window_send = T.alloc.gm((P, B, K, COMM_BLOCKS, 512), "uint8")
        window_recv = T.alloc.gm((B, K, COMM_BLOCKS, 512), "uint8")
        self_status_gm = T.alloc.gm((AIV_COUNT, 8), "int32")

        idx_ub = T.alloc.ub((3,), "int32")
        ep_send_count_ub = T.alloc.ub((E,), "int32")
        expand_ub = T.alloc.ub((DISPATCH_BUFFER_NUM, H), DTYPE_PAYLOAD)
        packet_ub = T.alloc.ub((DISPATCH_BUFFER_NUM, COMM_BLOCKS, 512), "uint8")
        packet_flag_fp32_ub = T.alloc.ub((DISPATCH_BUFFER_NUM, COMM_BLOCKS, 8), "float32")
        payload_pack_ub = T.alloc.ub((DISPATCH_BUFFER_NUM, COMM_PAYLOAD_BYTES), "uint8")
        flag_ub = T.alloc.ub((BUFFER_NUM, COMM_FLAG_BYTES), "uint8")
        flag_clear_ub = T.alloc.ub((BUFFER_NUM, COMM_FLAG_BYTES), "uint8")
        payload_bytes_ub = T.alloc.ub((BUFFER_NUM, COMM_PAYLOAD_BYTES), "uint8")
        scale_ub = T.alloc.ub((BUFFER_NUM, 1), "float32")
        accum_ub = T.alloc.ub((BUFFER_NUM, H), "float32")
        status_progress_ub = T.alloc.ub((1,), "int32")

        T.compute.source_event(
            event_kind="cann_v3_combine_context_window_binding",
            source_location="V3/combine_v3/op_host/moe_distribute_combine_v3_def.cpp:context; combine_v2/op_kernel/arch35/moe_distribute_combine_v2_a5_mte.h:InitComm",
            scope="host_to_device",
            repeat_count=1,
            details="The MC2 context is an opaque runtime/kernel pointer, not a public operator tensor input; local/remote Window buffers below are internal GM aliases.",
        )
        T.compute.source_event(
            event_kind="cann_v3_combine_host_buffer_selection",
            source_location="V3/combine_v2/op_host/op_tiling/moe_distribute_combine_v2_tiling.cpp:UbUsedCal/GetComputeBufferSize/GetCommBufferSize/GetReceiveBufferSize",
            scope="AIV",
            repeat_count=1,
            buffer_num=BUFFER_NUM,
            dispatch_buffer_num=DISPATCH_BUFFER_NUM,
            details="BUFFER_NUM is derived from the default unquantized Host UB budget. DISPATCH_BUFFER_NUM remains runtime-dependent on epSendCount and the kernel UB allocator.",
        )

        # Source A5 packet format: each block contains 480B payload + 32B flag.
        T.compute.duplicate(
            1.0, dst=packet_flag_fp32_ub[0:DISPATCH_BUFFER_NUM, 0:COMM_BLOCKS, 0:8],
            count=DISPATCH_BUFFER_NUM * COMM_BLOCKS * 8,
            shape=(DISPATCH_BUFFER_NUM, COMM_BLOCKS, 8), dtype="float32",
        )
        T.compute.duplicate(
            0, dst=flag_clear_ub[0:BUFFER_NUM, 0:COMM_FLAG_BYTES],
            count=BUFFER_NUM * COMM_FLAG_BYTES,
            shape=(BUFFER_NUM, COMM_FLAG_BYTES), dtype="uint8",
        )
        T.compute.data_copy_pad(
            ep_send_counts[0:E], dst=ep_send_count_ub[0:E],
            overload="ext_params", block_count=1, block_len=E * 4,
        )

        recv_aiv_num = RECV_AIV_NUM
        send_aiv_num = SEND_AIV_NUM
        early_token_num = EARLY_TOKEN_NUM
        T.compute.source_event(
            event_kind="cann_v3_combine_aiv_split",
            source_location="V3/combine_v2/op_kernel/arch35/moe_distribute_combine_v2_a5_mte.h:Init/LocalWindowSplitCoreCal",
            scope="all_AIVs",
            repeat_count=1,
            recv_aiv_num=recv_aiv_num,
            send_aiv_num=send_aiv_num,
            early_token_num=early_token_num,
            details="The Host/kernel formula assigns early receive tokens to recv AIVs and late receive tokens to send AIVs; send AIVs therefore participate in both send and receive phases.",
        )

        # SplitCoreCal in the CANN A5 source: first send_aiv_num AIVs send;
        # the remaining AIVs are receive-only.  epSendCount is a cumulative
        # expert-major/rank-minor prefix table and its last element is selfSendCnt.
        if core_id < send_aiv_num:
            self_send_count = T.compute.get_value(ep_send_count_ub[E - 1])
            send_base = self_send_count // send_aiv_num
            send_rem = self_send_count % send_aiv_num
            my_send_count = send_base + (core_id < send_rem)
            my_send_start = send_base * core_id + T.min(core_id, send_rem)
            T.compute.source_event(
                event_kind="cann_v3_combine_split_core_cal_send_range",
                source_location="V3/combine_v2/op_kernel/arch35/moe_distribute_combine_v2_a5_mte.h:SplitCoreCal/SetWaitTpStatusAndDisPatch",
                scope="send_AIV",
                repeat_count=1,
                self_send_count="ep_send_counts[E-1]",
                details="The source partitions selfSendCnt across the first sendAivNum AIVs using quotient/remainder; group-send permutation is disabled in this certified branch.",
            )
            for send_i in T.serial(MAX_SEND_PER_AIV):
                if send_i < my_send_count:
                    route_id = my_send_start + send_i
                    dispatch_buffer_slot = send_i % DISPATCH_BUFFER_NUM
                    T.compute.data_copy_pad(
                        expand_idx[3 * route_id:3 * route_id + 3], dst=idx_ub[0:3],
                        overload="ext_params", block_count=1, block_len=12,
                    )
                    T.compute.data_copy_pad(
                        expand_x[route_id, 0:H], dst=expand_ub[dispatch_buffer_slot, 0:H],
                        overload="ext_params", block_count=1, block_len=H * DP_BYTES,
                    )
                    payload_bytes = T.compute.reinterpret_cast(
                        expand_ub[dispatch_buffer_slot, 0:H], shape=(H * DP_BYTES,), dtype="uint8",
                    )
                    T.compute.duplicate(
                        0, dst=packet_ub[dispatch_buffer_slot, 0:COMM_BLOCKS, 0:512],
                        count=COMM_PACKET_BYTES, shape=(COMM_BLOCKS, 512), dtype="uint8",
                    )
                    T.compute.duplicate(
                        0, dst=payload_pack_ub[dispatch_buffer_slot, 0:COMM_PAYLOAD_BYTES],
                        count=COMM_PAYLOAD_BYTES, shape=(COMM_PAYLOAD_BYTES,), dtype="uint8",
                    )
                    T.compute.data_copy_pad(
                        payload_bytes[0:H * DP_BYTES],
                        dst=payload_pack_ub[dispatch_buffer_slot, 0:H * DP_BYTES],
                        overload="ext_params", block_count=1, block_len=H * DP_BYTES,
                    )
                    T.compute.data_copy_pad(
                        payload_pack_ub[dispatch_buffer_slot, 0:COMM_PAYLOAD_BYTES],
                        dst=packet_ub[dispatch_buffer_slot, 0:COMM_BLOCKS, 0:480],
                        overload="ext_params", block_count=COMM_BLOCKS,
                        block_len=480, dst_stride=32,
                    )
                    packed_flags = T.compute.reinterpret_cast(
                        packet_flag_fp32_ub[dispatch_buffer_slot, 0:COMM_BLOCKS, 0:8],
                        shape=(COMM_BLOCKS, 32), dtype="uint8",
                    )
                    T.compute.source_event(
                        event_kind="cann_v3_combine_pack_token_copy_mapping",
                        source_location="V3/combine_v2/op_kernel/arch35/moe_distribute_combine_v2_a5_mte.h:ExpertAlltoAllDispatchPackToken/Copy",
                        scope="one_token_topk",
                        repeat_count=2,
                        request_bytes=COMM_PACKET_BYTES,
                        details="The source's two Copy calls (64+56 float words per 512B block) are represented by interleaved UB2UB payload and flag placement; no unsupported vector Copy duration is invented.",
                    )
                    T.compute.data_copy_pad(
                        packed_flags[0:COMM_BLOCKS, 0:32],
                        dst=packet_ub[dispatch_buffer_slot, 0:COMM_BLOCKS, 480:512],
                        overload="ext_params", block_count=COMM_BLOCKS,
                        block_len=32, dst_stride=480,
                    )
                    T.compute.data_copy(
                        packet_ub[dispatch_buffer_slot, 0:COMM_BLOCKS, 0:512],
                        dst=window_send[idx_ub[0], idx_ub[1], idx_ub[2], 0:COMM_BLOCKS, 0:512],
                        overload="params", block_count=1, block_len=COMM_PACKET_BYTES,
                        transport="remote_window",
                    )
                    T.compute.source_event(
                        event_kind="cann_v3_combine_send_token_remote_visibility",
                        source_location="V3/combine_v2/op_kernel/arch35/moe_distribute_combine_v2_a5_mte.h:ExpertAlltoAllDispatchSendToken",
                        scope="rank_to_origin_rank",
                        repeat_count=1,
                        request_bytes=COMM_PACKET_BYTES,
                        runtime_dependent=True,
                        details="Remote Window DataCopy is explicit; link bandwidth, remote visibility and completion latency are not present in the supplied TileSim A5 target parameters.",
                    )
            T.compute.pipe_barrier(pipe="PIPE_ALL", core_type="AIV")

        # Receive phase: recv AIVs handle early tokens; send AIVs also handle
        # the late token range, matching LocalWindowSplitCoreCal.
        if core_id >= send_aiv_num:
            receive_aiv_num = recv_aiv_num
            receive_token_num = early_token_num
            begin_index = 0
            new_aiv_id = core_id - send_aiv_num
        else:
            receive_aiv_num = send_aiv_num
            receive_token_num = B - early_token_num
            begin_index = early_token_num
            new_aiv_id = core_id
        my_recv_count = receive_token_num // receive_aiv_num
        recv_remainder = receive_token_num % receive_aiv_num
        if new_aiv_id < recv_remainder:
            my_recv_count = my_recv_count + 1

        T.compute.source_event(
            event_kind="cann_v3_combine_receive_token_range",
            source_location="V3/combine_v2/op_kernel/arch35/moe_distribute_combine_v2_a5_mte.h:LocalWindowSplitCoreCal/LocalWindowCopy",
            scope="all_AIVs",
            repeat_count=1,
            details="Both AIV groups receive a disjoint contiguous token range; the early/late split is the source quotient/remainder allocation.",
        )
        for local_token in T.serial(T.ceildiv(B, T.min(recv_aiv_num, send_aiv_num))):
            if local_token < my_recv_count:
                token_id = begin_index + new_aiv_id + local_token * receive_aiv_num
                receive_buffer_slot = token_id % BUFFER_NUM
                T.compute.duplicate(
                    0.0, dst=accum_ub[receive_buffer_slot, 0:H], count=H,
                    shape=(H,), dtype="float32",
                )
                for topk_id in T.serial(K):
                    # Poll only the 32B flag area in each 512B packet block.
                    T.compute.data_copy_pad(
                        window_recv[token_id, topk_id, 0:COMM_BLOCKS, 480:512],
                        dst=flag_ub[receive_buffer_slot, 0:COMM_FLAG_BYTES],
                        overload="ext_params", block_count=COMM_BLOCKS,
                        block_len=32, src_stride=480,
                        transport="local",
                    )
                    T.compute.source_event(
                        event_kind="cann_v3_combine_check_packed_token_arrive",
                        source_location="V3/combine_v2/op_kernel/arch35/moe_distribute_combine_v2_a5_mte.h:CheckPackedTokenArrive/WaitDispatch",
                        scope="one_token_topk",
                        repeat_count=1,
                        runtime_dependent=True,
                        details="The source compares all eight float flags in every split block and polls until all are ready; one minimum poll is represented without inventing remote-wait latency.",
                    )
                    # Copy 480B payload sections, skipping each 32B flag area.
                    T.compute.data_copy_pad(
                        window_recv[token_id, topk_id, 0:COMM_BLOCKS, 0:480],
                        dst=payload_bytes_ub[receive_buffer_slot, 0:COMM_PAYLOAD_BYTES],
                        overload="ext_params", block_count=COMM_BLOCKS,
                        block_len=480, src_stride=32,
                        transport="local",
                    )
                    payload_ub = T.compute.reinterpret_cast(
                        payload_bytes_ub[receive_buffer_slot, 0:H * DP_BYTES],
                        shape=(H,), dtype=DTYPE_PAYLOAD,
                    )
                    T.compute.data_copy_pad(
                        expert_scales[token_id, topk_id], dst=scale_ub[receive_buffer_slot, 0:1],
                        overload="ext_params", block_count=1, block_len=4,
                    )
                    payload_fp32 = T.compute.cast(
                        payload_ub[0:H], shape=(H,), dtype="float32",
                    )
                    weighted_payload = T.compute.muls(
                        payload_fp32[0:H], scale_ub[receive_buffer_slot, 0],
                        shape=(H,), dtype="float32",
                    )
                    T.compute.add(
                        weighted_payload[0:H], accum_ub[receive_buffer_slot, 0:H],
                        dst=accum_ub[receive_buffer_slot, 0:H], shape=(H,), dtype="float32",
                    )
                    # Clear only the local Window flag bytes; payload is retained.
                    T.compute.data_copy_pad(
                    flag_clear_ub[receive_buffer_slot, 0:COMM_FLAG_BYTES],
                        dst=window_recv[token_id, topk_id, 0:COMM_BLOCKS, 480:512],
                        overload="ext_params", block_count=COMM_BLOCKS,
                        block_len=32, dst_stride=480,
                        transport="local",
                    )
                output_cast = T.compute.cast(
                    accum_ub[receive_buffer_slot, 0:H], shape=(H,), dtype=DTYPE_X,
                )
                T.compute.data_copy_pad(
                    output_cast[0:H], dst=x_out[token_id, 0:H],
                    overload="ext_params", block_count=1, block_len=H * DX_BYTES,
                )
                T.compute.source_event(
                    event_kind="cann_v3_combine_update_local_status",
                    source_location="V3/combine_v2/op_kernel/arch35/moe_distribute_combine_v2_a5_mte.h:LocalWindowCopy/UpdateStatus",
                    scope="AIV",
                    repeat_count=1,
                    details="The source updates per-AIV progress/status after local token accumulation; the status record is an internal workspace side effect.",
                )
                T.compute.set_value(
                    token_id + 1, dst=status_progress_ub[0:1],
                    dependency_source="scalar_ub",
                )
                T.compute.data_copy_pad(
                    status_progress_ub[0:1], dst=self_status_gm[core_id, 1:2],
                    overload="ext_params", block_count=1, block_len=4,
                )
