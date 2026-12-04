"""V2 LowLatency Dispatch A5 source-derived DSL.

The uploaded V2 source bundle includes the A5 device entry and device header,
not the Host tiling implementation. The DSL therefore models the device-visible
A5 path and keeps Host branch selection, SyncFunc internals, and runtime Window
visibility/poll iterations as explicit unpriced source events.
"""
from core.frontend.dsl import T
from ops.eng._moe_distribute_fusion.a5.symbols import (
    P, B, H, K, E, AIV_COUNT, BK, DX_BYTES, DP_BYTES, PAYLOAD_BYTES,
    PAYLOAD_ALIGN_BYTES, ASSIST_OFFSET_BYTES, W_RECORD_BYTES, PACKET_ELEMENTS,
    WINDOW_SLOT_STRIDE_BYTES, MAX_SEND_PER_AIV, MAX_RECV_PER_AIV,
    MAX_EXPERTS_PER_AIV, MAX_STATUS_PER_AIV, MAX_RECV_PER_RANK,
    E_PER_RANK, QUANT_MODE, DTYPE_X, DTYPE_PAYLOAD, EXPAND_ROWS,
    EP_RANK_ID, DYNAMIC_SCALES_ROWS, ACTIVE_AIV_COUNT,
)


@T.prim_func
def v2_low_latency_dispatch_a5(
    x: T.Tensor((B, H), DTYPE_X),
    expert_ids: T.Tensor((B, K), "int32"),
    expand_x_out: T.Tensor((EXPAND_ROWS, H), DTYPE_PAYLOAD),
    dynamic_scales_out: T.Tensor((DYNAMIC_SCALES_ROWS,), "float32"),
    assist_info_out: T.Tensor((EXPAND_ROWS * 3,), "int32"),
    expert_token_nums_out: T.Tensor((E_PER_RANK,), "int64"),
    ep_send_counts_out: T.Tensor((E,), "int32"),
    tp_send_counts_out: T.Tensor((0,), "int32"),
):
    with T.task("v2_dispatch_a5_send_receive", grid=(AIV_COUNT,), core_type="AIV") as core_id:
        # Workspace / HCCL Window addresses are resolved by the device kernel;
        # they are internal GM regions, not public operator inputs.
        window_send = T.alloc.gm((P, E_PER_RANK, B, WINDOW_SLOT_STRIDE_BYTES), "uint8")
        status_window_send = T.alloc.gm((P, E_PER_RANK, 8), "int32")
        status_window_recv = T.alloc.gm((E_PER_RANK, P, 8), "int32")
        window_recv = T.alloc.gm((P, E_PER_RANK, B, WINDOW_SLOT_STRIDE_BYTES), "uint8")
        expert_ids_ub = T.alloc.ub((BK,), "int32")
        x_ub = T.alloc.ub((H,), DTYPE_X)
        packet_ub = T.alloc.ub((PACKET_ELEMENTS,), "uint8")
        payload_view = T.compute.reinterpret_cast(
            packet_ub[0:PAYLOAD_BYTES], shape=(H,), dtype=DTYPE_PAYLOAD,
        )
        assist_view = T.compute.reinterpret_cast(
            packet_ub[ASSIST_OFFSET_BYTES:ASSIST_OFFSET_BYTES + 12],
            shape=(3,), dtype="int32",
        )
        duplicate_ub = T.alloc.ub((BK,), "int32")
        sub_ub = T.alloc.ub((BK,), "int32")
        abs_ub = T.alloc.ub((BK,), "int32")
        min_ub = T.alloc.ub((BK,), "int32")
        reduce_out_ub = T.alloc.ub((1,), "float32")
        reduce_work_ub = T.alloc.ub((BK,), "float32")
        cur_expert_count_ub = T.alloc.ub((1,), "int32")
        status_send_ub = T.alloc.ub((P, E_PER_RANK, 8), "int32")
        status_recv_ub = T.alloc.ub((E_PER_RANK, P, 8), "int32")
        expert_count_ub = T.alloc.ub((E_PER_RANK,), "int64")
        send_counts_ub = T.alloc.ub((E,), "int32")

        # Source Init copies the full expertIds tensor to AIV UB before routing.
        T.compute.data_copy_pad(
            expert_ids[0:B, 0:K],
            dst=expert_ids_ub[0:BK],
            overload="ext_params",
            block_count=1,
            block_len=BK * 4,
        )

        # SendToMoeExpert partitions the BK routes over AIVs using quotient/remainder.
        send_base = BK // AIV_COUNT
        send_rem = BK % AIV_COUNT
        my_send_count = send_base + (core_id < send_rem)
        my_send_start = core_id * send_base + T.min(core_id, send_rem)
        T.compute.source_event(
            event_kind="v2_dispatch_split_to_core",
            source_location="V2/moe_distribute_dispatch_v2_a5.h:SplitToCore/SendToMoeExpert",
            scope="one_local_rank_all_AIVs",
            repeat_count=my_send_count,
            details="Each AIV processes a contiguous quotient/remainder route range; route_id maps to token=route_id//K and topk=route_id%K.",
        )
        for local_route in T.serial(MAX_SEND_PER_AIV):
            if local_route < my_send_count:
                route_id = my_send_start + local_route
                token_id = route_id // K
                topk_id = route_id % K
                dst_rank = expert_ids_ub[route_id] // E_PER_RANK
                local_expert = expert_ids_ub[route_id] % E_PER_RANK

                # CalTokenSendExpertCnt: count prior occurrences of this expert in the route prefix.
                if token_id > 0 and route_id > 0:
                    T.compute.duplicate(
                        expert_ids_ub[route_id], dst=duplicate_ub[0:BK],
                        count=route_id, shape=(BK,), dtype="int32",
                    )
                    T.compute.sub(
                        expert_ids_ub[0:BK], duplicate_ub[0:BK], dst=sub_ub[0:BK],
                        count=route_id, shape=(BK,), dtype="int32",
                    )
                    T.compute.abs(
                        sub_ub[0:BK], dst=abs_ub[0:BK],
                        count=route_id, shape=(BK,), dtype="int32",
                    )
                    T.compute.mins(
                        abs_ub[0:BK], 1, dst=min_ub[0:BK],
                        count=route_id, shape=(BK,), dtype="int32",
                    )
                    min_fp32 = T.compute.reinterpret_cast(
                        min_ub[0:BK], shape=(BK,), dtype="float32",
                    )
                    T.compute.reduce_sum(
                        min_fp32[0:BK], reduce_work_ub[0:BK], dst=reduce_out_ub[0:1],
                        count=route_id, repeat_time=1,
                    )
                    T.compute.source_event(
                        event_kind="v2_dispatch_get_current_expert_count",
                        source_location="V2/moe_distribute_dispatch_v2_a5.h:CalTokenSendExpertCnt/GetValue",
                        scope="one_route",
                        repeat_count=1,
                        details="The source reads ReduceSum.GetValue() and computes curExpertCnt=route_id-otherExpertCount; scalar arithmetic and the int32 UB store are represented below.",
                    )
                    count_bits = T.compute.reinterpret_cast(reduce_out_ub[0:1], shape=(1,), dtype="int32")
                    other_expert_count = count_bits[0] + 0
                    cur_expert_count = T.max(0, route_id - other_expert_count)
                    T.compute.set_value(
                        cur_expert_count, dst=cur_expert_count_ub[0:1],
                        dependency_source="scalar_ub",
                    )
                else:
                    T.compute.set_value(0, dst=cur_expert_count_ub[0:1], dependency_source="scalar_ub")

                if QUANT_MODE == 0:
                    # Unquantized ProcessToken writes payload and the 12B assist triple into one UB record.
                    T.compute.data_copy_pad(
                        x[token_id, 0:H], dst=payload_view[0:H],
                        overload="ext_params", block_count=1, block_len=H * DX_BYTES,
                    )
                    T.compute.set_value(
                        EP_RANK_ID, dst=assist_view[0:1], dependency_source="scalar_ub",
                    )
                    T.compute.set_value(
                        token_id, dst=assist_view[1:2], dependency_source="scalar_ub",
                    )
                    T.compute.set_value(
                        topk_id, dst=assist_view[2:3], dependency_source="scalar_ub",
                    )
                    T.compute.source_event(
                        event_kind="v2_dispatch_fill_triple",
                        source_location="V2/moe_distribute_dispatch_v2_a5.h:ProcessToken/FillTriple",
                        scope="one_route",
                        repeat_count=1,
                        details="FillTriple's (originRank, tokenIndex, topKIndex) scalar stores are materialized above at ASSIST_OFFSET_BYTES.",
                    )
                elif QUANT_MODE == 1 or QUANT_MODE == 2:
                    T.compute.data_copy_pad(
                        x[token_id, 0:H], dst=x_ub[0:H],
                        overload="ext_params", block_count=1, block_len=H * DX_BYTES,
                    )
                    x_fp32 = T.compute.cast(x_ub[0:H], shape=(H,), dtype="float32")
                    x_abs = T.compute.abs(x_fp32[0:H], shape=(H,), dtype="float32")
                    x_max = T.compute.reduce_max(x_abs[0:H], axis=0, shape=(1,), dtype="float32")
                    T.compute.source_event(
                        event_kind="v2_dispatch_dynamic_quant_scale_and_pack",
                        source_location="V2/moe_distribute_dispatch_v2_a5.h:QuantProcess/QuantVariableInit",
                        scope="one_route",
                        repeat_count=1,
                        details="Cast/Abs/ReduceMax are explicit TileOps. Scalar GetValue, scale division, Muls, SetDeqScale and output quantized packing are retained as unpriced helper events because their common helper implementation is not in the supplied V2 bundle.",
                    )
                else:
                    T.compute.source_event(
                        event_kind="v2_dispatch_mx_quant_pack_unexpanded",
                        source_location="V2/moe_distribute_dispatch_v2_a5.h:MX QuantProcess",
                        scope="one_route",
                        repeat_count=1,
                        request_bytes=W_RECORD_BYTES,
                        runtime_dependent=True,
                        details="MXFP8/MXFP4 helper bodies are absent from the supplied V2 source bundle; do not infer vector work from dtype alone.",
                    )

                if QUANT_MODE != 0:
                    T.compute.set_value(
                        EP_RANK_ID, dst=assist_view[0:1], dependency_source="scalar_ub",
                    )
                    T.compute.set_value(
                        token_id, dst=assist_view[1:2], dependency_source="scalar_ub",
                    )
                    T.compute.set_value(
                        topk_id, dst=assist_view[2:3], dependency_source="scalar_ub",
                    )

                T.compute.data_copy_pad(
                    packet_ub[0:W_RECORD_BYTES],
                    dst=window_send[dst_rank, local_expert, cur_expert_count_ub[0], 0:W_RECORD_BYTES],
                    overload="ext_params",
                    block_count=1,
                    block_len=W_RECORD_BYTES,
                    transport="remote_window",
                )

        T.compute.pipe_barrier(pipe="PIPE_ALL", core_type="AIV")
        T.compute.duplicate(
            0, dst=status_send_ub[0:P, 0:E_PER_RANK, 0:8],
            count=E * 8, shape=(P, E_PER_RANK, 8), dtype="int32",
        )
        status_base = E // AIV_COUNT
        status_rem = E % AIV_COUNT
        my_status_count = status_base + (core_id < status_rem)
        my_status_start = core_id * status_base + T.min(core_id, status_rem)
        for local_status in T.serial(MAX_EXPERTS_PER_AIV):
            if local_status < my_status_count:
                expert_global_id = my_status_start + local_status
                T.compute.duplicate(
                    expert_global_id, dst=duplicate_ub[0:BK],
                    count=BK, shape=(BK,), dtype="int32",
                )
                T.compute.sub(
                    expert_ids_ub[0:BK], duplicate_ub[0:BK], dst=sub_ub[0:BK],
                    count=BK, shape=(BK,), dtype="int32",
                )
                T.compute.abs(
                    sub_ub[0:BK], dst=abs_ub[0:BK], count=BK,
                    shape=(BK,), dtype="int32",
                )
                T.compute.mins(
                    abs_ub[0:BK], 1, dst=min_ub[0:BK], count=BK,
                    shape=(BK,), dtype="int32",
                )
                min_fp32 = T.compute.reinterpret_cast(
                    min_ub[0:BK], shape=(BK,), dtype="float32",
                )
                T.compute.reduce_sum(
                    min_fp32[0:BK], reduce_work_ub[0:BK], dst=reduce_out_ub[0:1],
                    count=BK, repeat_time=1,
                )
                status_count_bits = T.compute.reinterpret_cast(reduce_out_ub[0:1], shape=(1,), dtype="int32")
                other_count = status_count_bits[0] + 0
                expert_count = T.max(0, BK - other_count)
                dst_rank = expert_global_id // E_PER_RANK
                local_expert = expert_global_id % E_PER_RANK
                T.compute.set_value(
                    1, dst=status_send_ub[dst_rank, local_expert, 0:1],
                    dependency_source="scalar_ub",
                )
                T.compute.set_value(
                    expert_count, dst=status_send_ub[dst_rank, local_expert, 1:2],
                    dependency_source="scalar_ub",
                )
        T.compute.source_event(
            event_kind="v2_dispatch_set_status",
            source_location="V2/moe_distribute_dispatch_v2_a5.h:SetStatus",
            scope="local_rank",
            repeat_count=my_status_count,
            request_bytes=my_status_count * 32,
            details="SetStatus materializes per-peer/local-expert counts and status flags; SyncFunc internals remain an explicit unpriced helper event.",
        )
        T.compute.sync_all(is_aiv_only=True, trigger_pipe="PIPE_ALL", wait_pipe="PIPE_ALL")
        for local_status in T.serial(MAX_EXPERTS_PER_AIV):
            if local_status < my_status_count:
                expert_global_id = my_status_start + local_status
                peer_rank = expert_global_id // E_PER_RANK
                local_expert = expert_global_id % E_PER_RANK
                T.compute.data_copy(
                    status_send_ub[peer_rank, local_expert, 0:8],
                    dst=status_window_send[peer_rank, local_expert, 0:8],
                    count=8, transport="remote_window",
                )
        T.compute.data_copy_pad(
            status_window_recv[0:E_PER_RANK, 0:P, 0:8],
            dst=status_recv_ub[0:E_PER_RANK, 0:P, 0:8],
            overload="ext_params",
            block_count=E,
            block_len=32,
            transport="local",
        )
        T.compute.source_event(
            event_kind="v2_dispatch_wait_dispatch_poll",
            source_location="V2/moe_distribute_dispatch_v2_a5.h:WaitDispatch",
            scope="cross_rank_status",
            repeat_count=1,
            request_bytes=E * 32,
            runtime_dependent=True,
            details="One minimum status check is represented; the actual poll loop terminates on peer visibility and is runtime-dependent.",
        )

        # LocalWindowCopy assigns each (peer rank, local expert) Window block to an AIV.
        recv_base = BK // E
        recv_rem = BK % E
        status_base = E // AIV_COUNT
        status_rem = E % AIV_COUNT
        my_status_count = status_base + (core_id < status_rem)
        my_status_start = core_id * status_base + T.min(core_id, status_rem)
        T.compute.source_event(
            event_kind="v2_dispatch_local_window_copy_prefix",
            source_location="V2/moe_distribute_dispatch_v2_a5.h:LocalWindowCopy/GetCumSum",
            scope="AIV_local_queue",
            repeat_count=MAX_EXPERTS_PER_AIV,
            details="The source prefix is computed from runtime status counts; the deterministic DSL uses the RC6 uniform-route quotient/remainder prefix over E peer/expert blocks.",
        )
        for local_status in T.serial(MAX_EXPERTS_PER_AIV):
            if local_status < my_status_count:
                expert_block_id = my_status_start + local_status
                peer_rank = expert_block_id % P
                local_expert = expert_block_id // P
                recv_count = recv_base + (expert_block_id < recv_rem)
                recv_start = expert_block_id * recv_base + T.min(expert_block_id, recv_rem)
                # LocalWindowCopy emits receive-side cumulative counts, not sender counts.
                # Uniform-route scenario only: exact GetCumSum depends on runtime status.
                T.compute.set_value(recv_start + recv_count, dst=send_counts_ub[local_status:local_status + 1], dependency_source="scalar_ub")
                for local_recv in T.serial(MAX_RECV_PER_AIV):
                    if local_recv < recv_count:
                        T.compute.data_copy_pad(
                            window_recv[peer_rank, local_expert, local_recv, 0:W_RECORD_BYTES],
                            dst=packet_ub[0:W_RECORD_BYTES],
                            overload="ext_params", block_count=1,
                            block_len=W_RECORD_BYTES, transport="local",
                        )
                        T.compute.source_event(
                            event_kind="v2_dispatch_unpack_window_record",
                            source_location="V2/moe_distribute_dispatch_v2_a5.h:LocalWindowCopy",
                            scope="one_received_route",
                            repeat_count=1,
                            request_bytes=W_RECORD_BYTES,
                            details="Unpack payload/quant scale/assist triple; quantized unpack helpers remain explicit unpriced source events.",
                        )
                        T.compute.data_copy_pad(
                            payload_view[0:H],
                            dst=expand_x_out[recv_start + local_recv, 0:H],
                            overload="ext_params", block_count=1,
                            block_len=PAYLOAD_BYTES,
                        )
                        T.compute.data_copy_pad(
                            assist_view[0:3],
                            dst=assist_info_out[3 * (recv_start + local_recv):3 * (recv_start + local_recv) + 3],
                            overload="ext_params", block_count=1,
                            block_len=12,
                        )

        if my_status_count > 0:
            T.compute.data_copy_pad(
                send_counts_ub[0:my_status_count],
                dst=ep_send_counts_out[my_status_start:my_status_start + my_status_count],
                overload="ext_params", block_count=1, block_len=my_status_count * 4,
            )
        T.compute.sync_all(is_aiv_only=True, trigger_pipe="PIPE_ALL", wait_pipe="PIPE_ALL")
        # Source UpdateTokenNumsOut uses private AIV workspaces and lastCore compaction.
        if core_id == ACTIVE_AIV_COUNT - 1:
            T.compute.sum(
                status_recv_ub[0:E_PER_RANK, 0:P, 1],
                dst=expert_count_ub[0:E_PER_RANK],
                axis=1,
                shape=(E_PER_RANK,),
                dtype="int64",
            )
            T.compute.source_event(
                event_kind="v2_dispatch_token_nums_private_workspace_and_last_core_compaction",
                source_location="V2/moe_distribute_dispatch_v2_a5.h:UpdateTokenNumsOut",
                scope="lastCore_after_SyncAll",
                repeat_count=1,
                details="The source writes cache-line-aligned private slots, synchronizes, then lastCore compacts int64 expertTokenNumsOut; this DSL retains the reduction and records the private-workspace compaction event.",
            )
            T.compute.source_event(
                event_kind="v2_dispatch_ep_send_counts_output",
                source_location="V2/moe_distribute_dispatch_v2_a5.h:UpdateTokenNumsOut",
                scope="rank_major_expert_prefix",
                repeat_count=E,
                details="The int32 epSendCountsOut table is the receiver prefix-count contract consumed by V2 Combine; uniform-route prefix is a scenario, not runtime GetCumSum parity.",
            )
            T.compute.data_copy_pad(
                expert_count_ub[0:E_PER_RANK],
                dst=expert_token_nums_out[0:E_PER_RANK],
                overload="ext_params",
                block_count=1,
                block_len=E_PER_RANK * 8,
            )
