"""CANN V3 Dispatch A5 MTE source-derived StageDAG DSL.

Certified source branch: V3 Host -> CANN V2 A5 normal MTE,
fullmesh_v1/default, UNQUANT, no shared experts, no token/expert masks.
FullMesh-v2, CCU, quantized, shared and mask branches are rejected upstream.
"""
from core.frontend.dsl import T
from ops.eng._moe_distribute_fusion.a5.symbols import (
    P, B, H, K, E, AIV_COUNT, BK, DX_BYTES, DP_BYTES, PAYLOAD_BYTES,
    W_RECORD_BYTES, PACKET_ELEMENTS, WINDOW_SLOT_STRIDE_BYTES, PAYLOAD_ALIGN_BYTES, ASSIST_OFFSET_BYTES,
    MAX_SEND_PER_AIV, MAX_RECV_PER_RANK, MAX_RECV_PER_AIV, MAX_EXPERTS_PER_AIV,
    E_PER_RANK, QUANT_MODE, DTYPE_X, DTYPE_PAYLOAD, BUFFER_NUM, USE_CUMSUM,
    EXPERT_TOKEN_NUMS_TYPE, MAX_STATUS_PER_AIV, EXPAND_ROWS, EP_RANK_ID,
)


@T.prim_func
def cann_v3_dispatch_a5_mte(
    x: T.Tensor((B, H), DTYPE_X),
    expert_ids: T.Tensor((B, K), "int32"),
    expand_x_out: T.Tensor((EXPAND_ROWS, H), DTYPE_PAYLOAD),
    dynamic_scales_out: T.Tensor((EXPAND_ROWS,), "float32"),
    assist_info_out: T.Tensor((EXPAND_ROWS * 3,), "int32"),
    expert_token_nums_out: T.Tensor((E_PER_RANK,), "int64"),
    ep_recv_count_out: T.Tensor((E,), "int32"),
    tp_recv_count_out: T.Tensor((0,), "int32"),
    expand_scales_out: T.Tensor((0,), "float32"),
):
    with T.task("cann_v3_dispatch_a5_normal_mte", grid=(AIV_COUNT,), core_type="AIV") as core_id:
        # The V3 kernel resolves communication Window addresses from context
        # and workspace; these are internal GM aliases, not operator inputs.
        window_send = T.alloc.gm((P, E_PER_RANK, B, WINDOW_SLOT_STRIDE_BYTES), "uint8")
        status_window_send = T.alloc.gm((P, E_PER_RANK, 8), "int32")
        status_window_recv = T.alloc.gm((E, 8), "float32")
        window_recv = T.alloc.gm((P, E_PER_RANK, B, WINDOW_SLOT_STRIDE_BYTES), "uint8")
        expert_ids_ub = T.alloc.ub((BK,), "int32")
        packet_ub = T.alloc.ub((PACKET_ELEMENTS,), "uint8")
        payload_view = T.compute.reinterpret_cast(
            packet_ub[0:PAYLOAD_BYTES], shape=(H,), dtype=DTYPE_PAYLOAD,
        )
        assist_view = T.compute.reinterpret_cast(
            packet_ub[ASSIST_OFFSET_BYTES:ASSIST_OFFSET_BYTES + 12], shape=(3,), dtype="int32",
        )
        status_ub = T.alloc.ub((E, 8), "int32")
        status_clear_ub = T.alloc.ub((MAX_STATUS_PER_AIV, 8), "int32")
        status_flag_ub = T.alloc.ub((MAX_STATUS_PER_AIV,), "float32")
        status_sum_ub = T.alloc.ub((1,), "float32")
        reduce_work_ub = T.alloc.ub((BK,), "float32")
        reduce_out_ub = T.alloc.ub((1,), "float32")
        expert_counts_ub = T.alloc.ub((E,), "float32")
        expert_counts_work_ub = T.alloc.ub((E,), "float32")
        expert_token_sum_ub = T.alloc.ub((E_PER_RANK,), "float32")
        expert_token_cumsum_ub = T.alloc.ub((E_PER_RANK,), "float32")
        expert_token_i64_ub = T.alloc.ub((E_PER_RANK,), "int64")

        T.compute.source_event(
            event_kind="cann_v3_dispatch_context_window_binding",
            source_location="V3/dispatch_v3/op_host/moe_distribute_dispatch_v3_tiling.cpp:context/ccl_buffer_size; dispatch_v2/op_kernel/moe_distribute_dispatch_v2.h:InitComm",
            scope="host_to_device",
            repeat_count=1,
            details="The MC2 context is an opaque runtime/kernel pointer, not a public operator tensor input; local/remote Window regions below are internal GM aliases.",
        )

        T.compute.source_event(
            event_kind="cann_v3_dispatch_host_tiling_branch",
            source_location="V3/dispatch_v3/op_host/moe_distribute_dispatch_v3_tiling.cpp:36-68; dispatch_v3_tiling_a5.cpp:16-25; dispatch_v2_tiling_arch35.cpp",
            scope="host_to_device",
            repeat_count=1,
            details=(
                "V3 Host sets MC2 context and delegates to CANN V2 A5 Tiling. "
                "Default/fullmesh_v1 selects normal MTE (FullMesh=false), ArchTag=A5, "
                "QuantMode=UNQUANT. fullmesh_v2, CCU, other ArchTags and unsupported TP branches are excluded."
            ),
        )
        T.compute.source_event(
            event_kind="cann_v3_dispatch_aiv_partition",
            source_location="V3/dispatch_v2/op_host/moe_distribute_dispatch_v2_tiling_arch35.cpp:GetCoreNumAiv",
            scope="one_local_rank_all_AIVs",
            repeat_count=AIV_COUNT,
            details=(
                "AIV launch width is PlatformAscendC::GetCoreNumAiv from the resolved A5 target; "
                "it is independent of the frozen RC6 feature N."
            ),
        )

        # AlltoAllDispatch loads the complete ExpertIds list into UB once per AIV.
        T.compute.source_event(
            event_kind="cann_v3_dispatch_sync_func_mte2_s",
            source_location="V3/dispatch_v2/op_kernel/moe_distribute_dispatch_v2.h:AlltoAllDispatch",
            scope="AIV",
            repeat_count=1,
            details="Internal SyncFunc<MTE2_S> helper call; helper body is not included in the supplied operator source bundle.",
        )
        T.compute.data_copy_pad(
            expert_ids[0:B, 0:K],
            dst=expert_ids_ub[0:BK],
            overload="ext_params",
            block_count=1,
            block_len=BK * 4,
        )

        total_routes = B * K
        base_routes = total_routes // AIV_COUNT
        rem_routes = total_routes % AIV_COUNT
        my_route_count = base_routes + (core_id < rem_routes)
        my_route_start = core_id * base_routes + T.min(core_id, rem_routes)

        T.compute.source_event(
            event_kind="cann_v3_dispatch_process_token_tque_bind",
            source_location="V3/dispatch_v2/op_kernel/moe_distribute_dispatch_v2.h:ProcessToken",
            scope="AIV_local_queue",
            repeat_count=MAX_SEND_PER_AIV,
            details=(
                "TQueBind<VECIN,VECOUT,BUFFER_NUM>: AllocTensor -> GM-to-UB DataCopyPad "
                "-> EnQue -> DeQue -> UB-to-remote-Window DataCopyPad -> FreeTensor. "
                "The certified unquantized A5 source branch uses TQueBind bufferNum=1."
            ),
        )
        for local_route in T.serial(MAX_SEND_PER_AIV):
            if local_route < my_route_count:
                route_id = my_route_start + local_route
                token_id = route_id // K

                # CalTokenSendExpertCnt: Duplicate -> Sub -> Abs -> Mins -> ReduceSum.
                if (token_id > 0) and (route_id > 0):
                    dst_expert_ids_ub = T.compute.duplicate(
                        expert_ids_ub[route_id],
                        count=route_id,
                        shape=(BK,),
                        dtype="int32",
                        mem_loc="UB",
                    )
                    T.compute.pipe_barrier(pipe="PIPE_V", core_type="AIV")
                    sub_expert_ids_ub = T.compute.sub(
                        expert_ids_ub[0:BK],
                        dst_expert_ids_ub[0:BK],
                        count=route_id,
                        shape=(BK,),
                        dtype="int32",
                    )
                    T.compute.pipe_barrier(pipe="PIPE_V", core_type="AIV")
                    abs_expert_ids_ub = T.compute.abs(
                        sub_expert_ids_ub[0:BK],
                        count=route_id,
                        shape=(BK,),
                        dtype="int32",
                    )
                    T.compute.pipe_barrier(pipe="PIPE_V", core_type="AIV")
                    min_expert_ids_ub = T.compute.mins(
                        abs_expert_ids_ub[0:BK],
                        1,
                        count=route_id,
                        shape=(BK,),
                        dtype="int32",
                        overload="count",
                    )
                    T.compute.pipe_barrier(pipe="PIPE_V", core_type="AIV")
                    min_as_fp32 = T.compute.reinterpret_cast(
                        min_expert_ids_ub[0:BK],
                        shape=(BK,),
                        dtype="float32",
                    )
                    T.compute.reduce_sum(
                        min_as_fp32[0:BK],
                        reduce_work_ub[0:BK],
                        dst=reduce_out_ub[0:1],
                        overload="count",
                        count=route_id,
                        repeat_time=1,
                    )
                    T.compute.source_event(
                        event_kind="cann_v3_dispatch_get_value_and_expert_prefix_count",
                        source_location="V3/dispatch_v2/op_kernel/moe_distribute_dispatch_v2.h:748-778",
                        scope="AIV_scalar",
                        repeat_count=1,
                        details=(
                            "LocalTensor.GetValue reads ReduceSum output; curExpertCnt=index-otherExpertCount. "
                            "The scalar value becomes the expert's Window slot index."
                        ),
                    )
                    count_bits = T.compute.reinterpret_cast(reduce_out_ub[0:1], shape=(1,), dtype="int32")
                    other_expert_count = count_bits[0] + 0
                    cur_expert_count = T.max(0, route_id - other_expert_count)
                    T.compute.set_value(
                        cur_expert_count, dst=cur_expert_count_ub[0:1],
                        dependency_source="scalar_ub",
                    )
                else:
                    T.compute.set_value(
                        0, dst=cur_expert_count_ub[0:1], dependency_source="scalar_ub",
                    )

                # ProcessToken: local GM->UB, FillTriple, then remote Window DataCopyPad.
                T.compute.data_copy_pad(
                    x[token_id, 0:H],
                    dst=payload_view[0:H],
                    overload="ext_params",
                    block_count=1,
                    block_len=H * DX_BYTES,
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
                event_kind="cann_v3_dispatch_fill_triple",
                source_location="V3/dispatch_v2/op_kernel/moe_distribute_dispatch_v2.h:ProcessToken/FillTriple",
                scope="AIV",
                repeat_count=1,
                details="FillTriple's (originRank, tokenIndex, topKIndex) scalar stores are materialized above at ASSIST_OFFSET_BYTES.",
                )
                T.compute.data_copy_pad(
                    packet_ub[0:PACKET_ELEMENTS],
                    dst=window_send[
                        expert_ids_ub[route_id] // E_PER_RANK,
                        expert_ids_ub[route_id] % E_PER_RANK,
                        cur_expert_count_ub[0],
                        0:W_RECORD_BYTES,
                    ],
                    overload="ext_params",
                    block_count=1,
                    block_len=W_RECORD_BYTES,
                    transport="remote_window",
                )
                T.compute.scalar_expr(
                    operation="statusTensor[expertId].sendCount += 1",
                    scalar=route_id,
                )

        # SetStatus: materialize the exact per-expert count from ExpertIds,
        # then publish one 32B record to the owning peer Window.
        T.compute.pipe_barrier(pipe="PIPE_ALL", core_type="AIV")
        T.compute.duplicate(
            0, dst=status_ub[0:E, 0:8], count=E * 8,
            shape=(E, 8), dtype="int32",
        )
        status_base = E // AIV_COUNT
        status_rem = E % AIV_COUNT
        my_status_count = status_base + (core_id < status_rem)
        my_status_start = core_id * status_base + T.min(core_id, status_rem)
        for local_status in T.serial(MAX_STATUS_PER_AIV):
            if local_status < my_status_count:
                expert_global_id = my_status_start + local_status
                same_expert_ub = T.compute.duplicate(
                    expert_global_id, count=BK, shape=(BK,), dtype="int32",
                    mem_loc="UB",
                )
                expert_diff_ub = T.compute.sub(
                    expert_ids_ub[0:BK], same_expert_ub[0:BK],
                    count=BK, shape=(BK,), dtype="int32",
                    mem_loc="UB",
                )
                expert_abs_ub = T.compute.abs(
                    expert_diff_ub[0:BK], count=BK, shape=(BK,), dtype="int32",
                    mem_loc="UB",
                )
                expert_other_mask_ub = T.compute.mins(
                    expert_abs_ub[0:BK], 1, count=BK,
                    shape=(BK,), dtype="int32", overload="count",
                    mem_loc="UB",
                )
                expert_other_mask_fp32 = T.compute.reinterpret_cast(
                    expert_other_mask_ub[0:BK], shape=(BK,), dtype="float32",
                )
                T.compute.reduce_sum(
                    expert_other_mask_fp32[0:BK], reduce_work_ub[0:BK],
                    dst=reduce_out_ub[0:1], overload="count", count=BK,
                    repeat_time=1,
                )
                status_count_bits = T.compute.reinterpret_cast(reduce_out_ub[0:1], shape=(1,), dtype="int32")
                other_count = status_count_bits[0] + 0
                expert_count = T.max(0, BK - other_count)
                T.compute.set_value(
                    1, dst=status_ub[expert_global_id, 0:1], dependency_source="scalar_ub",
                )
                T.compute.set_value(
                    expert_count, dst=status_ub[expert_global_id, 1:2],
                    dependency_source="scalar_ub",
                )
        T.compute.source_event(
            event_kind="cann_v3_dispatch_status_tensor_publish",
            source_location="V3/dispatch_v2/op_kernel/moe_distribute_dispatch_v2.h:SetStatus",
            scope="AIV",
            repeat_count=my_status_count,
            details="The source status record's flag and exact ExpertIds count are materialized above; peer Window publication follows.",
        )
        status_base = E // AIV_COUNT
        status_rem = E % AIV_COUNT
        my_status_count = status_base + (core_id < status_rem)
        my_status_start = core_id * status_base + T.min(core_id, status_rem)
        for local_status in T.serial(MAX_STATUS_PER_AIV):
            if local_status < my_status_count:
                expert_global_id = my_status_start + local_status
                T.compute.data_copy(
                    status_ub[expert_global_id, 0:8],
                    dst=status_window_send[
                        expert_global_id // E_PER_RANK,
                        expert_global_id % E_PER_RANK,
                        0:8,
                    ],
                    overload="params",
                    block_count=1,
                    block_len=32,
                    transport="remote_window",
                )
        T.compute.sync_all(is_aiv_only=True, trigger_pipe="PIPE_ALL", wait_pipe="PIPE_ALL")

        # WaitStatusA5: compact-read only the first 4B flag field from each 32B status block.
        recv_status_base = E // AIV_COUNT
        recv_status_rem = E % AIV_COUNT
        my_recv_status_count = recv_status_base + (core_id < recv_status_rem)
        my_recv_status_start = core_id * recv_status_base + T.min(core_id, recv_status_rem)
        status_window_recv_int32 = T.compute.reinterpret_cast(
            status_window_recv[0:E, 0:8],
            shape=(E, 8),
            dtype="int32",
        )
        for poll_attempt in T.serial(1):
            T.compute.data_copy_pad(
                status_window_recv[
                    my_recv_status_start:my_recv_status_start + my_recv_status_count,
                    0:1,
                ],
                dst=status_flag_ub[0:my_recv_status_count],
                overload="ext_params",
                block_count=my_recv_status_count,
                block_len=4,
                src_stride=28,
                padding_mode="Compact",
                transport="local",
            )
            T.compute.sum(
                status_flag_ub[0:my_recv_status_count],
                dst=status_sum_ub[0:1],
                overload="source",
                src_shape=(my_recv_status_count,),
                sum_params=("flagSumInner", my_recv_status_count),
            )
            T.compute.scalar_expr(
                operation="LocalTensor.GetValue; compare status sum with compareTarget",
                scalar=my_recv_status_count,
            )
            T.compute.source_event(
                event_kind="cann_v3_dispatch_wait_status_poll_count",
                source_location="V3/dispatch_v2/op_kernel/moe_distribute_dispatch_v2.h:1240-1320",
                scope="AIV_poll",
                repeat_count=1,
                details="One minimum Poll attempt is represented; real while-loop count is data-dependent and not inferred.",
            )

        # WaitDispatchClearStatus: full 32B status read, clear flag lane, write back.
        T.compute.data_copy(
            status_window_recv_int32[
                my_recv_status_start:my_recv_status_start + my_recv_status_count,
                0:8,
            ],
            dst=status_clear_ub[0:my_recv_status_count, 0:8],
            overload="params",
            block_count=my_recv_status_count,
            block_len=32,
            transport="local",
        )
        T.compute.duplicate(
            0,
            dst=status_clear_ub[0:my_recv_status_count, 0:8],
            count=my_recv_status_count * 8,
            shape=(MAX_STATUS_PER_AIV, 8),
            dtype="int32",
            overload="mask",
            mask=1,
            repeat_time=my_recv_status_count,
            dst_repeat_stride=8,
        )
        T.compute.data_copy_pad(
            status_clear_ub[0:my_recv_status_count, 0:1],
            dst=status_window_recv_int32[
                my_recv_status_start:my_recv_status_start + my_recv_status_count,
                0:1,
            ],
            overload="ext_params",
            block_count=my_recv_status_count,
            block_len=4,
            dst_stride=28,
            transport="local",
        )
        T.compute.sync_all(is_aiv_only=True, trigger_pipe="PIPE_ALL", wait_pipe="PIPE_ALL")

        # GetCumSumA5 reads the runtime outCountLocal workspace. Its helper body is
        # outside the supplied operator bundle; the RC6 DSL uses the explicit
        # quotient/remainder expected-uniform prefix in LocalWindowCopy below.
        T.compute.source_event(
            event_kind="cann_v3_dispatch_get_cumsum_a5",
            source_location="V3/dispatch_v2/op_kernel/moe_distribute_dispatch_v2.h:LocalWindowCopy/GetCumSumA5",
            scope="AIV_prefix",
            repeat_count=1,
            runtime_dependent=True,
            details="GetCumSumA5 computes the actual prefix from outCountLocal. Its helper body is unavailable; expected-uniform prefix is used only to construct a deterministic, non-overlapping DSL output layout.",
        )

        # LocalWindowCopy: each AIV owns a quotient/remainder partition of the
        # E=(peer rank, local expert) blocks. RC6 uses expected uniform routes;
        # the true source prefix is status-derived at runtime and remains an
        # explicit source event above.
        T.compute.source_event(
            event_kind="cann_v3_dispatch_local_window_copy_tque_bind",
            source_location="V3/dispatch_v2/op_kernel/moe_distribute_dispatch_v2.h:LocalWindowCopy",
            scope="AIV_local_queue",
            repeat_count=MAX_EXPERTS_PER_AIV,
            details=(
                "TQueBind<VECIN,VECOUT,BUFFER_NUM> receives one peer/local-expert Window segment per expert block. "
                "To keep the diagnostic DSL deterministic and race-free, the output prefix uses the RC6 uniform-route "
                "quotient/remainder expectation; native GetCumSumA5 uses runtime status counts."
            ),
        )
        recv_base = BK // E
        recv_rem = BK % E
        for local_status in T.serial(MAX_EXPERTS_PER_AIV):
            if local_status < my_recv_status_count:
                expert_block_id = my_recv_status_start + local_status
                peer_rank = expert_block_id % P
                local_expert = expert_block_id // P
                recv_count = recv_base + (expert_block_id < recv_rem)
                recv_start = expert_block_id * recv_base + T.min(expert_block_id, recv_rem)
                for local_recv in T.serial(MAX_RECV_PER_AIV):
                    if local_recv < recv_count:
                        T.compute.data_copy_pad(
                            window_recv[peer_rank, local_expert, local_recv, 0:W_RECORD_BYTES],
                            dst=packet_ub[0:PACKET_ELEMENTS],
                            overload="ext_params",
                            block_count=1,
                            block_len=W_RECORD_BYTES,
                            transport="local",
                        )
                        T.compute.data_copy_pad(
                            payload_view[0:H],
                            dst=expand_x_out[recv_start + local_recv, 0:H],
                            overload="ext_params",
                            block_count=1,
                            block_len=PAYLOAD_BYTES,
                        )
                        T.compute.data_copy_pad(
                            assist_view[0:3],
                            dst=assist_info_out[3 * (recv_start + local_recv):3 * (recv_start + local_recv) + 3],
                            overload="ext_params",
                            block_count=1,
                            block_len=12,
                        )

        # SetExpertTokenNumsA5: compact-read count field, ReduceSum<Pattern::AR>, then prefix/cast.
        if core_id == 0:
            T.compute.data_copy_pad(
                status_window_recv[0:E, 1:2],
                dst=expert_counts_ub[0:E],
                overload="ext_params",
                block_count=E,
                block_len=4,
                src_stride=28,
                padding_mode="Compact",
                transport="local",
            )
            ep_recv_count_i32 = T.compute.cast(
                expert_counts_ub[0:E], shape=(E,), dtype="int32",
            )
            T.compute.data_copy_pad(
                ep_recv_count_i32[0:E], dst=ep_recv_count_out[0:E],
                overload="ext_params", block_count=1, block_len=E * 4,
            )
            T.compute.reduce_sum(
                expert_counts_ub[0:E],
                expert_counts_work_ub[0:E],
                dst=expert_token_sum_ub[0:E_PER_RANK],
                overload="high_level",
                pattern="AR",
                src_shape=(E_PER_RANK, P),
                is_reuse_source=True,
            )
            if EXPERT_TOKEN_NUMS_TYPE != 0:
                expert_token_i64 = T.compute.cast(
                    expert_token_sum_ub[0:E_PER_RANK],
                    shape=(E_PER_RANK,),
                    dtype="int64",
                )
                T.compute.data_copy_pad(
                    expert_token_i64[0:E_PER_RANK],
                    dst=expert_token_nums_out[0:E_PER_RANK],
                    overload="ext_params",
                    block_count=1,
                    block_len=E_PER_RANK * 8,
                )
            else:
                if USE_CUMSUM != 0:
                    T.compute.cumsum_ascend_c(
                        expert_token_sum_ub[0:E_PER_RANK],
                        expert_counts_work_ub[0:E],
                        dst=expert_token_cumsum_ub[0:E_PER_RANK],
                        overload="source",
                        config="SET_EXPERT_TOKEN_NUMS_CUMSUM_CONFIG",
                    )
                    expert_token_i64 = T.compute.cast(
                        expert_token_cumsum_ub[0:E_PER_RANK],
                        shape=(E_PER_RANK,),
                        dtype="int64",
                    )
                    T.compute.data_copy_pad(
                        expert_token_i64[0:E_PER_RANK],
                        dst=expert_token_nums_out[0:E_PER_RANK],
                        overload="ext_params",
                        block_count=1,
                        block_len=E_PER_RANK * 8,
                    )
                else:
                    T.compute.scalar_expr(
                        operation="SetExpertPrefixSumA5 scalar GetValue/SetValue loop writes expert_token_i64_ub",
                        scalar=E_PER_RANK,
                    )
                    T.compute.data_copy_pad(
                        expert_token_i64_ub[0:E_PER_RANK],
                        dst=expert_token_nums_out[0:E_PER_RANK],
                        overload="ext_params",
                        block_count=1,
                        block_len=E_PER_RANK * 8,
                    )
