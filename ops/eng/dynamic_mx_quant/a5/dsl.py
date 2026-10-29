"""Source-aligned BF16 tail-axis DynamicMxQuant DSL for A5/Arch35."""
from __future__ import annotations

from core.frontend.dsl import T


(
    ROW,
    COL,
    COL_PACKED,
    SCALE_COL,
    USED_CORE_NUM,
    ROWS_PER_CORE,
    ROWS_PER_UB,
    ROW_UB_LOOPS,
    COL_BLOCKS,
    VFSIM_OUT_DIR,
) = T.define_symbol(10)



@T.prim_func
def dynamic_mx_quant_bf16_fp4(
    x: T.Tensor((ROW, COL), "bfloat16"),
    y_packed: T.Tensor((ROW, COL_PACKED), "int8"),
    mxscale: T.Tensor((ROW, SCALE_COL), "int8"),
):
    with T.task("dynamic_mx_quant_tail_axis", grid=(USED_CORE_NUM,), core_type="AIV") as core_id:
        max_exp_ub = T.alloc.ub((ROWS_PER_UB, COL_BLOCKS), "float16")
        recip_scale_ub = T.alloc.ub((ROWS_PER_UB, COL_BLOCKS), "float16")
        y_ub = T.alloc.ub((ROWS_PER_UB, COL_PACKED), "int8")
        scale_ub = T.alloc.ub((ROWS_PER_UB, SCALE_COL), "int8")

        x0 = T.alloc.reg((128,), "float16")
        x1 = T.alloc.reg((128,), "float16")
        exp_mask = T.alloc.reg((128,), "float16")
        extract0 = T.alloc.reg((128,), "float16")
        extract1 = T.alloc.reg((128,), "float16")
        max_exp = T.alloc.reg((128,), "float16")
        shared_exp = T.alloc.reg((128,), "float16")
        scale_value = T.alloc.reg((128,), "float16")
        half_scale = T.alloc.reg((128,), "float16")
        max_value = T.alloc.reg((128,), "float16")
        scale_bias = T.alloc.reg((128,), "float16")
        fp8_nan = T.alloc.reg((128,), "float16")
        zero = T.alloc.reg((128,), "float16")
        nan_value = T.alloc.reg((128,), "float16")
        special_exp = T.alloc.reg((128,), "float16")

        for ub_loop in T.serial(ROW_UB_LOOPS):
            row_start = core_id * ROWS_PER_CORE + ub_loop * ROWS_PER_UB
            row_end = T.min(row_start + ROWS_PER_UB, (core_id + 1) * ROWS_PER_CORE)
            total_blocks = ROWS_PER_UB * COL_BLOCKS
            loop_2vf = T.ceildiv(total_blocks, 8)
            loop_1vf = T.ceildiv(total_blocks, 128)

            x_ub = T.compute.data_copy_pad(
                x[row_start:row_end, 0:COL],
                overload="ext_params",
                block_count=ROWS_PER_UB,
                block_len=COL * 2,
                src_stride=0,
                dst_stride=0,
                is_pad=True,
                right_padding=0,
                shape=(ROWS_PER_UB, COL),
                dtype="bfloat16",
                mem_loc="UB",
                pipeline_role="tail_axis_copy_in_bf16",
            )

            with T.vf(
                vf_id="ComputeMaxExpOcpBf16",
                has_barrier=False,
                vfsim_out_dir=VFSIM_OUT_DIR,
                dtype_proxy="BF16/uint16 source leaves use current fp16 timing forms",
            ):
                T.vinst.vdup(exp_mask, scalar=0x7f80)
                for max_loop in T.serial(loop_2vf):
                    T.vinst.vlds(
                        x0, x_ub, dist="DIST_DINTLV_B16", result_arity=2,
                        source_api="Reg::LoadAlign<bfloat16_t,DIST_DINTLV_B16>",
                    )
                    T.vinst.vplaceholder(
                        x1, x0, source_op="VLDS_DIST_DINTLV_B16_SECOND_RESULT",
                        source_api="Reg::LoadAlign<bfloat16_t,DIST_DINTLV_B16>",
                        reason="tilesim_vf_has_one_destination_operand",
                    )
                    T.vinst.vand(extract0, x0, exp_mask)
                    T.vinst.vand(extract1, x0, exp_mask, source_lane="second distributed result")
                    T.vinst.vmax(max_exp, extract0, extract1)
                    T.vinst.vcgmax(max_exp, max_exp, source_api="Reg::ReduceMaxWithDataBlock")
                    T.vinst.vsts(max_exp_ub, max_exp, store_mode="unaligned_update")
                    T.vinst.vplaceholder(
                        max_exp, max_exp_ub, source_op="VSTS_UNALIGN_UPDATE_STATE",
                        source_api="Reg::StoreUnAlign<uint16_t,POST_MODE_UPDATE>",
                        reason="unaligned_store_state_not_supported_by_vfsimulator",
                    )
                T.vinst.vplaceholder(
                    max_exp, max_exp_ub, source_op="VSTS_UNALIGN_POST",
                    source_api="Reg::StoreUnAlignPost", reason="unalign_register_state_not_supported",
                )

            with T.vf(
                vf_id="ComputeScaleOcp",
                has_barrier=False,
                vfsim_out_dir=VFSIM_OUT_DIR,
                dtype_proxy="uint16 source leaves use current fp16 timing forms",
            ):
                T.vinst.vdup(exp_mask, scalar=0x7f80)
                T.vinst.vdup(max_value, scalar=0x0100)
                T.vinst.vdup(scale_bias, scalar=0x7f00)
                T.vinst.vdup(fp8_nan, scalar=0x00ff)
                T.vinst.vdup(zero, scalar=0)
                T.vinst.vdup(nan_value, scalar=0x7f81)
                T.vinst.vdup(special_exp, scalar=0x0040)
                for scale_loop in T.serial(loop_1vf):
                    T.vinst.vplaceholder(
                        max_exp, max_exp_ub, source_op="PLT_B16_POST_UPDATE",
                        source_api="Reg::UpdateMask<uint16_t>",
                        reason="predicate_instruction_not_supported_by_vfsimulator",
                    )
                    T.vinst.vlds(max_exp, max_exp_ub, source_api="Reg::LoadAlign<uint16_t>")
                    T.vinst.vplaceholder(
                        max_exp, exp_mask, source_op="VCMP_NE", source_api="Reg::Compare<NE>",
                        reason="VCMP_NE_not_in_loaded_vfsimulator_ISA",
                    )
                    T.vinst.vplaceholder(
                        max_exp, max_value, source_op="VCMP_LE", source_api="Reg::Compare<LE>",
                        reason="VCMP_LE_not_in_loaded_vfsimulator_ISA",
                    )
                    T.vinst.vsel(max_exp, max_value, max_exp, predicate="invalidDataMask")
                    T.vinst.vsub(shared_exp, max_exp, max_value)
                    T.vinst.vshrs(scale_value, shared_exp, shift=7)
                    T.vinst.vsel(scale_value, scale_value, fp8_nan, predicate="cmpResult")
                    T.vinst.vsts(scale_ub, scale_value, form="fp16", dist="DIST_PACK_B16")
                    T.vinst.vplaceholder(
                        scale_value, scale_ub, source_op="VSTS_DIST_PACK_B16_LAYOUT",
                        source_api="Reg::StoreAlign<uint16_t,DIST_PACK_B16>",
                        reason="store_dist_layout_not_represented_by_vfsimulator",
                    )
                    T.vinst.vplaceholder(
                        shared_exp, zero, source_op="VCMP_NE", source_api="Reg::Compare<NE>",
                        reason="VCMP_NE_not_in_loaded_vfsimulator_ISA",
                    )
                    T.vinst.vplaceholder(
                        shared_exp, scale_bias, source_op="VCMP_EQ", source_api="Reg::Compare<EQ>",
                        reason="predicate_result_not_represented_by_tilesim_vf",
                    )
                    T.vinst.vsub(half_scale, scale_bias, shared_exp)
                    T.vinst.vsel(half_scale, half_scale, nan_value, predicate="cmpResult")
                    T.vinst.vsel(half_scale, half_scale, zero, predicate="zeroMask")
                    T.vinst.vsel(half_scale, special_exp, half_scale, predicate="specialDataMask")
                    T.vinst.vsts(recip_scale_ub, half_scale, source_api="Reg::StoreAlign<uint16_t>")

            with T.vf(
                vf_id="ComputeDataOptimizeBf16",
                has_barrier=False,
                vfsim_out_dir=VFSIM_OUT_DIR,
                dtype_proxy="BF16 arithmetic uses current fp16 timing forms",
            ):
                for data_loop in T.serial(loop_2vf):
                    T.vinst.vlds(
                        half_scale, recip_scale_ub, dist="DIST_E2B_B16",
                        source_api="Reg::LoadAlign<uint16_t,DIST_E2B_B16>",
                    )
                    T.vinst.vplaceholder(
                        half_scale, recip_scale_ub, source_op="VLDS_DIST_E2B_B16_LAYOUT",
                        source_api="Reg::LoadAlign<uint16_t,DIST_E2B_B16>",
                        reason="load_dist_layout_not_represented_by_vfsimulator",
                    )
                    T.vinst.vlds(
                        x0, x_ub, dist="DIST_DINTLV_B16", result_arity=2,
                        source_api="Reg::LoadAlign<bfloat16_t,DIST_DINTLV_B16>",
                    )
                    T.vinst.vplaceholder(
                        x1, x0, source_op="VLDS_DIST_DINTLV_B16_SECOND_RESULT",
                        source_api="Reg::LoadAlign<bfloat16_t,DIST_DINTLV_B16>",
                        reason="tilesim_vf_has_one_destination_operand",
                    )
                    T.vinst.vmul(x0, x0, half_scale)
                    T.vinst.vmul(x1, x0, half_scale, source_lane="second distributed result")
                    T.vinst.vplaceholder(
                        x0, x1, source_op="VINTERLEAVE", source_api="Reg::Interleave",
                        reason="interleave_not_supported_by_vfsimulator",
                    )
                    T.vinst.vplaceholder(
                        x0, x0, source_op="VCVT_BF16_TO_FP4_E2M1_RINT", source_api="Reg::Cast<U,bfloat16_t>",
                        reason="FP4_cast_not_supported_by_vfsimulator",
                    )
                    T.vinst.vplaceholder(
                        x1, x1, source_op="VCVT_BF16_TO_FP4_E2M1_RINT", source_api="Reg::Cast<U,bfloat16_t>",
                        reason="FP4_cast_not_supported_by_vfsimulator",
                    )
                    T.vinst.vsts(y_ub, x0, form="fp16", dist="DIST_PACK4_B32")
                    T.vinst.vplaceholder(
                        x0, y_ub, source_op="VSTS_DIST_PACK4_B32_LAYOUT",
                        source_api="Reg::StoreAlign<int8_t,DIST_PACK4_B32>",
                        reason="FP4_pack_layout_not_represented_by_vfsimulator",
                    )
                    T.vinst.vsts(y_ub, x1, form="fp16", dist="DIST_PACK4_B32")
                    T.vinst.vplaceholder(
                        x1, y_ub, source_op="VSTS_DIST_PACK4_B32_LAYOUT",
                        source_api="Reg::StoreAlign<int8_t,DIST_PACK4_B32>",
                        reason="FP4_pack_layout_not_represented_by_vfsimulator",
                    )

            T.compute.data_copy_pad(
                y_ub[0:ROWS_PER_UB, 0:COL_PACKED],
                overload="ext_params",
                block_count=ROWS_PER_UB,
                block_len=COL_PACKED,
                src_stride=0,
                dst_stride=0,
                shape=(ROWS_PER_UB, COL_PACKED),
                dtype="int8",
                mem_loc="GM",
                workspace="dynamic_mx_quant_y",
                workspace_slot=core_id * ROW_UB_LOOPS + ub_loop,
                pipeline_role="tail_axis_copy_out_fp4_packed",
            )
            T.compute.data_copy_pad(
                scale_ub[0:ROWS_PER_UB, 0:SCALE_COL],
                overload="ext_params",
                block_count=ROWS_PER_UB,
                block_len=SCALE_COL,
                src_stride=0,
                dst_stride=0,
                padding_mode="Compact",
                shape=(ROWS_PER_UB, SCALE_COL),
                dtype="int8",
                mem_loc="GM",
                workspace="dynamic_mx_quant_mxscale",
                workspace_slot=core_id * ROW_UB_LOOPS + ub_loop,
                pipeline_role="tail_axis_copy_out_e8m0",
            )


__all__ = ["dynamic_mx_quant_bf16_fp4"]
