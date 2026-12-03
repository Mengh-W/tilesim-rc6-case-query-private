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
    MAX_UB_BLOCKS,
    VFSIM_OUT_DIR,
) = T.define_symbol(11)



@T.prim_func
def dynamic_mx_quant_bf16_fp4(
    x: T.Tensor((ROW, COL), "bfloat16"),
    y_packed: T.Tensor((ROW, COL_PACKED), "int8"),
    mxscale: T.Tensor((ROW, SCALE_COL), "int8"),
):
    with T.task("dynamic_mx_quant_tail_axis", grid=(USED_CORE_NUM,), core_type="AIV") as core_id:
        # Arch35 InitBuffer sizes a slot for the maximum number of 32-value blocks.
        x_slot_elements = MAX_UB_BLOCKS * 32
        y_slot_bytes = x_slot_elements // 2
        scale_slot_bytes = T.ceildiv(MAX_UB_BLOCKS, 128) * 128
        x_ub = T.alloc.ub((2 * x_slot_elements,), "bfloat16")
        max_exp_ub = T.alloc.ub((ROWS_PER_UB * COL_BLOCKS,), "uint16")
        recip_scale_ub = T.alloc.ub((ROWS_PER_UB * COL_BLOCKS,), "uint16")
        y_ub = T.alloc.ub((2 * y_slot_bytes,), "int8")
        scale_ub = T.alloc.ub((2 * scale_slot_bytes,), "int8")

        p = T.alloc.reg((128,), "bool", storage="PredicateRegister")
        valid = T.alloc.reg((128,), "bool", storage="PredicateRegister")
        nonzero = T.alloc.reg((128,), "bool", storage="PredicateRegister")
        special = T.alloc.reg((128,), "bool", storage="PredicateRegister")
        x0 = T.alloc.reg((128,), "bfloat16")
        x1 = T.alloc.reg((128,), "bfloat16")
        b0 = T.alloc.reg((128,), "bfloat16")
        b1 = T.alloc.reg((128,), "bfloat16")
        half_scale_bf = T.alloc.reg((128,), "bfloat16")
        q0 = T.alloc.reg((256,), "int8")
        q1 = T.alloc.reg((256,), "int8")
        exp_mask = T.alloc.reg((128,), "uint16")
        extract0 = T.alloc.reg((128,), "uint16")
        extract1 = T.alloc.reg((128,), "uint16")
        max_exp = T.alloc.reg((128,), "uint16")
        shared_exp = T.alloc.reg((128,), "uint16")
        scale_value = T.alloc.reg((128,), "uint16")
        half_scale = T.alloc.reg((128,), "uint16")
        max_value = T.alloc.reg((128,), "uint16")
        scale_bias = T.alloc.reg((128,), "uint16")
        fp8_nan = T.alloc.reg((128,), "uint16")
        zero = T.alloc.reg((128,), "uint16")
        nan_value = T.alloc.reg((128,), "uint16")
        special_exp = T.alloc.reg((128,), "uint16")
        mask_s = T.scalar(32640, dtype="uint16")
        max_s = T.scalar(256, dtype="uint16")
        bias_s = T.scalar(32512, dtype="uint16")
        nan8_s = T.scalar(255, dtype="uint16")
        zero_s = T.scalar(0, dtype="uint16")
        nan_s = T.scalar(32641, dtype="uint16")
        special_s = T.scalar(64, dtype="uint16")

        for ub_loop in T.serial(ROW_UB_LOOPS):
            row_start = core_id * ROWS_PER_CORE + ub_loop * ROWS_PER_UB
            row_end = T.min(row_start + ROWS_PER_UB, (core_id + 1) * ROWS_PER_CORE)
            active_rows = row_end - row_start
            total_blocks = active_rows * COL_BLOCKS
            loop_2vf = T.ceildiv(total_blocks, 8)
            loop_1vf = T.ceildiv(total_blocks, 128)

            slot = ub_loop % 2
            x_base = slot * x_slot_elements
            y_base = slot * y_slot_bytes
            scale_base = slot * scale_slot_bytes
            T.compute.data_copy_pad(
                x[row_start:row_end, 0:COL],
                overload="ext_params",
                block_count=active_rows,
                block_len=COL * 2,
                src_stride=0,
                dst_stride=0,
                is_pad=True,
                right_padding=0,
                dst=x_ub[x_base:x_base + active_rows * COL],
                pipeline_role="tail_axis_copy_in_bf16",
            )

            with T.vf(vf_id="ComputeMaxExpOcpBf16", has_barrier=False, bound_memory_regions=True):
                T.vinst.vbr(exp_mask, mask_s, form="b16")
                T.vinst.pset_b16(p, pattern="PAT_ALL")
                for i in T.serial(loop_2vf):
                    T.vinst.vlds((x0, x1), x_ub[x_base + i * 256:x_base + i * 256 + 256], catalog_mode="DINTLV_B16")
                    T.vinst.vand(extract0, x0, exp_mask, p, form="b16")
                    T.vinst.vand(extract1, x1, exp_mask, p, form="b16")
                    T.vinst.vmax(max_exp, extract0, extract1, p, form="uint16")
                    T.vinst.vcgmax(max_exp, max_exp, p, form="uint16")
                    T.vinst.vstui(max_exp_ub[i * 8:i * 8 + 8], max_exp, form="uint16", count=8, align_state_id="max_exp_store", align_state_operation="append")
                T.vinst.vstai(max_exp_ub, form="uint16", align_state_id="max_exp_store", align_state_operation="consume")
            count = T.scalar(total_blocks)
            with T.vf(vf_id="ComputeScaleOcp", has_barrier=False, bound_memory_regions=True):
                T.vinst.vbr(exp_mask, mask_s, form="b16")
                T.vinst.vbr(max_value, max_s, form="b16")
                T.vinst.vbr(scale_bias, bias_s, form="b16")
                T.vinst.vbr(fp8_nan, nan8_s, form="b16")
                T.vinst.vbr(zero, zero_s, form="b16")
                T.vinst.vbr(nan_value, nan_s, form="b16")
                T.vinst.vbr(special_exp, special_s, form="b16")
                for i in T.serial(loop_1vf):
                    T.vinst.vlds(max_exp, max_exp_ub[i * 128:i * 128 + 128])
                    T.vinst.plt((p, count), count, form="b16")
                    T.vinst.vcmp_le(nonzero, max_exp, max_value, p, form="uint16")
                    T.vinst.vcmp_ne(valid, max_exp, exp_mask, p, form="uint16")
                    T.vinst.vsel(max_exp, max_value, max_exp, nonzero, form="b16")
                    T.vinst.vsub(shared_exp, max_exp, max_value, p, form="uint16")
                    T.vinst.vshrs(scale_value, shared_exp, shift=7, predicate=p, form="uint16")
                    T.vinst.vcmp_ne(nonzero, shared_exp, zero, p, form="uint16")
                    T.vinst.vcmp_eq(special, shared_exp, scale_bias, p, form="uint16")
                    T.vinst.vsub(half_scale, scale_bias, shared_exp, p, form="uint16")
                    T.vinst.vsel(half_scale, half_scale, nan_value, valid, form="b16")
                    T.vinst.vsel(scale_value, scale_value, fp8_nan, valid, form="b16")
                    T.vinst.vsel(half_scale, half_scale, zero, nonzero, form="b16")
                    T.vinst.vsts(scale_ub[scale_base + i * 128:scale_base + i * 128 + 128], scale_value, p, form="uint16", catalog_mode="PK_B16")
                    T.vinst.vsel(half_scale, special_exp, half_scale, special, form="b16")
                    T.vinst.vsts(recip_scale_ub[i * 128:i * 128 + 128], half_scale, p, form="uint16")
            with T.vf(vf_id="ComputeDataOptimizeBf16", has_barrier=False, bound_memory_regions=True):
                T.vinst.pset_b16(p, pattern="PAT_ALL")
                for i in T.serial(loop_2vf):
                    T.vinst.vlds((x0, x1), x_ub[x_base + i * 256:x_base + i * 256 + 256], catalog_mode="DINTLV_B16")
                    T.vinst.vlds(half_scale_bf, recip_scale_ub[i * 8:i * 8 + 8], form="uint16", catalog_mode="E2B_B16")
                    T.vinst.vmul(b0, x0, half_scale_bf, p, form="bf16")
                    T.vinst.vmul(b1, x1, half_scale_bf, p, form="bf16")
                    T.vinst.vintlv((x0, x1), b0, b1, form="bf16")
                    T.vinst.vcvt_bf16_to_f4e2m1x2(q0, x0, p)
                    T.vinst.vcvt_bf16_to_f4e2m1x2(q1, x1, p)
                    T.vinst.vsts(y_ub[y_base + i * 128:y_base + i * 128 + 64], q0, p, form="int8", catalog_mode="PK4_B32")
                    T.vinst.vsts(y_ub[y_base + i * 128 + 64:y_base + i * 128 + 64 + 64], q1, p, form="int8", catalog_mode="PK4_B32")

            T.compute.data_copy_pad(
                y_ub[y_base:y_base + active_rows * COL_PACKED], dst=y_packed[row_start:row_end, 0:COL_PACKED],
                overload="ext_params", block_count=active_rows, block_len=COL_PACKED,
                pipeline_role="tail_axis_copy_out_fp4_packed",
                src_stride=0, dst_stride=0,
            )
            T.compute.data_copy_pad(
                scale_ub[scale_base:scale_base + active_rows * SCALE_COL], dst=mxscale[row_start:row_end, 0:SCALE_COL],
                overload="ext_params", block_count=active_rows, block_len=SCALE_COL,
                pipeline_role="tail_axis_copy_out_e8m0",
                src_stride=0, dst_stride=0, padding_mode="Compact",
            )


__all__ = ["dynamic_mx_quant_bf16_fp4"]
