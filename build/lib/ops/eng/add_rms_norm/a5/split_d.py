"""add_rms_norm SPLIT_D: general path and bounded specializations.

The first kernel covers the general source path. Specialized kernels retain
their own audited VF bodies; operator.py owns their dtype/tiling guards.
Task/VF identifiers are retained for trace and regression compatibility.
"""
from core.frontend.dsl import T

ROW, COL, NUM_CORES, BLOCK_FACTOR, ROW_FACTOR, EPSILON, UB_FACTOR, UB_LOOP, DTYPE_KIND, GAMMA_KIND, X_BYTES, TAIL_PAIRS, PAIR_CALLS, FORMER_CALLS, FIRST_COUNT, SECOND_COUNT, FIRST_POWER, SECOND_POWER, GAMMA_BYTES = T.define_symbol(19)
dtype_x, dtype_gamma, dtype_rstd = T.define_symbol(3)


# Source-phase SPLIT_D model with native loads, casts and reduction trees.
@T.prim_func
def addrmsnorm_split_d(
    x1: T.Tensor((ROW, COL), dtype_x),
    x2: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_x),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
    x_out: T.Tensor((ROW, COL), dtype_x),
):
    with T.task("addrmsnorm_split_native", grid=(NUM_CORES,), core_type="AIV") as core:
        core_start = core * BLOCK_FACTOR
        core_rows = T.min(BLOCK_FACTOR, ROW - core_start)
        xLocal1 = T.alloc.ub((UB_FACTOR,), dtype_x)
        xLocal2 = T.alloc.ub((UB_FACTOR,), dtype_x)
        gammaLocal = T.alloc.ub((UB_FACTOR,), dtype_gamma)
        xFp32 = T.alloc.ub((UB_FACTOR,), "float32")
        xOther = T.alloc.ub((UB_FACTOR,), "float32")
        yLocal = T.alloc.ub((UB_FACTOR,), dtype_x)
        xOutLocal = T.alloc.ub((UB_FACTOR,), dtype_x)
        rstdLocal = T.alloc.ub((T.ceildiv(ROW_FACTOR, 64) * 64,), "float32")
        work = T.alloc.ub((256,), "float32")
        level1 = T.alloc.ub((256,), "float32")
        level2 = T.alloc.ub((256,), "float32")
        level3 = T.alloc.ub((256,), "float32")
        temp = T.alloc.ub((64,), "float32")
        mask = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        one = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        a = T.alloc.reg((64,), "float32")
        b = T.alloc.reg((64,), "float32")
        c = T.alloc.reg((64,), "float32")
        d = T.alloc.reg((64,), "float32")
        a2 = T.alloc.reg((64,), "float32")
        b2 = T.alloc.reg((64,), "float32")
        c2 = T.alloc.reg((64,), "float32")
        d2 = T.alloc.reg((64,), "float32")
        mean = T.alloc.reg((64,), "float32")
        rs = T.alloc.reg((64,), "float32")
        ha = T.alloc.reg((128,), dtype_x)
        hb = T.alloc.reg((128,), dtype_x)
        hc = T.alloc.reg((128,), dtype_x)
        hd = T.alloc.reg((128,), dtype_x)
        ha2 = T.alloc.reg((128,), dtype_x)
        hb2 = T.alloc.reg((128,), dtype_x)
        hc2 = T.alloc.reg((128,), dtype_x)
        hd2 = T.alloc.reg((128,), dtype_x)

        gh0 = T.alloc.reg((128,), dtype_gamma)
        gh1 = T.alloc.reg((128,), dtype_gamma)
        for row_batch in T.serial(T.ceildiv(core_rows, ROW_FACTOR)):
            start = core_start + row_batch * ROW_FACTOR
            rows = T.min(ROW_FACTOR, core_rows - row_batch * ROW_FACTOR)
            clear_count = T.scalar(ROW_FACTOR)
            with T.vf(vf_id="Clear_rstdLocal", has_barrier=True):
                T.vinst.pset_b32(mask, pattern="PAT_ALL")
                T.vinst.vdup(a, scalar=0.0, predicate=mask)
                for i in T.serial(T.ceildiv(ROW_FACTOR, 64)):
                    T.vinst.plt((mask, clear_count), clear_count, form="b32")
                    T.vinst.vsts(rstdLocal[i * 64:i * 64 + 64], a, mask)
            for row in T.serial(rows):
                with T.vf(vf_id="Clear_levels", has_barrier=True):
                    T.vinst.pset_b32(mask, pattern="PAT_ALL")
                    T.vinst.vdup(a, scalar=0.0, predicate=mask)
                    for i in T.serial(4):
                        T.vinst.vsts(level1[i * 64:i * 64 + 64], a, mask)
                        T.vinst.vsts(level2[i * 64:i * 64 + 64], a, mask)
                        T.vinst.vsts(level3[i * 64:i * 64 + 64], a, mask)
                for former in T.serial(FORMER_CALLS):
                    # Source order: full tail pairs, optional partial pair, main blocks.
                    first = (former == 2 * TAIL_PAIRS)
                    second = (former == 2 * TAIL_PAIRS + 1)
                    count = UB_FACTOR + first * (FIRST_COUNT - UB_FACTOR) + second * (SECOND_COUNT - UB_FACTOR)
                    power = UB_FACTOR + first * (FIRST_POWER - UB_FACTOR) + second * (SECOND_POWER - UB_FACTOR)
                    offset = former * UB_FACTOR + (former > 2 * TAIL_PAIRS) * (FIRST_COUNT - UB_FACTOR) + (former > 2 * TAIL_PAIRS + 1) * (SECOND_COUNT - UB_FACTOR)
                    aligned = T.ceildiv(count * X_BYTES, 512) * 512 // X_BYTES
                    remain = aligned - power
                    master = power - remain
                    level_index = (former // 2) * (former < PAIR_CALLS) + (former - PAIR_CALLS + PAIR_CALLS // 2) * (former >= PAIR_CALLS)
                    T.compute.data_copy_pad(x1[start + row:start + row + 1, offset:offset + count], dst=xLocal1[0:aligned], overload="ext_params", block_count=1, block_len=count * X_BYTES, src_stride=0, dst_stride=0, is_pad=True, right_padding=T.ceildiv(count * X_BYTES, 32) * 32 // X_BYTES - count)
                    T.compute.data_copy_pad(x2[start + row:start + row + 1, offset:offset + count], dst=xLocal2[0:aligned], overload="ext_params", block_count=1, block_len=count * X_BYTES, src_stride=0, dst_stride=0, is_pad=True, right_padding=T.ceildiv(count * X_BYTES, 32) * 32 // X_BYTES - count)
                    pad_start = T.ceildiv(count * X_BYTES, 32) * 32 // X_BYTES
                    if aligned > pad_start:
                        pad_count = T.scalar(aligned - pad_start)
                        with T.vf(vf_id="PadFormerInputs", has_barrier=True):
                            T.vinst.pset_b32(mask, pattern="PAT_ALL")
                            T.vinst.vdup(a, scalar=0.0, predicate=mask)
                            if DTYPE_KIND == 1:
                                T.vinst.vcvt_f32_to_f16(ha, a, mask)
                            elif DTYPE_KIND == 2:
                                T.vinst.vcvt_f32_to_bf16(ha, a, mask)
                            for i in T.serial(T.ceildiv(aligned - pad_start, 64)):
                                T.vinst.plt((mask, pad_count), pad_count, form="b32")
                                if DTYPE_KIND == 0:
                                    T.vinst.vsts(xLocal1[pad_start + i * 64:pad_start + i * 64 + 64], a, mask)
                                    T.vinst.vsts(xLocal2[pad_start + i * 64:pad_start + i * 64 + 64], a, mask)
                                else:
                                    T.vinst.vsts(xLocal1[pad_start + i * 64:pad_start + i * 64 + 64], ha, mask, catalog_mode="PK_B32")
                                    T.vinst.vsts(xLocal2[pad_start + i * 64:pad_start + i * 64 + 64], ha, mask, catalog_mode="PK_B32")
                    remain_count = T.scalar(remain)
                    master_count = T.scalar(master)
                    merge_count = T.scalar(power // 128)
                    final_count = T.scalar(T.max(power // 16384, (power // 128) * (power < 16384)))
                    with T.vf(vf_id="ComputeFormerImplV2", has_barrier=True):
                        T.vinst.pset_b32(one, pattern="PAT_VL1")
                        for i in T.serial(remain // 128):
                            T.vinst.plt((mask, remain_count), remain_count, form="b32")
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(a, xLocal1[i * 128:i * 128 + 64])
                            else:
                                T.vinst.vlds(ha, xLocal1[i * 128:i * 128 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(a, ha, mask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(a, ha, mask)
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(b, xLocal1[i * 128 + 64:i * 128 + 64 + 64])
                            else:
                                T.vinst.vlds(hb, xLocal1[i * 128 + 64:i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(b, hb, mask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(b, hb, mask)
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(c, xLocal1[power + i * 128:power + i * 128 + 64])
                            else:
                                T.vinst.vlds(hc, xLocal1[power + i * 128:power + i * 128 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(c, hc, mask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(c, hc, mask)
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(d, xLocal1[power + i * 128 + 64:power + i * 128 + 64 + 64])
                            else:
                                T.vinst.vlds(hd, xLocal1[power + i * 128 + 64:power + i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(d, hd, mask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(d, hd, mask)
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(a2, xLocal2[i * 128:i * 128 + 64])
                            else:
                                T.vinst.vlds(ha2, xLocal2[i * 128:i * 128 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(a2, ha2, mask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(a2, ha2, mask)
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(b2, xLocal2[i * 128 + 64:i * 128 + 64 + 64])
                            else:
                                T.vinst.vlds(hb2, xLocal2[i * 128 + 64:i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(b2, hb2, mask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(b2, hb2, mask)
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(c2, xLocal2[power + i * 128:power + i * 128 + 64])
                            else:
                                T.vinst.vlds(hc2, xLocal2[power + i * 128:power + i * 128 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(c2, hc2, mask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(c2, hc2, mask)
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(d2, xLocal2[power + i * 128 + 64:power + i * 128 + 64 + 64])
                            else:
                                T.vinst.vlds(hd2, xLocal2[power + i * 128 + 64:power + i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(d2, hd2, mask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(d2, hd2, mask)
                            T.vinst.vadd(a, a, a2, mask)
                            T.vinst.vmul(a, a, a, mask)
                            T.vinst.vadd(b, b, b2, mask)
                            T.vinst.vmul(b, b, b, mask)
                            T.vinst.vadd(c, c, c2, mask)
                            T.vinst.vmul(c, c, c, mask)
                            T.vinst.vadd(d, d, d2, mask)
                            T.vinst.vmul(d, d, d, mask)
                            T.vinst.vadd(a, a, c, mask)
                            T.vinst.vadd(b, b, d, mask)
                            T.vinst.vadd(a, a, b, mask)
                            T.vinst.vcadd(mean, a, mask)
                            T.vinst.vsts(work[i:i + 1], mean, one, catalog_mode="ONEPT_B32")
                        for i in T.serial(master // 128):
                            T.vinst.plt((mask, master_count), master_count, form="b32")
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(a, xLocal1[remain + i * 128:remain + i * 128 + 64])
                            else:
                                T.vinst.vlds(ha, xLocal1[remain + i * 128:remain + i * 128 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(a, ha, mask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(a, ha, mask)
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(b, xLocal1[remain + i * 128 + 64:remain + i * 128 + 64 + 64])
                            else:
                                T.vinst.vlds(hb, xLocal1[remain + i * 128 + 64:remain + i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(b, hb, mask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(b, hb, mask)
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(a2, xLocal2[remain + i * 128:remain + i * 128 + 64])
                            else:
                                T.vinst.vlds(ha2, xLocal2[remain + i * 128:remain + i * 128 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(a2, ha2, mask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(a2, ha2, mask)
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(b2, xLocal2[remain + i * 128 + 64:remain + i * 128 + 64 + 64])
                            else:
                                T.vinst.vlds(hb2, xLocal2[remain + i * 128 + 64:remain + i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(b2, hb2, mask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(b2, hb2, mask)
                            T.vinst.vadd(a, a, a2, mask)
                            T.vinst.vmul(a, a, a, mask)
                            T.vinst.vadd(b, b, b2, mask)
                            T.vinst.vmul(b, b, b, mask)
                            T.vinst.vadd(a, a, b, mask)
                            T.vinst.vcadd(mean, a, mask)
                            T.vinst.vsts(work[remain // 128 + i:remain // 128 + i + 1], mean, one, catalog_mode="ONEPT_B32")
                        T.membar("VST_VLD")
                        for i in T.serial(power // 16384):
                            T.vinst.plt((mask, merge_count), merge_count, form="b32")
                            T.vinst.vlds(a, work[i * 128:i * 128 + 64])
                            T.vinst.vlds(b, work[i * 128 + 64:i * 128 + 64 + 64])
                            T.vinst.vadd(a, a, b, mask)
                            T.vinst.vcadd(mean, a, mask)
                            T.vinst.vsts(work[i:i + 1], mean, one, catalog_mode="ONEPT_B32")
                        T.membar("VST_VLD")
                        T.vinst.plt((mask, final_count), final_count, form="b32")
                        T.vinst.vlds(a, work[0:64])
                        T.vinst.vcadd(mean, a, mask)
                        for to_pair in T.serial((former < PAIR_CALLS) * 1):
                            T.vinst.vsts(temp[former % 2:former % 2 + 1], mean, one, catalog_mode="ONEPT_B32")
                        for to_level in T.serial((former >= PAIR_CALLS) * 1):
                            T.vinst.vsts(level1[level_index % 256:level_index % 256 + 1], mean, one, catalog_mode="ONEPT_B32")
                    if former < PAIR_CALLS and former % 2 == 1 and not (PAIR_CALLS == 2 and FORMER_CALLS == 2):
                        sum_count = T.scalar(2)
                        with T.vf(vf_id="ComputeSum", has_barrier=True):
                            T.vinst.pset_b32(one, pattern="PAT_VL1")
                            T.vinst.plt((mask, sum_count), sum_count, form="b32")
                            T.vinst.vlds(a, temp[0:64])
                            T.vinst.vcadd(a, a, mask)
                            T.vinst.vsts(level1[level_index % 256:level_index % 256 + 1], a, one, catalog_mode="ONEPT_B32")
                    if (former >= PAIR_CALLS or former % 2 == 1) and level_index % 256 == 255:
                        with T.vf(vf_id="MergeLevel1", has_barrier=True):
                            T.vinst.pset_b32(mask, pattern="PAT_ALL")
                            T.vinst.pset_b32(one, pattern="PAT_VL1")
                            T.vinst.vlds(a, level1[0:64])
                            T.vinst.vlds(b, level1[64:128])
                            T.vinst.vlds(c, level1[128:192])
                            T.vinst.vlds(d, level1[192:256])
                            T.vinst.vadd(a, a, b, mask)
                            T.vinst.vadd(c, c, d, mask)
                            T.vinst.vadd(a, a, c, mask)
                            T.vinst.vcadd(a, a, mask)
                            T.vinst.vsts(level2[(level_index // 256) % 256:(level_index // 256) % 256 + 1], a, one, catalog_mode="ONEPT_B32")
                            T.vinst.vdup(a, scalar=0.0, predicate=mask)
                            for clear in T.serial(4):
                                T.vinst.vsts(level1[clear * 64:clear * 64 + 64], a, mask)
                        if (level_index // 256) % 256 == 255:
                            with T.vf(vf_id="MergeLevel2", has_barrier=True):
                                T.vinst.pset_b32(mask, pattern="PAT_ALL")
                                T.vinst.pset_b32(one, pattern="PAT_VL1")
                                T.vinst.vlds(a, level2[0:64])
                                T.vinst.vlds(b, level2[64:128])
                                T.vinst.vlds(c, level2[128:192])
                                T.vinst.vlds(d, level2[192:256])
                                T.vinst.vadd(a, a, b, mask)
                                T.vinst.vadd(c, c, d, mask)
                                T.vinst.vadd(a, a, c, mask)
                                T.vinst.vcadd(a, a, mask)
                                T.vinst.vsts(level3[level_index // 65536:level_index // 65536 + 1], a, one, catalog_mode="ONEPT_B32")
                                T.vinst.vdup(a, scalar=0.0, predicate=mask)
                                for clear in T.serial(4):
                                    T.vinst.vsts(level2[clear * 64:clear * 64 + 64], a, mask)
                level_count = T.scalar(64)
                fused_sum_count = T.scalar(2)
                with T.vf(vf_id="LevelMerge", has_barrier=True):
                    T.vinst.pset_b32(one, pattern="PAT_VL1")
                    # The last paired reduction is adjacent to LevelMerge in
                    # CANN's two-former SplitD binary (FP16/BF16, 12288).
                    if PAIR_CALLS == 2 and FORMER_CALLS == 2:
                        T.vinst.plt((mask, fused_sum_count), fused_sum_count, form="b32")
                        T.vinst.vlds(a, temp[0:64])
                        T.vinst.vcadd(a, a, mask)
                        T.vinst.vsts(level1[0:1], a, one, catalog_mode="ONEPT_B32")
                        T.membar("VST_VLD")
                    T.vinst.plt((mask, level_count), level_count, form="b32")
                    if (FORMER_CALLS - PAIR_CALLS // 2) % 256 != 0:
                        T.vinst.vlds(a, level1[0:64])
                        T.vinst.vlds(b, level1[64:128])
                        T.vinst.vlds(c, level1[128:192])
                        T.vinst.vlds(d, level1[192:256])
                    elif ((FORMER_CALLS - PAIR_CALLS // 2) // 256) % 256 != 0:
                        T.vinst.vlds(a, level2[0:64])
                        T.vinst.vlds(b, level2[64:128])
                        T.vinst.vlds(c, level2[128:192])
                        T.vinst.vlds(d, level2[192:256])
                    else:
                        T.vinst.vlds(a, level3[0:64])
                        T.vinst.vlds(b, level3[64:128])
                        T.vinst.vlds(c, level3[128:192])
                        T.vinst.vlds(d, level3[192:256])
                    T.vinst.vadd(a, a, b, mask)
                    T.vinst.vadd(c, c, d, mask)
                    T.vinst.vadd(mean, a, c, mask)
                    T.vinst.vcadd(mean, mean, mask)
                    T.vinst.vsts(rstdLocal[row:row + 1], mean, one, catalog_mode="ONEPT_B32")
            rstd_count = T.scalar(rows)
            with T.vf(vf_id="ComputeRstd", has_barrier=True):
                for i in T.serial(T.ceildiv(rows, 64)):
                    T.vinst.vlds(a, rstdLocal[i * 64:i * 64 + 64])
                    T.vinst.plt((mask, rstd_count), rstd_count, form="b32")
                    T.vinst.vdup(d, scalar=1.0, predicate=mask)
                    T.vinst.vmuls(a, a, scalar=1.0 / COL, predicate=mask)
                    T.vinst.vadds(b, a, scalar=EPSILON, predicate=mask)
                    T.vinst.vsqrt(c, b, mask)
                    T.vinst.vdiv(b, d, c, mask)
                    T.vinst.vsts(rstdLocal[i * 64:i * 64 + 64], b, mask)

            for chunk in T.serial(T.ceildiv(COL, UB_FACTOR)):
                offset = chunk * UB_FACTOR
                count = T.min(UB_FACTOR, COL - offset)
                half = T.ceildiv(count * X_BYTES, 512) * 512 // X_BYTES // 2
                T.compute.data_copy_pad(gamma[offset:offset + count], dst=gammaLocal[0:count], overload="ext_params", block_count=1, block_len=count * GAMMA_BYTES, src_stride=0, dst_stride=0)
                for row in T.serial(rows):
                    T.compute.data_copy_pad(x1[start + row:start + row + 1, offset:offset + count], dst=xLocal1[0:count], overload="ext_params", block_count=1, block_len=count * X_BYTES, src_stride=0, dst_stride=0)
                    T.compute.data_copy_pad(x2[start + row:start + row + 1, offset:offset + count], dst=xLocal2[0:count], overload="ext_params", block_count=1, block_len=count * X_BYTES, src_stride=0, dst_stride=0)
                    cast_add_count = T.scalar(count)
                    with T.vf(vf_id="CastCastAdd", has_barrier=True):
                        for i in T.serial(T.ceildiv(count, 64)):
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(a, xLocal1[i * 64:i * 64 + 64])
                            else:
                                T.vinst.vlds(ha, xLocal1[i * 64:i * 64 + 64], catalog_mode='UNPK_B16')
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(b, xLocal2[i * 64:i * 64 + 64])
                            else:
                                T.vinst.vlds(hb, xLocal2[i * 64:i * 64 + 64], catalog_mode='UNPK_B16')
                            T.vinst.plt((mask, cast_add_count), cast_add_count, form="b32")
                            if DTYPE_KIND == 1:
                                T.vinst.vcvt_f16_to_f32(a, ha, mask)
                            elif DTYPE_KIND == 2:
                                T.vinst.vcvt_bf16_to_f32(a, ha, mask)
                            if DTYPE_KIND == 1:
                                T.vinst.vcvt_f16_to_f32(b, hb, mask)
                            elif DTYPE_KIND == 2:
                                T.vinst.vcvt_bf16_to_f32(b, hb, mask)
                            T.vinst.vadd(c, a, b, mask)
                            # CANN retains the second Cast's FP32 store. Its
                            # reload is forwarded, but the store still executes.
                            if DTYPE_KIND != 0:
                                T.vinst.vsts(xOther[i * 64:i * 64 + 64], b, mask)
                            T.vinst.vsts(xFp32[i * 64:i * 64 + 64], c, mask)
                    latter_count = T.scalar(half)
                    with T.vf(vf_id="ComputeLatterY", has_barrier=True):
                        T.vinst.vlds(rs, rstdLocal[row:row + 1], catalog_mode="BRC_B32")
                        for i in T.serial(T.ceildiv(half, 64)):
                            T.vinst.vlds(a, xFp32[i * 64:i * 64 + 64])
                            T.vinst.vlds(b, xFp32[half + i * 64:half + i * 64 + 64])
                            if GAMMA_KIND == 0:
                                T.vinst.vlds(c, gammaLocal[i * 64:i * 64 + 64])
                            else:
                                T.vinst.vlds(gh0, gammaLocal[i * 64:i * 64 + 64], catalog_mode="UNPK_B16")
                            if GAMMA_KIND == 0:
                                T.vinst.vlds(d, gammaLocal[half + i * 64:half + i * 64 + 64])
                            else:
                                T.vinst.vlds(gh1, gammaLocal[half + i * 64:half + i * 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.plt((mask, latter_count), latter_count, form="b32")
                            if GAMMA_KIND == 1:
                                T.vinst.vcvt_f16_to_f32(c, gh0, mask)
                            elif GAMMA_KIND == 2:
                                T.vinst.vcvt_bf16_to_f32(c, gh0, mask)
                            if GAMMA_KIND == 1:
                                T.vinst.vcvt_f16_to_f32(d, gh1, mask)
                            elif GAMMA_KIND == 2:
                                T.vinst.vcvt_bf16_to_f32(d, gh1, mask)
                            T.vinst.vmul(a2, a, rs, mask)
                            T.vinst.vmul(b2, b, rs, mask)
                            if DTYPE_KIND == 1:
                                T.vinst.vcvt_f32_to_f16(ha2, a, mask)
                            elif DTYPE_KIND == 2:
                                T.vinst.vcvt_f32_to_bf16(ha2, a, mask, round_mode="RINT")
                            if DTYPE_KIND == 1:
                                T.vinst.vcvt_f32_to_f16(hb2, b, mask)
                            elif DTYPE_KIND == 2:
                                T.vinst.vcvt_f32_to_bf16(hb2, b, mask, round_mode="RINT")
                            T.vinst.vmul(c2, a2, c, mask)
                            T.vinst.vmul(d2, b2, d, mask)
                            if DTYPE_KIND == 1:
                                T.vinst.vcvt_f32_to_f16(hc, c2, mask)
                            elif DTYPE_KIND == 2:
                                T.vinst.vcvt_f32_to_bf16(hc, c2, mask, round_mode="RINT")
                            if DTYPE_KIND == 1:
                                T.vinst.vcvt_f32_to_f16(hd, d2, mask)
                            elif DTYPE_KIND == 2:
                                T.vinst.vcvt_f32_to_bf16(hd, d2, mask, round_mode="RINT")
                            if DTYPE_KIND == 0:
                                T.vinst.vsts(yLocal[i * 64:i * 64 + 64], c2, mask)
                            else:
                                T.vinst.vsts(yLocal[i * 64:i * 64 + 64], hc, mask, catalog_mode='PK_B32')
                            if DTYPE_KIND == 0:
                                T.vinst.vsts(yLocal[half + i * 64:half + i * 64 + 64], d2, mask)
                            else:
                                T.vinst.vsts(yLocal[half + i * 64:half + i * 64 + 64], hd, mask, catalog_mode='PK_B32')
                            if DTYPE_KIND == 0:
                                T.vinst.vsts(xOutLocal[i * 64:i * 64 + 64], a, mask)
                            else:
                                T.vinst.vsts(xOutLocal[i * 64:i * 64 + 64], ha2, mask, catalog_mode='PK_B32')
                            if DTYPE_KIND == 0:
                                T.vinst.vsts(xOutLocal[half + i * 64:half + i * 64 + 64], b, mask)
                            else:
                                T.vinst.vsts(xOutLocal[half + i * 64:half + i * 64 + 64], hb2, mask, catalog_mode='PK_B32')
                    T.compute.data_copy_pad(yLocal[0:count], dst=y[start + row:start + row + 1, offset:offset + count], overload="ext_params", block_count=1, block_len=count * X_BYTES, src_stride=0, dst_stride=0)
                    T.compute.data_copy_pad(xOutLocal[0:count], dst=x_out[start + row:start + row + 1, offset:offset + count], overload="ext_params", block_count=1, block_len=count * X_BYTES, src_stride=0, dst_stride=0)
            T.compute.data_copy_pad(rstdLocal[0:rows], dst=rstd[start:start + rows, 0:1], overload="ext_params", block_count=1, block_len=rows * 4, src_stride=0, dst_stride=0)


# Source-aligned FP16 SPLIT_D specialization, COL=12288 / UB_FACTOR=8192.
#
# Matches add_rms_norm_regbase_split_d.h stage 2 (tail == ubFactor / 2).
# Former handles (count,power)=(8192,4096),(4096,4096), followed by
# ComputeSum and LevelMergeRstd<false>. Do not route other column layouts here.
# VF groups follow the CANN 9.1.0 -O2 default compiled FP16 kernel: three
# Duplicates fuse, ComputeSum/LevelMerge fuse with a VST_VLD barrier, and
# Cast/Cast/Add fuse with register forwarding. These are verified groups, not a
# generic fusion pass. Cross-VF startup overlap and UB bank conflicts remain
# backend limitations; no measured latency or global correction is used.
@T.prim_func
def addrmsnorm_split_d_fp16_12288(
    x1: T.Tensor((ROW, COL), dtype_x),
    x2: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_x),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
    x_out: T.Tensor((ROW, COL), dtype_x),
):
    with T.task("addrmsnorm_split_d_12288", grid=(NUM_CORES,), core_type="AIV") as core:
        core_start = core * BLOCK_FACTOR
        core_rows = T.min(BLOCK_FACTOR, ROW - core_start)
        xLocal1 = T.alloc.ub((8192,), "float16")
        xLocal2 = T.alloc.ub((8192,), "float16")
        gammaLocal = T.alloc.ub((8192,), "float16")
        xFp32 = T.alloc.ub((8192,), "float32")
        xOther = T.alloc.ub((8192,), "float32")
        yLocal = T.alloc.ub((8192,), "float16")
        xOutLocal = T.alloc.ub((8192,), "float16")
        rstdLocal = T.alloc.ub((T.ceildiv(ROW_FACTOR, 64) * 64,), "float32")
        work = T.alloc.ub((256,), "float32")
        level1 = T.alloc.ub((256,), "float32")
        level2 = T.alloc.ub((256,), "float32")
        level3 = T.alloc.ub((256,), "float32")
        temp = T.alloc.ub((64,), "float32")
        mask = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        one = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        a = T.alloc.reg((64,), "float32")
        b = T.alloc.reg((64,), "float32")
        c = T.alloc.reg((64,), "float32")
        d = T.alloc.reg((64,), "float32")
        a2 = T.alloc.reg((64,), "float32")
        b2 = T.alloc.reg((64,), "float32")
        c2 = T.alloc.reg((64,), "float32")
        d2 = T.alloc.reg((64,), "float32")
        mean = T.alloc.reg((64,), "float32")
        rs = T.alloc.reg((64,), "float32")
        ha = T.alloc.reg((128,), "float16")
        hb = T.alloc.reg((128,), "float16")
        hc = T.alloc.reg((128,), "float16")
        hd = T.alloc.reg((128,), "float16")
        ha2 = T.alloc.reg((128,), "float16")
        hb2 = T.alloc.reg((128,), "float16")
        hc2 = T.alloc.reg((128,), "float16")
        hd2 = T.alloc.reg((128,), "float16")

        for row_batch in T.serial(T.ceildiv(core_rows, ROW_FACTOR)):
            start = core_start + row_batch * ROW_FACTOR
            rows = T.min(ROW_FACTOR, core_rows - row_batch * ROW_FACTOR)
            clear_count = T.scalar(ROW_FACTOR)
            with T.vf(vf_id="Clear_rstdLocal", has_barrier=True):
                T.vinst.pset_b32(mask, pattern="PAT_ALL")
                T.vinst.vdup(a, scalar=0.0, predicate=mask)
                for i in T.serial(T.ceildiv(ROW_FACTOR, 64)):
                    T.vinst.plt((mask, clear_count), clear_count, form="b32")
                    T.vinst.vsts(rstdLocal[i * 64:i * 64 + 64], a, mask)
            for row in T.serial(rows):
                level_clear_count = T.scalar(256)
                with T.vf(vf_id="Clear_levels", has_barrier=True):
                    T.vinst.pset_b32(mask, pattern="PAT_ALL")
                    T.vinst.vdup(a, scalar=0.0, predicate=mask)
                    for i in T.serial(4):
                        T.vinst.plt((mask, level_clear_count), level_clear_count, form="b32")
                        T.vinst.vsts(level1[i * 64:i * 64 + 64], a, mask)
                        T.vinst.vsts(level2[i * 64:i * 64 + 64], a, mask)
                        T.vinst.vsts(level3[i * 64:i * 64 + 64], a, mask)

                T.copy(x1[start + row:start + row + 1, 0:8192], xLocal1[0:8192])
                T.copy(x2[start + row:start + row + 1, 0:8192], xLocal2[0:8192])
                remain_count = T.scalar(4096)
                mean_count = T.scalar(32)
                with T.vf(vf_id="Former8192", has_barrier=True):
                    T.vinst.pset_b32(one, pattern="PAT_VL1")
                    for i in T.serial(32):
                        T.vinst.vlds(ha, xLocal1[i * 128:i * 128 + 64], catalog_mode="UNPK_B16")
                        T.vinst.vlds(hb, xLocal1[i * 128 + 64:i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                        T.vinst.vlds(hc, xLocal1[4096 + i * 128:4096 + i * 128 + 64], catalog_mode="UNPK_B16")
                        T.vinst.vlds(hd, xLocal1[4160 + i * 128:4160 + i * 128 + 64], catalog_mode="UNPK_B16")
                        T.vinst.vlds(ha2, xLocal2[i * 128:i * 128 + 64], catalog_mode="UNPK_B16")
                        T.vinst.vlds(hb2, xLocal2[i * 128 + 64:i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                        T.vinst.vlds(hc2, xLocal2[4096 + i * 128:4096 + i * 128 + 64], catalog_mode="UNPK_B16")
                        T.vinst.vlds(hd2, xLocal2[4160 + i * 128:4160 + i * 128 + 64], catalog_mode="UNPK_B16")
                        T.vinst.plt((mask, remain_count), remain_count, form="b32")
                        T.vinst.vcvt_f16_to_f32(a, ha, mask)
                        T.vinst.vcvt_f16_to_f32(b, hb, mask)
                        T.vinst.vcvt_f16_to_f32(c, hc, mask)
                        T.vinst.vcvt_f16_to_f32(d, hd, mask)
                        T.vinst.vcvt_f16_to_f32(a2, ha2, mask)
                        T.vinst.vcvt_f16_to_f32(b2, hb2, mask)
                        T.vinst.vcvt_f16_to_f32(c2, hc2, mask)
                        T.vinst.vcvt_f16_to_f32(d2, hd2, mask)
                        T.vinst.vadd(a, a, a2, mask)
                        T.vinst.vadd(b, b, b2, mask)
                        T.vinst.vadd(c, c, c2, mask)
                        T.vinst.vadd(d, d, d2, mask)
                        T.vinst.vmul(a, a, a, mask)
                        T.vinst.vmul(b, b, b, mask)
                        T.vinst.vmul(c, c, c, mask)
                        T.vinst.vmul(d, d, d, mask)
                        T.vinst.vadd(a, a, c, mask)
                        T.vinst.vadd(b, b, d, mask)
                        T.vinst.vadd(a, a, b, mask)
                        T.vinst.vcadd(mean, a, mask)
                        T.vinst.vsts(work[i:i + 1], mean, one, catalog_mode="ONEPT_B32")
                    T.membar("VST_VLD")
                    T.membar("VST_VLD")
                    T.vinst.vlds(a, work[0:64])
                    T.vinst.plt((mask, mean_count), mean_count, form="b32")
                    T.vinst.vcadd(mean, a, mask)
                    T.vinst.vsts(temp[0:1], mean, one, catalog_mode="ONEPT_B32")

                T.copy(x1[start + row:start + row + 1, 8192:12288], xLocal1[0:4096])
                T.copy(x2[start + row:start + row + 1, 8192:12288], xLocal2[0:4096])
                master_count = T.scalar(4096)
                final_count = T.scalar(32)
                with T.vf(vf_id="Former4096", has_barrier=True):
                    T.vinst.pset_b32(one, pattern="PAT_VL1")
                    for i in T.serial(32):
                        T.vinst.vlds(ha, xLocal1[i * 128:i * 128 + 64], catalog_mode="UNPK_B16")
                        T.vinst.vlds(hb, xLocal1[i * 128 + 64:i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                        T.vinst.vlds(ha2, xLocal2[i * 128:i * 128 + 64], catalog_mode="UNPK_B16")
                        T.vinst.vlds(hb2, xLocal2[i * 128 + 64:i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                        T.vinst.plt((mask, master_count), master_count, form="b32")
                        T.vinst.vcvt_f16_to_f32(a, ha, mask)
                        T.vinst.vcvt_f16_to_f32(b, hb, mask)
                        T.vinst.vcvt_f16_to_f32(a2, ha2, mask)
                        T.vinst.vcvt_f16_to_f32(b2, hb2, mask)
                        T.vinst.vadd(a, a, a2, mask)
                        T.vinst.vadd(b, b, b2, mask)
                        T.vinst.vmul(a, a, a, mask)
                        T.vinst.vmul(b, b, b, mask)
                        T.vinst.vadd(a, a, b, mask)
                        T.vinst.vcadd(mean, a, mask)
                        T.vinst.vsts(work[i:i + 1], mean, one, catalog_mode="ONEPT_B32")
                    T.membar("VST_VLD")
                    T.membar("VST_VLD")
                    T.vinst.vlds(a, work[0:64])
                    T.vinst.plt((mask, final_count), final_count, form="b32")
                    T.vinst.vcadd(mean, a, mask)
                    T.vinst.vsts(temp[1:2], mean, one, catalog_mode="ONEPT_B32")
                sum_count = T.scalar(2)
                level_count = T.scalar(64)
                with T.vf(vf_id="ComputeSumLevelMerge", has_barrier=True):
                    T.vinst.pset_b32(one, pattern="PAT_VL1")
                    T.vinst.vlds(a, temp)
                    T.vinst.plt((mask, sum_count), sum_count, form="b32")
                    T.vinst.vcadd(mean, a, mask)
                    T.vinst.vsts(level1[0:1], mean, one, catalog_mode="ONEPT_B32")
                    # The compiler retains this memory dependency inside the VF.
                    T.membar("VST_VLD")
                    T.vinst.vlds(a, level1[0:64])
                    T.vinst.vlds(b, level1[64:128])
                    T.vinst.vlds(c, level1[128:192])
                    T.vinst.vlds(d, level1[192:256])
                    T.vinst.plt((mask, level_count), level_count, form="b32")
                    T.vinst.vadd(a, a, b, mask)
                    T.vinst.vadd(c, c, d, mask)
                    T.vinst.vadd(mean, a, c, mask)
                    T.vinst.vcadd(mean, mean, mask)
                    T.vinst.vsts(rstdLocal[row:row + 1], mean, one, catalog_mode="ONEPT_B32")

            rstd_count = T.scalar(rows)
            with T.vf(vf_id="ComputeRstd", has_barrier=True):
                for i in T.serial(T.ceildiv(rows, 64)):
                    T.vinst.vlds(a, rstdLocal[i * 64:i * 64 + 64])
                    T.vinst.plt((mask, rstd_count), rstd_count, form="b32")
                    T.vinst.vdup(d, scalar=1.0, predicate=mask)
                    T.vinst.vmuls(a, a, scalar=1.0 / COL, predicate=mask)
                    T.vinst.vadds(b, a, scalar=EPSILON, predicate=mask)
                    T.vinst.vsqrt(c, b, mask)
                    T.vinst.vdiv(b, d, c, mask)
                    T.vinst.vsts(rstdLocal[i * 64:i * 64 + 64], b, mask)

            for chunk in T.serial(2):
                offset = chunk * 8192
                count = T.min(8192, COL - offset)
                half = count // 2
                T.copy(gamma[offset:offset + count], gammaLocal[0:count])
                for row in T.serial(rows):
                    T.copy(x1[start + row:start + row + 1, offset:offset + count], xLocal1[0:count])
                    T.copy(x2[start + row:start + row + 1, offset:offset + count], xLocal2[0:count])
                    cast_add_count = T.scalar(count)
                    with T.vf(vf_id="CastCastAdd", has_barrier=True):
                        for i in T.serial(T.ceildiv(count, 64)):
                            T.vinst.vlds(ha, xLocal1[i * 64:i * 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(hb, xLocal2[i * 64:i * 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.plt((mask, cast_add_count), cast_add_count, form="b32")
                            T.vinst.vcvt_f16_to_f32(a, ha, mask)
                            T.vinst.vcvt_f16_to_f32(b, hb, mask)
                            T.vinst.vadd(c, a, b, mask)
                            # CANN retains the second Cast's FP32 store. Its
                            # reload is forwarded, but the store still executes.
                            T.vinst.vsts(xOther[i * 64:i * 64 + 64], b, mask)
                            T.vinst.vsts(xFp32[i * 64:i * 64 + 64], c, mask)
                    latter_count = T.scalar(half)
                    with T.vf(vf_id="ComputeLatterY", has_barrier=True):
                        T.vinst.vlds(rs, rstdLocal[row:row + 1], catalog_mode="BRC_B32")
                        for i in T.serial(T.ceildiv(half, 64)):
                            T.vinst.vlds(a, xFp32[i * 64:i * 64 + 64])
                            T.vinst.vlds(b, xFp32[half + i * 64:half + i * 64 + 64])
                            T.vinst.vlds(ha, gammaLocal[i * 64:i * 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(hb, gammaLocal[half + i * 64:half + i * 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.plt((mask, latter_count), latter_count, form="b32")
                            T.vinst.vcvt_f16_to_f32(c, ha, mask)
                            T.vinst.vcvt_f16_to_f32(d, hb, mask)
                            T.vinst.vmul(a2, a, rs, mask)
                            T.vinst.vmul(b2, b, rs, mask)
                            T.vinst.vcvt_f32_to_f16(ha2, a, mask)
                            T.vinst.vcvt_f32_to_f16(hb2, b, mask)
                            T.vinst.vmul(c2, a2, c, mask)
                            T.vinst.vmul(d2, b2, d, mask)
                            T.vinst.vcvt_f32_to_f16(hc, c2, mask)
                            T.vinst.vcvt_f32_to_f16(hd, d2, mask)
                            T.vinst.vsts(yLocal[i * 64:i * 64 + 64], hc, mask, catalog_mode="PK_B32")
                            T.vinst.vsts(yLocal[half + i * 64:half + i * 64 + 64], hd, mask, catalog_mode="PK_B32")
                            T.vinst.vsts(xOutLocal[i * 64:i * 64 + 64], ha2, mask, catalog_mode="PK_B32")
                            T.vinst.vsts(xOutLocal[half + i * 64:half + i * 64 + 64], hb2, mask, catalog_mode="PK_B32")
                    T.copy(yLocal[0:count], y[start + row:start + row + 1, offset:offset + count])
                    T.copy(xOutLocal[0:count], x_out[start + row:start + row + 1, offset:offset + count])
            T.copy(rstdLocal[0:rows], rstd[start:start + rows, 0:1])


# Compiled FP16 SPLIT_D layouts 32768/33024; separate Sum and Merge VFs.
@T.prim_func
def addrmsnorm_split_d_fp16_wide(
    x1: T.Tensor((ROW, COL), dtype_x),
    x2: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_x),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
    x_out: T.Tensor((ROW, COL), dtype_x),
):
    with T.task("addrmsnorm_split_d_12288", grid=(NUM_CORES,), core_type="AIV") as core:
        core_start = core * BLOCK_FACTOR
        core_rows = T.min(BLOCK_FACTOR, ROW - core_start)
        xLocal1 = T.alloc.ub((8192,), "float16")
        xLocal2 = T.alloc.ub((8192,), "float16")
        gammaLocal = T.alloc.ub((8192,), "float16")
        xFp32 = T.alloc.ub((8192,), "float32")
        xOther = T.alloc.ub((8192,), "float32")
        yLocal = T.alloc.ub((8192,), "float16")
        xOutLocal = T.alloc.ub((8192,), "float16")
        rstdLocal = T.alloc.ub((T.ceildiv(ROW_FACTOR, 64) * 64,), "float32")
        work = T.alloc.ub((256,), "float32")
        level1 = T.alloc.ub((256,), "float32")
        level2 = T.alloc.ub((256,), "float32")
        level3 = T.alloc.ub((256,), "float32")
        temp = T.alloc.ub((64,), "float32")
        mask = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        one = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        a = T.alloc.reg((64,), "float32")
        b = T.alloc.reg((64,), "float32")
        c = T.alloc.reg((64,), "float32")
        d = T.alloc.reg((64,), "float32")
        a2 = T.alloc.reg((64,), "float32")
        b2 = T.alloc.reg((64,), "float32")
        c2 = T.alloc.reg((64,), "float32")
        d2 = T.alloc.reg((64,), "float32")
        mean = T.alloc.reg((64,), "float32")
        rs = T.alloc.reg((64,), "float32")
        ha = T.alloc.reg((128,), "float16")
        hb = T.alloc.reg((128,), "float16")
        hc = T.alloc.reg((128,), "float16")
        hd = T.alloc.reg((128,), "float16")
        ha2 = T.alloc.reg((128,), "float16")
        hb2 = T.alloc.reg((128,), "float16")
        hc2 = T.alloc.reg((128,), "float16")
        hd2 = T.alloc.reg((128,), "float16")

        for row_batch in T.serial(T.ceildiv(core_rows, ROW_FACTOR)):
            start = core_start + row_batch * ROW_FACTOR
            rows = T.min(ROW_FACTOR, core_rows - row_batch * ROW_FACTOR)
            clear_count = T.scalar(ROW_FACTOR)
            with T.vf(vf_id="Clear_rstdLocal", has_barrier=True):
                T.vinst.pset_b32(mask, pattern="PAT_ALL")
                T.vinst.vdup(a, scalar=0.0, predicate=mask)
                for i in T.serial(T.ceildiv(ROW_FACTOR, 64)):
                    T.vinst.plt((mask, clear_count), clear_count, form="b32")
                    T.vinst.vsts(rstdLocal[i * 64:i * 64 + 64], a, mask)
            for row in T.serial(rows):
                level_clear_count = T.scalar(256)
                with T.vf(vf_id="Clear_levels", has_barrier=True):
                    T.vinst.pset_b32(mask, pattern="PAT_ALL")
                    T.vinst.vdup(a, scalar=0.0, predicate=mask)
                    for i in T.serial(4):
                        T.vinst.plt((mask, level_clear_count), level_clear_count, form="b32")
                        T.vinst.vsts(level1[i * 64:i * 64 + 64], a, mask)
                        T.vinst.vsts(level2[i * 64:i * 64 + 64], a, mask)
                        T.vinst.vsts(level3[i * 64:i * 64 + 64], a, mask)

                if COL == 33024:
                    T.copy(x1[start + row:start + row + 1, 0:4352], xLocal1[0:4352])
                    T.copy(x2[start + row:start + row + 1, 0:4352], xLocal2[0:4352])
                    remain_count = T.scalar(256)
                    master_count = T.scalar(3840)
                    final_count = T.scalar(32)
                    with T.vf(vf_id="Former4352", has_barrier=True):
                        T.vinst.pset_b32(one, pattern="PAT_VL1")
                        for i in T.serial(2):
                            T.vinst.vlds(ha, xLocal1[i * 128:i * 128 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(hb, xLocal1[i * 128 + 64:i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(hc, xLocal1[4096 + i * 128:4096 + i * 128 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(hd, xLocal1[4160 + i * 128:4160 + i * 128 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(ha2, xLocal2[i * 128:i * 128 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(hb2, xLocal2[i * 128 + 64:i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(hc2, xLocal2[4096 + i * 128:4096 + i * 128 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(hd2, xLocal2[4160 + i * 128:4160 + i * 128 + 64], catalog_mode="UNPK_B16")
                            T.vinst.plt((mask, remain_count), remain_count, form="b32")
                            T.vinst.vcvt_f16_to_f32(a, ha, mask)
                            T.vinst.vcvt_f16_to_f32(b, hb, mask)
                            T.vinst.vcvt_f16_to_f32(c, hc, mask)
                            T.vinst.vcvt_f16_to_f32(d, hd, mask)
                            T.vinst.vcvt_f16_to_f32(a2, ha2, mask)
                            T.vinst.vcvt_f16_to_f32(b2, hb2, mask)
                            T.vinst.vcvt_f16_to_f32(c2, hc2, mask)
                            T.vinst.vcvt_f16_to_f32(d2, hd2, mask)
                            T.vinst.vadd(a, a, a2, mask)
                            T.vinst.vadd(b, b, b2, mask)
                            T.vinst.vadd(c, c, c2, mask)
                            T.vinst.vadd(d, d, d2, mask)
                            T.vinst.vmul(a, a, a, mask)
                            T.vinst.vmul(b, b, b, mask)
                            T.vinst.vmul(c, c, c, mask)
                            T.vinst.vmul(d, d, d, mask)
                            T.vinst.vadd(a, a, c, mask)
                            T.vinst.vadd(b, b, d, mask)
                            T.vinst.vadd(a, a, b, mask)
                            T.vinst.vcadd(mean, a, mask)
                            T.vinst.vsts(work[i:i + 1], mean, one, catalog_mode="ONEPT_B32")
                        for i in T.serial(30):
                            T.vinst.vlds(ha, xLocal1[256 + i * 128:256 + i * 128 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(hb, xLocal1[256 + i * 128 + 64:256 + i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(ha2, xLocal2[256 + i * 128:256 + i * 128 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(hb2, xLocal2[256 + i * 128 + 64:256 + i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.plt((mask, master_count), master_count, form="b32")
                            T.vinst.vcvt_f16_to_f32(a, ha, mask)
                            T.vinst.vcvt_f16_to_f32(b, hb, mask)
                            T.vinst.vcvt_f16_to_f32(a2, ha2, mask)
                            T.vinst.vcvt_f16_to_f32(b2, hb2, mask)
                            T.vinst.vadd(a, a, a2, mask)
                            T.vinst.vadd(b, b, b2, mask)
                            T.vinst.vmul(a, a, a, mask)
                            T.vinst.vmul(b, b, b, mask)
                            T.vinst.vadd(a, a, b, mask)
                            T.vinst.vcadd(mean, a, mask)
                            T.vinst.vsts(work[i + 2:i + 2 + 1], mean, one, catalog_mode="ONEPT_B32")
                        T.membar("VST_VLD")
                        T.membar("VST_VLD")
                        T.vinst.vlds(a, work[0:64])
                        T.vinst.plt((mask, final_count), final_count, form="b32")
                        T.vinst.vcadd(mean, a, mask)
                        T.vinst.vsts(temp[0:1], mean, one, catalog_mode="ONEPT_B32")
                    T.copy(x1[start + row:start + row + 1, 4352:8448], xLocal1[0:4096])
                    T.copy(x2[start + row:start + row + 1, 4352:8448], xLocal2[0:4096])
                    master_count = T.scalar(4096)
                    final_count = T.scalar(32)
                    with T.vf(vf_id="Former4096", has_barrier=True):
                        T.vinst.pset_b32(one, pattern="PAT_VL1")
                        for i in T.serial(32):
                            T.vinst.vlds(ha, xLocal1[i * 128:i * 128 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(hb, xLocal1[i * 128 + 64:i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(ha2, xLocal2[i * 128:i * 128 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(hb2, xLocal2[i * 128 + 64:i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.plt((mask, master_count), master_count, form="b32")
                            T.vinst.vcvt_f16_to_f32(a, ha, mask)
                            T.vinst.vcvt_f16_to_f32(b, hb, mask)
                            T.vinst.vcvt_f16_to_f32(a2, ha2, mask)
                            T.vinst.vcvt_f16_to_f32(b2, hb2, mask)
                            T.vinst.vadd(a, a, a2, mask)
                            T.vinst.vadd(b, b, b2, mask)
                            T.vinst.vmul(a, a, a, mask)
                            T.vinst.vmul(b, b, b, mask)
                            T.vinst.vadd(a, a, b, mask)
                            T.vinst.vcadd(mean, a, mask)
                            T.vinst.vsts(work[i:i + 1], mean, one, catalog_mode="ONEPT_B32")
                        T.membar("VST_VLD")
                        T.membar("VST_VLD")
                        T.vinst.vlds(a, work[0:64])
                        T.vinst.plt((mask, final_count), final_count, form="b32")
                        T.vinst.vcadd(mean, a, mask)
                        T.vinst.vsts(temp[1:2], mean, one, catalog_mode="ONEPT_B32")
                    sum_count = T.scalar(2)
                    with T.vf(vf_id="ComputeSum", has_barrier=True):
                        T.vinst.pset_b32(one, pattern="PAT_VL1")
                        T.vinst.vlds(a, temp)
                        T.vinst.plt((mask, sum_count), sum_count, form="b32")
                        T.vinst.vcadd(mean, a, mask)
                        T.vinst.vsts(level1[0:1], mean, one, catalog_mode="ONEPT_B32")
                for chunk in T.serial(4 - T.ceildiv(COL % 8192, 8192)):
                    offset = chunk * 8192 + T.ceildiv(COL % 8192, 8192) * (8192 + COL % 8192)
                    T.copy(x1[start + row:start + row + 1, offset:offset + 8192], xLocal1[0:8192])
                    T.copy(x2[start + row:start + row + 1, offset:offset + 8192], xLocal2[0:8192])
                    master_count = T.scalar(8192)
                    final_count = T.scalar(64)
                    with T.vf(vf_id="Former8192", has_barrier=True):
                        T.vinst.pset_b32(one, pattern="PAT_VL1")
                        for i in T.serial(64):
                            T.vinst.vlds(ha, xLocal1[i * 128:i * 128 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(hb, xLocal1[i * 128 + 64:i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(ha2, xLocal2[i * 128:i * 128 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(hb2, xLocal2[i * 128 + 64:i * 128 + 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.plt((mask, master_count), master_count, form="b32")
                            T.vinst.vcvt_f16_to_f32(a, ha, mask)
                            T.vinst.vcvt_f16_to_f32(b, hb, mask)
                            T.vinst.vcvt_f16_to_f32(a2, ha2, mask)
                            T.vinst.vcvt_f16_to_f32(b2, hb2, mask)
                            T.vinst.vadd(a, a, a2, mask)
                            T.vinst.vadd(b, b, b2, mask)
                            T.vinst.vmul(a, a, a, mask)
                            T.vinst.vmul(b, b, b, mask)
                            T.vinst.vadd(a, a, b, mask)
                            T.vinst.vcadd(mean, a, mask)
                            T.vinst.vsts(work[i:i + 1], mean, one, catalog_mode="ONEPT_B32")
                        T.membar("VST_VLD")
                        T.membar("VST_VLD")
                        T.vinst.vlds(a, work[0:64])
                        T.vinst.plt((mask, final_count), final_count, form="b32")
                        T.vinst.vcadd(mean, a, mask)
                        T.vinst.vsts(level1[chunk + T.ceildiv(COL % 8192, 8192):chunk + T.ceildiv(COL % 8192, 8192) + 1], mean, one, catalog_mode="ONEPT_B32")
                level_count = T.scalar(64)
                with T.vf(vf_id="LevelMerge", has_barrier=True):
                    T.vinst.pset_b32(one, pattern="PAT_VL1")
                    T.vinst.vlds(a, level1[0:64])
                    T.vinst.vlds(b, level1[64:128])
                    T.vinst.vlds(c, level1[128:192])
                    T.vinst.vlds(d, level1[192:256])
                    T.vinst.plt((mask, level_count), level_count, form="b32")
                    T.vinst.vadd(a, a, b, mask)
                    T.vinst.vadd(c, c, d, mask)
                    T.vinst.vadd(mean, a, c, mask)
                    T.vinst.vcadd(mean, mean, mask)
                    T.vinst.vsts(rstdLocal[row:row + 1], mean, one, catalog_mode="ONEPT_B32")

            rstd_count = T.scalar(rows)
            with T.vf(vf_id="ComputeRstd", has_barrier=True):
                for i in T.serial(T.ceildiv(rows, 64)):
                    T.vinst.vlds(a, rstdLocal[i * 64:i * 64 + 64])
                    T.vinst.plt((mask, rstd_count), rstd_count, form="b32")
                    T.vinst.vdup(d, scalar=1.0, predicate=mask)
                    T.vinst.vmuls(a, a, scalar=1.0 / COL, predicate=mask)
                    T.vinst.vadds(b, a, scalar=EPSILON, predicate=mask)
                    T.vinst.vsqrt(c, b, mask)
                    T.vinst.vdiv(b, d, c, mask)
                    T.vinst.vsts(rstdLocal[i * 64:i * 64 + 64], b, mask)

            for chunk in T.serial(T.ceildiv(COL, 8192)):
                offset = chunk * 8192
                count = T.min(8192, COL - offset)
                half = count // 2
                T.copy(gamma[offset:offset + count], gammaLocal[0:count])
                for row in T.serial(rows):
                    T.copy(x1[start + row:start + row + 1, offset:offset + count], xLocal1[0:count])
                    T.copy(x2[start + row:start + row + 1, offset:offset + count], xLocal2[0:count])
                    cast_add_count = T.scalar(count)
                    with T.vf(vf_id="CastCastAdd", has_barrier=True):
                        for i in T.serial(T.ceildiv(count, 64)):
                            T.vinst.vlds(ha, xLocal1[i * 64:i * 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(hb, xLocal2[i * 64:i * 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.plt((mask, cast_add_count), cast_add_count, form="b32")
                            T.vinst.vcvt_f16_to_f32(a, ha, mask)
                            T.vinst.vcvt_f16_to_f32(b, hb, mask)
                            T.vinst.vadd(c, a, b, mask)
                            # CANN retains the second Cast's FP32 store. Its
                            # reload is forwarded, but the store still executes.
                            T.vinst.vsts(xOther[i * 64:i * 64 + 64], b, mask)
                            T.vinst.vsts(xFp32[i * 64:i * 64 + 64], c, mask)
                    latter_count = T.scalar(half)
                    with T.vf(vf_id="ComputeLatterY", has_barrier=True):
                        T.vinst.vlds(rs, rstdLocal[row:row + 1], catalog_mode="BRC_B32")
                        for i in T.serial(T.ceildiv(half, 64)):
                            T.vinst.vlds(a, xFp32[i * 64:i * 64 + 64])
                            T.vinst.vlds(b, xFp32[half + i * 64:half + i * 64 + 64])
                            T.vinst.vlds(ha, gammaLocal[i * 64:i * 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.vlds(hb, gammaLocal[half + i * 64:half + i * 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.plt((mask, latter_count), latter_count, form="b32")
                            T.vinst.vcvt_f16_to_f32(c, ha, mask)
                            T.vinst.vcvt_f16_to_f32(d, hb, mask)
                            T.vinst.vmul(a2, a, rs, mask)
                            T.vinst.vmul(b2, b, rs, mask)
                            T.vinst.vcvt_f32_to_f16(ha2, a, mask)
                            T.vinst.vcvt_f32_to_f16(hb2, b, mask)
                            T.vinst.vmul(c2, a2, c, mask)
                            T.vinst.vmul(d2, b2, d, mask)
                            T.vinst.vcvt_f32_to_f16(hc, c2, mask)
                            T.vinst.vcvt_f32_to_f16(hd, d2, mask)
                            T.vinst.vsts(yLocal[i * 64:i * 64 + 64], hc, mask, catalog_mode="PK_B32")
                            T.vinst.vsts(yLocal[half + i * 64:half + i * 64 + 64], hd, mask, catalog_mode="PK_B32")
                            T.vinst.vsts(xOutLocal[i * 64:i * 64 + 64], ha2, mask, catalog_mode="PK_B32")
                            T.vinst.vsts(xOutLocal[half + i * 64:half + i * 64 + 64], hb2, mask, catalog_mode="PK_B32")
                    T.copy(yLocal[0:count], y[start + row:start + row + 1, offset:offset + count])
                    T.copy(xOutLocal[0:count], x_out[start + row:start + row + 1, offset:offset + count])
            T.copy(rstdLocal[0:rows], rstd[start:start + rows, 0:1])
