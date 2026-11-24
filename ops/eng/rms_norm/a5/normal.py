"""rms_norm NORMAL: general path and bounded specializations.

The first kernel covers the general source path. Specialized kernels retain
their own audited VF bodies; operator.py owns their dtype/tiling guards.
Task/VF identifiers are retained for trace and regression compatibility.
"""
from core.frontend.dsl import T

ROW, COL, NUM_CORES, BLOCK_FACTOR, UB_FACTOR, EPSILON, NUM_COL_ALIGN, FOLD_POINT, DTYPE_KIND, GAMMA_KIND, X_BYTES, GAMMA_BYTES = T.define_symbol(12)
dtype_x, dtype_gamma, dtype_y, dtype_rstd = T.define_symbol(4)


# Arch35 RmsNorm NORMAL: native R1-R4 reduction, batched Newton, typed Y.
@T.prim_func
def rmsnorm_normal(
    x: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_y),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
):
    with T.task("rmsnorm_normal_native", grid=(NUM_CORES,), core_type="AIV") as core:
        start = core * BLOCK_FACTOR
        core_rows = T.min(BLOCK_FACTOR, ROW - start)
        xa = T.alloc.ub((2 * (UB_FACTOR * NUM_COL_ALIGN),), dtype_x)
        yo = T.alloc.ub((2 * (UB_FACTOR * NUM_COL_ALIGN),), dtype_x)
        gl = T.alloc.ub((NUM_COL_ALIGN,), dtype_gamma)
        partial = T.alloc.ub((2 * (UB_FACTOR * T.ceildiv(FOLD_POINT // 64, 8) * 8),), "float32")
        sums = T.alloc.ub((2 * (T.ceildiv(UB_FACTOR, 64) * 64),), "float32")
        rs = T.alloc.ub((2 * (T.ceildiv(UB_FACTOR, 64) * 64),), "float32")
        p = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        allp = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        onep = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        infinity = T.scalar(1e999, dtype="float32")
        cmp = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        gh = T.alloc.reg((128,), dtype_gamma)
        tailp = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        fold_view = T.alloc.reg((64,), "float32")
        h0 = T.alloc.reg((128,), dtype_x)
        h1 = T.alloc.reg((128,), dtype_x)
        v0 = T.alloc.reg((64,), "float32")
        v1 = T.alloc.reg((64,), "float32")
        v2 = T.alloc.reg((64,), "float32")
        v3 = T.alloc.reg((64,), "float32")
        v4 = T.alloc.reg((64,), "float32")
        v5 = T.alloc.reg((64,), "float32")
        v6 = T.alloc.reg((64,), "float32")
        v7 = T.alloc.reg((64,), "float32")
        v8 = T.alloc.reg((64,), "float32")
        T.compute.data_copy_pad(gamma[0:COL], dst=gl[0:COL], overload="ext_params", block_count=1, block_len=COL * GAMMA_BYTES, src_stride=0, dst_stride=0)
        for batch in T.serial(T.ceildiv(core_rows, UB_FACTOR)):
            rows = T.min(UB_FACTOR, core_rows - batch * UB_FACTOR)
            offset = start + batch * UB_FACTOR
            T.compute.data_copy_pad(x[offset:offset + rows, 0:COL], dst=xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + 0:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + rows * NUM_COL_ALIGN], overload="ext_params", block_count=rows, block_len=COL * X_BYTES, src_stride=0, dst_stride=(NUM_COL_ALIGN - COL) * X_BYTES // 32)
            row_count = T.scalar(rows)
            with T.vf(vf_id="CalculateSquareReduceSum", has_barrier=True, bound_memory_regions=True):
                T.vinst.pset_b32(allp, pattern="PAT_ALL")
                T.vinst.pset_b32(onep, pattern="PAT_VL1")
                if COL <= 64:
                    reduce_n = T.scalar(COL)
                    T.vinst.plt((p, reduce_n), reduce_n, form="b32")
                    for row in T.serial(rows):
                        if DTYPE_KIND == 0:
                            T.vinst.vlds(v0, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + 64])
                        else:
                            T.vinst.vlds(h0, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + 64], catalog_mode="UNPK_B16")
                            if DTYPE_KIND == 1:
                                T.vinst.vcvt_f16_to_f32(v0, h0, p)
                            else:
                                T.vinst.vcvt_bf16_to_f32(v0, h0, p)
                        T.vinst.vmul(v0, v0, v0, p)
                        T.vinst.vcadd(v0, v0, p)
                        T.vinst.vsts(sums[(batch % 2) * (T.ceildiv(UB_FACTOR, 64) * 64) + row:(batch % 2) * (T.ceildiv(UB_FACTOR, 64) * 64) + row + 1], v0, onep, catalog_mode="ONEPT_B32")
                elif COL <= 128:
                    tail_n = T.scalar(COL - 64)
                    T.vinst.plt((tailp, tail_n), tail_n, form="b32")
                    for row in T.serial(rows):
                        if DTYPE_KIND == 0:
                            T.vinst.vlds(v0, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + 64])
                        else:
                            T.vinst.vlds(h0, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + 64], catalog_mode="UNPK_B16")
                            if DTYPE_KIND == 1:
                                T.vinst.vcvt_f16_to_f32(v0, h0, allp)
                            else:
                                T.vinst.vcvt_bf16_to_f32(v0, h0, allp)
                        if DTYPE_KIND == 0:
                            T.vinst.vlds(fold_view, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + 64:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + 64 + 64])
                        else:
                            T.vinst.vlds(h0, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + 64:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + 64 + 64], catalog_mode="UNPK_B16")
                            if DTYPE_KIND == 1:
                                T.vinst.vcvt_f16_to_f32(fold_view, h0, tailp)
                            else:
                                T.vinst.vcvt_bf16_to_f32(fold_view, h0, tailp)
                        T.vinst.vmul(v0, v0, v0, allp)
                        T.vinst.vmul(fold_view, fold_view, fold_view, tailp)
                        T.vinst.vshls(fold_view, fold_view, shift=0, predicate=tailp, form="b32")
                        T.vinst.vadd(v0, v0, fold_view, allp)
                        T.vinst.vcadd(v0, v0, allp)
                        T.vinst.vsts(sums[(batch % 2) * (T.ceildiv(UB_FACTOR, 64) * 64) + row:(batch % 2) * (T.ceildiv(UB_FACTOR, 64) * 64) + row + 1], v0, onep, catalog_mode="ONEPT_B32")
                else:
                    for row in T.serial(rows):
                        for i in T.serial((COL - FOLD_POINT) // 64):
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(v0, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + i * 64:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + i * 64 + 64])
                            else:
                                T.vinst.vlds(h0, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + i * 64:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + i * 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(v0, h0, allp)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(v0, h0, allp)
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(v1, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + FOLD_POINT + i * 64:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + FOLD_POINT + i * 64 + 64])
                            else:
                                T.vinst.vlds(h0, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + FOLD_POINT + i * 64:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + FOLD_POINT + i * 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(v1, h0, allp)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(v1, h0, allp)
                            T.vinst.vmul(v0, v0, v0, allp)
                            T.vinst.vmul(v1, v1, v1, allp)
                            T.vinst.vadd(v0, v0, v1, allp)
                            T.vinst.vcadd(v0, v0, allp)
                            T.vinst.vsts(partial[(batch % 2) * (UB_FACTOR * T.ceildiv(FOLD_POINT // 64, 8) * 8) + row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + i:(batch % 2) * (UB_FACTOR * T.ceildiv(FOLD_POINT // 64, 8) * 8) + row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + i + 1], v0, onep, catalog_mode="ONEPT_B32")
                        # Fold a partial tail, then reduce remaining main vectors.
                        if (COL - FOLD_POINT) % 64 != 0:
                            tail_n = T.scalar((COL - FOLD_POINT) % 64)
                            T.vinst.plt((tailp, tail_n), tail_n, form="b32")
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(v0, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + (COL - FOLD_POINT) // 64 * 64:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + (COL - FOLD_POINT) // 64 * 64 + 64])
                            else:
                                T.vinst.vlds(h0, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + (COL - FOLD_POINT) // 64 * 64:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + (COL - FOLD_POINT) // 64 * 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(v0, h0, allp)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(v0, h0, allp)
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(fold_view, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + FOLD_POINT + (COL - FOLD_POINT) // 64 * 64:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + FOLD_POINT + (COL - FOLD_POINT) // 64 * 64 + 64])
                            else:
                                T.vinst.vlds(h0, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + FOLD_POINT + (COL - FOLD_POINT) // 64 * 64:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + FOLD_POINT + (COL - FOLD_POINT) // 64 * 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(fold_view, h0, tailp)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(fold_view, h0, tailp)
                            T.vinst.vmul(v0, v0, v0, allp)
                            T.vinst.vmul(fold_view, fold_view, fold_view, tailp)
                            T.vinst.vshls(fold_view, fold_view, shift=0, predicate=tailp, form="b32")
                            T.vinst.vadd(v0, v0, fold_view, allp)
                            T.vinst.vcadd(v0, v0, allp)
                            T.vinst.vsts(partial[(batch % 2) * (UB_FACTOR * T.ceildiv(FOLD_POINT // 64, 8) * 8) + row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + ((COL - FOLD_POINT) // 64):(batch % 2) * (UB_FACTOR * T.ceildiv(FOLD_POINT // 64, 8) * 8) + row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + ((COL - FOLD_POINT) // 64) + 1], v0, onep, catalog_mode="ONEPT_B32")
                        for i in T.serial(T.ceildiv(FOLD_POINT, 64) - T.ceildiv(COL - FOLD_POINT, 64)):
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(v0, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + (i + T.ceildiv(COL - FOLD_POINT, 64)) * 64:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + (i + T.ceildiv(COL - FOLD_POINT, 64)) * 64 + 64])
                            else:
                                T.vinst.vlds(h0, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + (i + T.ceildiv(COL - FOLD_POINT, 64)) * 64:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + (i + T.ceildiv(COL - FOLD_POINT, 64)) * 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(v0, h0, allp)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(v0, h0, allp)
                            T.vinst.vmul(v0, v0, v0, allp)
                            T.vinst.vcadd(v0, v0, allp)
                            T.vinst.vsts(partial[(batch % 2) * (UB_FACTOR * T.ceildiv(FOLD_POINT // 64, 8) * 8) + row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + i + T.ceildiv(COL - FOLD_POINT, 64):(batch % 2) * (UB_FACTOR * T.ceildiv(FOLD_POINT // 64, 8) * 8) + row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + i + T.ceildiv(COL - FOLD_POINT, 64) + 1], v0, onep, catalog_mode="ONEPT_B32")
                    T.membar("VST_VLD")
                    final_n = T.scalar(FOLD_POINT // 64 if COL <= 8192 else FOLD_POINT // 64 - 64)
                    T.vinst.plt((tailp, final_n), final_n, form="b32")
                    for row in T.serial(rows):
                        T.vinst.vlds(v0, partial[(batch % 2) * (UB_FACTOR * T.ceildiv(FOLD_POINT // 64, 8) * 8) + row * (T.ceildiv(FOLD_POINT // 64, 8) * 8):(batch % 2) * (UB_FACTOR * T.ceildiv(FOLD_POINT // 64, 8) * 8) + row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + 64])
                        if COL > 8192:
                            T.vinst.vlds(fold_view, partial[(batch % 2) * (UB_FACTOR * T.ceildiv(FOLD_POINT // 64, 8) * 8) + row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + 64:(batch % 2) * (UB_FACTOR * T.ceildiv(FOLD_POINT // 64, 8) * 8) + row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + 64 + 64])
                            T.vinst.vshls(fold_view, fold_view, shift=0, predicate=tailp, form="b32")
                            T.vinst.vadd(v0, v0, fold_view, allp)
                            T.vinst.vcadd(v0, v0, allp)
                        else:
                            T.vinst.vcadd(v0, v0, tailp)
                        T.vinst.vsts(sums[(batch % 2) * (T.ceildiv(UB_FACTOR, 64) * 64) + row:(batch % 2) * (T.ceildiv(UB_FACTOR, 64) * 64) + row + 1], v0, onep, catalog_mode="ONEPT_B32")
            with T.vf(vf_id="ComputeRstdNewtonRaphson", has_barrier=True, bound_memory_regions=True):
                for i in T.serial(T.ceildiv(rows, 64)):
                    T.vinst.vlds(v0, sums[(batch % 2) * (T.ceildiv(UB_FACTOR, 64) * 64) + i * 64:(batch % 2) * (T.ceildiv(UB_FACTOR, 64) * 64) + i * 64 + 64])
                    T.vinst.plt((p, row_count), row_count, form="b32")
                    T.vinst.vdup(v3, scalar=1.0, predicate=p)
                    T.vinst.vdup(v5, scalar=1.5, predicate=p)
                    T.vinst.vdup(v4, scalar=0.5, predicate=p)
                    T.vinst.vdup(v2, scalar=0.0, predicate=p)
                    T.vinst.vdup(v1, infinity, p)
                    T.vinst.vmuls(v0, v0, scalar=1.0 / COL, predicate=p)
                    T.vinst.vadds(v0, v0, scalar=EPSILON, predicate=p)
                    T.vinst.vmuls(v8, v0, scalar=-0.5, predicate=p)
                    T.vinst.vcmps_eq(cmp, v0, infinity, p)
                    T.vinst.vdiv(v6, v3, v0, p)
                    T.vinst.vsqrt(v7, v6, p)
                    T.vinst.vmul(v8, v8, v7, p)
                    T.vinst.vmula(v5, v5, v8, v7, p)
                    T.vinst.vmul(v5, v7, v5, p)
                    T.vinst.vmuls(v7, v0, scalar=-1.0, predicate=p)
                    T.vinst.vmula(v3, v3, v7, v6, p)
                    T.vinst.vmuls(v7, v5, scalar=-1.0, predicate=p)
                    T.vinst.vmula(v6, v6, v7, v5, p)
                    T.vinst.vmula(v3, v3, v0, v6, p)
                    T.vinst.vmul(v3, v3, v5, p)
                    T.vinst.vmula(v5, v5, v3, v4, p)
                    T.vinst.vsel(v2, v2, v5, cmp)
                    T.vinst.vcmps_eq(cmp, v0, scalar=0.0, predicate=p)
                    T.vinst.vsel(v0, v1, v2, cmp)
                    T.vinst.vsts(rs[(batch % 2) * (T.ceildiv(UB_FACTOR, 64) * 64) + i * 64:(batch % 2) * (T.ceildiv(UB_FACTOR, 64) * 64) + i * 64 + 64], v0, p)
            T.compute.data_copy_pad(rs[(batch % 2) * (T.ceildiv(UB_FACTOR, 64) * 64) + 0:(batch % 2) * (T.ceildiv(UB_FACTOR, 64) * 64) + rows], dst=rstd[offset:offset + rows, 0:1], overload="ext_params", block_count=1, block_len=rows * 4, src_stride=0, dst_stride=0)
            with T.vf(vf_id="ComputeY", has_barrier=True, bound_memory_regions=True):
                for row in T.serial(rows):
                    T.vinst.vlds(v0, rs[(batch % 2) * (T.ceildiv(UB_FACTOR, 64) * 64) + row:(batch % 2) * (T.ceildiv(UB_FACTOR, 64) * 64) + row + 1], catalog_mode="BRC_B32")
                    count_y = T.scalar(COL)
                    for i in T.serial(T.ceildiv(COL, 64)):
                        T.vinst.plt((p, count_y), count_y, form="b32")
                        if DTYPE_KIND == 0:
                            T.vinst.vlds(v1, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + i * 64:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + i * 64 + 64])
                        else:
                            T.vinst.vlds(h0, xa[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + i * 64:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + i * 64 + 64], catalog_mode="UNPK_B16")
                            if DTYPE_KIND == 1:
                                T.vinst.vcvt_f16_to_f32(v1, h0, p)
                            else:
                                T.vinst.vcvt_bf16_to_f32(v1, h0, p)
                        if GAMMA_KIND == 0:
                            T.vinst.vlds(v2, gl[i * 64:i * 64 + 64])
                        else:
                            T.vinst.vlds(gh, gl[i * 64:i * 64 + 64], catalog_mode="UNPK_B16")
                            if GAMMA_KIND == 1:
                                T.vinst.vcvt_f16_to_f32(v2, gh, p)
                            else:
                                T.vinst.vcvt_bf16_to_f32(v2, gh, p)
                        T.vinst.vmul(v1, v1, v0, p)
                        T.vinst.vmul(v1, v1, v2, p)
                        if DTYPE_KIND == 0:
                            T.vinst.vsts(yo[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + i * 64:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + i * 64 + 64], v1, p)
                        else:
                            if DTYPE_KIND == 1:
                                T.vinst.vcvt_f32_to_f16(h0, v1, p)
                            else:
                                T.vinst.vcvt_f32_to_bf16(h0, v1, p, round_mode="RINT")
                            T.vinst.vsts(yo[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + i * 64:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + row * NUM_COL_ALIGN + i * 64 + 64], h0, p, catalog_mode="PK_B32")
            T.compute.data_copy_pad(yo[(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + 0:(batch % 2) * (UB_FACTOR * NUM_COL_ALIGN) + rows * NUM_COL_ALIGN], dst=y[offset:offset + rows, 0:COL], overload="ext_params", block_count=rows, block_len=COL * X_BYTES, src_stride=(NUM_COL_ALIGN - COL) * X_BYTES // 32, dst_stride=0)


# CANN 9.1 BF16/FP32-gamma power-of-two NORMAL: three independent VFs.
@T.prim_func
def rmsnorm_normal_bf16_fp32_gamma(
    x: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_y),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
):
    with T.task("rmsnorm_normal_compiled", grid=(NUM_CORES,), core_type="AIV") as core:
        start = core * BLOCK_FACTOR
        core_rows = T.min(BLOCK_FACTOR, ROW - start)
        xa = T.alloc.ub((2 * (UB_FACTOR * COL),), "bfloat16")
        yo = T.alloc.ub((2 * (UB_FACTOR * COL),), "bfloat16")
        gl = T.alloc.ub((COL,), "float32")
        partial = T.alloc.ub((2 * (UB_FACTOR * (COL // 128)),), "float32")
        sums = T.alloc.ub((2 * (64),), "float32")
        rs = T.alloc.ub((2 * (64),), "float32")
        p = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        allp = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        onep = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        infinity = T.scalar(1e999, dtype="float32")
        cmp = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        h0 = T.alloc.reg((128,), "bfloat16")
        h1 = T.alloc.reg((128,), "bfloat16")
        v0 = T.alloc.reg((64,), "float32")
        v1 = T.alloc.reg((64,), "float32")
        v2 = T.alloc.reg((64,), "float32")
        v3 = T.alloc.reg((64,), "float32")
        v4 = T.alloc.reg((64,), "float32")
        v5 = T.alloc.reg((64,), "float32")
        v6 = T.alloc.reg((64,), "float32")
        v7 = T.alloc.reg((64,), "float32")
        v8 = T.alloc.reg((64,), "float32")
        T.compute.data_copy_pad(gamma[0:COL], dst=gl[0:COL], overload="ext_params", block_count=1, block_len=COL * 4, src_stride=0, dst_stride=0, is_pad=False)
        for batch in T.serial(T.ceildiv(core_rows, UB_FACTOR)):
            rows = T.min(UB_FACTOR, core_rows - batch * UB_FACTOR)
            offset = start + batch * UB_FACTOR
            T.compute.data_copy_pad(x[offset:offset + rows, 0:COL], dst=xa[(batch % 2) * (UB_FACTOR * COL) + 0:(batch % 2) * (UB_FACTOR * COL) + rows * COL], overload="ext_params", block_count=1, block_len=rows * COL * 2, src_stride=0, dst_stride=0, is_pad=False)
            reduce_count = T.scalar(COL // 128)
            row_count = T.scalar(rows)
            with T.vf(vf_id="SquareReduce", has_barrier=True, bound_memory_regions=True):
                T.vinst.pset_b32(onep, pattern="PAT_VL1")
                T.vinst.pset_b32(allp, pattern="PAT_ALL")
                for row in T.serial(rows):
                    for i in T.serial(COL // 128):
                        T.vinst.vlds(h0, xa[(batch % 2) * (UB_FACTOR * COL) + row * COL + i * 64:(batch % 2) * (UB_FACTOR * COL) + row * COL + i * 64 + 64], catalog_mode="UNPK_B16")
                        T.vinst.vlds(h1, xa[(batch % 2) * (UB_FACTOR * COL) + row * COL + COL // 2 + i * 64:(batch % 2) * (UB_FACTOR * COL) + row * COL + COL // 2 + i * 64 + 64], catalog_mode="UNPK_B16")
                        T.vinst.vcvt_bf16_to_f32(v0, h0, allp)
                        T.vinst.vcvt_bf16_to_f32(v1, h1, allp)
                        T.vinst.vmul(v0, v0, v0, allp)
                        T.vinst.vmul(v1, v1, v1, allp)
                        T.vinst.vadd(v0, v0, v1, allp)
                        T.vinst.vcadd(v0, v0, allp)
                        T.vinst.vsts(partial[(batch % 2) * (UB_FACTOR * (COL // 128)) + row * (COL // 128) + i:(batch % 2) * (UB_FACTOR * (COL // 128)) + row * (COL // 128) + i + 1], v0, onep, catalog_mode="ONEPT_B32")
                T.membar("VST_VLD")
                T.vinst.plt((allp, reduce_count), reduce_count, form="b32")
                for row in T.serial(rows):
                    T.vinst.vlds(v0, partial[(batch % 2) * (UB_FACTOR * (COL // 128)) + row * (COL // 128):(batch % 2) * (UB_FACTOR * (COL // 128)) + row * (COL // 128) + COL // 128])
                    T.vinst.vcadd(v0, v0, allp)
                    T.vinst.vsts(sums[(batch % 2) * (64) + row:(batch % 2) * (64) + row + 1], v0, onep, catalog_mode="ONEPT_B32")
            with T.vf(vf_id="ComputeRstdNewtonRaphson", has_barrier=True, bound_memory_regions=True):
                for i in T.serial(T.ceildiv(rows, 64)):
                    T.vinst.vlds(v0, sums[(batch % 2) * (64) + i * 64:(batch % 2) * (64) + i * 64 + 64])
                    T.vinst.plt((p, row_count), row_count, form="b32")
                    T.vinst.vdup(v3, scalar=1.0, predicate=p)
                    T.vinst.vdup(v5, scalar=1.5, predicate=p)
                    T.vinst.vdup(v4, scalar=0.5, predicate=p)
                    T.vinst.vdup(v2, scalar=0.0, predicate=p)
                    T.vinst.vdup(v1, infinity, p)
                    T.vinst.vmuls(v0, v0, scalar=1.0 / COL, predicate=p)
                    T.vinst.vadds(v0, v0, scalar=EPSILON, predicate=p)
                    T.vinst.vmuls(v8, v0, scalar=-0.5, predicate=p)
                    T.vinst.vcmps_eq(cmp, v0, infinity, p)
                    T.vinst.vdiv(v6, v3, v0, p)
                    T.vinst.vsqrt(v7, v6, p)
                    T.vinst.vmul(v8, v8, v7, p)
                    T.vinst.vmula(v5, v5, v8, v7, p)
                    T.vinst.vmul(v5, v7, v5, p)
                    T.vinst.vmuls(v7, v0, scalar=-1.0, predicate=p)
                    T.vinst.vmula(v3, v3, v7, v6, p)
                    T.vinst.vmuls(v7, v5, scalar=-1.0, predicate=p)
                    T.vinst.vmula(v6, v6, v7, v5, p)
                    T.vinst.vmula(v3, v3, v0, v6, p)
                    T.vinst.vmul(v3, v3, v5, p)
                    T.vinst.vmula(v5, v5, v3, v4, p)
                    T.vinst.vsel(v2, v2, v5, cmp)
                    T.vinst.vcmps_eq(cmp, v0, scalar=0.0, predicate=p)
                    T.vinst.vsel(v0, v1, v2, cmp)
                    T.vinst.vsts(rs[(batch % 2) * (64) + i * 64:(batch % 2) * (64) + i * 64 + 64], v0, p)
            T.compute.data_copy_pad(rs[(batch % 2) * (64) + 0:(batch % 2) * (64) + rows], dst=rstd[offset:offset + rows, 0:1], overload="ext_params", block_count=1, block_len=rows * 4, src_stride=0, dst_stride=0)
            with T.vf(vf_id="ComputeY", has_barrier=True, bound_memory_regions=True):
                for row in T.serial(rows):
                    T.vinst.vlds(v0, rs[(batch % 2) * (64) + row:(batch % 2) * (64) + row + 1], catalog_mode="BRC_B32")
                    count_y = T.scalar(COL)
                    for i in T.serial(COL // 64):
                        T.vinst.vlds(h0, xa[(batch % 2) * (UB_FACTOR * COL) + row * COL + i * 64:(batch % 2) * (UB_FACTOR * COL) + row * COL + i * 64 + 64], catalog_mode="UNPK_B16")
                        T.vinst.plt((p, count_y), count_y, form="b32")
                        T.vinst.vlds(v2, gl[i * 64:i * 64 + 64])
                        T.vinst.vcvt_bf16_to_f32(v1, h0, p)
                        T.vinst.vmul(v1, v1, v0, p)
                        T.vinst.vmul(v1, v1, v2, p)
                        T.vinst.vcvt_f32_to_bf16(h0, v1, p)
                        T.vinst.vsts(yo[(batch % 2) * (UB_FACTOR * COL) + row * COL + i * 64:(batch % 2) * (UB_FACTOR * COL) + row * COL + i * 64 + 64], h0, p, catalog_mode="PK_B32")
            T.compute.data_copy_pad(yo[(batch % 2) * (UB_FACTOR * COL) + 0:(batch % 2) * (UB_FACTOR * COL) + rows * COL], dst=y[offset:offset + rows, 0:COL], overload="ext_params", block_count=1, block_len=rows * COL * 2, src_stride=0, dst_stride=0)
