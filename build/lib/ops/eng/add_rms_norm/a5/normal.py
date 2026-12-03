"""add_rms_norm NORMAL: general path and bounded specializations.

The first kernel covers the general source path. Specialized kernels retain
their own audited VF bodies; operator.py owns their dtype/tiling guards.
Task/VF identifiers are retained for trace and regression compatibility.
"""
from core.frontend.dsl import T

ROW, COL, NUM_CORES, BLOCK_FACTOR, ROW_FACTOR, EPSILON, NUM_COL_ALIGN, FOLD_POINT, DTYPE_KIND, GAMMA_KIND = T.define_symbol(10)
dtype_x, dtype_gamma, dtype_rstd = T.define_symbol(3)


# Native dtype and folded-reduction paths for Arch35 AddRmsNorm NORMAL.
#
# Specialized machine-order paths remain selected for the audited FP16 layouts.
# This path follows CalculateXAdd, NormCommon square reduction/Newton and Y.
@T.prim_func
def addrmsnorm_normal(
    x1: T.Tensor((ROW, COL), dtype_x),
    x2: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_x),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
    x_out: T.Tensor((ROW, COL), dtype_x),
):
    with T.task("addrmsnorm_normal_compiled", grid=(NUM_CORES,), core_type="AIV") as core:
        start = core * BLOCK_FACTOR
        core_rows = T.min(BLOCK_FACTOR, ROW - start)
        xa_rows = T.alloc.ub((ROW_FACTOR, NUM_COL_ALIGN), dtype_x)
        xa = T.compute.view(xa_rows, offsets=(0, 0), shape=(ROW_FACTOR * NUM_COL_ALIGN,), dtype=dtype_x)
        xb_rows = T.alloc.ub((ROW_FACTOR, NUM_COL_ALIGN), dtype_x)
        xb = T.compute.view(xb_rows, offsets=(0, 0), shape=(ROW_FACTOR * NUM_COL_ALIGN,), dtype=dtype_x)
        xf = T.alloc.ub((ROW_FACTOR * NUM_COL_ALIGN,), "float32")
        xo_rows = T.alloc.ub((ROW_FACTOR, NUM_COL_ALIGN), dtype_x)
        xo = T.compute.view(xo_rows, offsets=(0, 0), shape=(ROW_FACTOR * NUM_COL_ALIGN,), dtype=dtype_x)
        yo_rows = T.alloc.ub((ROW_FACTOR, NUM_COL_ALIGN), dtype_x)
        yo = T.compute.view(yo_rows, offsets=(0, 0), shape=(ROW_FACTOR * NUM_COL_ALIGN,), dtype=dtype_x)
        gl = T.alloc.ub((NUM_COL_ALIGN,), dtype_gamma)
        partial = T.alloc.ub((ROW_FACTOR * T.ceildiv(FOLD_POINT // 64, 8) * 8,), "float32")
        sums = T.alloc.ub((T.ceildiv(ROW_FACTOR, 64) * 64,), "float32")
        rs = T.alloc.ub((T.ceildiv(ROW_FACTOR, 64) * 64,), "float32")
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
        T.copy(gamma[0:COL], gl[0:COL])
        for batch in T.serial(T.ceildiv(core_rows, ROW_FACTOR)):
            rows = T.min(ROW_FACTOR, core_rows - batch * ROW_FACTOR)
            offset = start + batch * ROW_FACTOR
            T.copy(x1[offset:offset + rows, 0:COL], xa_rows[0:rows, 0:COL])
            T.copy(x2[offset:offset + rows, 0:COL], xb_rows[0:rows, 0:COL])
            count = T.scalar(rows * NUM_COL_ALIGN)
            with T.vf(vf_id="CalculateXAdd", has_barrier=True):
                for i in T.serial(T.ceildiv(rows * NUM_COL_ALIGN, 64)):
                    T.vinst.plt((p, count), count, form="b32")
                    if DTYPE_KIND == 0:
                        T.vinst.vlds(v0, xa[i * 64:i * 64 + 64])
                        T.vinst.vlds(v1, xb[i * 64:i * 64 + 64])
                    else:
                        T.vinst.vlds(h0, xa[i * 64:i * 64 + 64], catalog_mode='UNPK_B16')
                        T.vinst.vlds(h1, xb[i * 64:i * 64 + 64], catalog_mode='UNPK_B16')
                        if DTYPE_KIND == 1:
                            T.vinst.vcvt_f16_to_f32(v0, h0, p)
                            T.vinst.vcvt_f16_to_f32(v1, h1, p)
                        else:
                            T.vinst.vcvt_bf16_to_f32(v0, h0, p)
                            T.vinst.vcvt_bf16_to_f32(v1, h1, p)
                    T.vinst.vadd(v0, v0, v1, p)
                    if DTYPE_KIND == 0:
                        T.vinst.vsts(xo[i * 64:i * 64 + 64], v0, p)
                    else:
                        if DTYPE_KIND == 1:
                            T.vinst.vcvt_f32_to_f16(h1, v0, p)
                        else:
                            T.vinst.vcvt_f32_to_bf16(h1, v0, p, round_mode="RINT")
                        T.vinst.vsts(xo[i * 64:i * 64 + 64], h1, p, catalog_mode="PK_B32")
                    T.vinst.vsts(xf[i * 64:i * 64 + 64], v0, p)
            T.copy(xo_rows[0:rows, 0:COL], x_out[offset:offset + rows, 0:COL])
            row_count = T.scalar(rows)
            with T.vf(vf_id="SquareReduce_Rstd", has_barrier=True):
                T.vinst.pset_b32(allp, pattern="PAT_ALL")
                T.vinst.pset_b32(onep, pattern="PAT_VL1")
                if COL <= 64:
                    reduce_n = T.scalar(COL)
                    T.vinst.plt((p, reduce_n), reduce_n, form="b32")
                    for row in T.serial(rows):
                        T.vinst.vlds(v0, xf[row * NUM_COL_ALIGN:row * NUM_COL_ALIGN + 64])
                        T.vinst.vmul(v0, v0, v0, p)
                        T.vinst.vcadd(v0, v0, p)
                        T.vinst.vsts(sums[row:row + 1], v0, onep, catalog_mode="ONEPT_B32")
                elif COL <= 128:
                    tail_n = T.scalar(COL - 64)
                    T.vinst.plt((tailp, tail_n), tail_n, form="b32")
                    for row in T.serial(rows):
                        T.vinst.vlds(v0, xf[row * NUM_COL_ALIGN:row * NUM_COL_ALIGN + 64])
                        T.vinst.vlds(fold_view, xf[row * NUM_COL_ALIGN + 64:row * NUM_COL_ALIGN + 64 + 64])
                        T.vinst.vmul(v0, v0, v0, allp)
                        T.vinst.vmul(fold_view, fold_view, fold_view, tailp)
                        T.vinst.vshls(fold_view, fold_view, shift=0, predicate=tailp, form="b32")
                        T.vinst.vadd(v0, v0, fold_view, allp)
                        T.vinst.vcadd(v0, v0, allp)
                        T.vinst.vsts(sums[row:row + 1], v0, onep, catalog_mode="ONEPT_B32")
                else:
                    for row in T.serial(rows):
                        for i in T.serial((COL - FOLD_POINT) // 64):
                            T.vinst.vlds(v0, xf[row * NUM_COL_ALIGN + i * 64:row * NUM_COL_ALIGN + i * 64 + 64])
                            T.vinst.vlds(v1, xf[row * NUM_COL_ALIGN + FOLD_POINT + i * 64:row * NUM_COL_ALIGN + FOLD_POINT + i * 64 + 64])
                            T.vinst.vmul(v0, v0, v0, allp)
                            T.vinst.vmul(v1, v1, v1, allp)
                            T.vinst.vadd(v0, v0, v1, allp)
                            T.vinst.vcadd(v0, v0, allp)
                            T.vinst.vsts(partial[row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + i:row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + i + 1], v0, onep, catalog_mode="ONEPT_B32")
                        # Fold a partial tail, then reduce remaining main vectors.
                        if (COL - FOLD_POINT) % 64 != 0:
                            tail_n = T.scalar((COL - FOLD_POINT) % 64)
                            T.vinst.plt((tailp, tail_n), tail_n, form="b32")
                            T.vinst.vlds(v0, xf[row * NUM_COL_ALIGN + (COL - FOLD_POINT) // 64 * 64:row * NUM_COL_ALIGN + (COL - FOLD_POINT) // 64 * 64 + 64])
                            T.vinst.vlds(fold_view, xf[row * NUM_COL_ALIGN + FOLD_POINT + (COL - FOLD_POINT) // 64 * 64:row * NUM_COL_ALIGN + FOLD_POINT + (COL - FOLD_POINT) // 64 * 64 + 64])
                            T.vinst.vmul(v0, v0, v0, allp)
                            T.vinst.vmul(fold_view, fold_view, fold_view, tailp)
                            T.vinst.vshls(fold_view, fold_view, shift=0, predicate=tailp, form="b32")
                            T.vinst.vadd(v0, v0, fold_view, allp)
                            T.vinst.vcadd(v0, v0, allp)
                            T.vinst.vsts(partial[row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + ((COL - FOLD_POINT) // 64):row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + ((COL - FOLD_POINT) // 64) + 1], v0, onep, catalog_mode="ONEPT_B32")
                        for i in T.serial(T.ceildiv(FOLD_POINT, 64) - T.ceildiv(COL - FOLD_POINT, 64)):
                            T.vinst.vlds(v0, xf[row * NUM_COL_ALIGN + (i + T.ceildiv(COL - FOLD_POINT, 64)) * 64:row * NUM_COL_ALIGN + (i + T.ceildiv(COL - FOLD_POINT, 64)) * 64 + 64])
                            T.vinst.vmul(v0, v0, v0, allp)
                            T.vinst.vcadd(v0, v0, allp)
                            T.vinst.vsts(partial[row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + i + T.ceildiv(COL - FOLD_POINT, 64):row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + i + T.ceildiv(COL - FOLD_POINT, 64) + 1], v0, onep, catalog_mode="ONEPT_B32")
                    T.membar("VST_VLD")
                    final_n = T.scalar(FOLD_POINT // 64 if COL <= 8192 else FOLD_POINT // 64 - 64)
                    T.vinst.plt((tailp, final_n), final_n, form="b32")
                    for row in T.serial(rows):
                        T.vinst.vlds(v0, partial[row * (T.ceildiv(FOLD_POINT // 64, 8) * 8):row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + 64])
                        if COL > 8192:
                            T.vinst.vlds(fold_view, partial[row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + 64:row * (T.ceildiv(FOLD_POINT // 64, 8) * 8) + 64 + 64])
                            T.vinst.vshls(fold_view, fold_view, shift=0, predicate=tailp, form="b32")
                            T.vinst.vadd(v0, v0, fold_view, allp)
                            T.vinst.vcadd(v0, v0, allp)
                        else:
                            T.vinst.vcadd(v0, v0, tailp)
                        T.vinst.vsts(sums[row:row + 1], v0, onep, catalog_mode="ONEPT_B32")
                T.membar("VST_VLD")
                for i in T.serial(T.ceildiv(rows, 64)):
                    T.vinst.vlds(v0, sums[i * 64:i * 64 + 64])
                    T.vinst.plt((p, row_count), row_count, form="b32")
                    T.vinst.vdup(v3, scalar=1.0, predicate=p)
                    T.vinst.vdup(v5, scalar=1.5, predicate=p)
                    T.vinst.vdup(v4, scalar=0.5, predicate=p)
                    T.vinst.vdup(v2, scalar=0.0, predicate=p)
                    T.vinst.vdup(v1, infinity, p)
                    T.vinst.vmuls(v0, v0, scalar=1.0 / COL, predicate=p)
                    T.vinst.vadds(v0, v0, scalar=EPSILON, predicate=p)
                    T.vinst.vmaxs(v0, v0, scalar=-99.99, predicate=p)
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
                    T.vinst.vsts(rs[i * 64:i * 64 + 64], v0, p)
            T.copy(rs[0:rows], rstd[offset:offset + rows, 0:1])
            with T.vf(vf_id="CalculateY", has_barrier=True):
                for pair in T.serial(rows // 2):
                    T.vinst.vlds(v0, rs[pair * 2:pair * 2 + 1], catalog_mode='BRC_B32')
                    T.vinst.vlds(v1, rs[pair * 2 + 1:pair * 2 + 1 + 1], catalog_mode='BRC_B32')
                    count_y = T.scalar(COL)
                    for i in T.serial(T.ceildiv(COL, 64)):
                        T.vinst.vlds(v2, xf[pair * 2 * NUM_COL_ALIGN + i * 64:pair * 2 * NUM_COL_ALIGN + i * 64 + 64])
                        if GAMMA_KIND == 0:
                            T.vinst.vlds(v4, gl[i * 64:i * 64 + 64])
                        else:
                            T.vinst.vlds(gh, gl[i * 64:i * 64 + 64], catalog_mode='UNPK_B16')
                        T.vinst.vlds(v3, xf[(pair * 2 + 1) * NUM_COL_ALIGN + i * 64:(pair * 2 + 1) * NUM_COL_ALIGN + i * 64 + 64])
                        T.vinst.plt((p, count_y), count_y, form="b32")
                        T.vinst.vmul(v2, v2, v0, p)
                        if GAMMA_KIND == 1:
                            T.vinst.vcvt_f16_to_f32(v4, gh, p)
                        elif GAMMA_KIND == 2:
                            T.vinst.vcvt_bf16_to_f32(v4, gh, p)
                        T.vinst.vmul(v3, v3, v1, p)
                        T.vinst.vmul(v2, v2, v4, p)
                        T.vinst.vmul(v3, v3, v4, p)
                        if DTYPE_KIND == 1:
                            T.vinst.vcvt_f32_to_f16(h0, v2, p)
                        elif DTYPE_KIND == 2:
                            T.vinst.vcvt_f32_to_bf16(h0, v2, p, round_mode="RINT")
                        if DTYPE_KIND == 0:
                            T.vinst.vsts(yo[pair * 2 * NUM_COL_ALIGN + i * 64:pair * 2 * NUM_COL_ALIGN + i * 64 + 64], v2, p)
                        else:
                            T.vinst.vsts(yo[pair * 2 * NUM_COL_ALIGN + i * 64:pair * 2 * NUM_COL_ALIGN + i * 64 + 64], h0, p, catalog_mode='PK_B32')
                        if DTYPE_KIND == 1:
                            T.vinst.vcvt_f32_to_f16(h1, v3, p)
                        elif DTYPE_KIND == 2:
                            T.vinst.vcvt_f32_to_bf16(h1, v3, p, round_mode="RINT")
                        if DTYPE_KIND == 0:
                            T.vinst.vsts(yo[(pair * 2 + 1) * NUM_COL_ALIGN + i * 64:(pair * 2 + 1) * NUM_COL_ALIGN + i * 64 + 64], v3, p)
                        else:
                            T.vinst.vsts(yo[(pair * 2 + 1) * NUM_COL_ALIGN + i * 64:(pair * 2 + 1) * NUM_COL_ALIGN + i * 64 + 64], h1, p, catalog_mode='PK_B32')
                for last in T.serial(rows % 2):
                    last_count = T.scalar(COL)
                    T.vinst.vlds(v0, rs[rows - 1:rows - 1 + 1], catalog_mode='BRC_B32')
                    for i in T.serial(T.ceildiv(COL, 64)):
                        T.vinst.vlds(v1, xf[(rows - 1) * NUM_COL_ALIGN + i * 64:(rows - 1) * NUM_COL_ALIGN + i * 64 + 64])
                        if GAMMA_KIND == 0:
                            T.vinst.vlds(v2, gl[i * 64:i * 64 + 64])
                        else:
                            T.vinst.vlds(gh, gl[i * 64:i * 64 + 64], catalog_mode='UNPK_B16')
                        T.vinst.plt((p, last_count), last_count, form="b32")
                        T.vinst.vmul(v1, v1, v0, p)
                        if GAMMA_KIND == 1:
                            T.vinst.vcvt_f16_to_f32(v2, gh, p)
                        elif GAMMA_KIND == 2:
                            T.vinst.vcvt_bf16_to_f32(v2, gh, p)
                        T.vinst.vmul(v1, v1, v2, p)
                        if DTYPE_KIND == 1:
                            T.vinst.vcvt_f32_to_f16(h0, v1, p)
                        elif DTYPE_KIND == 2:
                            T.vinst.vcvt_f32_to_bf16(h0, v1, p, round_mode="RINT")
                        if DTYPE_KIND == 0:
                            T.vinst.vsts(yo[(rows - 1) * NUM_COL_ALIGN + i * 64:(rows - 1) * NUM_COL_ALIGN + i * 64 + 64], v1, p)
                        else:
                            T.vinst.vsts(yo[(rows - 1) * NUM_COL_ALIGN + i * 64:(rows - 1) * NUM_COL_ALIGN + i * 64 + 64], h0, p, catalog_mode='PK_B32')
            T.copy(yo_rows[0:rows, 0:COL], y[offset:offset + rows, 0:COL])


# CANN 9.1 FP16 NORMAL path: XAdd / SquareReduce+Rstd / Y.
#
# The three VF boundaries and Newton-Raphson sequence follow the compiled kernel.
# The wrapper selects this path for FP16 input/gamma and 4096/8192 columns;
@T.prim_func
def addrmsnorm_normal_fp16(
    x1: T.Tensor((ROW, COL), dtype_x),
    x2: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_x),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
    x_out: T.Tensor((ROW, COL), dtype_x),
):
    with T.task("addrmsnorm_normal_compiled", grid=(NUM_CORES,), core_type="AIV") as core:
        start = core * BLOCK_FACTOR
        core_rows = T.min(BLOCK_FACTOR, ROW - start)
        xa = T.alloc.ub((ROW_FACTOR * COL,), "float16")
        xb = T.alloc.ub((ROW_FACTOR * COL,), "float16")
        xf = T.alloc.ub((ROW_FACTOR * COL,), "float32")
        xo = T.alloc.ub((ROW_FACTOR * COL,), "float16")
        yo = T.alloc.ub((ROW_FACTOR * COL,), "float16")
        gl = T.alloc.ub((COL,), "float16")
        partial = T.alloc.ub((ROW_FACTOR * (COL // 128),), "float32")
        sums = T.alloc.ub((64,), "float32")
        rs = T.alloc.ub((64,), "float32")
        p = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        allp = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        onep = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        infinity = T.scalar(1e999, dtype="float32")
        cmp = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        h0 = T.alloc.reg((128,), "float16")
        h1 = T.alloc.reg((128,), "float16")
        v0 = T.alloc.reg((64,), "float32")
        v1 = T.alloc.reg((64,), "float32")
        v2 = T.alloc.reg((64,), "float32")
        v3 = T.alloc.reg((64,), "float32")
        v4 = T.alloc.reg((64,), "float32")
        v5 = T.alloc.reg((64,), "float32")
        v6 = T.alloc.reg((64,), "float32")
        v7 = T.alloc.reg((64,), "float32")
        v8 = T.alloc.reg((64,), "float32")
        T.copy(gamma[0:COL], gl[0:COL])
        for batch in T.serial(T.ceildiv(core_rows, ROW_FACTOR)):
            rows = T.min(ROW_FACTOR, core_rows - batch * ROW_FACTOR)
            offset = start + batch * ROW_FACTOR
            T.copy(x1[offset:offset + rows, 0:COL], xa[0:rows * COL])
            T.copy(x2[offset:offset + rows, 0:COL], xb[0:rows * COL])
            count = T.scalar(rows * COL)
            with T.vf(vf_id="CalculateXAdd", has_barrier=True):
                for i in T.serial(T.ceildiv(rows * COL, 64)):
                    T.vinst.vlds(h0, xa[i * 64:i * 64 + 64], catalog_mode="UNPK_B16")
                    T.vinst.vlds(h1, xb[i * 64:i * 64 + 64], catalog_mode="UNPK_B16")
                    T.vinst.plt((p, count), count, form="b32")
                    T.vinst.vcvt_f16_to_f32(v0, h0, p)
                    T.vinst.vcvt_f16_to_f32(v1, h1, p)
                    T.vinst.vadd(v0, v0, v1, p)
                    T.vinst.vcvt_f32_to_f16(h1, v0, p)
                    T.vinst.vsts(xo[i * 64:i * 64 + 64], h1, p, catalog_mode="PK_B32")
                    T.vinst.vsts(xf[i * 64:i * 64 + 64], v0, p)
            T.copy(xo[0:rows * COL], x_out[offset:offset + rows, 0:COL])
            reduce_count = T.scalar(COL // 128)
            row_count = T.scalar(rows)
            with T.vf(vf_id="SquareReduce_Rstd", has_barrier=True):
                T.vinst.pset_b32(allp, pattern="PAT_ALL")
                T.vinst.pset_b32(onep, pattern="PAT_VL1")
                for row in T.serial(rows):
                    for i in T.serial(COL // 128):
                        T.vinst.vlds(v0, xf[row * COL + i * 64:row * COL + i * 64 + 64])
                        T.vinst.vlds(v1, xf[row * COL + COL // 2 + i * 64:row * COL + COL // 2 + i * 64 + 64])
                        T.vinst.vmul(v0, v0, v0, allp)
                        T.vinst.vmul(v1, v1, v1, allp)
                        T.vinst.vadd(v0, v0, v1, allp)
                        T.vinst.vcadd(v0, v0, allp)
                        T.vinst.vsts(partial[row * (COL // 128) + i:row * (COL // 128) + i + 1], v0, onep, catalog_mode="ONEPT_B32")
                T.membar("VST_VLD")
                T.vinst.plt((allp, reduce_count), reduce_count, form="b32")
                for row in T.serial(rows):
                    T.vinst.vlds(v0, partial[row * (COL // 128):row * (COL // 128) + COL // 128])
                    T.vinst.vcadd(v0, v0, allp)
                    T.vinst.vsts(sums[row:row + 1], v0, onep, catalog_mode="ONEPT_B32")
                T.membar("VST_VLD")
                for i in T.serial(T.ceildiv(rows, 64)):
                    T.vinst.vlds(v0, sums[i * 64:i * 64 + 64])
                    T.vinst.plt((p, row_count), row_count, form="b32")
                    T.vinst.vdup(v3, scalar=1.0, predicate=p)
                    T.vinst.vdup(v5, scalar=1.5, predicate=p)
                    T.vinst.vdup(v4, scalar=0.5, predicate=p)
                    T.vinst.vdup(v2, scalar=0.0, predicate=p)
                    T.vinst.vdup(v1, infinity, p)
                    T.vinst.vmuls(v0, v0, scalar=1.0 / COL, predicate=p)
                    T.vinst.vadds(v0, v0, scalar=EPSILON, predicate=p)
                    T.vinst.vmaxs(v0, v0, scalar=-99.99, predicate=p)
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
                    T.vinst.vsts(rs[i * 64:i * 64 + 64], v0, p)
            T.copy(rs[0:rows], rstd[offset:offset + rows, 0:1])
            with T.vf(vf_id="CalculateY", has_barrier=True):
                for pair in T.serial(rows // 2):
                    T.vinst.vlds(v0, rs[pair * 2:pair * 2 + 1], catalog_mode="BRC_B32")
                    T.vinst.vlds(v1, rs[pair * 2 + 1:pair * 2 + 1 + 1], catalog_mode="BRC_B32")
                    count_y = T.scalar(COL)
                    for i in T.serial(COL // 64):
                        T.vinst.vlds(v2, xf[pair * 2 * COL + i * 64:pair * 2 * COL + i * 64 + 64])
                        T.vinst.vlds(h0, gl[i * 64:i * 64 + 64], catalog_mode="UNPK_B16")
                        T.vinst.vlds(v3, xf[(pair * 2 + 1) * COL + i * 64:(pair * 2 + 1) * COL + i * 64 + 64])
                        T.vinst.plt((p, count_y), count_y, form="b32")
                        T.vinst.vmul(v2, v2, v0, p)
                        T.vinst.vcvt_f16_to_f32(v4, h0, p)
                        T.vinst.vmul(v3, v3, v1, p)
                        T.vinst.vmul(v2, v2, v4, p)
                        T.vinst.vmul(v3, v3, v4, p)
                        T.vinst.vcvt_f32_to_f16(h0, v2, p)
                        T.vinst.vsts(yo[pair * 2 * COL + i * 64:pair * 2 * COL + i * 64 + 64], h0, p, catalog_mode="PK_B32")
                        T.vinst.vcvt_f32_to_f16(h1, v3, p)
                        T.vinst.vsts(yo[(pair * 2 + 1) * COL + i * 64:(pair * 2 + 1) * COL + i * 64 + 64], h1, p, catalog_mode="PK_B32")
                for last in T.serial(rows % 2):
                    last_count = T.scalar(COL)
                    T.vinst.vlds(v0, rs[rows - 1:rows], catalog_mode="BRC_B32")
                    for i in T.serial(COL // 64):
                        T.vinst.vlds(v1, xf[(rows - 1) * COL + i * 64:(rows - 1) * COL + i * 64 + 64])
                        T.vinst.vlds(h0, gl[i * 64:i * 64 + 64], catalog_mode="UNPK_B16")
                        T.vinst.plt((p, last_count), last_count, form="b32")
                        T.vinst.vmul(v1, v1, v0, p)
                        T.vinst.vcvt_f16_to_f32(v2, h0, p)
                        T.vinst.vmul(v1, v1, v2, p)
                        T.vinst.vcvt_f32_to_f16(h0, v1, p)
                        T.vinst.vsts(yo[(rows - 1) * COL + i * 64:(rows - 1) * COL + i * 64 + 64], h0, p, catalog_mode="PK_B32")
            T.copy(yo[0:rows * COL], y[offset:offset + rows, 0:COL])
