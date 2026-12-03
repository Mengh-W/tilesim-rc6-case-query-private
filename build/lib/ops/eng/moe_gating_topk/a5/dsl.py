# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""A5/Arch35 MoeGatingTopK DSL with source-stage VF segments."""

from __future__ import annotations

from core.frontend.dsl import T


(
    ROW,
    EXPERT,
    K,
    K_ALIGN,
    EXPERT_ALIGN,
    NUM_CORES,
    PER_CORE_ROWS,
    K_GROUP,
    GROUP_COUNT,
    PER_GROUP_EXPERT,
    PER_GROUP_EXPERT_ALIGN,
    GROUP_SELECT_MODE,
    NORM_TYPE,
    NEED_NORM,
    BIAS_FLAG,
    OUT_FLAG,
    HASH_FLAG,
    HASH_TABLE_ROWS,
    DTYPE_KIND,
    TID_DTYPE_KIND,
    VMS_COUNT,
    SMALL_K,
    ROUTED_SCALING_FACTOR,
    EPSILON,
    VFSIM_OUT_DIR,
) = T.define_symbol(25)
dtype_x, dtype_bias, dtype_input_ids, dtype_tid2eid, dtype_y, dtype_idx, dtype_out = T.define_symbol(7)

VL_FP32 = 64


# pyright: reportInvalidTypeForm=false
@T.prim_func
def moe_gating_topk_a5(
    x: T.Tensor((ROW, EXPERT), dtype_x),
    bias: T.Tensor((EXPERT,), dtype_bias),
    inputIds: T.Tensor((ROW,), dtype_input_ids),
    tid2eid: T.Tensor((HASH_TABLE_ROWS, K), dtype_tid2eid),
    y: T.Tensor((ROW, K), dtype_y),
    expertIdx: T.Tensor((ROW, K), dtype_idx),
    out: T.Tensor((ROW, EXPERT), dtype_out),
):
    with T.task("moe_gating_topk", grid=(NUM_CORES,), core_type="AIV") as core_id:
        rowStart = core_id * PER_CORE_ROWS
        rowEnd = T.min(rowStart + PER_CORE_ROWS, ROW)
        coreRows = rowEnd - rowStart

        xLocal = T.alloc.ub((EXPERT_ALIGN,), dtype_x)
        biasLocal = T.alloc.ub((EXPERT_ALIGN,), dtype_bias)
        normLocal = T.alloc.ub((EXPERT_ALIGN,), "float32")
        fp32Native = T.alloc.ub((EXPERT_ALIGN,), "float32")
        scoreLocal = T.alloc.ub((EXPERT_ALIGN,), "float32")
        indexLocal = T.alloc.ub((EXPERT_ALIGN,), "int32")
        sortedScoreLocal = T.alloc.ub((EXPERT_ALIGN,), "float32")
        sortedIndexLocal = T.alloc.ub((EXPERT_ALIGN,), "int32")
        groupScoreLocal = T.alloc.ub((T.ceildiv(GROUP_COUNT, 32) * 32,), "float32")
        selectedScoreLocal = T.alloc.ub((K_ALIGN,), "float32")
        selectedIndexLocal = T.alloc.ub((K_ALIGN,), "int32")
        yLocal = T.alloc.ub((K_ALIGN,), dtype_y)
        expertIdxLocal = T.alloc.ub((K_ALIGN,), dtype_idx)
        inputIdLocal = T.alloc.ub((1,), dtype_input_ids)
        hashIdsLocal = T.alloc.ub((1, K_ALIGN), dtype_tid2eid)

        xInputReg = T.alloc.reg((VL_FP32,), "float32")
        xReg = T.alloc.reg((VL_FP32,), "float32")
        biasInputReg = T.alloc.reg((VL_FP32,), "float32")
        biasReg = T.alloc.reg((VL_FP32,), "float32")
        normReg = T.alloc.reg((VL_FP32,), "float32")
        scoreReg = T.alloc.reg((VL_FP32,), "float32")
        maxReg = T.alloc.reg((VL_FP32,), "float32")
        tempReg = T.alloc.reg((VL_FP32,), "float32")
        sumReg = T.alloc.reg((VL_FP32,), "float32")
        oneReg = T.alloc.reg((VL_FP32,), "float32")
        idxReg = T.alloc.reg((VL_FP32,), "int32")
        hashIdxReg = T.alloc.reg((VL_FP32,), "int32")
        yReg = T.alloc.reg((VL_FP32,), "float32")
        yHalfReg = T.alloc.reg((128,), "float16")
        yBf16Reg = T.alloc.reg((128,), "bfloat16")
        hashIdx64Reg = T.alloc.reg((32,), "int64")
        nativeInput = T.alloc.reg((128,), dtype_x)
        nativeBias = T.alloc.reg((128,), dtype_bias)
        padScalar = T.scalar(-1e999, dtype="float32")
        padReg = T.alloc.reg((64,), "float32")
        discardedScore = T.alloc.reg((64,), "float32")
        discardedIndex = T.alloc.reg((64,), "int32")
        groupIndices = T.alloc.ub((T.ceildiv(K_GROUP, 32) * 32,), "int32")
        sortedPairs = T.alloc.ub((EXPERT_ALIGN * 2,), "float32")
        sortedGroups = T.alloc.ub((T.ceildiv(GROUP_COUNT, 32) * 64,), "int32")
        nativeAll = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        nativeOne = T.alloc.reg((64,), "bool", storage="PredicateRegister")
        genericTmp = T.alloc.ub((128,), "float32")
        genericZero = T.scalar(0, dtype="uint32")
        nativeMask = T.alloc.reg((64,), "bool", storage="PredicateRegister")

        if BIAS_FLAG == 1:
            for group in T.serial(GROUP_COUNT):
                T.copy(bias[group * PER_GROUP_EXPERT:(group + 1) * PER_GROUP_EXPERT], biasLocal[group * PER_GROUP_EXPERT_ALIGN:group * PER_GROUP_EXPERT_ALIGN + PER_GROUP_EXPERT])

        for rowLoop in T.serial(coreRows):
            row = rowStart + rowLoop
            for group in T.serial(GROUP_COUNT):
                T.copy(x[row:row + 1, group * PER_GROUP_EXPERT:(group + 1) * PER_GROUP_EXPERT], xLocal[group * PER_GROUP_EXPERT_ALIGN:group * PER_GROUP_EXPERT_ALIGN + PER_GROUP_EXPERT])
            expertLoops = T.ceildiv(EXPERT_ALIGN, VL_FP32)

            if NORM_TYPE == 0:
                if DTYPE_KIND == 1 and EXPERT == 2048 and BIAS_FLAG == 0:
                    h = T.alloc.reg((128,), "float16")
                    p = T.alloc.reg((64,), "bool", storage="PredicateRegister")
                    onep = T.alloc.reg((64,), "bool", storage="PredicateRegister")
                    negative_inf = T.scalar(-1e999, dtype="float32")
                    zero_s = T.scalar(0, dtype="uint32")
                    tmp = T.alloc.ub((128,), "float32")
                    fp32Local = T.alloc.ub((EXPERT_ALIGN,), "float32")
                    cast_count = T.scalar(EXPERT)
                    with T.vf(vf_id="CastInput", has_barrier=True):
                        for i in T.serial(T.ceildiv(EXPERT, 64)):
                            T.vinst.vlds(h, xLocal[i * 64:i * 64 + 64], catalog_mode="UNPK_B16")
                            T.vinst.plt((p, cast_count), cast_count, form="b32")
                            T.vinst.vcvt_f16_to_f32(xReg, h, p)
                            T.vinst.vsts(fp32Local[i * 64:i * 64 + 64], xReg, p)
                    with T.vf(vf_id="SoftMaxGenericND", has_barrier=True):
                        T.vinst.pset_b32(p, pattern="PAT_ALL")
                        T.vinst.pset_b32(onep, pattern="PAT_VL1")
                        T.vinst.vbr(oneReg, negative_inf, form="b32")
                        T.vinst.vmov(maxReg, oneReg)
                        for i in T.serial(EXPERT // 64):
                            T.vinst.vlds(xReg, fp32Local[i * 64:i * 64 + 64])
                            T.vinst.vmax(maxReg, maxReg, xReg, p)
                        T.vinst.vcmax(maxReg, maxReg, p)
                        T.vinst.vsts(tmp[0:1], maxReg, onep, catalog_mode="ONEPT_B32")
                        T.vinst.vbr(oneReg, zero_s, form="b32")
                        T.membar("VST_VLD")
                        T.vinst.vlds(maxReg, tmp[0:1], catalog_mode="BRC_B32")
                        T.vinst.vmov(sumReg, oneReg)
                        for i in T.serial(EXPERT // 64):
                            T.vinst.vlds(xReg, fp32Local[i * 64:i * 64 + 64])
                            T.vinst.vexpdif(xReg, xReg, maxReg, p)
                            T.vinst.vsts(fp32Local[i * 64:i * 64 + 64], xReg, p)
                            T.vinst.vadd(sumReg, sumReg, xReg, p)
                        T.vinst.vcadd(sumReg, sumReg, p)
                        T.vinst.vsts(tmp[64:65], sumReg, onep, catalog_mode="ONEPT_B32")
                        T.membar("VST_VLD")
                        T.vinst.vlds(sumReg, tmp[64:65], catalog_mode="BRC_B32")
                        for i in T.serial(EXPERT // 64):
                            T.vinst.vlds(xReg, fp32Local[i * 64:i * 64 + 64])
                            T.vinst.vdiv(xReg, xReg, sumReg, p)
                            T.vinst.vsts(normLocal[i * 64:i * 64 + 64], xReg, p)
                    score_count = T.scalar(EXPERT)
                    with T.vf(vf_id="SoftMaxWithoutBias", has_barrier=True):
                        for i in T.serial(EXPERT // 64):
                            index_base = T.scalar(i * 64, dtype="int32")
                            T.vinst.vlds(xReg, normLocal[i * 64:i * 64 + 64])
                            T.vinst.plt((p, score_count), score_count, form="b32")
                            T.vinst.vci(idxReg, index_base, form="int32")
                            T.vinst.vsts(scoreLocal[i * 64:i * 64 + 64], xReg, p)
                            T.vinst.vsts(indexLocal[i * 64:i * 64 + 64], idxReg, p)
                        T.membar("VST_VST")
                        T.vinst.vbr(xReg, negative_inf, form="b32")
                        T.vinst.vstui(scoreLocal, xReg, form="fp32", count=0, align_state_id="pad", align_state_operation="append")
                        T.vinst.vstai(scoreLocal, form="fp32", align_state_id="pad", align_state_operation="consume")
                else:
                    if DTYPE_KIND != 0:
                        generic_cast_count = T.scalar(EXPERT_ALIGN)
                        with T.vf(vf_id="CastInput", has_barrier=True):
                            for i in T.serial(expertLoops):
                                T.vinst.vlds(nativeInput, xLocal[i * 64:i * 64 + 64], catalog_mode="UNPK_B16")
                                T.vinst.plt((nativeMask, generic_cast_count), generic_cast_count, form="b32")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(xInputReg, nativeInput, predicate=nativeMask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(xInputReg, nativeInput, predicate=nativeMask)
                                T.vinst.vsts(fp32Native[i * 64:i * 64 + 64], xInputReg, nativeMask)
                    if PER_GROUP_EXPERT_ALIGN != PER_GROUP_EXPERT:
                        with T.vf(vf_id="PadSoftMaxInput", has_barrier=True):
                            T.vinst.vbr(padReg, padScalar, form="b32")
                            for group in T.serial(GROUP_COUNT):
                                padding_count = T.scalar(PER_GROUP_EXPERT_ALIGN - PER_GROUP_EXPERT)
                                T.vinst.plt((nativeMask, padding_count), padding_count, form="b32")
                                if DTYPE_KIND == 0:
                                    T.vinst.vsts(xLocal[group * PER_GROUP_EXPERT_ALIGN + PER_GROUP_EXPERT:group * PER_GROUP_EXPERT_ALIGN + PER_GROUP_EXPERT + 64], padReg, nativeMask)
                                else:
                                    T.vinst.vsts(fp32Native[group * PER_GROUP_EXPERT_ALIGN + PER_GROUP_EXPERT:group * PER_GROUP_EXPERT_ALIGN + PER_GROUP_EXPERT + 64], padReg, nativeMask)
                    with T.vf(
                        vf_id="SoftMaxGenericND",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        if EXPERT_ALIGN % 64 == 0:
                            T.vinst.pset_b32(nativeAll, pattern="PAT_ALL")
                            T.vinst.pset_b32(nativeOne, pattern="PAT_VL1")
                            T.vinst.vbr(oneReg, padScalar, form="b32")
                            T.vinst.vmov(maxReg, oneReg)
                            for i in T.serial(EXPERT_ALIGN // 64):
                                if DTYPE_KIND == 0:
                                    T.vinst.vlds(xReg, xLocal[i * 64:i * 64 + 64])
                                else:
                                    T.vinst.vlds(xReg, fp32Native[i * 64:i * 64 + 64])
                                T.vinst.vmax(maxReg, maxReg, xReg, nativeAll)
                            T.vinst.vcmax(maxReg, maxReg, nativeAll)
                            T.vinst.vsts(genericTmp[0:1], maxReg, nativeOne, catalog_mode="ONEPT_B32")
                            T.vinst.vbr(oneReg, genericZero, form="b32")
                            T.membar("VST_VLD")
                            T.vinst.vlds(maxReg, genericTmp[0:1], catalog_mode="BRC_B32")
                            T.vinst.vmov(sumReg, oneReg)
                            for i in T.serial(EXPERT_ALIGN // 64):
                                if DTYPE_KIND == 0:
                                    T.vinst.vlds(xReg, xLocal[i * 64:i * 64 + 64])
                                else:
                                    T.vinst.vlds(xReg, fp32Native[i * 64:i * 64 + 64])
                                T.vinst.vexpdif(xReg, xReg, maxReg, nativeAll)
                                if DTYPE_KIND == 0:
                                    T.vinst.vsts(xLocal[i * 64:i * 64 + 64], xReg, nativeAll)
                                else:
                                    T.vinst.vsts(fp32Native[i * 64:i * 64 + 64], xReg, nativeAll)
                                T.vinst.vadd(sumReg, sumReg, xReg, nativeAll)
                            T.vinst.vcadd(sumReg, sumReg, nativeAll)
                            T.vinst.vsts(genericTmp[64:65], sumReg, nativeOne, catalog_mode="ONEPT_B32")
                            T.membar("VST_VLD")
                            T.vinst.vlds(sumReg, genericTmp[64:65], catalog_mode="BRC_B32")
                            for i in T.serial(EXPERT_ALIGN // 64):
                                if DTYPE_KIND == 0:
                                    T.vinst.vlds(xReg, xLocal[i * 64:i * 64 + 64])
                                else:
                                    T.vinst.vlds(xReg, fp32Native[i * 64:i * 64 + 64])
                                T.vinst.vdiv(xReg, xReg, sumReg, nativeAll)
                                T.vinst.vsts(normLocal[i * 64:i * 64 + 64], xReg, nativeAll)
                        else:
                            T.vinst.pset_b32(nativeAll, pattern="PAT_ALL")
                            T.vinst.vbr(maxReg, padScalar, form="b32")
                            T.vinst.vdup(sumReg, scalar=0.0, predicate=nativeAll)
                            for _expertLoop in T.serial(expertLoops):
                                chunk_count_0 = T.scalar(T.min(64, EXPERT_ALIGN - _expertLoop * 64), dtype="uint32")
                                T.vinst.plt((nativeMask, chunk_count_0), chunk_count_0, form="b32")
                                if DTYPE_KIND == 0:
                                    T.vinst.vlds(xInputReg, xLocal[_expertLoop * 64:_expertLoop * 64 + 64])
                                else:
                                    T.vinst.vlds(xInputReg, fp32Native[_expertLoop * 64:_expertLoop * 64 + 64])
                                T.vinst.vcmax(tempReg, xInputReg, predicate=nativeMask)
                                T.vinst.vmax(maxReg, maxReg, tempReg, predicate=nativeMask)
                            T.vinst.vdup(maxReg, maxReg, predicate=nativeAll)
                            for _expertLoop in T.serial(expertLoops):
                                chunk_count_1 = T.scalar(T.min(64, EXPERT_ALIGN - _expertLoop * 64), dtype="uint32")
                                T.vinst.plt((nativeMask, chunk_count_1), chunk_count_1, form="b32")
                                if DTYPE_KIND == 0:
                                    T.vinst.vlds(xInputReg, xLocal[_expertLoop * 64:_expertLoop * 64 + 64])
                                else:
                                    T.vinst.vlds(xInputReg, fp32Native[_expertLoop * 64:_expertLoop * 64 + 64])
                                T.vinst.vsub(tempReg, xInputReg, maxReg, predicate=nativeMask)
                                T.vinst.vexp(normReg, tempReg, predicate=nativeMask)
                                T.vinst.vcadd(tempReg, normReg, predicate=nativeMask)
                                T.vinst.vadd(sumReg, sumReg, tempReg, predicate=nativeMask)
                                T.vinst.vsts(normLocal[_expertLoop * 64:_expertLoop * 64 + 64], normReg, predicate=nativeMask)
                            T.membar("VST_VLD")
                            T.vinst.vdup(sumReg, sumReg, predicate=nativeAll)
                            for _expertLoop in T.serial(expertLoops):
                                chunk_count_2 = T.scalar(T.min(64, EXPERT_ALIGN - _expertLoop * 64), dtype="uint32")
                                T.vinst.plt((nativeMask, chunk_count_2), chunk_count_2, form="b32")
                                T.vinst.vlds(normReg, normLocal[_expertLoop * 64:_expertLoop * 64 + 64])
                                T.vinst.vdiv(normReg, normReg, sumReg, predicate=nativeMask)
                                T.vinst.vsts(normLocal[_expertLoop * 64:_expertLoop * 64 + 64], normReg, predicate=nativeMask)
                    with T.vf(vf_id="SoftMaxScore", has_barrier=True):
                        for _expertLoop in T.serial(expertLoops):
                            post_count = T.scalar(T.min(64, EXPERT_ALIGN - _expertLoop * 64), dtype="uint32")
                            T.vinst.plt((nativeMask, post_count), post_count, form="b32")
                            T.vinst.vlds(normReg, normLocal[_expertLoop * 64:_expertLoop * 64 + 64])
                            if BIAS_FLAG == 1:
                                if DTYPE_KIND == 0:
                                    T.vinst.vlds(biasReg, biasLocal[_expertLoop * 64:_expertLoop * 64 + 64])
                                else:
                                    T.vinst.vlds(nativeBias, biasLocal[_expertLoop * 64:_expertLoop * 64 + 64], catalog_mode="UNPK_B16")
                                    if DTYPE_KIND == 1:
                                        T.vinst.vcvt_f16_to_f32(biasReg, nativeBias, predicate=nativeMask)
                                    else:
                                        T.vinst.vcvt_bf16_to_f32(biasReg, nativeBias, predicate=nativeMask)
                                T.vinst.vadd(normReg, normReg, biasReg, predicate=nativeMask)
                            index_base = T.scalar(_expertLoop * VL_FP32, dtype="int32")
                            T.vinst.vci(idxReg, index_base, form="int32")
                            T.vinst.vsts(scoreLocal[_expertLoop * 64:_expertLoop * 64 + 64], normReg, predicate=nativeMask)
                            T.vinst.vsts(indexLocal[_expertLoop * 64:_expertLoop * 64 + 64], idxReg, predicate=nativeMask)
                        T.membar("VST_VST")
                        T.vinst.vbr(padReg, padScalar, form="b32")
                        for pad_group in T.serial(GROUP_COUNT):
                            T.vinst.vstui(scoreLocal[pad_group * PER_GROUP_EXPERT_ALIGN + PER_GROUP_EXPERT:pad_group * PER_GROUP_EXPERT_ALIGN + PER_GROUP_EXPERT + 64], padReg, count=PER_GROUP_EXPERT_ALIGN - PER_GROUP_EXPERT, form="fp32", align_state_id="pad_groups", align_state_operation="append")
                            T.vinst.vstai(scoreLocal, form="fp32", align_state_id="pad_groups", align_state_operation="consume")
            elif NORM_TYPE == 1:
                if BIAS_FLAG == 1:
                    with T.vf(
                        vf_id="ComputeWithSigmoid",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        T.vinst.pset_b32(nativeAll, pattern="PAT_ALL")
                        for _expertLoop in T.serial(expertLoops):
                            chunk_count_3 = T.scalar(T.min(64, EXPERT_ALIGN - _expertLoop * 64), dtype="uint32")
                            T.vinst.plt((nativeMask, chunk_count_3), chunk_count_3, form="b32")
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(xInputReg, xLocal[_expertLoop * 64:_expertLoop * 64 + 64])
                            else:
                                T.vinst.vlds(nativeInput, xLocal[_expertLoop * 64:_expertLoop * 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(xInputReg, nativeInput, predicate=nativeMask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(xInputReg, nativeInput, predicate=nativeMask)
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(biasInputReg, biasLocal[_expertLoop * 64:_expertLoop * 64 + 64])
                            else:
                                T.vinst.vlds(nativeBias, biasLocal[_expertLoop * 64:_expertLoop * 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(biasInputReg, nativeBias, predicate=nativeMask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(biasInputReg, nativeBias, predicate=nativeMask)
                            T.vinst.vmuls(xReg, xInputReg, scalar=1.0, predicate=nativeMask)
                            T.vinst.vmuls(tempReg, xReg, scalar=-1.0, predicate=nativeMask)
                            T.vinst.vexp(tempReg, tempReg, predicate=nativeMask)
                            T.vinst.vadds(tempReg, tempReg, scalar=1.0, predicate=nativeMask)
                            T.vinst.vmuls(oneReg, xReg, scalar=0.0, predicate=nativeMask)
                            T.vinst.vadds(oneReg, oneReg, scalar=1.0, predicate=nativeMask)
                            T.vinst.vdiv(normReg, oneReg, tempReg, predicate=nativeMask)
                            T.vinst.vadd(scoreReg, normReg, biasInputReg, predicate=nativeMask)
                            index_base = T.scalar(_expertLoop * VL_FP32, dtype="int32")
                            T.vinst.vci(idxReg, index_base, form="int32")
                            T.vinst.vsts(normLocal[_expertLoop * 64:_expertLoop * 64 + 64], normReg, predicate=nativeMask)
                            T.vinst.vsts(scoreLocal[_expertLoop * 64:_expertLoop * 64 + 64], scoreReg, predicate=nativeMask)
                            T.vinst.vsts(indexLocal[_expertLoop * 64:_expertLoop * 64 + 64], idxReg, predicate=nativeMask)
                        T.membar("VST_VST")
                        T.vinst.vbr(padReg, padScalar, form="b32")
                        for pad_group in T.serial(GROUP_COUNT):
                            T.vinst.vstui(scoreLocal[pad_group * PER_GROUP_EXPERT_ALIGN + PER_GROUP_EXPERT:pad_group * PER_GROUP_EXPERT_ALIGN + PER_GROUP_EXPERT + 64], padReg, count=PER_GROUP_EXPERT_ALIGN - PER_GROUP_EXPERT, form="fp32", align_state_id="pad_groups", align_state_operation="append")
                            T.vinst.vstai(scoreLocal, form="fp32", align_state_id="pad_groups", align_state_operation="consume")
                else:
                    with T.vf(
                        vf_id="ComputeWithSigmoid",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        T.vinst.pset_b32(nativeAll, pattern="PAT_ALL")
                        for _expertLoop in T.serial(expertLoops):
                            chunk_count_4 = T.scalar(T.min(64, EXPERT_ALIGN - _expertLoop * 64), dtype="uint32")
                            T.vinst.plt((nativeMask, chunk_count_4), chunk_count_4, form="b32")
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(xInputReg, xLocal[_expertLoop * 64:_expertLoop * 64 + 64])
                            else:
                                T.vinst.vlds(nativeInput, xLocal[_expertLoop * 64:_expertLoop * 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(xInputReg, nativeInput, predicate=nativeMask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(xInputReg, nativeInput, predicate=nativeMask)
                            T.vinst.vmuls(xReg, xInputReg, scalar=1.0, predicate=nativeMask)
                            T.vinst.vmuls(tempReg, xReg, scalar=-1.0, predicate=nativeMask)
                            T.vinst.vexp(tempReg, tempReg, predicate=nativeMask)
                            T.vinst.vadds(tempReg, tempReg, scalar=1.0, predicate=nativeMask)
                            T.vinst.vmuls(oneReg, xReg, scalar=0.0, predicate=nativeMask)
                            T.vinst.vadds(oneReg, oneReg, scalar=1.0, predicate=nativeMask)
                            T.vinst.vdiv(normReg, oneReg, tempReg, predicate=nativeMask)
                            T.vinst.vmuls(scoreReg, normReg, scalar=1.0, predicate=nativeMask)
                            index_base = T.scalar(_expertLoop * VL_FP32, dtype="int32")
                            T.vinst.vci(idxReg, index_base, form="int32")
                            T.vinst.vsts(normLocal[_expertLoop * 64:_expertLoop * 64 + 64], normReg, predicate=nativeMask)
                            T.vinst.vsts(scoreLocal[_expertLoop * 64:_expertLoop * 64 + 64], scoreReg, predicate=nativeMask)
                            T.vinst.vsts(indexLocal[_expertLoop * 64:_expertLoop * 64 + 64], idxReg, predicate=nativeMask)
                        T.membar("VST_VST")
                        T.vinst.vbr(padReg, padScalar, form="b32")
                        for pad_group in T.serial(GROUP_COUNT):
                            T.vinst.vstui(scoreLocal[pad_group * PER_GROUP_EXPERT_ALIGN + PER_GROUP_EXPERT:pad_group * PER_GROUP_EXPERT_ALIGN + PER_GROUP_EXPERT + 64], padReg, count=PER_GROUP_EXPERT_ALIGN - PER_GROUP_EXPERT, form="fp32", align_state_id="pad_groups", align_state_operation="append")
                            T.vinst.vstai(scoreLocal, form="fp32", align_state_id="pad_groups", align_state_operation="consume")
            else:
                if BIAS_FLAG == 1:
                    with T.vf(
                        vf_id="ComputeWithSoftPlus",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        T.vinst.pset_b32(nativeAll, pattern="PAT_ALL")
                        for _expertLoop in T.serial(expertLoops):
                            chunk_count_5 = T.scalar(T.min(64, EXPERT_ALIGN - _expertLoop * 64), dtype="uint32")
                            T.vinst.plt((nativeMask, chunk_count_5), chunk_count_5, form="b32")
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(xInputReg, xLocal[_expertLoop * 64:_expertLoop * 64 + 64])
                            else:
                                T.vinst.vlds(nativeInput, xLocal[_expertLoop * 64:_expertLoop * 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(xInputReg, nativeInput, predicate=nativeMask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(xInputReg, nativeInput, predicate=nativeMask)
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(biasInputReg, biasLocal[_expertLoop * 64:_expertLoop * 64 + 64])
                            else:
                                T.vinst.vlds(nativeBias, biasLocal[_expertLoop * 64:_expertLoop * 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(biasInputReg, nativeBias, predicate=nativeMask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(biasInputReg, nativeBias, predicate=nativeMask)
                            T.vinst.vmuls(xReg, xInputReg, scalar=1.0, predicate=nativeMask)
                            T.vinst.vexp(normReg, xReg, predicate=nativeMask)
                            T.vinst.vadds(normReg, normReg, scalar=1.0, predicate=nativeMask)
                            T.vinst.vln(normReg, normReg, predicate=nativeMask)
                            T.vinst.vsqrt(normReg, normReg, predicate=nativeMask)
                            T.vinst.vadd(scoreReg, normReg, biasInputReg, predicate=nativeMask)
                            index_base = T.scalar(_expertLoop * VL_FP32, dtype="int32")
                            T.vinst.vci(idxReg, index_base, form="int32")
                            T.vinst.vsts(normLocal[_expertLoop * 64:_expertLoop * 64 + 64], normReg, predicate=nativeMask)
                            T.vinst.vsts(scoreLocal[_expertLoop * 64:_expertLoop * 64 + 64], scoreReg, predicate=nativeMask)
                            T.vinst.vsts(indexLocal[_expertLoop * 64:_expertLoop * 64 + 64], idxReg, predicate=nativeMask)
                        T.membar("VST_VST")
                        T.vinst.vbr(padReg, padScalar, form="b32")
                        for pad_group in T.serial(GROUP_COUNT):
                            T.vinst.vstui(scoreLocal[pad_group * PER_GROUP_EXPERT_ALIGN + PER_GROUP_EXPERT:pad_group * PER_GROUP_EXPERT_ALIGN + PER_GROUP_EXPERT + 64], padReg, count=PER_GROUP_EXPERT_ALIGN - PER_GROUP_EXPERT, form="fp32", align_state_id="pad_groups", align_state_operation="append")
                            T.vinst.vstai(scoreLocal, form="fp32", align_state_id="pad_groups", align_state_operation="consume")
                else:
                    with T.vf(
                        vf_id="ComputeWithSoftPlus",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        T.vinst.pset_b32(nativeAll, pattern="PAT_ALL")
                        for _expertLoop in T.serial(expertLoops):
                            chunk_count_6 = T.scalar(T.min(64, EXPERT_ALIGN - _expertLoop * 64), dtype="uint32")
                            T.vinst.plt((nativeMask, chunk_count_6), chunk_count_6, form="b32")
                            if DTYPE_KIND == 0:
                                T.vinst.vlds(xInputReg, xLocal[_expertLoop * 64:_expertLoop * 64 + 64])
                            else:
                                T.vinst.vlds(nativeInput, xLocal[_expertLoop * 64:_expertLoop * 64 + 64], catalog_mode="UNPK_B16")
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f16_to_f32(xInputReg, nativeInput, predicate=nativeMask)
                                else:
                                    T.vinst.vcvt_bf16_to_f32(xInputReg, nativeInput, predicate=nativeMask)
                            T.vinst.vmuls(xReg, xInputReg, scalar=1.0, predicate=nativeMask)
                            T.vinst.vexp(normReg, xReg, predicate=nativeMask)
                            T.vinst.vadds(normReg, normReg, scalar=1.0, predicate=nativeMask)
                            T.vinst.vln(normReg, normReg, predicate=nativeMask)
                            T.vinst.vsqrt(normReg, normReg, predicate=nativeMask)
                            T.vinst.vmuls(scoreReg, normReg, scalar=1.0, predicate=nativeMask)
                            index_base = T.scalar(_expertLoop * VL_FP32, dtype="int32")
                            T.vinst.vci(idxReg, index_base, form="int32")
                            T.vinst.vsts(normLocal[_expertLoop * 64:_expertLoop * 64 + 64], normReg, predicate=nativeMask)
                            T.vinst.vsts(scoreLocal[_expertLoop * 64:_expertLoop * 64 + 64], scoreReg, predicate=nativeMask)
                            T.vinst.vsts(indexLocal[_expertLoop * 64:_expertLoop * 64 + 64], idxReg, predicate=nativeMask)
                        T.membar("VST_VST")
                        T.vinst.vbr(padReg, padScalar, form="b32")
                        for pad_group in T.serial(GROUP_COUNT):
                            T.vinst.vstui(scoreLocal[pad_group * PER_GROUP_EXPERT_ALIGN + PER_GROUP_EXPERT:pad_group * PER_GROUP_EXPERT_ALIGN + PER_GROUP_EXPERT + 64], padReg, count=PER_GROUP_EXPERT_ALIGN - PER_GROUP_EXPERT, form="fp32", align_state_id="pad_groups", align_state_operation="append")
                            T.vinst.vstai(scoreLocal, form="fp32", align_state_id="pad_groups", align_state_operation="consume")

            if BIAS_FLAG == 1 and NORM_TYPE == 0:
                with T.vf(
                    vf_id="AddBiasToSelectionScore",
                    has_barrier=True,
                    vfsim_out_dir=VFSIM_OUT_DIR,
                ):
                    T.vinst.pset_b32(nativeAll, pattern="PAT_ALL")
                    for _expertLoop in T.serial(expertLoops):
                        chunk_count_7 = T.scalar(T.min(64, EXPERT_ALIGN - _expertLoop * 64), dtype="uint32")
                        T.vinst.plt((nativeMask, chunk_count_7), chunk_count_7, form="b32")
                        T.vinst.vlds(scoreReg, scoreLocal[_expertLoop * 64:_expertLoop * 64 + 64])
                        T.vinst.vlds(biasReg, biasLocal[_expertLoop * 64:_expertLoop * 64 + 64])
                        T.vinst.vadd(scoreReg, scoreReg, biasReg, predicate=nativeMask)
                        T.vinst.vsts(scoreLocal[_expertLoop * 64:_expertLoop * 64 + 64], scoreReg, predicate=nativeMask)

            if OUT_FLAG == 1:
                T.copy(normLocal[0:EXPERT], out[row:row + 1, 0:EXPERT])

            if HASH_FLAG == 1:
                T.copy(inputIds[row:row + 1], inputIdLocal[0:1])
                T.copy(tid2eid[0:1, 0:K], hashIdsLocal[0:1, 0:K])
                with T.vf(
                    vf_id="HashIndexCast",
                    has_barrier=True,
                    vfsim_out_dir=VFSIM_OUT_DIR,
                ):
                    T.vinst.pset_b32(nativeAll, pattern="PAT_ALL")
                    if TID_DTYPE_KIND == 2:
                        T.vinst.vlds(hashIdx64Reg, hashIdsLocal[0:1, 0:K_ALIGN])
                        T.vinst.vcvt_s64_to_s32(hashIdxReg, hashIdx64Reg, predicate=nativeAll)
                    else:
                        T.vinst.vlds(hashIdxReg, hashIdsLocal[0:1, 0:K_ALIGN])
                    T.vinst.vshrs(hashIdxReg, hashIdxReg, shift=0, predicate=nativeAll)
                    T.vinst.vsts(expertIdxLocal[0:K_ALIGN], hashIdxReg, predicate=nativeAll)
                if NEED_NORM == 1:
                    with T.vf(
                        vf_id="HashGatherOutCompute",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        T.vinst.pset_b32(nativeAll, pattern="PAT_ALL")
                        selected_count = T.scalar(K, dtype="uint32")
                        T.vinst.plt((nativeMask, selected_count), selected_count, form="b32")
                        T.vinst.vlds(hashIdxReg, expertIdxLocal[0:K_ALIGN])

                        T.vinst.vgather2(yReg, normLocal, hashIdxReg, form="fp32", predicate=nativeMask)
                        T.vinst.vcadd(sumReg, yReg, predicate=nativeMask)
                        T.vinst.vadds(sumReg, sumReg, scalar=EPSILON, predicate=nativeMask)
                        T.vinst.vdup(sumReg, sumReg, predicate=nativeMask)
                        T.vinst.vdiv(yReg, yReg, sumReg, predicate=nativeMask)
                        T.vinst.vmuls(yReg, yReg, scalar=ROUTED_SCALING_FACTOR, predicate=nativeMask)
                        if DTYPE_KIND == 1:
                            T.vinst.vcvt_f32_to_f16(yHalfReg, yReg, round_mode="RINT", predicate=nativeMask)
                            T.vinst.vsts(yLocal[0:K_ALIGN], yHalfReg, catalog_mode="PK_B32", predicate=nativeMask)
                        elif DTYPE_KIND == 2:
                            T.vinst.vcvt_f32_to_bf16(yBf16Reg, yReg, round_mode="RINT", predicate=nativeMask)
                            T.vinst.vsts(yLocal[0:K_ALIGN], yBf16Reg, catalog_mode="PK_B32", predicate=nativeMask)
                        else:
                            T.vinst.vsts(yLocal[0:K_ALIGN], yReg, predicate=nativeMask)
                else:
                    with T.vf(
                        vf_id="HashGatherOutCompute",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        T.vinst.pset_b32(nativeAll, pattern="PAT_ALL")
                        selected_count = T.scalar(K, dtype="uint32")
                        T.vinst.plt((nativeMask, selected_count), selected_count, form="b32")
                        T.vinst.vlds(hashIdxReg, expertIdxLocal[0:K_ALIGN])

                        T.vinst.vgather2(yReg, normLocal, hashIdxReg, form="fp32", predicate=nativeMask)
                        T.vinst.vmuls(yReg, yReg, scalar=ROUTED_SCALING_FACTOR, predicate=nativeMask)
                        if DTYPE_KIND == 1:
                            T.vinst.vcvt_f32_to_f16(yHalfReg, yReg, round_mode="RINT", predicate=nativeMask)
                            T.vinst.vsts(yLocal[0:K_ALIGN], yHalfReg, catalog_mode="PK_B32", predicate=nativeMask)
                        elif DTYPE_KIND == 2:
                            T.vinst.vcvt_f32_to_bf16(yBf16Reg, yReg, round_mode="RINT", predicate=nativeMask)
                            T.vinst.vsts(yLocal[0:K_ALIGN], yBf16Reg, catalog_mode="PK_B32", predicate=nativeMask)
                        else:
                            T.vinst.vsts(yLocal[0:K_ALIGN], yReg, predicate=nativeMask)

            else:
                # UB sorting runs outside hardware VF. Each packed Sort expands
                # to Sort32 batches followed by a 4-way merge tree in TileSim.
                if GROUP_COUNT == 1:
                    T.compute.sort_pairs(scoreLocal, indexLocal, dst=sortedPairs, count=EXPERT_ALIGN)
                else:
                    for sortGroup in T.serial(GROUP_COUNT):
                        T.compute.sort_pairs(
                            scoreLocal[sortGroup * PER_GROUP_EXPERT_ALIGN:(sortGroup + 1) * PER_GROUP_EXPERT_ALIGN],
                            indexLocal[sortGroup * PER_GROUP_EXPERT_ALIGN:(sortGroup + 1) * PER_GROUP_EXPERT_ALIGN],
                            dst=sortedPairs[sortGroup * PER_GROUP_EXPERT_ALIGN * 2:(sortGroup + 1) * PER_GROUP_EXPERT_ALIGN * 2],
                            count=PER_GROUP_EXPERT_ALIGN,
                        )

                    with T.vf(vf_id="SelectTopKGroupIndex", has_barrier=True):
                        T.vinst.pset_b32(nativeAll, pattern="PAT_ALL")
                        T.vinst.vbr(padReg, padScalar, form="b32")
                        for _group in T.serial(GROUP_COUNT):
                            T.vinst.vlds((scoreReg, discardedScore), sortedPairs[_group * PER_GROUP_EXPERT_ALIGN * 2:_group * PER_GROUP_EXPERT_ALIGN * 2 + 128], catalog_mode="DINTLV_B32")
                            if GROUP_SELECT_MODE == 1:
                                T.vinst.vcpadd(scoreReg, scoreReg, predicate=nativeAll)
                            T.vinst.vstui(groupScoreLocal[_group:_group + 1], scoreReg, count=1, form="fp32", align_state_id="group_score", align_state_operation="append")
                        T.vinst.vstui(groupScoreLocal[GROUP_COUNT:GROUP_COUNT + 32], padReg, count=T.ceildiv(GROUP_COUNT, 32) * 32 - GROUP_COUNT, form="fp32", align_state_id="group_score", align_state_operation="append")
                        T.vinst.vstai(groupScoreLocal, form="fp32", align_state_id="group_score", align_state_operation="consume")
                    T.compute.sort_pairs(groupScoreLocal, indexLocal, dst=sortedGroups,
                                         count=T.ceildiv(GROUP_COUNT, 32) * 32)
                    with T.vf(vf_id="SelectTopKAfterSort", has_barrier=True):
                        T.vinst.pset_b32(nativeAll, pattern="PAT_ALL")
                        group_count = T.scalar(K_GROUP, dtype="uint32")
                        for group_chunk in T.serial(T.ceildiv(K_GROUP, 64)):
                            T.vinst.plt((nativeMask, group_count), group_count, form="b32")
                            T.vinst.vlds((discardedIndex, idxReg), sortedGroups[group_chunk * 128:group_chunk * 128 + 128], catalog_mode="DINTLV_B32")
                            T.vinst.vsts(groupIndices[group_chunk * 64:group_chunk * 64 + 64], idxReg, nativeMask)
                        T.membar("VST_VST")
                        T.vinst.vbr(padReg, padScalar, form="b32")
                        T.vinst.vstui(groupIndices[K_GROUP:K_GROUP + 32], padReg, count=T.ceildiv(K_GROUP, 32) * 32 - K_GROUP, form="fp32", align_state_id="group_index", align_state_operation="append")
                        T.vinst.vstai(groupIndices, form="int32", align_state_id="group_index", align_state_operation="consume")
                    T.compute.sort_pairs(groupIndices, indexLocal, dst=sortedGroups,
                                         count=T.ceildiv(K_GROUP, 32) * 32)
                    # Keep both the full queue buffer and selected-index buffer
                    # as reads. Values of selected indices are not executed by
                    # this timing DSL; group identities do not change this model.
                    T.compute.merge_pairs(sortedPairs, sortedGroups, dst=sortedPairs,
                                          queue_count=K_GROUP, queue_length=PER_GROUP_EXPERT_ALIGN)

                if SMALL_K == 1:
                    if NEED_NORM == 1:
                        with T.vf(
                            vf_id="GatherOutComputeSmallK",
                            has_barrier=True,
                            vfsim_out_dir=VFSIM_OUT_DIR,
                        ):
                            T.vinst.pset_b32(nativeAll, pattern="PAT_ALL")
                            selected_count = T.scalar(K, dtype="uint32")
                            T.vinst.plt((nativeMask, selected_count), selected_count, form="b32")
                            T.vinst.vlds((discardedIndex, idxReg), sortedPairs[0:128], catalog_mode="DINTLV_B32")
                            T.vinst.vgather2(yReg, normLocal, idxReg, form="fp32", predicate=nativeMask)
                            T.vinst.vcadd(sumReg, yReg, predicate=nativeMask)
                            T.vinst.vadds(sumReg, sumReg, scalar=EPSILON, predicate=nativeMask)
                            T.vinst.vdup(sumReg, sumReg, predicate=nativeMask)
                            T.vinst.vdiv(yReg, yReg, sumReg, predicate=nativeMask)
                            T.vinst.vmuls(yReg, yReg, scalar=ROUTED_SCALING_FACTOR, predicate=nativeMask)
                            if PER_GROUP_EXPERT_ALIGN != PER_GROUP_EXPERT:
                                T.vinst.vdup(discardedIndex, scalar=PER_GROUP_EXPERT_ALIGN, form="uint32", predicate=nativeMask)
                                T.vinst.vplaceholder(discardedIndex, idxReg, discardedIndex, source_op="VDIV_UINT32", source_api="Div<uint32_t>", reason="vfsim_0_4_0_has_no_uint32_divide_form")
                                T.vinst.vmuls(discardedIndex, discardedIndex, scalar=PER_GROUP_EXPERT_ALIGN - PER_GROUP_EXPERT, form="uint32", predicate=nativeMask)
                                T.vinst.vsub(idxReg, idxReg, discardedIndex, form="uint32", predicate=nativeMask)
                            if DTYPE_KIND == 1:
                                T.vinst.vcvt_f32_to_f16(yHalfReg, yReg, round_mode="RINT", predicate=nativeMask)
                                T.vinst.vsts(yLocal[0:K_ALIGN], yHalfReg, catalog_mode="PK_B32", predicate=nativeMask)
                            elif DTYPE_KIND == 2:
                                T.vinst.vcvt_f32_to_bf16(yBf16Reg, yReg, round_mode="RINT", predicate=nativeMask)
                                T.vinst.vsts(yLocal[0:K_ALIGN], yBf16Reg, catalog_mode="PK_B32", predicate=nativeMask)
                            else:
                                T.vinst.vsts(yLocal[0:K_ALIGN], yReg, predicate=nativeMask)
                            T.vinst.vsts(expertIdxLocal[0:K_ALIGN], idxReg, nativeMask)
                    else:
                        with T.vf(
                            vf_id="GatherOutComputeSmallK",
                            has_barrier=True,
                            vfsim_out_dir=VFSIM_OUT_DIR,
                        ):
                            T.vinst.pset_b32(nativeAll, pattern="PAT_ALL")
                            selected_count = T.scalar(K, dtype="uint32")
                            T.vinst.plt((nativeMask, selected_count), selected_count, form="b32")
                            T.vinst.vlds((discardedIndex, idxReg), sortedPairs[0:128], catalog_mode="DINTLV_B32")
                            T.vinst.vgather2(yReg, normLocal, idxReg, form="fp32", predicate=nativeMask)
                            T.vinst.vmuls(yReg, yReg, scalar=ROUTED_SCALING_FACTOR, predicate=nativeMask)
                            if PER_GROUP_EXPERT_ALIGN != PER_GROUP_EXPERT:
                                T.vinst.vdup(discardedIndex, scalar=PER_GROUP_EXPERT_ALIGN, form="uint32", predicate=nativeMask)
                                T.vinst.vplaceholder(discardedIndex, idxReg, discardedIndex, source_op="VDIV_UINT32", source_api="Div<uint32_t>", reason="vfsim_0_4_0_has_no_uint32_divide_form")
                                T.vinst.vmuls(discardedIndex, discardedIndex, scalar=PER_GROUP_EXPERT_ALIGN - PER_GROUP_EXPERT, form="uint32", predicate=nativeMask)
                                T.vinst.vsub(idxReg, idxReg, discardedIndex, form="uint32", predicate=nativeMask)
                            if DTYPE_KIND == 1:
                                T.vinst.vcvt_f32_to_f16(yHalfReg, yReg, round_mode="RINT", predicate=nativeMask)
                                T.vinst.vsts(yLocal[0:K_ALIGN], yHalfReg, catalog_mode="PK_B32", predicate=nativeMask)
                            elif DTYPE_KIND == 2:
                                T.vinst.vcvt_f32_to_bf16(yBf16Reg, yReg, round_mode="RINT", predicate=nativeMask)
                                T.vinst.vsts(yLocal[0:K_ALIGN], yBf16Reg, catalog_mode="PK_B32", predicate=nativeMask)
                            else:
                                T.vinst.vsts(yLocal[0:K_ALIGN], yReg, predicate=nativeMask)
                            T.vinst.vsts(expertIdxLocal[0:K_ALIGN], idxReg, nativeMask)
                else:
                    if NEED_NORM == 1:
                        with T.vf(
                            vf_id="GatherOutComputeLargeK",
                            has_barrier=True,
                            vfsim_out_dir=VFSIM_OUT_DIR,
                        ):
                            T.vinst.pset_b32(nativeAll, pattern="PAT_ALL")
                            T.vinst.vdup(sumReg, scalar=0.0, predicate=nativeAll)
                            for _kLoop in T.serial(T.ceildiv(K, VL_FP32)):
                                chunk_count_8 = T.scalar(T.min(64, K - _kLoop * 64), dtype="uint32")
                                T.vinst.plt((nativeMask, chunk_count_8), chunk_count_8, form="b32")
                                T.vinst.vlds((discardedIndex, idxReg), sortedPairs[_kLoop * 128:_kLoop * 128 + 128], catalog_mode="DINTLV_B32")
                                T.vinst.vgather2(scoreReg, normLocal, idxReg, form="fp32", predicate=nativeMask)
                                T.vinst.vadd(sumReg, sumReg, scoreReg, predicate=nativeAll)
                            T.vinst.vcadd(sumReg, sumReg, predicate=nativeAll)
                            T.vinst.vadds(sumReg, sumReg, scalar=EPSILON, predicate=nativeAll)
                            T.vinst.vdup(sumReg, sumReg, predicate=nativeAll)

                            for _kLoop in T.serial(T.ceildiv(K, VL_FP32)):
                                chunk_count_9 = T.scalar(T.min(64, K - _kLoop * 64), dtype="uint32")
                                T.vinst.plt((nativeMask, chunk_count_9), chunk_count_9, form="b32")
                                T.vinst.vlds((discardedIndex, idxReg), sortedPairs[_kLoop * 128:_kLoop * 128 + 128], catalog_mode="DINTLV_B32")
                                T.vinst.vgather2(yReg, normLocal, idxReg, form="fp32", predicate=nativeMask)
                                T.vinst.vdiv(yReg, yReg, sumReg, predicate=nativeMask)
                                T.vinst.vmuls(yReg, yReg, scalar=ROUTED_SCALING_FACTOR, predicate=nativeMask)
                                if PER_GROUP_EXPERT_ALIGN != PER_GROUP_EXPERT:
                                    T.vinst.vdup(discardedIndex, scalar=PER_GROUP_EXPERT_ALIGN, form="uint32", predicate=nativeMask)
                                    T.vinst.vplaceholder(discardedIndex, idxReg, discardedIndex, source_op="VDIV_UINT32", source_api="Div<uint32_t>", reason="vfsim_0_4_0_has_no_uint32_divide_form")
                                    T.vinst.vmuls(discardedIndex, discardedIndex, scalar=PER_GROUP_EXPERT_ALIGN - PER_GROUP_EXPERT, form="uint32", predicate=nativeMask)
                                    T.vinst.vsub(idxReg, idxReg, discardedIndex, form="uint32", predicate=nativeMask)
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f32_to_f16(yHalfReg, yReg, round_mode="RINT", predicate=nativeMask)
                                    T.vinst.vsts(yLocal[_kLoop * 64:_kLoop * 64 + 64], yHalfReg, catalog_mode="PK_B32", predicate=nativeMask)
                                elif DTYPE_KIND == 2:
                                    T.vinst.vcvt_f32_to_bf16(yBf16Reg, yReg, round_mode="RINT", predicate=nativeMask)
                                    T.vinst.vsts(yLocal[_kLoop * 64:_kLoop * 64 + 64], yBf16Reg, catalog_mode="PK_B32", predicate=nativeMask)
                                else:
                                    T.vinst.vsts(yLocal[_kLoop * 64:_kLoop * 64 + 64], yReg, predicate=nativeMask)
                                T.vinst.vsts(expertIdxLocal[_kLoop * 64:_kLoop * 64 + 64], idxReg, nativeMask)
                    else:
                        with T.vf(
                            vf_id="GatherOutComputeLargeK",
                            has_barrier=True,
                            vfsim_out_dir=VFSIM_OUT_DIR,
                        ):
                            # CANN removes the unused no-renorm accumulation
                            # loop; the compiled VF contains only output gather.
                            for _kLoop in T.serial(T.ceildiv(K, VL_FP32)):
                                chunk_count_11 = T.scalar(T.min(64, K - _kLoop * 64), dtype="uint32")
                                T.vinst.plt((nativeMask, chunk_count_11), chunk_count_11, form="b32")
                                T.vinst.vlds((discardedIndex, idxReg), sortedPairs[_kLoop * 128:_kLoop * 128 + 128], catalog_mode="DINTLV_B32")
                                T.vinst.vgather2(yReg, normLocal, idxReg, form="fp32", predicate=nativeMask)
                                T.vinst.vmuls(yReg, yReg, scalar=ROUTED_SCALING_FACTOR, predicate=nativeMask)
                                if PER_GROUP_EXPERT_ALIGN != PER_GROUP_EXPERT:
                                    T.vinst.vdup(discardedIndex, scalar=PER_GROUP_EXPERT_ALIGN, form="uint32", predicate=nativeMask)
                                    T.vinst.vplaceholder(discardedIndex, idxReg, discardedIndex, source_op="VDIV_UINT32", source_api="Div<uint32_t>", reason="vfsim_0_4_0_has_no_uint32_divide_form")
                                    T.vinst.vmuls(discardedIndex, discardedIndex, scalar=PER_GROUP_EXPERT_ALIGN - PER_GROUP_EXPERT, form="uint32", predicate=nativeMask)
                                    T.vinst.vsub(idxReg, idxReg, discardedIndex, form="uint32", predicate=nativeMask)
                                if DTYPE_KIND == 1:
                                    T.vinst.vcvt_f32_to_f16(yHalfReg, yReg, round_mode="RINT", predicate=nativeMask)
                                    T.vinst.vsts(yLocal[_kLoop * 64:_kLoop * 64 + 64], yHalfReg, catalog_mode="PK_B32", predicate=nativeMask)
                                elif DTYPE_KIND == 2:
                                    T.vinst.vcvt_f32_to_bf16(yBf16Reg, yReg, round_mode="RINT", predicate=nativeMask)
                                    T.vinst.vsts(yLocal[_kLoop * 64:_kLoop * 64 + 64], yBf16Reg, catalog_mode="PK_B32", predicate=nativeMask)
                                else:
                                    T.vinst.vsts(yLocal[_kLoop * 64:_kLoop * 64 + 64], yReg, predicate=nativeMask)
                                T.vinst.vsts(expertIdxLocal[_kLoop * 64:_kLoop * 64 + 64], idxReg, nativeMask)

            T.copy(yLocal[0:K], y[row:row + 1, 0:K])
            T.copy(expertIdxLocal[0:K], expertIdx[row:row + 1, 0:K])
