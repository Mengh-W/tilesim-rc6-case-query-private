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
        scoreLocal = T.alloc.ub((EXPERT_ALIGN,), "float32")
        indexLocal = T.alloc.ub((EXPERT_ALIGN,), "int32")
        sortedScoreLocal = T.alloc.ub((EXPERT_ALIGN,), "float32")
        sortedIndexLocal = T.alloc.ub((EXPERT_ALIGN,), "int32")
        groupScoreLocal = T.alloc.ub((GROUP_COUNT,), "float32")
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

        if BIAS_FLAG == 1:
            T.copy(bias[0:EXPERT], biasLocal[0:EXPERT])

        for rowLoop in T.serial(coreRows):
            row = rowStart + rowLoop
            T.copy(x[row:row + 1, 0:EXPERT], xLocal[0:EXPERT])
            expertLoops = T.ceildiv(EXPERT_ALIGN, VL_FP32)

            if NORM_TYPE == 0:
                with T.vf(
                    vf_id="ComputeWithSoftMax",
                    has_barrier=True,
                    vfsim_out_dir=VFSIM_OUT_DIR,
                ):
                    for _expertLoop in T.serial(expertLoops):
                        T.vinst.vlds(xInputReg, xLocal[0:EXPERT_ALIGN])
                        T.vinst.vcmax(tempReg, xInputReg)
                        T.vinst.vmax(maxReg, maxReg, tempReg)
                    for _expertLoop in T.serial(expertLoops):
                        T.vinst.vlds(xInputReg, xLocal[0:EXPERT_ALIGN])
                        T.vinst.vsub(tempReg, xInputReg, maxReg)
                        T.vinst.vexp(normReg, tempReg)
                        T.vinst.vcadd(tempReg, normReg)
                        T.vinst.vadd(sumReg, sumReg, tempReg)
                        T.vinst.vsts(normLocal[0:EXPERT_ALIGN], normReg)
                    for _expertLoop in T.serial(expertLoops):
                        T.vinst.vlds(normReg, normLocal[0:EXPERT_ALIGN])
                        T.vinst.vdiv(normReg, normReg, sumReg)
                        T.vinst.vmuls(scoreReg, normReg, scalar=1.0)
                        T.vinst.vcvt_f32_to_s32(idxReg, normReg)
                        T.vinst.vplaceholder(
                            idxReg,
                            idxReg,
                            source_op="ARANGE_EXPERT_INDEX",
                            source_api="AscendC::Arange",
                            reason="arange_not_in_vfsimulator",
                        )
                        T.vinst.vplaceholder(
                            scoreReg,
                            scoreReg,
                            source_op="PAD_MINUS_INF",
                            source_api="Muls(-inf, tailMask)",
                            reason="masked_tail_fill_not_in_vfsimulator",
                        )
                        T.vinst.vsts(normLocal[0:EXPERT_ALIGN], normReg)
                        T.vinst.vsts(scoreLocal[0:EXPERT_ALIGN], scoreReg)
                        T.vinst.vsts(indexLocal[0:EXPERT_ALIGN], idxReg)
            elif NORM_TYPE == 1:
                if BIAS_FLAG == 1:
                    with T.vf(
                        vf_id="ComputeWithSigmoid",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        for _expertLoop in T.serial(expertLoops):
                            T.vinst.vlds(xInputReg, xLocal[0:EXPERT_ALIGN])
                            T.vinst.vlds(biasInputReg, biasLocal[0:EXPERT_ALIGN])
                            T.vinst.vmuls(xReg, xInputReg, scalar=1.0)
                            T.vinst.vmuls(tempReg, xReg, scalar=-1.0)
                            T.vinst.vexp(tempReg, tempReg)
                            T.vinst.vadds(tempReg, tempReg, scalar=1.0)
                            T.vinst.vmuls(oneReg, xReg, scalar=0.0)
                            T.vinst.vadds(oneReg, oneReg, scalar=1.0)
                            T.vinst.vdiv(normReg, oneReg, tempReg)
                            T.vinst.vadd(scoreReg, normReg, biasInputReg)
                            T.vinst.vcvt_f32_to_s32(idxReg, xReg)
                            T.vinst.vplaceholder(
                                idxReg,
                                idxReg,
                                source_op="ARANGE_EXPERT_INDEX",
                                source_api="AscendC::Arange",
                                reason="arange_not_in_vfsimulator",
                            )
                            T.vinst.vplaceholder(
                                scoreReg,
                                scoreReg,
                                source_op="PAD_MINUS_INF",
                                source_api="Muls(-inf, tailMask)",
                                reason="masked_tail_fill_not_in_vfsimulator",
                            )
                            T.vinst.vsts(normLocal[0:EXPERT_ALIGN], normReg)
                            T.vinst.vsts(scoreLocal[0:EXPERT_ALIGN], scoreReg)
                            T.vinst.vsts(indexLocal[0:EXPERT_ALIGN], idxReg)
                else:
                    with T.vf(
                        vf_id="ComputeWithSigmoid",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        for _expertLoop in T.serial(expertLoops):
                            T.vinst.vlds(xInputReg, xLocal[0:EXPERT_ALIGN])
                            T.vinst.vmuls(xReg, xInputReg, scalar=1.0)
                            T.vinst.vmuls(tempReg, xReg, scalar=-1.0)
                            T.vinst.vexp(tempReg, tempReg)
                            T.vinst.vadds(tempReg, tempReg, scalar=1.0)
                            T.vinst.vmuls(oneReg, xReg, scalar=0.0)
                            T.vinst.vadds(oneReg, oneReg, scalar=1.0)
                            T.vinst.vdiv(normReg, oneReg, tempReg)
                            T.vinst.vmuls(scoreReg, normReg, scalar=1.0)
                            T.vinst.vcvt_f32_to_s32(idxReg, xReg)
                            T.vinst.vplaceholder(
                                idxReg,
                                idxReg,
                                source_op="ARANGE_EXPERT_INDEX",
                                source_api="AscendC::Arange",
                                reason="arange_not_in_vfsimulator",
                            )
                            T.vinst.vplaceholder(
                                scoreReg,
                                scoreReg,
                                source_op="PAD_MINUS_INF",
                                source_api="Muls(-inf, tailMask)",
                                reason="masked_tail_fill_not_in_vfsimulator",
                            )
                            T.vinst.vsts(normLocal[0:EXPERT_ALIGN], normReg)
                            T.vinst.vsts(scoreLocal[0:EXPERT_ALIGN], scoreReg)
                            T.vinst.vsts(indexLocal[0:EXPERT_ALIGN], idxReg)
            else:
                if BIAS_FLAG == 1:
                    with T.vf(
                        vf_id="ComputeWithSoftPlus",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        for _expertLoop in T.serial(expertLoops):
                            T.vinst.vlds(xInputReg, xLocal[0:EXPERT_ALIGN])
                            T.vinst.vlds(biasInputReg, biasLocal[0:EXPERT_ALIGN])
                            T.vinst.vmuls(xReg, xInputReg, scalar=1.0)
                            T.vinst.vexp(normReg, xReg)
                            T.vinst.vadds(normReg, normReg, scalar=1.0)
                            T.vinst.vplaceholder(
                                normReg,
                                normReg,
                                source_op="VLOG_SOFTPLUS",
                                source_api="AscendC::Ln",
                                reason="vector_log_not_in_vfsimulator",
                            )
                            T.vinst.vplaceholder(
                                normReg,
                                normReg,
                                source_op="VSQRT_SOFTPLUS",
                                source_api="AscendC::Sqrt",
                                reason="sqrt_not_in_vfsimulator",
                            )
                            T.vinst.vadd(scoreReg, normReg, biasInputReg)
                            T.vinst.vcvt_f32_to_s32(idxReg, xReg)
                            T.vinst.vplaceholder(
                                idxReg,
                                idxReg,
                                source_op="ARANGE_EXPERT_INDEX",
                                source_api="AscendC::Arange",
                                reason="arange_not_in_vfsimulator",
                            )
                            T.vinst.vplaceholder(
                                scoreReg,
                                scoreReg,
                                source_op="PAD_MINUS_INF",
                                source_api="Muls(-inf, tailMask)",
                                reason="masked_tail_fill_not_in_vfsimulator",
                            )
                            T.vinst.vsts(normLocal[0:EXPERT_ALIGN], normReg)
                            T.vinst.vsts(scoreLocal[0:EXPERT_ALIGN], scoreReg)
                            T.vinst.vsts(indexLocal[0:EXPERT_ALIGN], idxReg)
                else:
                    with T.vf(
                        vf_id="ComputeWithSoftPlus",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        for _expertLoop in T.serial(expertLoops):
                            T.vinst.vlds(xInputReg, xLocal[0:EXPERT_ALIGN])
                            T.vinst.vmuls(xReg, xInputReg, scalar=1.0)
                            T.vinst.vexp(normReg, xReg)
                            T.vinst.vadds(normReg, normReg, scalar=1.0)
                            T.vinst.vplaceholder(
                                normReg,
                                normReg,
                                source_op="VLOG_SOFTPLUS",
                                source_api="AscendC::Ln",
                                reason="vector_log_not_in_vfsimulator",
                            )
                            T.vinst.vplaceholder(
                                normReg,
                                normReg,
                                source_op="VSQRT_SOFTPLUS",
                                source_api="AscendC::Sqrt",
                                reason="sqrt_not_in_vfsimulator",
                            )
                            T.vinst.vmuls(scoreReg, normReg, scalar=1.0)
                            T.vinst.vcvt_f32_to_s32(idxReg, xReg)
                            T.vinst.vplaceholder(
                                idxReg,
                                idxReg,
                                source_op="ARANGE_EXPERT_INDEX",
                                source_api="AscendC::Arange",
                                reason="arange_not_in_vfsimulator",
                            )
                            T.vinst.vplaceholder(
                                scoreReg,
                                scoreReg,
                                source_op="PAD_MINUS_INF",
                                source_api="Muls(-inf, tailMask)",
                                reason="masked_tail_fill_not_in_vfsimulator",
                            )
                            T.vinst.vsts(normLocal[0:EXPERT_ALIGN], normReg)
                            T.vinst.vsts(scoreLocal[0:EXPERT_ALIGN], scoreReg)
                            T.vinst.vsts(indexLocal[0:EXPERT_ALIGN], idxReg)

            if BIAS_FLAG == 1 and NORM_TYPE == 0:
                with T.vf(
                    vf_id="AddBiasToSelectionScore",
                    has_barrier=True,
                    vfsim_out_dir=VFSIM_OUT_DIR,
                ):
                    for _expertLoop in T.serial(expertLoops):
                        T.vinst.vlds(scoreReg, scoreLocal[0:EXPERT_ALIGN])
                        T.vinst.vlds(biasReg, biasLocal[0:EXPERT_ALIGN])
                        T.vinst.vadd(scoreReg, scoreReg, biasReg)
                        T.vinst.vsts(scoreLocal[0:EXPERT_ALIGN], scoreReg)

            if OUT_FLAG == 1:
                T.copy(normLocal[0:EXPERT], out[row:row + 1, 0:EXPERT])

            if HASH_FLAG == 1:
                T.copy(inputIds[row:row + 1], inputIdLocal[0:1])
                T.copy(tid2eid[0:1, 0:K], hashIdsLocal[0:1, 0:K])
                if NEED_NORM == 1:
                    with T.vf(
                        vf_id="HashGatherOutCompute",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        T.vinst.vplaceholder(
                            hashIdxReg, hashIdsLocal[0:1, 0:K_ALIGN],
                            source_op="LOAD_INDEX_AND_CAST_TO_INT32",
                            source_api="DataCopy/AscendC::Cast",
                            reason="conditional_int64_index_load_and_cast_not_in_vfsimulator",
                        )
                        T.vinst.vcvt_s32_to_f32(yReg, hashIdxReg)
                        T.vinst.vplaceholder(
                            yReg,
                            yReg,
                            source_op="HASH_GATHER_NORMALIZED_SCORE",
                            source_api="DataCopy(GatherMask)",
                            reason="indexed_gather_not_in_vfsimulator",
                        )
                        T.vinst.vcadd(sumReg, yReg)
                        T.vinst.vadds(sumReg, sumReg, scalar=EPSILON)
                        T.vinst.vdiv(yReg, yReg, sumReg)
                        T.vinst.vmuls(yReg, yReg, scalar=ROUTED_SCALING_FACTOR)
                        T.vinst.vplaceholder(
                            yReg,
                            yReg,
                            source_op="CAST_FP32_TO_B16_OR_FP32_IDENTITY",
                            source_api="AscendC::Cast(CAST_RINT)/identity",
                            reason="dtype_conditional_output_cast_not_expressible_in_one_vf",
                        )
                        T.vinst.vsts(yLocal[0:K_ALIGN], yReg)
                else:
                    with T.vf(
                        vf_id="HashGatherOutCompute",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        T.vinst.vplaceholder(
                            hashIdxReg, hashIdsLocal[0:1, 0:K_ALIGN],
                            source_op="LOAD_INDEX_AND_CAST_TO_INT32",
                            source_api="DataCopy/AscendC::Cast",
                            reason="conditional_int64_index_load_and_cast_not_in_vfsimulator",
                        )
                        T.vinst.vcvt_s32_to_f32(yReg, hashIdxReg)
                        T.vinst.vplaceholder(
                            yReg,
                            yReg,
                            source_op="HASH_GATHER_NORMALIZED_SCORE",
                            source_api="DataCopy(GatherMask)",
                            reason="indexed_gather_not_in_vfsimulator",
                        )
                        T.vinst.vmuls(yReg, yReg, scalar=ROUTED_SCALING_FACTOR)
                        T.vinst.vplaceholder(
                            yReg,
                            yReg,
                            source_op="CAST_FP32_TO_B16_OR_FP32_IDENTITY",
                            source_api="AscendC::Cast(CAST_RINT)/identity",
                            reason="dtype_conditional_output_cast_not_expressible_in_one_vf",
                        )
                        T.vinst.vsts(yLocal[0:K_ALIGN], yReg)
                with T.vf(
                    vf_id="HashIndexCast",
                    has_barrier=True,
                    vfsim_out_dir=VFSIM_OUT_DIR,
                ):
                    T.vinst.vplaceholder(
                        hashIdxReg, hashIdsLocal[0:1, 0:K_ALIGN],
                        source_op="LOAD_INDEX_AND_CAST_TO_INT32",
                        source_api="DataCopy/AscendC::Cast",
                        reason="conditional_int64_index_load_and_cast_not_in_vfsimulator",
                    )
                    T.vinst.vshrs(hashIdxReg, hashIdxReg, shift=0)
                    T.vinst.vsts(expertIdxLocal[0:K_ALIGN], hashIdxReg)
                    T.vinst.vplaceholder(
                        hashIdxReg,
                        hashIdxReg,
                        source_op="CAST_INT64_TO_INT32_OR_INT32_IDENTITY",
                        source_api="AscendC::Cast(CAST_NONE)/identity",
                        reason="dtype_conditional_index_cast_not_expressible_in_one_vf",
                    )
            else:
                if GROUP_COUNT == 1:
                    with T.vf(
                        vf_id="TopKComputeSort",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        for _sortLoop in T.serial(expertLoops):
                            T.vinst.vlds(scoreReg, scoreLocal[0:EXPERT_ALIGN])
                            T.vinst.vmuls(scoreReg, scoreReg, scalar=1.0)
                            T.vinst.vsts(sortedScoreLocal[0:EXPERT_ALIGN], scoreReg)
                            T.vinst.vplaceholder(
                                scoreReg,
                                scoreReg,
                                source_op="SORT_EXPERT_SCORE_INDEX",
                                source_api="AscendC::Sort<float, true>",
                                reason="sort_not_in_vfsimulator",
                            )
                    T.copy(indexLocal[0:EXPERT_ALIGN], sortedIndexLocal[0:EXPERT_ALIGN])
                else:
                    with T.vf(
                        vf_id="SortInGroup",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        for _group in T.serial(GROUP_COUNT):
                            T.vinst.vlds(scoreReg, scoreLocal[0:EXPERT_ALIGN])
                            T.vinst.vmuls(scoreReg, scoreReg, scalar=1.0)
                            T.vinst.vsts(sortedScoreLocal[0:EXPERT_ALIGN], scoreReg)
                            T.vinst.vplaceholder(
                                scoreReg,
                                scoreReg,
                                source_op="SORT32_OR_GENERAL_IN_GROUP",
                                source_api="AscendC::Sort32/Sort<float, true>",
                                reason="tiling_conditional_sort_not_in_vfsimulator",
                            )
                    T.copy(indexLocal[0:EXPERT_ALIGN], sortedIndexLocal[0:EXPERT_ALIGN])

                    with T.vf(
                        vf_id="SelectTopKGroupIndex",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        for _group in T.serial(GROUP_COUNT):
                            T.vinst.vlds(scoreReg, sortedScoreLocal[0:EXPERT_ALIGN])
                            T.vinst.vmuls(scoreReg, scoreReg, scalar=1.0)
                            T.vinst.vsts(groupScoreLocal[0:GROUP_COUNT], scoreReg)
                            T.vinst.vplaceholder(
                                scoreReg,
                                scoreReg,
                                source_op="DIST_DINTLV_GROUP_TOP2",
                                source_api="DataCopy(LoadDist::DIST_DINTLV_B32)",
                                reason="load_distribution_not_in_vfsimulator",
                            )
                            T.vinst.vplaceholder(
                                scoreReg,
                                scoreReg,
                                source_op="GROUP_SCORE_MAX_OR_TOP2_SUM",
                                source_api="PairReduceMax/PairReduceSum",
                                reason="group_score_reduction_not_in_vfsimulator",
                            )
                        T.vinst.vlds(scoreReg, groupScoreLocal[0:GROUP_COUNT])
                        T.vinst.vmuls(scoreReg, scoreReg, scalar=1.0)
                        T.vinst.vsts(groupScoreLocal[0:GROUP_COUNT], scoreReg)
                        T.vinst.vplaceholder(
                            scoreReg,
                            scoreReg,
                            source_op="SORT_GROUP_SCORE",
                            source_api="AscendC::Sort<float, true>",
                            reason="sort_not_in_vfsimulator",
                        )
                        T.vinst.vplaceholder(
                            scoreReg,
                            scoreReg,
                            source_op="SELECT_TOP_K_GROUP_INDEX",
                            source_api="SelectTopKAfterSort",
                            reason="top-k group index extraction is unavailable in vfsimulator",
                        )

                    with T.vf(
                        vf_id="FinalSortByKGroup",
                        has_barrier=True,
                        vfsim_out_dir=VFSIM_OUT_DIR,
                    ):
                        for _quartet in T.serial(T.ceildiv(K_GROUP, 4)):
                            T.vinst.vlds(scoreReg, sortedScoreLocal[0:EXPERT_ALIGN])
                            T.vinst.vmuls(scoreReg, scoreReg, scalar=1.0)
                            T.vinst.vsts(sortedScoreLocal[0:EXPERT_ALIGN], scoreReg)
                            T.vinst.vplaceholder(
                                scoreReg,
                                scoreReg,
                                source_op="MRG_SORT_SELECTED_GROUPS",
                                source_api="AscendC::MrgSort",
                                reason="merge_sort_not_in_vfsimulator",
                            )
                    if VMS_COUNT > 0:
                        with T.vf(
                            vf_id="FinalSortAfterKGroup",
                            has_barrier=True,
                            vfsim_out_dir=VFSIM_OUT_DIR,
                        ):
                            for _mergeLevel in T.serial(VMS_COUNT):
                                T.vinst.vlds(scoreReg, sortedScoreLocal[0:EXPERT_ALIGN])
                                T.vinst.vmuls(scoreReg, scoreReg, scalar=1.0)
                                T.vinst.vsts(sortedScoreLocal[0:EXPERT_ALIGN], scoreReg)
                                T.vinst.vplaceholder(
                                    scoreReg,
                                    scoreReg,
                                    source_op="MRG_SORT_SELECTED_GROUPS",
                                    source_api="AscendC::MrgSort",
                                    reason="merge_sort_not_in_vfsimulator",
                                )

                if SMALL_K == 1:
                    if NEED_NORM == 1:
                        with T.vf(
                            vf_id="GatherOutComputeSmallK",
                            has_barrier=True,
                            vfsim_out_dir=VFSIM_OUT_DIR,
                        ):
                            T.vinst.vlds(idxReg, sortedIndexLocal[0:K_ALIGN])
                            T.vinst.vcvt_s32_to_f32(yReg, idxReg)
                            T.vinst.vplaceholder(
                                yReg,
                                yReg,
                                source_op="GATHER_NORMALIZED_SCORE",
                                source_api="DataCopy(GatherMask)",
                                reason="indexed_gather_not_in_vfsimulator",
                            )
                            T.vinst.vcadd(sumReg, yReg)
                            T.vinst.vadds(sumReg, sumReg, scalar=EPSILON)
                            T.vinst.vdiv(yReg, yReg, sumReg)
                            T.vinst.vmuls(yReg, yReg, scalar=ROUTED_SCALING_FACTOR)
                            T.vinst.vplaceholder(
                                idxReg,
                                idxReg,
                                source_op="ADJUST_PADDED_EXPERT_INDEX_IF_NEEDED",
                                source_api="Muls/Add/Sub/identity",
                                reason="tiling_conditional_index_adjustment_not_in_vfsimulator",
                            )
                            T.vinst.vplaceholder(
                                yReg,
                                yReg,
                                source_op="CAST_FP32_TO_B16_OR_FP32_IDENTITY",
                                source_api="AscendC::Cast(CAST_RINT)/identity",
                                reason="dtype_conditional_output_cast_not_expressible_in_one_vf",
                            )
                            T.vinst.vsts(yLocal[0:K_ALIGN], yReg)
                    else:
                        with T.vf(
                            vf_id="GatherOutComputeSmallK",
                            has_barrier=True,
                            vfsim_out_dir=VFSIM_OUT_DIR,
                        ):
                            T.vinst.vlds(idxReg, sortedIndexLocal[0:K_ALIGN])
                            T.vinst.vcvt_s32_to_f32(yReg, idxReg)
                            T.vinst.vplaceholder(
                                yReg,
                                yReg,
                                source_op="GATHER_NORMALIZED_SCORE",
                                source_api="DataCopy(GatherMask)",
                                reason="indexed_gather_not_in_vfsimulator",
                            )
                            T.vinst.vmuls(yReg, yReg, scalar=ROUTED_SCALING_FACTOR)
                            T.vinst.vplaceholder(
                                idxReg,
                                idxReg,
                                source_op="ADJUST_PADDED_EXPERT_INDEX_IF_NEEDED",
                                source_api="Muls/Add/Sub/identity",
                                reason="tiling_conditional_index_adjustment_not_in_vfsimulator",
                            )
                            T.vinst.vplaceholder(
                                yReg,
                                yReg,
                                source_op="CAST_FP32_TO_B16_OR_FP32_IDENTITY",
                                source_api="AscendC::Cast(CAST_RINT)/identity",
                                reason="dtype_conditional_output_cast_not_expressible_in_one_vf",
                            )
                            T.vinst.vsts(yLocal[0:K_ALIGN], yReg)
                    T.copy(sortedIndexLocal[0:K], expertIdxLocal[0:K])
                else:
                    if NEED_NORM == 1:
                        with T.vf(
                            vf_id="GatherOutComputeLargeKAccumulate",
                            has_barrier=True,
                            vfsim_out_dir=VFSIM_OUT_DIR,
                        ):
                            for _kLoop in T.serial(T.ceildiv(K, VL_FP32)):
                                T.vinst.vlds(idxReg, sortedIndexLocal[0:K_ALIGN])
                                T.vinst.vplaceholder(
                                    scoreReg,
                                    idxReg,
                                    source_op="LARGE_K_GATHER_AND_ACCUMULATE",
                                    source_api="DataCopyGather",
                                    reason="indexed_gather_not_in_vfsimulator",
                                )
                                T.vinst.vadd(sumReg, sumReg, scoreReg)
                            T.vinst.vcadd(sumReg, sumReg)
                            T.vinst.vadds(sumReg, sumReg, scalar=EPSILON)
                            T.vinst.vsts(selectedScoreLocal[0:1], sumReg)

                        with T.vf(
                            vf_id="GatherOutComputeLargeKWrite",
                            has_barrier=True,
                            vfsim_out_dir=VFSIM_OUT_DIR,
                        ):
                            for _kLoop in T.serial(T.ceildiv(K, VL_FP32)):
                                T.vinst.vlds(idxReg, sortedIndexLocal[0:K_ALIGN])
                                T.vinst.vcvt_s32_to_f32(yReg, idxReg)
                                T.vinst.vplaceholder(
                                    yReg,
                                    yReg,
                                    source_op="GATHER_NORMALIZED_SCORE",
                                    source_api="DataCopy(GatherMask)",
                                    reason="indexed_gather_not_in_vfsimulator",
                                )
                                T.vinst.vlds(sumReg, selectedScoreLocal[0:1])
                                T.vinst.vdiv(yReg, yReg, sumReg)
                                T.vinst.vmuls(yReg, yReg, scalar=ROUTED_SCALING_FACTOR)
                                T.vinst.vplaceholder(
                                    idxReg,
                                    idxReg,
                                    source_op="ADJUST_PADDED_EXPERT_INDEX_IF_NEEDED",
                                    source_api="Muls/Add/Sub/identity",
                                    reason="tiling_conditional_index_adjustment_not_in_vfsimulator",
                                )
                                T.vinst.vplaceholder(
                                    yReg,
                                    yReg,
                                    source_op="CAST_FP32_TO_B16_OR_FP32_IDENTITY",
                                    source_api="AscendC::Cast(CAST_RINT)/identity",
                                    reason="dtype_conditional_output_cast_not_expressible_in_one_vf",
                                )
                                T.vinst.vsts(yLocal[0:K_ALIGN], yReg)
                    else:
                        with T.vf(
                            vf_id="GatherOutComputeLargeKAccumulate",
                            has_barrier=True,
                            vfsim_out_dir=VFSIM_OUT_DIR,
                        ):
                            # The Arch35 no-renorm kernels still execute their
                            # first gather/add loop even though the accumulated
                            # value is not consumed by the output loop.
                            for _kLoop in T.serial(T.ceildiv(K, VL_FP32)):
                                T.vinst.vlds(idxReg, sortedIndexLocal[0:K_ALIGN])
                                T.vinst.vplaceholder(
                                    scoreReg,
                                    idxReg,
                                    source_op="LARGE_K_GATHER_AND_ACCUMULATE",
                                    source_api="DataCopyGather",
                                    reason="indexed_gather_not_in_vfsimulator",
                                )
                                T.vinst.vadd(sumReg, sumReg, scoreReg)

                        with T.vf(
                            vf_id="GatherOutComputeLargeKWrite",
                            has_barrier=True,
                            vfsim_out_dir=VFSIM_OUT_DIR,
                        ):
                            for _kLoop in T.serial(T.ceildiv(K, VL_FP32)):
                                T.vinst.vlds(idxReg, sortedIndexLocal[0:K_ALIGN])
                                T.vinst.vcvt_s32_to_f32(yReg, idxReg)
                                T.vinst.vplaceholder(
                                    yReg,
                                    yReg,
                                    source_op="GATHER_NORMALIZED_SCORE",
                                    source_api="DataCopy(GatherMask)",
                                    reason="indexed_gather_not_in_vfsimulator",
                                )
                                T.vinst.vmuls(yReg, yReg, scalar=ROUTED_SCALING_FACTOR)
                                T.vinst.vplaceholder(
                                    idxReg,
                                    idxReg,
                                    source_op="ADJUST_PADDED_EXPERT_INDEX_IF_NEEDED",
                                    source_api="Muls/Add/Sub/identity",
                                    reason="tiling_conditional_index_adjustment_not_in_vfsimulator",
                                )
                                T.vinst.vplaceholder(
                                    yReg,
                                    yReg,
                                    source_op="CAST_FP32_TO_B16_OR_FP32_IDENTITY",
                                    source_api="AscendC::Cast(CAST_RINT)/identity",
                                    reason="dtype_conditional_output_cast_not_expressible_in_one_vf",
                                )
                                T.vinst.vsts(yLocal[0:K_ALIGN], yReg)
                    T.copy(sortedIndexLocal[0:K], expertIdxLocal[0:K])

            T.copy(yLocal[0:K], y[row:row + 1, 0:K])
            T.copy(expertIdxLocal[0:K], expertIdx[row:row + 1, 0:K])
