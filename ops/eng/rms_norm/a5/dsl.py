# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""A5/Arch35 RmsNorm DSL kernels with source-aligned VF stages."""

from __future__ import annotations

from core.frontend.dsl import T


(
    ROW,
    COL,
    NUM_CORES,
    BLOCK_FACTOR,
    NUM_COL_ALIGN,
    UB_FACTOR,
    ROW_FACTOR,
    COL_BUFFER_LENGTH,
    REDUCE_KIND,
    REDUCE_PARTIAL_LOOPS,
    REDUCE_FINAL_INPUTS,
    GAMMA_IS_FP32,
    AVG_FACTOR,
    EPSILON,
    VFSIM_OUT_DIR,
    X_BYTES,
    GAMMA_BYTES,
) = T.define_symbol(17)
dtype_x, dtype_gamma, dtype_y, dtype_rstd = T.define_symbol(4)

VL_FP32 = 64


@T.prim_func
def rms_norm_normal_fp32(
    x: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_y),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
):
    with T.task("rms_norm_normal", grid=(NUM_CORES,), core_type="AIV") as core_id:
        rowStart = core_id * BLOCK_FACTOR
        rowEnd = T.min(rowStart + BLOCK_FACTOR, ROW)
        coreRows = rowEnd - rowStart

        yLocal = T.alloc.ub((2 * UB_FACTOR, NUM_COL_ALIGN), dtype_y)
        reduceLocal = T.alloc.ub((2 * UB_FACTOR,), "float32")
        partialLocal = T.alloc.ub((2 * UB_FACTOR, REDUCE_PARTIAL_LOOPS), "float32")

        xReg = T.alloc.reg((VL_FP32,), "float32")
        xFoldReg = T.alloc.reg((VL_FP32,), "float32")
        sumReg = T.alloc.reg((VL_FP32,), "float32")
        partialReg = T.alloc.reg((VL_FP32,), "float32")
        varReg = T.alloc.reg((VL_FP32,), "float32")
        rReg = T.alloc.reg((VL_FP32,), "float32")
        tReg = T.alloc.reg((VL_FP32,), "float32")
        t1Reg = T.alloc.reg((VL_FP32,), "float32")
        sReg = T.alloc.reg((VL_FP32,), "float32")
        rstdReg = T.alloc.reg((VL_FP32,), "float32")
        oneReg = T.alloc.reg((VL_FP32,), "float32")
        gammaReg = T.alloc.reg((VL_FP32,), "float32")
        outReg = T.alloc.reg((VL_FP32,), "float32")

        gammaLocal = T.compute.data_copy_pad(
            gamma[0:COL],
            overload="ext_params",
            block_count=1,
            block_len=COL * GAMMA_BYTES,
            src_stride=0,
            dst_stride=0,
            is_pad=False,
            shape=(NUM_COL_ALIGN,),
            dtype=dtype_gamma,
            mem_loc="UB",
            pipeline_role="rms_norm_gamma_copy_in",
        )
        blockLoops = T.ceildiv(coreRows, UB_FACTOR)
        for blockLoop in T.serial(blockLoops):
            chunkRowStart = rowStart + blockLoop * UB_FACTOR
            chunkRowEnd = T.min(chunkRowStart + UB_FACTOR, rowEnd)
            chunkRows = chunkRowEnd - chunkRowStart
            slot = blockLoop % 2
            slotRow = slot * UB_FACTOR
            xLocal = T.compute.data_copy_pad(
                x[chunkRowStart:chunkRowEnd, 0:COL],
                overload="ext_params",
                block_count=chunkRows,
                block_len=COL * X_BYTES,
                src_stride=0,
                dst_stride=(NUM_COL_ALIGN - COL) * X_BYTES // 32,
                is_pad=False,
                shape=(UB_FACTOR, NUM_COL_ALIGN),
                dtype=dtype_x,
                mem_loc="UB",
                pipeline_role="rms_norm_x_copy_in",
            )

            if REDUCE_KIND == 1:
                with T.vf(
                    vf_id="CalculateSquareReduceSum",
                    has_barrier=True,
                    vfsim_out_dir=VFSIM_OUT_DIR,
                ):
                    for row in T.serial(chunkRows):
                        T.vinst.vlds(xReg, xLocal[row:row + 1, 0:NUM_COL_ALIGN])
                        T.vinst.vmul(xReg, xReg, xReg)
                        T.vinst.vcadd(sumReg, xReg)
                        T.vinst.vsts(reduceLocal[slotRow + row:slotRow + row + 1], sumReg)
                        T.vinst.vplaceholder(
                            sumReg,
                            sumReg,
                            source_op="VSTS_DIST_FIRST_ELEMENT_B32",
                            source_api="DataCopy<StoreDist::DIST_FIRST_ELEMENT_B32>",
                            reason="store_distribution_not_in_vfsimulator",
                        )
            elif REDUCE_KIND == 2:
                with T.vf(
                    vf_id="CalculateSquareReduceSum",
                    has_barrier=True,
                    vfsim_out_dir=VFSIM_OUT_DIR,
                ):
                    for row in T.serial(chunkRows):
                        T.vinst.vlds(xReg, xLocal[row:row + 1, 0:VL_FP32])
                        T.vinst.vlds(xFoldReg, xLocal[row:row + 1, VL_FP32:NUM_COL_ALIGN])
                        T.vinst.vmul(xReg, xReg, xReg)
                        T.vinst.vmul(xFoldReg, xFoldReg, xFoldReg)
                        T.vinst.vshls(xFoldReg, xFoldReg, shift=0)
                        T.vinst.vadd(sumReg, xReg, xFoldReg)
                        T.vinst.vcadd(sumReg, sumReg)
                        T.vinst.vsts(reduceLocal[slotRow + row:slotRow + row + 1], sumReg)
                        T.vinst.vplaceholder(
                            sumReg,
                            sumReg,
                            source_op="VSTS_DIST_FIRST_ELEMENT_B32",
                            source_api="DataCopy<StoreDist::DIST_FIRST_ELEMENT_B32>",
                            reason="store_distribution_not_in_vfsimulator",
                        )
            else:
                with T.vf(
                    vf_id="CalculateSquareReduceSum",
                    has_barrier=True,
                    vfsim_out_dir=VFSIM_OUT_DIR,
                ):
                    for row in T.serial(chunkRows):
                        for partial in T.serial(REDUCE_PARTIAL_LOOPS):
                            T.vinst.vlds(
                                xReg,
                                xLocal[row:row + 1, 0:NUM_COL_ALIGN],
                            )
                            T.vinst.vmul(xReg, xReg, xReg)
                            T.vinst.vcadd(sumReg, xReg)
                            T.vinst.vsts(partialLocal[slotRow + row:slotRow + row + 1, partial:partial + 1], sumReg)
                            T.vinst.vplaceholder(
                                sumReg,
                                sumReg,
                                source_op="VSTS_DIST_FIRST_ELEMENT_B32",
                                source_api="DataCopy<StoreDist::DIST_FIRST_ELEMENT_B32>",
                                reason="store_distribution_not_in_vfsimulator",
                            )
                        T.vinst.vplaceholder(
                            sumReg,
                            sumReg,
                            source_op="MEM_BAR_VST_VLD",
                            source_api="LocalMemBar<VEC_STORE,VEC_LOAD>",
                            reason="local_memory_barrier_not_in_vfsimulator",
                        )
                        T.vinst.vdup(sumReg, scalar=0.0)
                        for finalInput in T.serial(REDUCE_FINAL_INPUTS):
                            T.vinst.vlds(
                                partialReg,
                                partialLocal[
                                    slotRow + row:slotRow + row + 1,
                                    finalInput * 64:finalInput * 64 + 64,
                                ],
                            )
                            T.vinst.vadd(sumReg, sumReg, partialReg)
                        T.vinst.vcadd(sumReg, sumReg)
                        T.vinst.vsts(reduceLocal[slotRow + row:slotRow + row + 1], sumReg)

            with T.vf(
                vf_id="ComputeRstdNewtonRaphson",
                has_barrier=True,
                vfsim_out_dir=VFSIM_OUT_DIR,
            ):
                for row in T.serial(chunkRows):
                    T.vinst.vlds(varReg, reduceLocal[slotRow + row:slotRow + row + 1])
                    T.vinst.vmuls(varReg, varReg, scalar=AVG_FACTOR)
                    T.vinst.vdup(oneReg, scalar=1.0)
                    T.vinst.vdup(t1Reg, scalar=1.5)
                    T.vinst.vdup(sReg, scalar=1.0)
                    T.vinst.vadds(varReg, varReg, scalar=EPSILON)
                    T.vinst.vdiv(rReg, oneReg, varReg)
                    T.vinst.vplaceholder(
                        rReg,
                        rReg,
                        source_op="VSQRT",
                        source_api="Sqrt",
                        reason="sqrt_not_in_vfsimulator",
                    )
                    T.vinst.vmuls(tReg, varReg, scalar=-0.5)
                    T.vinst.vmul(tReg, tReg, rReg)
                    T.vinst.vplaceholder(
                        t1Reg,
                        t1Reg,
                        source_op="VMULA_NEWTON_STEP_1",
                        source_api="Mula(t1,t,y)",
                        reason="vector_mula_not_in_vfsimulator",
                    )
                    T.vinst.vmul(rstdReg, rReg, t1Reg)
                    T.vinst.vplaceholder(
                        rstdReg,
                        rstdReg,
                        source_op="NEWTON_CORRECTION_AND_SPECIAL_SELECT",
                        source_api="Muls/Mula/CompareScalar/Select",
                        reason="mula_and_compare_select_sequence_not_in_vfsimulator",
                    )
                    T.vinst.vsts(reduceLocal[slotRow + row:slotRow + row + 1], rstdReg)

            T.compute.data_copy_pad(
                reduceLocal[slotRow:slotRow + chunkRows],
                overload="ext_params",
                block_count=1,
                block_len=chunkRows * 4,
                src_stride=0,
                dst_stride=0,
                shape=(chunkRows, 1),
                dtype="float32",
                mem_loc="GM",
                workspace="rms_norm_rstd",
                workspace_slot=core_id * T.ceildiv(BLOCK_FACTOR, UB_FACTOR) + blockLoop,
                pipeline_role="rms_norm_rstd_copy_out",
            )

            with T.vf(
                vf_id="ComputeY",
                has_barrier=True,
                vfsim_out_dir=VFSIM_OUT_DIR,
            ):
                for row in T.serial(chunkRows):
                    T.vinst.vlds(rstdReg, reduceLocal[slotRow + row:slotRow + row + 1])
                    T.vinst.vplaceholder(
                        rstdReg,
                        rstdReg,
                        source_op="VLDS_DIST_BRC_B32",
                        source_api="DataCopy<LoadDist::DIST_BRC_B32>",
                        reason="load_distribution_not_in_vfsimulator",
                    )
                    for colLoop in T.serial(T.ceildiv(COL, VL_FP32)):
                        T.vinst.vlds(xReg, xLocal[row:row + 1, 0:NUM_COL_ALIGN])
                        T.vinst.vmul(outReg, xReg, rstdReg)
                        T.vinst.vlds(gammaReg, gammaLocal[0:NUM_COL_ALIGN])
                        T.vinst.vmul(outReg, outReg, gammaReg)
                        T.vinst.vsts(yLocal[slotRow + row:slotRow + row + 1, 0:NUM_COL_ALIGN], outReg)

            T.compute.data_copy_pad(
                yLocal[slotRow:slotRow + chunkRows, 0:COL],
                overload="ext_params",
                block_count=chunkRows,
                block_len=COL * X_BYTES,
                src_stride=(NUM_COL_ALIGN - COL) * X_BYTES // 32,
                dst_stride=0,
                shape=(chunkRows, COL),
                dtype=dtype_y,
                mem_loc="GM",
                workspace="rms_norm_y",
                workspace_slot=core_id * T.ceildiv(BLOCK_FACTOR, UB_FACTOR) + blockLoop,
                pipeline_role="rms_norm_y_copy_out",
            )


@T.prim_func
def rms_norm_normal_fp16(
    x: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_y),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
):
    with T.task("rms_norm_normal", grid=(NUM_CORES,), core_type="AIV") as core_id:
        rowStart = core_id * BLOCK_FACTOR
        rowEnd = T.min(rowStart + BLOCK_FACTOR, ROW)
        coreRows = rowEnd - rowStart
        yLocal = T.alloc.ub((2 * UB_FACTOR, NUM_COL_ALIGN), dtype_y)
        reduceLocal = T.alloc.ub((2 * UB_FACTOR,), "float32")
        partialLocal = T.alloc.ub((2 * UB_FACTOR, REDUCE_PARTIAL_LOOPS), "float32")

        xB16Reg = T.alloc.reg((VL_FP32,), "float32")
        xReg = T.alloc.reg((VL_FP32,), "float32")
        xFoldB16Reg = T.alloc.reg((VL_FP32,), "float32")
        xFoldReg = T.alloc.reg((VL_FP32,), "float32")
        sumReg = T.alloc.reg((VL_FP32,), "float32")
        partialReg = T.alloc.reg((VL_FP32,), "float32")
        varReg = T.alloc.reg((VL_FP32,), "float32")
        rReg = T.alloc.reg((VL_FP32,), "float32")
        tReg = T.alloc.reg((VL_FP32,), "float32")
        t1Reg = T.alloc.reg((VL_FP32,), "float32")
        sReg = T.alloc.reg((VL_FP32,), "float32")
        rstdReg = T.alloc.reg((VL_FP32,), "float32")
        oneReg = T.alloc.reg((VL_FP32,), "float32")
        gammaB16Reg = T.alloc.reg((VL_FP32,), "float32")
        gammaReg = T.alloc.reg((VL_FP32,), "float32")
        outReg = T.alloc.reg((VL_FP32,), "float32")
        outB16Reg = T.alloc.reg((VL_FP32,), "float32")

        gammaLocal = T.compute.data_copy_pad(
            gamma[0:COL],
            overload="ext_params",
            block_count=1,
            block_len=COL * GAMMA_BYTES,
            src_stride=0,
            dst_stride=0,
            is_pad=False,
            shape=(NUM_COL_ALIGN,),
            dtype=dtype_gamma,
            mem_loc="UB",
            pipeline_role="rms_norm_gamma_copy_in",
        )
        blockLoops = T.ceildiv(coreRows, UB_FACTOR)
        for blockLoop in T.serial(blockLoops):
            chunkRowStart = rowStart + blockLoop * UB_FACTOR
            chunkRowEnd = T.min(chunkRowStart + UB_FACTOR, rowEnd)
            chunkRows = chunkRowEnd - chunkRowStart
            slot = blockLoop % 2
            slotRow = slot * UB_FACTOR
            xLocal = T.compute.data_copy_pad(
                x[chunkRowStart:chunkRowEnd, 0:COL],
                overload="ext_params",
                block_count=chunkRows,
                block_len=COL * X_BYTES,
                src_stride=0,
                dst_stride=(NUM_COL_ALIGN - COL) * X_BYTES // 32,
                is_pad=False,
                shape=(UB_FACTOR, NUM_COL_ALIGN),
                dtype=dtype_x,
                mem_loc="UB",
                pipeline_role="rms_norm_x_copy_in",
            )

            if REDUCE_KIND == 1:
                with T.vf(vf_id="CalculateSquareReduceSum", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                    for row in T.serial(chunkRows):
                        T.vinst.vlds(xB16Reg, xLocal[row:row + 1, 0:NUM_COL_ALIGN])
                        T.vinst.vcvt_f16_to_f32(xReg, xB16Reg)
                        T.vinst.vmul(xReg, xReg, xReg)
                        T.vinst.vcadd(sumReg, xReg)
                        T.vinst.vsts(reduceLocal[slotRow + row:slotRow + row + 1], sumReg)
            elif REDUCE_KIND == 2:
                with T.vf(vf_id="CalculateSquareReduceSum", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                    for row in T.serial(chunkRows):
                        T.vinst.vlds(xB16Reg, xLocal[row:row + 1, 0:VL_FP32])
                        T.vinst.vcvt_f16_to_f32(xReg, xB16Reg)
                        T.vinst.vlds(xFoldB16Reg, xLocal[row:row + 1, VL_FP32:NUM_COL_ALIGN])
                        T.vinst.vcvt_f16_to_f32(xFoldReg, xFoldB16Reg)
                        T.vinst.vmul(xReg, xReg, xReg)
                        T.vinst.vmul(xFoldReg, xFoldReg, xFoldReg)
                        T.vinst.vshls(xFoldReg, xFoldReg, shift=0)
                        T.vinst.vadd(sumReg, xReg, xFoldReg)
                        T.vinst.vcadd(sumReg, sumReg)
                        T.vinst.vsts(reduceLocal[slotRow + row:slotRow + row + 1], sumReg)
            else:
                with T.vf(vf_id="CalculateSquareReduceSum", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                    for row in T.serial(chunkRows):
                        for partial in T.serial(REDUCE_PARTIAL_LOOPS):
                            T.vinst.vlds(xB16Reg, xLocal[row:row + 1, 0:NUM_COL_ALIGN])
                            T.vinst.vcvt_f16_to_f32(xReg, xB16Reg)
                            T.vinst.vmul(xReg, xReg, xReg)
                            T.vinst.vcadd(sumReg, xReg)
                            T.vinst.vsts(partialLocal[slotRow + row:slotRow + row + 1, partial:partial + 1], sumReg)
                        T.vinst.vplaceholder(
                            sumReg,
                            sumReg,
                            source_op="MEM_BAR_VST_VLD",
                            source_api="LocalMemBar<VEC_STORE,VEC_LOAD>",
                            reason="local_memory_barrier_not_in_vfsimulator",
                        )
                        T.vinst.vdup(sumReg, scalar=0.0)
                        for finalInput in T.serial(REDUCE_FINAL_INPUTS):
                            T.vinst.vlds(
                                partialReg,
                                partialLocal[slotRow + row:slotRow + row + 1, finalInput * 64:finalInput * 64 + 64],
                            )
                            T.vinst.vadd(sumReg, sumReg, partialReg)
                        T.vinst.vcadd(sumReg, sumReg)
                        T.vinst.vsts(reduceLocal[slotRow + row:slotRow + row + 1], sumReg)

            with T.vf(vf_id="ComputeRstdNewtonRaphson", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                for row in T.serial(chunkRows):
                    T.vinst.vlds(varReg, reduceLocal[slotRow + row:slotRow + row + 1])
                    T.vinst.vmuls(varReg, varReg, scalar=AVG_FACTOR)
                    T.vinst.vdup(oneReg, scalar=1.0)
                    T.vinst.vdup(t1Reg, scalar=1.5)
                    T.vinst.vdup(sReg, scalar=1.0)
                    T.vinst.vadds(varReg, varReg, scalar=EPSILON)
                    T.vinst.vdiv(rReg, oneReg, varReg)
                    T.vinst.vplaceholder(
                        rReg,
                        rReg,
                        source_op="VSQRT",
                        source_api="Sqrt",
                        reason="sqrt_not_in_vfsimulator",
                    )
                    T.vinst.vmuls(tReg, varReg, scalar=-0.5)
                    T.vinst.vmul(tReg, tReg, rReg)
                    T.vinst.vplaceholder(
                        t1Reg,
                        t1Reg,
                        source_op="VMULA_NEWTON_STEP_1",
                        source_api="Mula(t1,t,y)",
                        reason="vector_mula_not_in_vfsimulator",
                    )
                    T.vinst.vmul(rstdReg, rReg, t1Reg)
                    T.vinst.vplaceholder(
                        rstdReg,
                        rstdReg,
                        source_op="NEWTON_CORRECTION_AND_SPECIAL_SELECT",
                        source_api="Muls/Mula/CompareScalar/Select",
                        reason="mula_and_compare_select_sequence_not_in_vfsimulator",
                    )
                    T.vinst.vsts(reduceLocal[slotRow + row:slotRow + row + 1], rstdReg)

            T.compute.data_copy_pad(
                reduceLocal[slotRow:slotRow + chunkRows],
                overload="ext_params",
                block_count=1,
                block_len=chunkRows * 4,
                src_stride=0,
                dst_stride=0,
                shape=(chunkRows, 1),
                dtype="float32",
                mem_loc="GM",
                workspace="rms_norm_rstd",
                workspace_slot=core_id * T.ceildiv(BLOCK_FACTOR, UB_FACTOR) + blockLoop,
                pipeline_role="rms_norm_rstd_copy_out",
            )

            if GAMMA_IS_FP32 == 1:
                with T.vf(vf_id="ComputeY", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                    for row in T.serial(chunkRows):
                        T.vinst.vlds(rstdReg, reduceLocal[slotRow + row:slotRow + row + 1])
                        T.vinst.vplaceholder(
                            rstdReg,
                            rstdReg,
                            source_op="VLDS_DIST_BRC_B32",
                            source_api="DataCopy<LoadDist::DIST_BRC_B32>",
                            reason="load_distribution_not_in_vfsimulator",
                        )
                        for colLoop in T.serial(T.ceildiv(COL, VL_FP32)):
                            T.vinst.vlds(xB16Reg, xLocal[row:row + 1, 0:NUM_COL_ALIGN])
                            T.vinst.vcvt_f16_to_f32(xReg, xB16Reg)
                            T.vinst.vmul(outReg, xReg, rstdReg)
                            T.vinst.vlds(gammaReg, gammaLocal[0:NUM_COL_ALIGN])
                            T.vinst.vmul(outReg, outReg, gammaReg)
                            T.vinst.vcvt_f32_to_f16(outB16Reg, outReg)
                            T.vinst.vsts(yLocal[slotRow + row:slotRow + row + 1, 0:NUM_COL_ALIGN], outB16Reg)
            else:
                with T.vf(vf_id="ComputeY", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                    for row in T.serial(chunkRows):
                        T.vinst.vlds(rstdReg, reduceLocal[slotRow + row:slotRow + row + 1])
                        T.vinst.vplaceholder(
                            rstdReg,
                            rstdReg,
                            source_op="VLDS_DIST_BRC_B32",
                            source_api="DataCopy<LoadDist::DIST_BRC_B32>",
                            reason="load_distribution_not_in_vfsimulator",
                        )
                        for colLoop in T.serial(T.ceildiv(COL, VL_FP32)):
                            T.vinst.vlds(xB16Reg, xLocal[row:row + 1, 0:NUM_COL_ALIGN])
                            T.vinst.vcvt_f16_to_f32(xReg, xB16Reg)
                            T.vinst.vmul(outReg, xReg, rstdReg)
                            T.vinst.vlds(gammaB16Reg, gammaLocal[0:NUM_COL_ALIGN])
                            T.vinst.vcvt_f16_to_f32(gammaReg, gammaB16Reg)
                            T.vinst.vmul(outReg, outReg, gammaReg)
                            T.vinst.vcvt_f32_to_f16(outB16Reg, outReg)
                            T.vinst.vsts(yLocal[slotRow + row:slotRow + row + 1, 0:NUM_COL_ALIGN], outB16Reg)

            T.compute.data_copy_pad(
                yLocal[slotRow:slotRow + chunkRows, 0:COL],
                overload="ext_params",
                block_count=chunkRows,
                block_len=COL * X_BYTES,
                src_stride=(NUM_COL_ALIGN - COL) * X_BYTES // 32,
                dst_stride=0,
                shape=(chunkRows, COL),
                dtype=dtype_y,
                mem_loc="GM",
                workspace="rms_norm_y",
                workspace_slot=core_id * T.ceildiv(BLOCK_FACTOR, UB_FACTOR) + blockLoop,
                pipeline_role="rms_norm_y_copy_out",
            )


@T.prim_func
def rms_norm_normal_bf16(
    x: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_y),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
):
    with T.task("rms_norm_normal", grid=(NUM_CORES,), core_type="AIV") as core_id:
        rowStart = core_id * BLOCK_FACTOR
        rowEnd = T.min(rowStart + BLOCK_FACTOR, ROW)
        coreRows = rowEnd - rowStart
        yLocal = T.alloc.ub((2 * UB_FACTOR, NUM_COL_ALIGN), dtype_y)
        reduceLocal = T.alloc.ub((2 * UB_FACTOR,), "float32")
        partialLocal = T.alloc.ub((2 * UB_FACTOR, REDUCE_PARTIAL_LOOPS), "float32")

        xReg = T.alloc.reg((VL_FP32,), "float32")
        xFoldReg = T.alloc.reg((VL_FP32,), "float32")
        sumReg = T.alloc.reg((VL_FP32,), "float32")
        partialReg = T.alloc.reg((VL_FP32,), "float32")
        varReg = T.alloc.reg((VL_FP32,), "float32")
        rReg = T.alloc.reg((VL_FP32,), "float32")
        tReg = T.alloc.reg((VL_FP32,), "float32")
        t1Reg = T.alloc.reg((VL_FP32,), "float32")
        sReg = T.alloc.reg((VL_FP32,), "float32")
        rstdReg = T.alloc.reg((VL_FP32,), "float32")
        oneReg = T.alloc.reg((VL_FP32,), "float32")
        gammaReg = T.alloc.reg((VL_FP32,), "float32")
        outReg = T.alloc.reg((VL_FP32,), "float32")

        gammaLocal = T.compute.data_copy_pad(
            gamma[0:COL],
            overload="ext_params",
            block_count=1,
            block_len=COL * GAMMA_BYTES,
            src_stride=0,
            dst_stride=0,
            is_pad=False,
            shape=(NUM_COL_ALIGN,),
            dtype=dtype_gamma,
            mem_loc="UB",
            pipeline_role="rms_norm_gamma_copy_in",
        )
        blockLoops = T.ceildiv(coreRows, UB_FACTOR)
        for blockLoop in T.serial(blockLoops):
            chunkRowStart = rowStart + blockLoop * UB_FACTOR
            chunkRowEnd = T.min(chunkRowStart + UB_FACTOR, rowEnd)
            chunkRows = chunkRowEnd - chunkRowStart
            slot = blockLoop % 2
            slotRow = slot * UB_FACTOR
            xLocal = T.compute.data_copy_pad(
                x[chunkRowStart:chunkRowEnd, 0:COL],
                overload="ext_params",
                block_count=chunkRows,
                block_len=COL * X_BYTES,
                src_stride=0,
                dst_stride=(NUM_COL_ALIGN - COL) * X_BYTES // 32,
                is_pad=False,
                shape=(UB_FACTOR, NUM_COL_ALIGN),
                dtype=dtype_x,
                mem_loc="UB",
                pipeline_role="rms_norm_x_copy_in",
            )

            if REDUCE_KIND == 1:
                with T.vf(vf_id="CalculateSquareReduceSum", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                    for row in T.serial(chunkRows):
                        T.vinst.vlds(xReg, xLocal[row:row + 1, 0:NUM_COL_ALIGN])
                        T.vinst.vplaceholder(
                            xReg,
                            xReg,
                            source_op="CAST_BF16_TO_FP32",
                            source_api="Cast<float,bfloat16_t>",
                            reason="bf16_conversion_not_in_vfsimulator",
                        )
                        T.vinst.vmul(xReg, xReg, xReg)
                        T.vinst.vcadd(sumReg, xReg)
                        T.vinst.vsts(reduceLocal[slotRow + row:slotRow + row + 1], sumReg)
            elif REDUCE_KIND == 2:
                with T.vf(vf_id="CalculateSquareReduceSum", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                    for row in T.serial(chunkRows):
                        T.vinst.vlds(xReg, xLocal[row:row + 1, 0:VL_FP32])
                        T.vinst.vplaceholder(
                            xReg,
                            xReg,
                            source_op="CAST_BF16_TO_FP32",
                            source_api="Cast<float,bfloat16_t>",
                            reason="bf16_conversion_not_in_vfsimulator",
                        )
                        T.vinst.vlds(xFoldReg, xLocal[row:row + 1, VL_FP32:NUM_COL_ALIGN])
                        T.vinst.vplaceholder(
                            xFoldReg,
                            xFoldReg,
                            source_op="CAST_BF16_TO_FP32",
                            source_api="Cast<float,bfloat16_t>",
                            reason="bf16_conversion_not_in_vfsimulator",
                        )
                        T.vinst.vmul(xReg, xReg, xReg)
                        T.vinst.vmul(xFoldReg, xFoldReg, xFoldReg)
                        T.vinst.vshls(xFoldReg, xFoldReg, shift=0)
                        T.vinst.vadd(sumReg, xReg, xFoldReg)
                        T.vinst.vcadd(sumReg, sumReg)
                        T.vinst.vsts(reduceLocal[slotRow + row:slotRow + row + 1], sumReg)
            else:
                with T.vf(vf_id="CalculateSquareReduceSum", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                    for row in T.serial(chunkRows):
                        for partial in T.serial(REDUCE_PARTIAL_LOOPS):
                            T.vinst.vlds(xReg, xLocal[row:row + 1, 0:NUM_COL_ALIGN])
                            T.vinst.vplaceholder(
                                xReg,
                                xReg,
                                source_op="CAST_BF16_TO_FP32",
                                source_api="Cast<float,bfloat16_t>",
                                reason="bf16_conversion_not_in_vfsimulator",
                            )
                            T.vinst.vmul(xReg, xReg, xReg)
                            T.vinst.vcadd(sumReg, xReg)
                            T.vinst.vsts(partialLocal[slotRow + row:slotRow + row + 1, partial:partial + 1], sumReg)
                        T.vinst.vplaceholder(
                            sumReg,
                            sumReg,
                            source_op="MEM_BAR_VST_VLD",
                            source_api="LocalMemBar<VEC_STORE,VEC_LOAD>",
                            reason="local_memory_barrier_not_in_vfsimulator",
                        )
                        T.vinst.vdup(sumReg, scalar=0.0)
                        for finalInput in T.serial(REDUCE_FINAL_INPUTS):
                            T.vinst.vlds(
                                partialReg,
                                partialLocal[slotRow + row:slotRow + row + 1, finalInput * 64:finalInput * 64 + 64],
                            )
                            T.vinst.vadd(sumReg, sumReg, partialReg)
                        T.vinst.vcadd(sumReg, sumReg)
                        T.vinst.vsts(reduceLocal[slotRow + row:slotRow + row + 1], sumReg)

            with T.vf(vf_id="ComputeRstdNewtonRaphson", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                for row in T.serial(chunkRows):
                    T.vinst.vlds(varReg, reduceLocal[slotRow + row:slotRow + row + 1])
                    T.vinst.vmuls(varReg, varReg, scalar=AVG_FACTOR)
                    T.vinst.vdup(oneReg, scalar=1.0)
                    T.vinst.vdup(t1Reg, scalar=1.5)
                    T.vinst.vdup(sReg, scalar=1.0)
                    T.vinst.vadds(varReg, varReg, scalar=EPSILON)
                    T.vinst.vdiv(rReg, oneReg, varReg)
                    T.vinst.vplaceholder(
                        rReg,
                        rReg,
                        source_op="VSQRT",
                        source_api="Sqrt",
                        reason="sqrt_not_in_vfsimulator",
                    )
                    T.vinst.vmuls(tReg, varReg, scalar=-0.5)
                    T.vinst.vmul(tReg, tReg, rReg)
                    T.vinst.vplaceholder(
                        t1Reg,
                        t1Reg,
                        source_op="VMULA_NEWTON_STEP_1",
                        source_api="Mula(t1,t,y)",
                        reason="vector_mula_not_in_vfsimulator",
                    )
                    T.vinst.vmul(rstdReg, rReg, t1Reg)
                    T.vinst.vplaceholder(
                        rstdReg,
                        rstdReg,
                        source_op="NEWTON_CORRECTION_AND_SPECIAL_SELECT",
                        source_api="Muls/Mula/CompareScalar/Select",
                        reason="mula_and_compare_select_sequence_not_in_vfsimulator",
                    )
                    T.vinst.vsts(reduceLocal[slotRow + row:slotRow + row + 1], rstdReg)

            T.compute.data_copy_pad(
                reduceLocal[slotRow:slotRow + chunkRows],
                overload="ext_params",
                block_count=1,
                block_len=chunkRows * 4,
                src_stride=0,
                dst_stride=0,
                shape=(chunkRows, 1),
                dtype="float32",
                mem_loc="GM",
                workspace="rms_norm_rstd",
                workspace_slot=core_id * T.ceildiv(BLOCK_FACTOR, UB_FACTOR) + blockLoop,
                pipeline_role="rms_norm_rstd_copy_out",
            )

            if GAMMA_IS_FP32 == 1:
                with T.vf(vf_id="ComputeY", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                    for row in T.serial(chunkRows):
                        T.vinst.vlds(rstdReg, reduceLocal[slotRow + row:slotRow + row + 1])
                        T.vinst.vplaceholder(
                            rstdReg,
                            rstdReg,
                            source_op="VLDS_DIST_BRC_B32",
                            source_api="DataCopy<LoadDist::DIST_BRC_B32>",
                            reason="load_distribution_not_in_vfsimulator",
                        )
                        for colLoop in T.serial(T.ceildiv(COL, VL_FP32)):
                            T.vinst.vlds(xReg, xLocal[row:row + 1, 0:NUM_COL_ALIGN])
                            T.vinst.vplaceholder(
                                xReg,
                                xReg,
                                source_op="CAST_BF16_TO_FP32",
                                source_api="Cast<float,bfloat16_t>",
                                reason="bf16_conversion_not_in_vfsimulator",
                            )
                            T.vinst.vmul(outReg, xReg, rstdReg)
                            T.vinst.vlds(gammaReg, gammaLocal[0:NUM_COL_ALIGN])
                            T.vinst.vmul(outReg, outReg, gammaReg)
                            T.vinst.vplaceholder(
                                outReg,
                                outReg,
                                source_op="CAST_FP32_TO_BF16",
                                source_api="Cast<bfloat16_t,float>",
                                reason="bf16_conversion_not_in_vfsimulator",
                            )
                            T.vinst.vsts(yLocal[slotRow + row:slotRow + row + 1, 0:NUM_COL_ALIGN], outReg)
            else:
                with T.vf(vf_id="ComputeY", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                    for row in T.serial(chunkRows):
                        T.vinst.vlds(rstdReg, reduceLocal[slotRow + row:slotRow + row + 1])
                        T.vinst.vplaceholder(
                            rstdReg,
                            rstdReg,
                            source_op="VLDS_DIST_BRC_B32",
                            source_api="DataCopy<LoadDist::DIST_BRC_B32>",
                            reason="load_distribution_not_in_vfsimulator",
                        )
                        for colLoop in T.serial(T.ceildiv(COL, VL_FP32)):
                            T.vinst.vlds(xReg, xLocal[row:row + 1, 0:NUM_COL_ALIGN])
                            T.vinst.vplaceholder(
                                xReg,
                                xReg,
                                source_op="CAST_BF16_TO_FP32",
                                source_api="Cast<float,bfloat16_t>",
                                reason="bf16_conversion_not_in_vfsimulator",
                            )
                            T.vinst.vmul(outReg, xReg, rstdReg)
                            T.vinst.vlds(gammaReg, gammaLocal[0:NUM_COL_ALIGN])
                            T.vinst.vplaceholder(
                                gammaReg,
                                gammaReg,
                                source_op="CAST_BF16_TO_FP32",
                                source_api="Cast<float,bfloat16_t>",
                                reason="bf16_conversion_not_in_vfsimulator",
                            )
                            T.vinst.vmul(outReg, outReg, gammaReg)
                            T.vinst.vplaceholder(
                                outReg,
                                outReg,
                                source_op="CAST_FP32_TO_BF16",
                                source_api="Cast<bfloat16_t,float>",
                                reason="bf16_conversion_not_in_vfsimulator",
                            )
                            T.vinst.vsts(yLocal[slotRow + row:slotRow + row + 1, 0:NUM_COL_ALIGN], outReg)

            T.compute.data_copy_pad(
                yLocal[slotRow:slotRow + chunkRows, 0:COL],
                overload="ext_params",
                block_count=chunkRows,
                block_len=COL * X_BYTES,
                src_stride=(NUM_COL_ALIGN - COL) * X_BYTES // 32,
                dst_stride=0,
                shape=(chunkRows, COL),
                dtype=dtype_y,
                mem_loc="GM",
                workspace="rms_norm_y",
                workspace_slot=core_id * T.ceildiv(BLOCK_FACTOR, UB_FACTOR) + blockLoop,
                pipeline_role="rms_norm_y_copy_out",
            )


@T.prim_func
def rms_norm_split_fp32(
    x: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_y),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
):
    with T.task("rms_norm_split_d", grid=(NUM_CORES,), core_type="AIV") as core_id:
        rowStart = core_id * BLOCK_FACTOR
        rowEnd = T.min(rowStart + BLOCK_FACTOR, ROW)
        coreRows = rowEnd - rowStart
        yLocal = T.alloc.ub((2 * COL_BUFFER_LENGTH,), dtype_y)
        rstdLocal = T.alloc.ub((ROW_FACTOR,), "float32")
        partialLocal = T.alloc.ub((ROW_FACTOR, T.ceildiv(COL, UB_FACTOR)), "float32")
        xReg = T.alloc.reg((VL_FP32,), "float32")
        xReg2 = T.alloc.reg((VL_FP32,), "float32")
        sumReg = T.alloc.reg((VL_FP32,), "float32")
        partialReg = T.alloc.reg((VL_FP32,), "float32")
        oneReg = T.alloc.reg((VL_FP32,), "float32")
        gammaReg = T.alloc.reg((VL_FP32,), "float32")
        rstdReg = T.alloc.reg((VL_FP32,), "float32")
        outReg = T.alloc.reg((VL_FP32,), "float32")

        rowRepeats = T.ceildiv(coreRows, ROW_FACTOR)
        for rowRepeat in T.serial(rowRepeats):
            groupStart = rowStart + rowRepeat * ROW_FACTOR
            groupEnd = T.min(groupStart + ROW_FACTOR, rowEnd)
            groupRows = groupEnd - groupStart
            with T.vf(vf_id="InitRstd", has_barrier=False, vfsim_out_dir=VFSIM_OUT_DIR):
                T.vinst.vdup(sumReg, scalar=0.0)
                T.vinst.vsts(rstdLocal[0:groupRows], sumReg)

            colRepeats = T.ceildiv(COL, UB_FACTOR)
            for row in T.serial(groupRows):
                for colRepeat in T.serial(colRepeats):
                    colStart = colRepeat * UB_FACTOR
                    colEnd = T.min(colStart + UB_FACTOR, COL)
                    colCount = colEnd - colStart
                    slot = colRepeat % 2
                    slotOffset = slot * COL_BUFFER_LENGTH
                    xFormerLocal = T.compute.data_copy_pad(
                        x[groupStart + row:groupStart + row + 1, colStart:colEnd],
                        overload="ext_params",
                        block_count=1,
                        block_len=colCount * X_BYTES,
                        src_stride=0,
                        dst_stride=0,
                        is_pad=True,
                        right_padding=T.ceildiv(colCount * X_BYTES, 32) * 32 // X_BYTES - colCount,
                        shape=(COL_BUFFER_LENGTH,),
                        dtype=dtype_x,
                        mem_loc="UB",
                        pipeline_role="rms_norm_split_former_x_copy_in",
                    )
                    with T.vf(vf_id="ComputeFormerImplV2", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                        for vectorPair in T.serial(T.ceildiv(colCount, 2 * VL_FP32)):
                            T.vinst.vlds(xReg, xFormerLocal[0:colCount])
                            T.vinst.vlds(xReg2, xFormerLocal[0:colCount])
                            T.vinst.vmul(xReg, xReg, xReg)
                            T.vinst.vmul(xReg2, xReg2, xReg2)
                            T.vinst.vadd(xReg, xReg, xReg2)
                            T.vinst.vcadd(sumReg, xReg)
                            T.vinst.vsts(partialLocal[row:row + 1, colRepeat:colRepeat + 1], sumReg)
                        T.vinst.vplaceholder(
                            sumReg,
                            sumReg,
                            source_op="MEM_BAR_VST_VLD",
                            source_api="LocalMemBar<VEC_STORE,VEC_LOAD>",
                            reason="local_memory_barrier_not_in_vfsimulator",
                        )
                with T.vf(vf_id="ComputeMultiLevelRstd", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                    T.vinst.vdup(sumReg, scalar=0.0)
                    for partial in T.serial(colRepeats):
                        T.vinst.vlds(partialReg, partialLocal[row:row + 1, partial:partial + 1])
                        T.vinst.vadd(sumReg, sumReg, partialReg)
                    T.vinst.vcadd(sumReg, sumReg)
                    T.vinst.vsts(rstdLocal[row:row + 1], sumReg)

            with T.vf(vf_id="ComputeRstd", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                for row in T.serial(groupRows):
                    T.vinst.vlds(sumReg, rstdLocal[row:row + 1])
                    T.vinst.vmuls(sumReg, sumReg, scalar=AVG_FACTOR)
                    T.vinst.vadds(sumReg, sumReg, scalar=EPSILON)
                    T.vinst.vplaceholder(
                        sumReg,
                        sumReg,
                        source_op="VSQRT",
                        source_api="Sqrt",
                        reason="sqrt_not_in_vfsimulator",
                    )
                    T.vinst.vdup(oneReg, scalar=1.0)
                    T.vinst.vdiv(rstdReg, oneReg, sumReg)
                    T.vinst.vsts(rstdLocal[row:row + 1], rstdReg)

            for colRepeat in T.serial(colRepeats):
                colStart = colRepeat * UB_FACTOR
                colEnd = T.min(colStart + UB_FACTOR, COL)
                colCount = colEnd - colStart
                slot = colRepeat % 2
                slotOffset = slot * COL_BUFFER_LENGTH
                gammaChunkLocal = T.compute.data_copy_pad(
                    gamma[colStart:colEnd],
                    overload="ext_params",
                    block_count=1,
                    block_len=colCount * GAMMA_BYTES,
                    src_stride=0,
                    dst_stride=0,
                    is_pad=False,
                    shape=(COL_BUFFER_LENGTH,),
                    dtype=dtype_gamma,
                    mem_loc="UB",
                    pipeline_role="rms_norm_split_gamma_copy_in",
                )
                for row in T.serial(groupRows):
                    xLatterLocal = T.compute.data_copy_pad(
                        x[groupStart + row:groupStart + row + 1, colStart:colEnd],
                        overload="ext_params",
                        block_count=1,
                        block_len=colCount * X_BYTES,
                        src_stride=0,
                        dst_stride=0,
                        is_pad=True,
                        right_padding=0,
                        shape=(COL_BUFFER_LENGTH,),
                        dtype=dtype_x,
                        mem_loc="UB",
                        pipeline_role="rms_norm_split_latter_x_copy_in",
                    )
                    with T.vf(vf_id="ComputeLatterY", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                        T.vinst.vlds(rstdReg, rstdLocal[row:row + 1])
                        T.vinst.vplaceholder(
                            rstdReg,
                            rstdReg,
                            source_op="VLDS_DIST_BRC_B32",
                            source_api="DataCopy<LoadDist::DIST_BRC_B32>",
                            reason="load_distribution_not_in_vfsimulator",
                        )
                        for vectorLoop in T.serial(T.ceildiv(colCount, VL_FP32)):
                            T.vinst.vlds(xReg, xLatterLocal[0:colCount])
                            T.vinst.vmul(outReg, xReg, rstdReg)
                            T.vinst.vlds(gammaReg, gammaChunkLocal[0:colCount])
                            T.vinst.vmul(outReg, outReg, gammaReg)
                            T.vinst.vsts(yLocal[slotOffset:slotOffset + colCount], outReg)
                    T.compute.data_copy_pad(
                        yLocal[slotOffset:slotOffset + colCount],
                        overload="ext_params",
                        block_count=1,
                        block_len=colCount * X_BYTES,
                        src_stride=0,
                        dst_stride=0,
                        shape=(colCount,),
                        dtype=dtype_y,
                        mem_loc="GM",
                        workspace="rms_norm_y",
                        workspace_slot=(
                            (core_id * rowRepeats + rowRepeat) * colRepeats * ROW_FACTOR
                            + colRepeat * ROW_FACTOR
                            + row
                        ),
                        pipeline_role="rms_norm_split_y_copy_out",
                    )
            T.compute.data_copy_pad(
                rstdLocal[0:groupRows],
                overload="ext_params",
                block_count=1,
                block_len=groupRows * 4,
                src_stride=0,
                dst_stride=0,
                shape=(groupRows, 1),
                dtype="float32",
                mem_loc="GM",
                workspace="rms_norm_rstd",
                workspace_slot=core_id * rowRepeats + rowRepeat,
                pipeline_role="rms_norm_split_rstd_copy_out",
            )


@T.prim_func
def rms_norm_split_fp16(
    x: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_y),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
):
    with T.task("rms_norm_split_d", grid=(NUM_CORES,), core_type="AIV") as core_id:
        rowStart = core_id * BLOCK_FACTOR
        rowEnd = T.min(rowStart + BLOCK_FACTOR, ROW)
        coreRows = rowEnd - rowStart
        yLocal = T.alloc.ub((2 * COL_BUFFER_LENGTH,), dtype_y)
        rstdLocal = T.alloc.ub((ROW_FACTOR,), "float32")
        partialLocal = T.alloc.ub((ROW_FACTOR, T.ceildiv(COL, UB_FACTOR)), "float32")
        xB16Reg = T.alloc.reg((VL_FP32,), "float32")
        xB16Reg2 = T.alloc.reg((VL_FP32,), "float32")
        xReg = T.alloc.reg((VL_FP32,), "float32")
        xReg2 = T.alloc.reg((VL_FP32,), "float32")
        sumReg = T.alloc.reg((VL_FP32,), "float32")
        partialReg = T.alloc.reg((VL_FP32,), "float32")
        oneReg = T.alloc.reg((VL_FP32,), "float32")
        gammaB16Reg = T.alloc.reg((VL_FP32,), "float32")
        gammaReg = T.alloc.reg((VL_FP32,), "float32")
        rstdReg = T.alloc.reg((VL_FP32,), "float32")
        outReg = T.alloc.reg((VL_FP32,), "float32")
        outB16Reg = T.alloc.reg((VL_FP32,), "float32")

        rowRepeats = T.ceildiv(coreRows, ROW_FACTOR)
        for rowRepeat in T.serial(rowRepeats):
            groupStart = rowStart + rowRepeat * ROW_FACTOR
            groupEnd = T.min(groupStart + ROW_FACTOR, rowEnd)
            groupRows = groupEnd - groupStart
            with T.vf(vf_id="InitRstd", has_barrier=False, vfsim_out_dir=VFSIM_OUT_DIR):
                T.vinst.vdup(sumReg, scalar=0.0)
                T.vinst.vsts(rstdLocal[0:groupRows], sumReg)
            colRepeats = T.ceildiv(COL, UB_FACTOR)
            for row in T.serial(groupRows):
                for colRepeat in T.serial(colRepeats):
                    colStart = colRepeat * UB_FACTOR
                    colEnd = T.min(colStart + UB_FACTOR, COL)
                    colCount = colEnd - colStart
                    slot = colRepeat % 2
                    slotOffset = slot * COL_BUFFER_LENGTH
                    xFormerLocal = T.compute.data_copy_pad(
                        x[groupStart + row:groupStart + row + 1, colStart:colEnd],
                        overload="ext_params",
                        block_count=1,
                        block_len=colCount * X_BYTES,
                        src_stride=0,
                        dst_stride=0,
                        is_pad=True,
                        right_padding=T.ceildiv(colCount * X_BYTES, 32) * 32 // X_BYTES - colCount,
                        shape=(COL_BUFFER_LENGTH,),
                        dtype=dtype_x,
                        mem_loc="UB",
                        pipeline_role="rms_norm_split_former_x_copy_in",
                    )
                    with T.vf(vf_id="ComputeFormerImplV2", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                        for vectorPair in T.serial(T.ceildiv(colCount, 2 * VL_FP32)):
                            T.vinst.vlds(xB16Reg, xFormerLocal[0:colCount])
                            T.vinst.vlds(xB16Reg2, xFormerLocal[0:colCount])
                            T.vinst.vcvt_f16_to_f32(xReg, xB16Reg)
                            T.vinst.vcvt_f16_to_f32(xReg2, xB16Reg2)
                            T.vinst.vmul(xReg, xReg, xReg)
                            T.vinst.vmul(xReg2, xReg2, xReg2)
                            T.vinst.vadd(xReg, xReg, xReg2)
                            T.vinst.vcadd(sumReg, xReg)
                            T.vinst.vsts(partialLocal[row:row + 1, colRepeat:colRepeat + 1], sumReg)
                        T.vinst.vplaceholder(
                            sumReg,
                            sumReg,
                            source_op="MEM_BAR_VST_VLD",
                            source_api="LocalMemBar<VEC_STORE,VEC_LOAD>",
                            reason="local_memory_barrier_not_in_vfsimulator",
                        )
                with T.vf(vf_id="ComputeMultiLevelRstd", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                    T.vinst.vdup(sumReg, scalar=0.0)
                    for partial in T.serial(colRepeats):
                        T.vinst.vlds(partialReg, partialLocal[row:row + 1, partial:partial + 1])
                        T.vinst.vadd(sumReg, sumReg, partialReg)
                    T.vinst.vcadd(sumReg, sumReg)
                    T.vinst.vsts(rstdLocal[row:row + 1], sumReg)
            with T.vf(vf_id="ComputeRstd", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                for row in T.serial(groupRows):
                    T.vinst.vlds(sumReg, rstdLocal[row:row + 1])
                    T.vinst.vmuls(sumReg, sumReg, scalar=AVG_FACTOR)
                    T.vinst.vadds(sumReg, sumReg, scalar=EPSILON)
                    T.vinst.vplaceholder(
                        sumReg,
                        sumReg,
                        source_op="VSQRT",
                        source_api="Sqrt",
                        reason="sqrt_not_in_vfsimulator",
                    )
                    T.vinst.vdup(oneReg, scalar=1.0)
                    T.vinst.vdiv(rstdReg, oneReg, sumReg)
                    T.vinst.vsts(rstdLocal[row:row + 1], rstdReg)
            for colRepeat in T.serial(colRepeats):
                colStart = colRepeat * UB_FACTOR
                colEnd = T.min(colStart + UB_FACTOR, COL)
                colCount = colEnd - colStart
                slot = colRepeat % 2
                slotOffset = slot * COL_BUFFER_LENGTH
                gammaChunkLocal = T.compute.data_copy_pad(
                    gamma[colStart:colEnd],
                    overload="ext_params",
                    block_count=1,
                    block_len=colCount * GAMMA_BYTES,
                    src_stride=0,
                    dst_stride=0,
                    is_pad=False,
                    shape=(COL_BUFFER_LENGTH,),
                    dtype=dtype_gamma,
                    mem_loc="UB",
                    pipeline_role="rms_norm_split_gamma_copy_in",
                )
                for row in T.serial(groupRows):
                    xLatterLocal = T.compute.data_copy_pad(
                        x[groupStart + row:groupStart + row + 1, colStart:colEnd],
                        overload="ext_params",
                        block_count=1,
                        block_len=colCount * X_BYTES,
                        src_stride=0,
                        dst_stride=0,
                        is_pad=True,
                        right_padding=0,
                        shape=(COL_BUFFER_LENGTH,),
                        dtype=dtype_x,
                        mem_loc="UB",
                        pipeline_role="rms_norm_split_latter_x_copy_in",
                    )
                    if GAMMA_IS_FP32 == 1:
                        with T.vf(vf_id="ComputeLatterY", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                            T.vinst.vlds(rstdReg, rstdLocal[row:row + 1])
                            T.vinst.vplaceholder(
                                rstdReg,
                                rstdReg,
                                source_op="VLDS_DIST_BRC_B32",
                                source_api="DataCopy<LoadDist::DIST_BRC_B32>",
                                reason="load_distribution_not_in_vfsimulator",
                            )
                            for vectorLoop in T.serial(T.ceildiv(colCount, VL_FP32)):
                                T.vinst.vlds(xB16Reg, xLatterLocal[0:colCount])
                                T.vinst.vcvt_f16_to_f32(xReg, xB16Reg)
                                T.vinst.vmul(outReg, xReg, rstdReg)
                                T.vinst.vlds(gammaReg, gammaChunkLocal[0:colCount])
                                T.vinst.vmul(outReg, outReg, gammaReg)
                                T.vinst.vcvt_f32_to_f16(outB16Reg, outReg)
                                T.vinst.vsts(yLocal[slotOffset:slotOffset + colCount], outB16Reg)
                    else:
                        with T.vf(vf_id="ComputeLatterY", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                            T.vinst.vlds(rstdReg, rstdLocal[row:row + 1])
                            T.vinst.vplaceholder(
                                rstdReg,
                                rstdReg,
                                source_op="VLDS_DIST_BRC_B32",
                                source_api="DataCopy<LoadDist::DIST_BRC_B32>",
                                reason="load_distribution_not_in_vfsimulator",
                            )
                            for vectorLoop in T.serial(T.ceildiv(colCount, VL_FP32)):
                                T.vinst.vlds(xB16Reg, xLatterLocal[0:colCount])
                                T.vinst.vcvt_f16_to_f32(xReg, xB16Reg)
                                T.vinst.vmul(outReg, xReg, rstdReg)
                                T.vinst.vlds(gammaB16Reg, gammaChunkLocal[0:colCount])
                                T.vinst.vcvt_f16_to_f32(gammaReg, gammaB16Reg)
                                T.vinst.vmul(outReg, outReg, gammaReg)
                                T.vinst.vcvt_f32_to_f16(outB16Reg, outReg)
                                T.vinst.vsts(yLocal[slotOffset:slotOffset + colCount], outB16Reg)
                    T.compute.data_copy_pad(
                        yLocal[slotOffset:slotOffset + colCount],
                        overload="ext_params",
                        block_count=1,
                        block_len=colCount * X_BYTES,
                        src_stride=0,
                        dst_stride=0,
                        shape=(colCount,),
                        dtype=dtype_y,
                        mem_loc="GM",
                        workspace="rms_norm_y",
                        workspace_slot=(
                            (core_id * rowRepeats + rowRepeat) * colRepeats * ROW_FACTOR
                            + colRepeat * ROW_FACTOR
                            + row
                        ),
                        pipeline_role="rms_norm_split_y_copy_out",
                    )
            T.compute.data_copy_pad(
                rstdLocal[0:groupRows],
                overload="ext_params",
                block_count=1,
                block_len=groupRows * 4,
                src_stride=0,
                dst_stride=0,
                shape=(groupRows, 1),
                dtype="float32",
                mem_loc="GM",
                workspace="rms_norm_rstd",
                workspace_slot=core_id * rowRepeats + rowRepeat,
                pipeline_role="rms_norm_split_rstd_copy_out",
            )


@T.prim_func
def rms_norm_split_bf16(
    x: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_y),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
):
    with T.task("rms_norm_split_d", grid=(NUM_CORES,), core_type="AIV") as core_id:
        rowStart = core_id * BLOCK_FACTOR
        rowEnd = T.min(rowStart + BLOCK_FACTOR, ROW)
        coreRows = rowEnd - rowStart
        yLocal = T.alloc.ub((2 * COL_BUFFER_LENGTH,), dtype_y)
        rstdLocal = T.alloc.ub((ROW_FACTOR,), "float32")
        partialLocal = T.alloc.ub((ROW_FACTOR, T.ceildiv(COL, UB_FACTOR)), "float32")
        xReg = T.alloc.reg((VL_FP32,), "float32")
        xReg2 = T.alloc.reg((VL_FP32,), "float32")
        sumReg = T.alloc.reg((VL_FP32,), "float32")
        partialReg = T.alloc.reg((VL_FP32,), "float32")
        oneReg = T.alloc.reg((VL_FP32,), "float32")
        gammaReg = T.alloc.reg((VL_FP32,), "float32")
        rstdReg = T.alloc.reg((VL_FP32,), "float32")
        outReg = T.alloc.reg((VL_FP32,), "float32")

        rowRepeats = T.ceildiv(coreRows, ROW_FACTOR)
        for rowRepeat in T.serial(rowRepeats):
            groupStart = rowStart + rowRepeat * ROW_FACTOR
            groupEnd = T.min(groupStart + ROW_FACTOR, rowEnd)
            groupRows = groupEnd - groupStart
            with T.vf(vf_id="InitRstd", has_barrier=False, vfsim_out_dir=VFSIM_OUT_DIR):
                T.vinst.vdup(sumReg, scalar=0.0)
                T.vinst.vsts(rstdLocal[0:groupRows], sumReg)
            colRepeats = T.ceildiv(COL, UB_FACTOR)
            for row in T.serial(groupRows):
                for colRepeat in T.serial(colRepeats):
                    colStart = colRepeat * UB_FACTOR
                    colEnd = T.min(colStart + UB_FACTOR, COL)
                    colCount = colEnd - colStart
                    slot = colRepeat % 2
                    slotOffset = slot * COL_BUFFER_LENGTH
                    xFormerLocal = T.compute.data_copy_pad(
                        x[groupStart + row:groupStart + row + 1, colStart:colEnd],
                        overload="ext_params",
                        block_count=1,
                        block_len=colCount * X_BYTES,
                        src_stride=0,
                        dst_stride=0,
                        is_pad=True,
                        right_padding=T.ceildiv(colCount * X_BYTES, 32) * 32 // X_BYTES - colCount,
                        shape=(COL_BUFFER_LENGTH,),
                        dtype=dtype_x,
                        mem_loc="UB",
                        pipeline_role="rms_norm_split_former_x_copy_in",
                    )
                    with T.vf(vf_id="ComputeFormerImplV2", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                        for vectorPair in T.serial(T.ceildiv(colCount, 2 * VL_FP32)):
                            T.vinst.vlds(xReg, xFormerLocal[0:colCount])
                            T.vinst.vlds(xReg2, xFormerLocal[0:colCount])
                            T.vinst.vplaceholder(
                                xReg,
                                xReg,
                                source_op="CAST_BF16_TO_FP32",
                                source_api="Cast<float,bfloat16_t>",
                                reason="bf16_conversion_not_in_vfsimulator",
                            )
                            T.vinst.vplaceholder(
                                xReg2,
                                xReg2,
                                source_op="CAST_BF16_TO_FP32",
                                source_api="Cast<float,bfloat16_t>",
                                reason="bf16_conversion_not_in_vfsimulator",
                            )
                            T.vinst.vmul(xReg, xReg, xReg)
                            T.vinst.vmul(xReg2, xReg2, xReg2)
                            T.vinst.vadd(xReg, xReg, xReg2)
                            T.vinst.vcadd(sumReg, xReg)
                            T.vinst.vsts(partialLocal[row:row + 1, colRepeat:colRepeat + 1], sumReg)
                        T.vinst.vplaceholder(
                            sumReg,
                            sumReg,
                            source_op="MEM_BAR_VST_VLD",
                            source_api="LocalMemBar<VEC_STORE,VEC_LOAD>",
                            reason="local_memory_barrier_not_in_vfsimulator",
                        )
                with T.vf(vf_id="ComputeMultiLevelRstd", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                    T.vinst.vdup(sumReg, scalar=0.0)
                    for partial in T.serial(colRepeats):
                        T.vinst.vlds(partialReg, partialLocal[row:row + 1, partial:partial + 1])
                        T.vinst.vadd(sumReg, sumReg, partialReg)
                    T.vinst.vcadd(sumReg, sumReg)
                    T.vinst.vsts(rstdLocal[row:row + 1], sumReg)
            with T.vf(vf_id="ComputeRstd", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                for row in T.serial(groupRows):
                    T.vinst.vlds(sumReg, rstdLocal[row:row + 1])
                    T.vinst.vmuls(sumReg, sumReg, scalar=AVG_FACTOR)
                    T.vinst.vadds(sumReg, sumReg, scalar=EPSILON)
                    T.vinst.vplaceholder(
                        sumReg,
                        sumReg,
                        source_op="VSQRT",
                        source_api="Sqrt",
                        reason="sqrt_not_in_vfsimulator",
                    )
                    T.vinst.vdup(oneReg, scalar=1.0)
                    T.vinst.vdiv(rstdReg, oneReg, sumReg)
                    T.vinst.vsts(rstdLocal[row:row + 1], rstdReg)
            for colRepeat in T.serial(colRepeats):
                colStart = colRepeat * UB_FACTOR
                colEnd = T.min(colStart + UB_FACTOR, COL)
                colCount = colEnd - colStart
                slot = colRepeat % 2
                slotOffset = slot * COL_BUFFER_LENGTH
                gammaChunkLocal = T.compute.data_copy_pad(
                    gamma[colStart:colEnd],
                    overload="ext_params",
                    block_count=1,
                    block_len=colCount * GAMMA_BYTES,
                    src_stride=0,
                    dst_stride=0,
                    is_pad=False,
                    shape=(COL_BUFFER_LENGTH,),
                    dtype=dtype_gamma,
                    mem_loc="UB",
                    pipeline_role="rms_norm_split_gamma_copy_in",
                )
                for row in T.serial(groupRows):
                    xLatterLocal = T.compute.data_copy_pad(
                        x[groupStart + row:groupStart + row + 1, colStart:colEnd],
                        overload="ext_params",
                        block_count=1,
                        block_len=colCount * X_BYTES,
                        src_stride=0,
                        dst_stride=0,
                        is_pad=True,
                        right_padding=0,
                        shape=(COL_BUFFER_LENGTH,),
                        dtype=dtype_x,
                        mem_loc="UB",
                        pipeline_role="rms_norm_split_latter_x_copy_in",
                    )
                    if GAMMA_IS_FP32 == 1:
                        with T.vf(vf_id="ComputeLatterY", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                            T.vinst.vlds(rstdReg, rstdLocal[row:row + 1])
                            T.vinst.vplaceholder(
                                rstdReg,
                                rstdReg,
                                source_op="VLDS_DIST_BRC_B32",
                                source_api="DataCopy<LoadDist::DIST_BRC_B32>",
                                reason="load_distribution_not_in_vfsimulator",
                            )
                            for vectorLoop in T.serial(T.ceildiv(colCount, VL_FP32)):
                                T.vinst.vlds(xReg, xLatterLocal[0:colCount])
                                T.vinst.vplaceholder(
                                    xReg,
                                    xReg,
                                    source_op="CAST_BF16_TO_FP32",
                                    source_api="Cast<float,bfloat16_t>",
                                    reason="bf16_conversion_not_in_vfsimulator",
                                )
                                T.vinst.vmul(outReg, xReg, rstdReg)
                                T.vinst.vlds(gammaReg, gammaChunkLocal[0:colCount])
                                T.vinst.vmul(outReg, outReg, gammaReg)
                                T.vinst.vplaceholder(
                                    outReg,
                                    outReg,
                                    source_op="CAST_FP32_TO_BF16",
                                    source_api="Cast<bfloat16_t,float>",
                                    reason="bf16_conversion_not_in_vfsimulator",
                                )
                                T.vinst.vsts(yLocal[slotOffset:slotOffset + colCount], outReg)
                    else:
                        with T.vf(vf_id="ComputeLatterY", has_barrier=True, vfsim_out_dir=VFSIM_OUT_DIR):
                            T.vinst.vlds(rstdReg, rstdLocal[row:row + 1])
                            T.vinst.vplaceholder(
                                rstdReg,
                                rstdReg,
                                source_op="VLDS_DIST_BRC_B32",
                                source_api="DataCopy<LoadDist::DIST_BRC_B32>",
                                reason="load_distribution_not_in_vfsimulator",
                            )
                            for vectorLoop in T.serial(T.ceildiv(colCount, VL_FP32)):
                                T.vinst.vlds(xReg, xLatterLocal[0:colCount])
                                T.vinst.vplaceholder(
                                    xReg,
                                    xReg,
                                    source_op="CAST_BF16_TO_FP32",
                                    source_api="Cast<float,bfloat16_t>",
                                    reason="bf16_conversion_not_in_vfsimulator",
                                )
                                T.vinst.vmul(outReg, xReg, rstdReg)
                                T.vinst.vlds(gammaReg, gammaChunkLocal[0:colCount])
                                T.vinst.vplaceholder(
                                    gammaReg,
                                    gammaReg,
                                    source_op="CAST_BF16_TO_FP32",
                                    source_api="Cast<float,bfloat16_t>",
                                    reason="bf16_conversion_not_in_vfsimulator",
                                )
                                T.vinst.vmul(outReg, outReg, gammaReg)
                                T.vinst.vplaceholder(
                                    outReg,
                                    outReg,
                                    source_op="CAST_FP32_TO_BF16",
                                    source_api="Cast<bfloat16_t,float>",
                                    reason="bf16_conversion_not_in_vfsimulator",
                                )
                                T.vinst.vsts(yLocal[slotOffset:slotOffset + colCount], outReg)
                    T.compute.data_copy_pad(
                        yLocal[slotOffset:slotOffset + colCount],
                        overload="ext_params",
                        block_count=1,
                        block_len=colCount * X_BYTES,
                        src_stride=0,
                        dst_stride=0,
                        shape=(colCount,),
                        dtype=dtype_y,
                        mem_loc="GM",
                        workspace="rms_norm_y",
                        workspace_slot=(
                            (core_id * rowRepeats + rowRepeat) * colRepeats * ROW_FACTOR
                            + colRepeat * ROW_FACTOR
                            + row
                        ),
                        pipeline_role="rms_norm_split_y_copy_out",
                    )
            T.compute.data_copy_pad(
                rstdLocal[0:groupRows],
                overload="ext_params",
                block_count=1,
                block_len=groupRows * 4,
                src_stride=0,
                dst_stride=0,
                shape=(groupRows, 1),
                dtype="float32",
                mem_loc="GM",
                workspace="rms_norm_rstd",
                workspace_slot=core_id * rowRepeats + rowRepeat,
                pipeline_role="rms_norm_split_rstd_copy_out",
            )
