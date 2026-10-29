# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""AddRMSNorm A5/Arch35 DSL kernels with source-aligned VF segments.

The VF blocks intentionally mirror the Arch35 RegBase source function layout:

* ``add_rms_norm_regbase.h``:
  ``CalculateXAdd`` -> ``CalculateSquareReduceSum`` ->
  ``ComputeRstdNewtonRaphson`` -> ``CalculateY``.
* ``add_rms_norm_regbase_split_d.h`` and
  ``add_rms_norm_regbase_common.h``:
  ``ComputeFormer`` / ``ComputeFormerImplV2`` -> ``ComputeRstd`` ->
  ``ComputeLatter`` / ``ComputeLatterY``.

Unsupported source VF instructions are represented by ``T.vinst.vplaceholder``
with ``source_op=...``. A placeholder is kept in TS-MIR/trace metadata but is
filtered before invoking the current vfsimulator ISA. This keeps source coverage
auditable without pretending the unsupported instruction has a precise latency.
"""
from __future__ import annotations

from core.frontend.dsl import T

# Runtime-bound symbols.
ROW, COL, NUM_CORES, BLOCK_FACTOR, NUM_COL_ALIGN, ROW_FACTOR = T.define_symbol(6)
dtype_x, dtype_gamma, dtype_rstd = T.define_symbol(3)

# SPLIT_D-specific symbols. ``COL_BUFER_LENGTH`` preserves the source typo used
# by the existing tiling replay.
UB_FACTOR, UB_LOOP, COL_BUFER_LENGTH = T.define_symbol(3)

VL_FP32 = 64
V_LENGTH = 64
EPSILON = 0.000001


@T.prim_func
def addrmsnorm_a5_normal_b16(
    x1: T.Tensor((ROW, COL), dtype_x),
    x2: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_x),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
    x_out: T.Tensor((ROW, COL), dtype_x),
):
    with T.task("addrmsnorm_a5_normal", grid=(NUM_CORES,), core_type="AIV") as core_id:
        row_start = core_id * BLOCK_FACTOR
        row_end = T.min(row_start + BLOCK_FACTOR, ROW)
        curRows = row_end - row_start

        gammaLocal = T.alloc.ub((NUM_COL_ALIGN,), dtype_gamma)
        xLocal1 = T.alloc.ub((ROW_FACTOR, NUM_COL_ALIGN), dtype_x)
        xLocal2 = T.alloc.ub((ROW_FACTOR, NUM_COL_ALIGN), dtype_x)
        xOutLocal = T.alloc.ub((ROW_FACTOR, NUM_COL_ALIGN), dtype_x)
        xFp32Local = T.alloc.ub((ROW_FACTOR, NUM_COL_ALIGN), "float32")
        xReduceLocal = T.alloc.ub((ROW_FACTOR,), "float32")
        binaryAddBuf = T.alloc.ub((ROW_FACTOR, NUM_COL_ALIGN), "float32")
        yLocal = T.alloc.ub((ROW_FACTOR, NUM_COL_ALIGN), dtype_x)
        rstdLocal = T.alloc.ub((ROW_FACTOR,), "float32")

        x1Reg = T.alloc.reg((VL_FP32,), "float32")
        x1RegFp32 = T.alloc.reg((VL_FP32,), "float32")
        x2Reg = T.alloc.reg((VL_FP32,), "float32")
        x2RegFp32 = T.alloc.reg((VL_FP32,), "float32")
        xSum = T.alloc.reg((VL_FP32,), "float32")
        xOutReg = T.alloc.reg((VL_FP32,), "float32")
        x1RowReg = T.alloc.reg((VL_FP32,), "float32")
        x2RowReg = T.alloc.reg((VL_FP32,), "float32")
        gammaReg = T.alloc.reg((VL_FP32,), "float32")
        gammaRegFp32 = T.alloc.reg((VL_FP32,), "float32")
        rstd1Reg = T.alloc.reg((VL_FP32,), "float32")
        rstd2Reg = T.alloc.reg((VL_FP32,), "float32")
        mul1Reg = T.alloc.reg((VL_FP32,), "float32")
        mul1UnrollReg = T.alloc.reg((VL_FP32,), "float32")
        mul2Reg = T.alloc.reg((VL_FP32,), "float32")
        mul2UnrollReg = T.alloc.reg((VL_FP32,), "float32")
        yReg = T.alloc.reg((VL_FP32,), "float32")
        yUnrollReg = T.alloc.reg((VL_FP32,), "float32")
        placeholderReg = T.alloc.reg((VL_FP32,), "float32")

        T.copy(gamma[0:COL], gammaLocal[0:COL])
        T.copy(x1[row_start:row_start + curRows, 0:COL], xLocal1[0:curRows, 0:COL])
        T.copy(x2[row_start:row_start + curRows, 0:COL], xLocal2[0:curRows, 0:COL])

        sreg = curRows * NUM_COL_ALIGN
        xAddLoopCount = T.ceildiv(sreg, VL_FP32)
        with T.vf(vf_id="CalculateXAdd", has_barrier=True):
            for _i in T.serial(xAddLoopCount):
                T.vinst.vplaceholder(placeholderReg, xLocal1, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                T.vinst.vlds(x1Reg, xLocal1)
                T.vinst.vcvt_f16_to_f32(x1RegFp32, x1Reg)
                T.vinst.vlds(x2Reg, xLocal2)
                T.vinst.vcvt_f16_to_f32(x2RegFp32, x2Reg)
                T.vinst.vadd(xSum, x1RegFp32, x2RegFp32)
                T.vinst.vcvt_f32_to_f16(xOutReg, xSum)
                T.vinst.vsts(xOutLocal, xOutReg)
                T.vinst.vsts(xFp32Local, xSum)

        T.copy(xOutLocal[0:curRows, 0:COL], x_out[row_start:row_start + curRows, 0:COL])

        reduceLoopRows = curRows
        reduceLoopCols = T.ceildiv(COL, VL_FP32)
        with T.vf(vf_id="CalculateSquareReduceSum", has_barrier=True):
            for _row in T.serial(reduceLoopRows):
                for _col in T.serial(reduceLoopCols):
                    T.vinst.vplaceholder(placeholderReg, xFp32Local, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                    T.vinst.vlds(x1RowReg, xFp32Local)
                    T.vinst.vmul(mul1Reg, x1RowReg, x1RowReg)
                    T.vinst.vcadd(placeholderReg, mul1Reg)
                    T.vinst.vplaceholder(binaryAddBuf, placeholderReg, source_op="VSTS_DIST_FIRST_ELEMENT_B32", source_api="DataCopy<StoreDist::DIST_FIRST_ELEMENT_B32>", dist="DIST_FIRST_ELEMENT_B32")
                T.vinst.vplaceholder(placeholderReg, binaryAddBuf, source_op="MEM_BAR_VST_VLD", source_api="LocalMemBar<VEC_STORE,VEC_LOAD>")
                T.vinst.vplaceholder(xReduceLocal, binaryAddBuf, source_op="VADD_VCADD_REDUCTION_TREE", source_api="MultiLevelReduceSum", target_sequence="VLDS,VADD,VCADD,VSTS")

        rstdLoopRows = curRows
        with T.vf(vf_id="ComputeRstdNewtonRaphson", has_barrier=True):
            for _row in T.serial(rstdLoopRows):
                T.vinst.vlds(x1RowReg, xReduceLocal)
                T.vinst.vmuls(mul1Reg, x1RowReg, scalar=1.0 / COL)
                T.vinst.vadds(mul1Reg, mul1Reg, scalar=EPSILON)
                T.vinst.vplaceholder(placeholderReg, mul1Reg, source_op="VSQRT", source_api="Sqrt", reason="sqrt_not_in_vfsimulator")
                T.vinst.vdup(x2RowReg, placeholderReg)
                T.vinst.vdiv(rstd1Reg, x2RowReg, placeholderReg)
                T.vinst.vsts(rstdLocal, rstd1Reg)

        T.copy(rstdLocal[0:curRows], rstd[row_start:row_start + curRows, 0:1])

        loopRows = curRows
        loopCols = T.ceildiv(COL, VL_FP32)
        loopRowsFold = loopRows // 2
        loopRowsHasLast = loopRows % 2
        with T.vf(vf_id="CalculateY", has_barrier=True):
            for _row_pair in T.serial(loopRowsFold):
                T.vinst.vplaceholder(rstd1Reg, rstdLocal, source_op="VLDS_DIST_BRC_B32", source_api="DataCopy<LoadDist::DIST_BRC_B32>", dist="DIST_BRC_B32")
                T.vinst.vplaceholder(rstd2Reg, rstdLocal, source_op="VLDS_DIST_BRC_B32", source_api="DataCopy<LoadDist::DIST_BRC_B32>", dist="DIST_BRC_B32")
                for _col in T.serial(loopCols):
                    T.vinst.vplaceholder(placeholderReg, xFp32Local, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                    T.vinst.vlds(x1RowReg, xFp32Local)
                    T.vinst.vlds(x2RowReg, xFp32Local)
                    T.vinst.vmul(mul1Reg, x1RowReg, rstd1Reg)
                    T.vinst.vmul(mul1UnrollReg, x2RowReg, rstd2Reg)
                    T.vinst.vlds(gammaReg, gammaLocal)
                    T.vinst.vcvt_f16_to_f32(gammaRegFp32, gammaReg)
                    T.vinst.vmul(mul2Reg, mul1Reg, gammaRegFp32)
                    T.vinst.vmul(mul2UnrollReg, mul1UnrollReg, gammaRegFp32)
                    T.vinst.vcvt_f32_to_f16(yReg, mul2Reg)
                    T.vinst.vcvt_f32_to_f16(yUnrollReg, mul2UnrollReg)
                    T.vinst.vsts(yLocal, yReg)
                    T.vinst.vsts(yLocal, yUnrollReg)
            for _tail in T.serial(loopRowsHasLast):
                T.vinst.vplaceholder(rstd1Reg, rstdLocal, source_op="VLDS_DIST_BRC_B32", source_api="DataCopy<LoadDist::DIST_BRC_B32>", dist="DIST_BRC_B32")
                for _col in T.serial(loopCols):
                    T.vinst.vplaceholder(placeholderReg, xFp32Local, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                    T.vinst.vlds(x1RowReg, xFp32Local)
                    T.vinst.vmul(mul1Reg, x1RowReg, rstd1Reg)
                    T.vinst.vlds(gammaReg, gammaLocal)
                    T.vinst.vcvt_f16_to_f32(gammaRegFp32, gammaReg)
                    T.vinst.vmul(mul2Reg, mul1Reg, gammaRegFp32)
                    T.vinst.vcvt_f32_to_f16(yReg, mul2Reg)
                    T.vinst.vsts(yLocal, yReg)

        T.copy(yLocal[0:curRows, 0:COL], y[row_start:row_start + curRows, 0:COL])


@T.prim_func
def addrmsnorm_a5_normal_fp32(
    x1: T.Tensor((ROW, COL), dtype_x),
    x2: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_x),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
    x_out: T.Tensor((ROW, COL), dtype_x),
):
    with T.task("addrmsnorm_a5_normal", grid=(NUM_CORES,), core_type="AIV") as core_id:
        row_start = core_id * BLOCK_FACTOR
        row_end = T.min(row_start + BLOCK_FACTOR, ROW)
        curRows = row_end - row_start

        gammaLocal = T.alloc.ub((NUM_COL_ALIGN,), dtype_gamma)
        xLocal1 = T.alloc.ub((ROW_FACTOR, NUM_COL_ALIGN), dtype_x)
        xLocal2 = T.alloc.ub((ROW_FACTOR, NUM_COL_ALIGN), dtype_x)
        xOutLocal = T.alloc.ub((ROW_FACTOR, NUM_COL_ALIGN), dtype_x)
        xFp32Local = T.alloc.ub((ROW_FACTOR, NUM_COL_ALIGN), "float32")
        xReduceLocal = T.alloc.ub((ROW_FACTOR,), "float32")
        binaryAddBuf = T.alloc.ub((ROW_FACTOR, NUM_COL_ALIGN), "float32")
        yLocal = T.alloc.ub((ROW_FACTOR, NUM_COL_ALIGN), dtype_x)
        rstdLocal = T.alloc.ub((ROW_FACTOR,), "float32")

        x1Reg = T.alloc.reg((VL_FP32,), "float32")
        x2Reg = T.alloc.reg((VL_FP32,), "float32")
        xSum = T.alloc.reg((VL_FP32,), "float32")
        gammaReg = T.alloc.reg((VL_FP32,), "float32")
        rstd1Reg = T.alloc.reg((VL_FP32,), "float32")
        rstd2Reg = T.alloc.reg((VL_FP32,), "float32")
        mul1Reg = T.alloc.reg((VL_FP32,), "float32")
        mul1UnrollReg = T.alloc.reg((VL_FP32,), "float32")
        mul2Reg = T.alloc.reg((VL_FP32,), "float32")
        mul2UnrollReg = T.alloc.reg((VL_FP32,), "float32")
        placeholderReg = T.alloc.reg((VL_FP32,), "float32")

        T.copy(gamma[0:COL], gammaLocal[0:COL])
        T.copy(x1[row_start:row_start + curRows, 0:COL], xLocal1[0:curRows, 0:COL])
        T.copy(x2[row_start:row_start + curRows, 0:COL], xLocal2[0:curRows, 0:COL])

        sreg = curRows * NUM_COL_ALIGN
        xAddLoopCount = T.ceildiv(sreg, VL_FP32)
        with T.vf(vf_id="CalculateXAdd", has_barrier=True):
            for _i in T.serial(xAddLoopCount):
                T.vinst.vplaceholder(placeholderReg, xLocal1, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                T.vinst.vlds(x1Reg, xLocal1)
                T.vinst.vlds(x2Reg, xLocal2)
                T.vinst.vadd(xSum, x1Reg, x2Reg)
                T.vinst.vsts(xOutLocal, xSum)
                T.vinst.vsts(xFp32Local, xSum)

        T.copy(xOutLocal[0:curRows, 0:COL], x_out[row_start:row_start + curRows, 0:COL])

        reduceLoopRows = curRows
        reduceLoopCols = T.ceildiv(COL, VL_FP32)
        with T.vf(vf_id="CalculateSquareReduceSum", has_barrier=True):
            for _row in T.serial(reduceLoopRows):
                for _col in T.serial(reduceLoopCols):
                    T.vinst.vplaceholder(placeholderReg, xFp32Local, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                    T.vinst.vlds(x1Reg, xFp32Local)
                    T.vinst.vmul(mul1Reg, x1Reg, x1Reg)
                    T.vinst.vcadd(placeholderReg, mul1Reg)
                    T.vinst.vplaceholder(binaryAddBuf, placeholderReg, source_op="VSTS_DIST_FIRST_ELEMENT_B32", source_api="DataCopy<StoreDist::DIST_FIRST_ELEMENT_B32>", dist="DIST_FIRST_ELEMENT_B32")
                T.vinst.vplaceholder(placeholderReg, binaryAddBuf, source_op="MEM_BAR_VST_VLD", source_api="LocalMemBar<VEC_STORE,VEC_LOAD>")
                T.vinst.vplaceholder(xReduceLocal, binaryAddBuf, source_op="VADD_VCADD_REDUCTION_TREE", source_api="MultiLevelReduceSum", target_sequence="VLDS,VADD,VCADD,VSTS")

        with T.vf(vf_id="ComputeRstdNewtonRaphson", has_barrier=True):
            for _row in T.serial(curRows):
                T.vinst.vlds(x1Reg, xReduceLocal)
                T.vinst.vmuls(mul1Reg, x1Reg, scalar=1.0 / COL)
                T.vinst.vadds(mul1Reg, mul1Reg, scalar=EPSILON)
                T.vinst.vplaceholder(placeholderReg, mul1Reg, source_op="VSQRT", source_api="Sqrt", reason="sqrt_not_in_vfsimulator")
                T.vinst.vdup(x2Reg, placeholderReg)
                T.vinst.vdiv(rstd1Reg, x2Reg, placeholderReg)
                T.vinst.vsts(rstdLocal, rstd1Reg)

        T.copy(rstdLocal[0:curRows], rstd[row_start:row_start + curRows, 0:1])

        loopRows = curRows
        loopCols = T.ceildiv(COL, VL_FP32)
        loopRowsFold = loopRows // 2
        loopRowsHasLast = loopRows % 2
        with T.vf(vf_id="CalculateY", has_barrier=True):
            for _row_pair in T.serial(loopRowsFold):
                T.vinst.vplaceholder(rstd1Reg, rstdLocal, source_op="VLDS_DIST_BRC_B32", source_api="DataCopy<LoadDist::DIST_BRC_B32>", dist="DIST_BRC_B32")
                T.vinst.vplaceholder(rstd2Reg, rstdLocal, source_op="VLDS_DIST_BRC_B32", source_api="DataCopy<LoadDist::DIST_BRC_B32>", dist="DIST_BRC_B32")
                for _col in T.serial(loopCols):
                    T.vinst.vplaceholder(placeholderReg, xFp32Local, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                    T.vinst.vlds(x1Reg, xFp32Local)
                    T.vinst.vlds(x2Reg, xFp32Local)
                    T.vinst.vmul(mul1Reg, x1Reg, rstd1Reg)
                    T.vinst.vmul(mul1UnrollReg, x2Reg, rstd2Reg)
                    T.vinst.vlds(gammaReg, gammaLocal)
                    T.vinst.vmul(mul2Reg, mul1Reg, gammaReg)
                    T.vinst.vmul(mul2UnrollReg, mul1UnrollReg, gammaReg)
                    T.vinst.vsts(yLocal, mul2Reg)
                    T.vinst.vsts(yLocal, mul2UnrollReg)
            for _tail in T.serial(loopRowsHasLast):
                T.vinst.vplaceholder(rstd1Reg, rstdLocal, source_op="VLDS_DIST_BRC_B32", source_api="DataCopy<LoadDist::DIST_BRC_B32>", dist="DIST_BRC_B32")
                for _col in T.serial(loopCols):
                    T.vinst.vplaceholder(placeholderReg, xFp32Local, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                    T.vinst.vlds(x1Reg, xFp32Local)
                    T.vinst.vmul(mul1Reg, x1Reg, rstd1Reg)
                    T.vinst.vlds(gammaReg, gammaLocal)
                    T.vinst.vmul(mul2Reg, mul1Reg, gammaReg)
                    T.vinst.vsts(yLocal, mul2Reg)

        T.copy(yLocal[0:curRows, 0:COL], y[row_start:row_start + curRows, 0:COL])


@T.prim_func
def addrmsnorm_a5_split_d_b16(
    x1: T.Tensor((ROW, COL), dtype_x),
    x2: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_x),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
    x_out: T.Tensor((ROW, COL), dtype_x),
):
    with T.task("addrmsnorm_a5_split_d", grid=(NUM_CORES,), core_type="AIV") as core_id:
        row_start = core_id * BLOCK_FACTOR
        row_end = T.min(row_start + BLOCK_FACTOR, ROW)
        calRowNum = row_end - row_start

        xLocal1 = T.alloc.ub((ROW_FACTOR, COL_BUFER_LENGTH), dtype_x)
        xLocal2 = T.alloc.ub((ROW_FACTOR, COL_BUFER_LENGTH), dtype_x)
        gammaLocal = T.alloc.ub((COL_BUFER_LENGTH,), dtype_gamma)
        xOutLocal = T.alloc.ub((ROW_FACTOR, COL_BUFER_LENGTH), dtype_x)
        xFp32 = T.alloc.ub((ROW_FACTOR, COL_BUFER_LENGTH), "float32")
        yLocal = T.alloc.ub((ROW_FACTOR, COL_BUFER_LENGTH), dtype_x)
        rstdLocal = T.alloc.ub((ROW_FACTOR,), "float32")
        workLocal = T.alloc.ub((ROW_FACTOR, UB_LOOP), "float32")

        mainA = T.alloc.reg((V_LENGTH,), "float32")
        mainB = T.alloc.reg((V_LENGTH,), "float32")
        tailA = T.alloc.reg((V_LENGTH,), "float32")
        tailB = T.alloc.reg((V_LENGTH,), "float32")
        vMean = T.alloc.reg((V_LENGTH,), "float32")
        xB32Reg1 = T.alloc.reg((V_LENGTH,), "float32")
        xB32Reg2 = T.alloc.reg((V_LENGTH,), "float32")
        gammaReg1 = T.alloc.reg((V_LENGTH,), "float32")
        gammaReg2 = T.alloc.reg((V_LENGTH,), "float32")
        gammaFp32Reg1 = T.alloc.reg((V_LENGTH,), "float32")
        gammaFp32Reg2 = T.alloc.reg((V_LENGTH,), "float32")
        rstdReg = T.alloc.reg((V_LENGTH,), "float32")
        dst1Reg = T.alloc.reg((V_LENGTH,), "float32")
        dst2Reg = T.alloc.reg((V_LENGTH,), "float32")
        yReg1 = T.alloc.reg((V_LENGTH,), "float32")
        yReg2 = T.alloc.reg((V_LENGTH,), "float32")
        yB16Reg1 = T.alloc.reg((V_LENGTH,), "float32")
        yB16Reg2 = T.alloc.reg((V_LENGTH,), "float32")
        xout16Reg1 = T.alloc.reg((V_LENGTH,), "float32")
        xout16Reg2 = T.alloc.reg((V_LENGTH,), "float32")
        placeholderReg = T.alloc.reg((V_LENGTH,), "float32")

        for row in T.serial(calRowNum):
            for d_chunk in T.serial(UB_LOOP):
                d_offset = d_chunk * UB_FACTOR
                d_len = T.min(UB_FACTOR, COL - d_offset)
                T.copy(x1[row_start + row:row_start + row + 1, d_offset:d_offset + d_len], xLocal1[0:1, 0:d_len])
                T.copy(x2[row_start + row:row_start + row + 1, d_offset:d_offset + d_len], xLocal2[0:1, 0:d_len])

                count = COL_BUFER_LENGTH
                powerSplit = UB_FACTOR
                remainTile = count - powerSplit
                masterTile = powerSplit - remainTile
                remainRepeats = remainTile // (2 * V_LENGTH)
                masterRepeats = masterTile // (2 * V_LENGTH)
                mergeTile = powerSplit // (2 * V_LENGTH)
                mergeRepeats = mergeTile // (2 * V_LENGTH)
                meanTile = T.max(mergeTile, mergeRepeats)
                with T.vf(vf_id="ComputeFormerImplV2", has_barrier=True):
                    for _i in T.serial(remainRepeats):
                        T.vinst.vplaceholder(placeholderReg, xLocal1, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                        T.vinst.vplaceholder(mainA, xLocal1, source_op="VLDS_VCVT_VADD_VMUL_REMAIN_V2", source_api="LoadForHandleRemainV2", target_sequence="VLDS_DIST_UNPACK_B16,VCVT,VADD,VMUL")
                        T.vinst.vplaceholder(mainB, xLocal1, source_op="VLDS_VCVT_VADD_VMUL_REMAIN_V2", source_api="LoadForHandleRemainV2", target_sequence="VLDS_DIST_UNPACK_B16,VCVT,VADD,VMUL")
                        T.vinst.vplaceholder(tailA, xLocal2, source_op="VLDS_VCVT_VADD_VMUL_REMAIN_V2", source_api="LoadForHandleRemainV2", target_sequence="VLDS_DIST_UNPACK_B16,VCVT,VADD,VMUL")
                        T.vinst.vplaceholder(tailB, xLocal2, source_op="VLDS_VCVT_VADD_VMUL_REMAIN_V2", source_api="LoadForHandleRemainV2", target_sequence="VLDS_DIST_UNPACK_B16,VCVT,VADD,VMUL")
                        T.vinst.vadd(mainA, mainA, tailA)
                        T.vinst.vadd(mainB, mainB, tailB)
                        T.vinst.vadd(mainA, mainA, mainB)
                        T.vinst.vcadd(vMean, mainA)
                        T.vinst.vplaceholder(workLocal, vMean, source_op="VSTS_DIST_FIRST_ELEMENT_B32", source_api="DataCopy<StoreDist::DIST_FIRST_ELEMENT_B32>", dist="DIST_FIRST_ELEMENT_B32")
                    for _i in T.serial(masterRepeats):
                        T.vinst.vplaceholder(placeholderReg, xLocal1, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                        T.vinst.vplaceholder(mainA, xLocal1, source_op="VLDS_VCVT_VADD_VMUL_MASTER_V2", source_api="LoadForHandleMasterV2", target_sequence="VLDS_DIST_UNPACK_B16,VCVT,VADD,VMUL")
                        T.vinst.vplaceholder(mainB, xLocal2, source_op="VLDS_VCVT_VADD_VMUL_MASTER_V2", source_api="LoadForHandleMasterV2", target_sequence="VLDS_DIST_UNPACK_B16,VCVT,VADD,VMUL")
                        T.vinst.vadd(mainA, mainA, mainB)
                        T.vinst.vcadd(vMean, mainA)
                        T.vinst.vplaceholder(workLocal, vMean, source_op="VSTS_DIST_FIRST_ELEMENT_B32", source_api="DataCopy<StoreDist::DIST_FIRST_ELEMENT_B32>", dist="DIST_FIRST_ELEMENT_B32")
                    T.vinst.vplaceholder(placeholderReg, workLocal, source_op="MEM_BAR_VST_VLD", source_api="LocalMemBar<VEC_STORE,VEC_LOAD>")
                    for _i in T.serial(mergeRepeats):
                        T.vinst.vplaceholder(placeholderReg, workLocal, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                        T.vinst.vlds(mainA, workLocal)
                        T.vinst.vlds(mainB, workLocal)
                        T.vinst.vadd(mainA, mainA, mainB)
                        T.vinst.vcadd(vMean, mainA)
                        T.vinst.vplaceholder(workLocal, vMean, source_op="VSTS_DIST_FIRST_ELEMENT_B32", source_api="DataCopy<StoreDist::DIST_FIRST_ELEMENT_B32>", dist="DIST_FIRST_ELEMENT_B32")
                    T.vinst.vplaceholder(placeholderReg, workLocal, source_op="MEM_BAR_VST_VLD", source_api="LocalMemBar<VEC_STORE,VEC_LOAD>")
                    T.vinst.vplaceholder(placeholderReg, workLocal, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                    T.vinst.vlds(mainA, workLocal)
                    T.vinst.vcadd(vMean, mainA)
                    T.vinst.vplaceholder(rstdLocal, vMean, source_op="VSTS_DIST_FIRST_ELEMENT_B32", source_api="DataCopy<StoreDist::DIST_FIRST_ELEMENT_B32>", dist="DIST_FIRST_ELEMENT_B32")

        with T.vf(vf_id="ComputeRstd", has_barrier=True):
            for row in T.serial(calRowNum):
                T.vinst.vlds(mainA, rstdLocal)
                T.vinst.vmuls(mainA, mainA, scalar=1.0 / COL)
                T.vinst.vadds(mainA, mainA, scalar=EPSILON)
                T.vinst.vplaceholder(vMean, mainA, source_op="VSQRT", source_api="Sqrt", reason="sqrt_not_in_vfsimulator")
                T.vinst.vdup(mainB, vMean)
                T.vinst.vdiv(rstdReg, mainB, vMean)
                T.vinst.vsts(rstdLocal, rstdReg)

        T.copy(rstdLocal[0:calRowNum], rstd[row_start:row_start + calRowNum, 0:1])

        colRepeats = T.ceildiv(COL, UB_FACTOR)
        for rowRepeat in T.serial(colRepeats):
            d_offset = rowRepeat * UB_FACTOR
            calCount = T.min(UB_FACTOR, COL - d_offset)
            T.copy(gamma[d_offset:d_offset + calCount], gammaLocal[0:calCount])
            T.copy(x1[row_start:row_start + calRowNum, d_offset:d_offset + calCount], xLocal1[0:calRowNum, 0:calCount])
            T.copy(x2[row_start:row_start + calRowNum, d_offset:d_offset + calCount], xLocal2[0:calRowNum, 0:calCount])
            T.copy(xFp32[0:calRowNum, 0:calCount], xFp32[0:calRowNum, 0:calCount])

            halfCount = calCount // 2
            repeatTimes = T.ceildiv(halfCount, V_LENGTH)
            with T.vf(vf_id="ComputeLatterY", has_barrier=True):
                for row in T.serial(calRowNum):
                    T.vinst.vplaceholder(rstdReg, rstdLocal, source_op="VLDS_DIST_BRC_B32", source_api="DataCopy<LoadDist::DIST_BRC_B32>", dist="DIST_BRC_B32")
                    for _i in T.serial(repeatTimes):
                        T.vinst.vplaceholder(placeholderReg, xFp32, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                        T.vinst.vlds(xB32Reg1, xFp32)
                        T.vinst.vlds(xB32Reg2, xFp32)
                        T.vinst.vplaceholder(gammaReg1, gammaLocal, source_op="VLDS_DIST_UNPACK_B16", source_api="DataCopy<LoadDist::DIST_UNPACK_B16>", dist="DIST_UNPACK_B16")
                        T.vinst.vplaceholder(gammaReg2, gammaLocal, source_op="VLDS_DIST_UNPACK_B16", source_api="DataCopy<LoadDist::DIST_UNPACK_B16>", dist="DIST_UNPACK_B16")
                        T.vinst.vcvt_f16_to_f32(gammaFp32Reg1, gammaReg1)
                        T.vinst.vcvt_f16_to_f32(gammaFp32Reg2, gammaReg2)
                        T.vinst.vmul(dst1Reg, xB32Reg1, rstdReg)
                        T.vinst.vmul(dst2Reg, xB32Reg2, rstdReg)
                        T.vinst.vmul(yReg1, dst1Reg, gammaFp32Reg1)
                        T.vinst.vmul(yReg2, dst2Reg, gammaFp32Reg2)
                        T.vinst.vcvt_f32_to_f16(yB16Reg1, yReg1)
                        T.vinst.vcvt_f32_to_f16(yB16Reg2, yReg2)
                        T.vinst.vplaceholder(yLocal, yB16Reg1, source_op="VSTS_DIST_PACK_B32", source_api="DataCopy<StoreDist::DIST_PACK_B32>", dist="DIST_PACK_B32")
                        T.vinst.vplaceholder(yLocal, yB16Reg2, source_op="VSTS_DIST_PACK_B32", source_api="DataCopy<StoreDist::DIST_PACK_B32>", dist="DIST_PACK_B32")
                        T.vinst.vcvt_f32_to_f16(xout16Reg1, xB32Reg1)
                        T.vinst.vcvt_f32_to_f16(xout16Reg2, xB32Reg2)
                        T.vinst.vplaceholder(xOutLocal, xout16Reg1, source_op="VSTS_DIST_PACK_B32", source_api="DataCopy<StoreDist::DIST_PACK_B32>", dist="DIST_PACK_B32")
                        T.vinst.vplaceholder(xOutLocal, xout16Reg2, source_op="VSTS_DIST_PACK_B32", source_api="DataCopy<StoreDist::DIST_PACK_B32>", dist="DIST_PACK_B32")

            T.copy(xOutLocal[0:calRowNum, 0:calCount], x_out[row_start:row_start + calRowNum, d_offset:d_offset + calCount])
            T.copy(yLocal[0:calRowNum, 0:calCount], y[row_start:row_start + calRowNum, d_offset:d_offset + calCount])


@T.prim_func
def addrmsnorm_a5_split_d_fp32(
    x1: T.Tensor((ROW, COL), dtype_x),
    x2: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y: T.Tensor((ROW, COL), dtype_x),
    rstd: T.Tensor((ROW, 1), dtype_rstd),
    x_out: T.Tensor((ROW, COL), dtype_x),
):
    with T.task("addrmsnorm_a5_split_d", grid=(NUM_CORES,), core_type="AIV") as core_id:
        row_start = core_id * BLOCK_FACTOR
        row_end = T.min(row_start + BLOCK_FACTOR, ROW)
        calRowNum = row_end - row_start

        xLocal1 = T.alloc.ub((ROW_FACTOR, COL_BUFER_LENGTH), dtype_x)
        xLocal2 = T.alloc.ub((ROW_FACTOR, COL_BUFER_LENGTH), dtype_x)
        gammaLocal = T.alloc.ub((COL_BUFER_LENGTH,), dtype_gamma)
        xOutLocal = T.alloc.ub((ROW_FACTOR, COL_BUFER_LENGTH), dtype_x)
        xFp32 = T.alloc.ub((ROW_FACTOR, COL_BUFER_LENGTH), "float32")
        yLocal = T.alloc.ub((ROW_FACTOR, COL_BUFER_LENGTH), dtype_x)
        rstdLocal = T.alloc.ub((ROW_FACTOR,), "float32")
        workLocal = T.alloc.ub((ROW_FACTOR, UB_LOOP), "float32")

        mainA = T.alloc.reg((V_LENGTH,), "float32")
        mainB = T.alloc.reg((V_LENGTH,), "float32")
        tailA = T.alloc.reg((V_LENGTH,), "float32")
        tailB = T.alloc.reg((V_LENGTH,), "float32")
        vMean = T.alloc.reg((V_LENGTH,), "float32")
        gammaReg1 = T.alloc.reg((V_LENGTH,), "float32")
        gammaReg2 = T.alloc.reg((V_LENGTH,), "float32")
        rstdReg = T.alloc.reg((V_LENGTH,), "float32")
        dst1Reg = T.alloc.reg((V_LENGTH,), "float32")
        dst2Reg = T.alloc.reg((V_LENGTH,), "float32")
        yReg1 = T.alloc.reg((V_LENGTH,), "float32")
        yReg2 = T.alloc.reg((V_LENGTH,), "float32")
        placeholderReg = T.alloc.reg((V_LENGTH,), "float32")

        for row in T.serial(calRowNum):
            for d_chunk in T.serial(UB_LOOP):
                d_offset = d_chunk * UB_FACTOR
                d_len = T.min(UB_FACTOR, COL - d_offset)
                T.copy(x1[row_start + row:row_start + row + 1, d_offset:d_offset + d_len], xLocal1[0:1, 0:d_len])
                T.copy(x2[row_start + row:row_start + row + 1, d_offset:d_offset + d_len], xLocal2[0:1, 0:d_len])

                count = COL_BUFER_LENGTH
                powerSplit = UB_FACTOR
                remainTile = count - powerSplit
                masterTile = powerSplit - remainTile
                remainRepeats = remainTile // (2 * V_LENGTH)
                masterRepeats = masterTile // (2 * V_LENGTH)
                mergeTile = powerSplit // (2 * V_LENGTH)
                mergeRepeats = mergeTile // (2 * V_LENGTH)
                with T.vf(vf_id="ComputeFormerImplV2", has_barrier=True):
                    for _i in T.serial(remainRepeats):
                        T.vinst.vplaceholder(placeholderReg, xLocal1, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                        T.vinst.vplaceholder(mainA, xLocal1, source_op="VLDS_VCVT_VADD_VMUL_REMAIN_V2", source_api="LoadForHandleRemainV2", target_sequence="VLDS_DIST_UNPACK_B16,VCVT,VADD,VMUL")
                        T.vinst.vplaceholder(mainB, xLocal1, source_op="VLDS_VCVT_VADD_VMUL_REMAIN_V2", source_api="LoadForHandleRemainV2", target_sequence="VLDS_DIST_UNPACK_B16,VCVT,VADD,VMUL")
                        T.vinst.vplaceholder(tailA, xLocal2, source_op="VLDS_VCVT_VADD_VMUL_REMAIN_V2", source_api="LoadForHandleRemainV2", target_sequence="VLDS_DIST_UNPACK_B16,VCVT,VADD,VMUL")
                        T.vinst.vplaceholder(tailB, xLocal2, source_op="VLDS_VCVT_VADD_VMUL_REMAIN_V2", source_api="LoadForHandleRemainV2", target_sequence="VLDS_DIST_UNPACK_B16,VCVT,VADD,VMUL")
                        T.vinst.vadd(mainA, mainA, tailA)
                        T.vinst.vadd(mainB, mainB, tailB)
                        T.vinst.vadd(mainA, mainA, mainB)
                        T.vinst.vcadd(vMean, mainA)
                        T.vinst.vplaceholder(workLocal, vMean, source_op="VSTS_DIST_FIRST_ELEMENT_B32", source_api="DataCopy<StoreDist::DIST_FIRST_ELEMENT_B32>", dist="DIST_FIRST_ELEMENT_B32")
                    for _i in T.serial(masterRepeats):
                        T.vinst.vplaceholder(placeholderReg, xLocal1, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                        T.vinst.vplaceholder(mainA, xLocal1, source_op="VLDS_VCVT_VADD_VMUL_MASTER_V2", source_api="LoadForHandleMasterV2", target_sequence="VLDS_DIST_UNPACK_B16,VCVT,VADD,VMUL")
                        T.vinst.vplaceholder(mainB, xLocal2, source_op="VLDS_VCVT_VADD_VMUL_MASTER_V2", source_api="LoadForHandleMasterV2", target_sequence="VLDS_DIST_UNPACK_B16,VCVT,VADD,VMUL")
                        T.vinst.vadd(mainA, mainA, mainB)
                        T.vinst.vcadd(vMean, mainA)
                        T.vinst.vplaceholder(workLocal, vMean, source_op="VSTS_DIST_FIRST_ELEMENT_B32", source_api="DataCopy<StoreDist::DIST_FIRST_ELEMENT_B32>", dist="DIST_FIRST_ELEMENT_B32")
                    T.vinst.vplaceholder(placeholderReg, workLocal, source_op="MEM_BAR_VST_VLD", source_api="LocalMemBar<VEC_STORE,VEC_LOAD>")
                    for _i in T.serial(mergeRepeats):
                        T.vinst.vplaceholder(placeholderReg, workLocal, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                        T.vinst.vlds(mainA, workLocal)
                        T.vinst.vlds(mainB, workLocal)
                        T.vinst.vadd(mainA, mainA, mainB)
                        T.vinst.vcadd(vMean, mainA)
                        T.vinst.vplaceholder(workLocal, vMean, source_op="VSTS_DIST_FIRST_ELEMENT_B32", source_api="DataCopy<StoreDist::DIST_FIRST_ELEMENT_B32>", dist="DIST_FIRST_ELEMENT_B32")
                    T.vinst.vplaceholder(placeholderReg, workLocal, source_op="MEM_BAR_VST_VLD", source_api="LocalMemBar<VEC_STORE,VEC_LOAD>")
                    T.vinst.vplaceholder(placeholderReg, workLocal, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                    T.vinst.vlds(mainA, workLocal)
                    T.vinst.vcadd(vMean, mainA)
                    T.vinst.vplaceholder(rstdLocal, vMean, source_op="VSTS_DIST_FIRST_ELEMENT_B32", source_api="DataCopy<StoreDist::DIST_FIRST_ELEMENT_B32>", dist="DIST_FIRST_ELEMENT_B32")

        with T.vf(vf_id="ComputeRstd", has_barrier=True):
            for row in T.serial(calRowNum):
                T.vinst.vlds(mainA, rstdLocal)
                T.vinst.vmuls(mainA, mainA, scalar=1.0 / COL)
                T.vinst.vadds(mainA, mainA, scalar=EPSILON)
                T.vinst.vplaceholder(vMean, mainA, source_op="VSQRT", source_api="Sqrt", reason="sqrt_not_in_vfsimulator")
                T.vinst.vdup(mainB, vMean)
                T.vinst.vdiv(rstdReg, mainB, vMean)
                T.vinst.vsts(rstdLocal, rstdReg)

        T.copy(rstdLocal[0:calRowNum], rstd[row_start:row_start + calRowNum, 0:1])

        colRepeats = T.ceildiv(COL, UB_FACTOR)
        for rowRepeat in T.serial(colRepeats):
            d_offset = rowRepeat * UB_FACTOR
            calCount = T.min(UB_FACTOR, COL - d_offset)
            T.copy(gamma[d_offset:d_offset + calCount], gammaLocal[0:calCount])
            T.copy(xFp32[0:calRowNum, 0:calCount], xFp32[0:calRowNum, 0:calCount])

            halfCount = calCount // 2
            repeatTimes = T.ceildiv(halfCount, V_LENGTH)
            with T.vf(vf_id="ComputeLatterY", has_barrier=True):
                for row in T.serial(calRowNum):
                    T.vinst.vplaceholder(rstdReg, rstdLocal, source_op="VLDS_DIST_BRC_B32", source_api="DataCopy<LoadDist::DIST_BRC_B32>", dist="DIST_BRC_B32")
                    for _i in T.serial(repeatTimes):
                        T.vinst.vplaceholder(placeholderReg, xFp32, source_op="PLT_POST_UPDATE", source_api="UpdateMask", reason="mask_not_in_vfsimulator")
                        T.vinst.vlds(dst1Reg, xFp32)
                        T.vinst.vlds(dst2Reg, xFp32)
                        T.vinst.vlds(gammaReg1, gammaLocal)
                        T.vinst.vlds(gammaReg2, gammaLocal)
                        T.vinst.vmul(yReg1, dst1Reg, rstdReg)
                        T.vinst.vmul(yReg2, dst2Reg, rstdReg)
                        T.vinst.vmul(yReg1, yReg1, gammaReg1)
                        T.vinst.vmul(yReg2, yReg2, gammaReg2)
                        T.vinst.vsts(yLocal, yReg1)
                        T.vinst.vsts(yLocal, yReg2)
                        T.vinst.vsts(xOutLocal, dst1Reg)
                        T.vinst.vsts(xOutLocal, dst2Reg)

            T.copy(xOutLocal[0:calRowNum, 0:calCount], x_out[row_start:row_start + calRowNum, d_offset:d_offset + calCount])
            T.copy(yLocal[0:calRowNum, 0:calCount], y[row_start:row_start + calRowNum, d_offset:d_offset + calCount])
