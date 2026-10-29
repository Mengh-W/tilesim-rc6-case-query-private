# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""A5/Arch35 SwiGlu DSL kernels with source-aligned VF segments."""

from __future__ import annotations

from core.frontend.dsl import T


(
    ROW,
    COL,
    BASE_ROW_LEN,
    BASE_COL_LEN,
    ALIGNED_BASE_COL_LEN,
    ROW_TILE_NUM,
    COL_TILE_NUM,
    TOTAL_TILE_NUM,
    USED_CORE_NUM,
    BUFFER_NUM,
    ALIGN_ELEMENTS,
    VFSIM_OUT_DIR,
) = T.define_symbol(12)
dtype_x, dtype_y = T.define_symbol(2)

VL_FP32 = 64


# pyright: reportInvalidTypeForm=false
@T.prim_func
def swi_glu_fp16(
    x: T.Tensor((ROW, COL * 2), dtype_x),
    y: T.Tensor((ROW, COL), dtype_y),
):
    with T.task("swi_glu", grid=(USED_CORE_NUM,), core_type="AIV") as core_id:
        aLocal = T.alloc.ub((BUFFER_NUM * BASE_ROW_LEN, ALIGNED_BASE_COL_LEN), dtype_x)
        bLocal = T.alloc.ub((BUFFER_NUM * BASE_ROW_LEN, ALIGNED_BASE_COL_LEN), dtype_x)
        outLocal = T.alloc.ub((BUFFER_NUM * BASE_ROW_LEN, ALIGNED_BASE_COL_LEN), dtype_y)
        inputTemp = T.alloc.ub((BASE_ROW_LEN, ALIGNED_BASE_COL_LEN), "float32")
        outputTemp = T.alloc.ub((BASE_ROW_LEN, ALIGNED_BASE_COL_LEN), "float32")

        aInputReg = T.alloc.reg((VL_FP32,), "float16")
        aFp32Reg = T.alloc.reg((VL_FP32,), "float32")
        bInputReg = T.alloc.reg((VL_FP32,), "float16")
        bFp32Reg = T.alloc.reg((VL_FP32,), "float32")
        outFp32Reg = T.alloc.reg((VL_FP32,), "float32")
        outReg = T.alloc.reg((VL_FP32,), "float16")

        tileLoopCount = T.ceildiv(TOTAL_TILE_NUM - core_id, USED_CORE_NUM)
        for tileLoop in T.serial(tileLoopCount):
            tileIdx = core_id + tileLoop * USED_CORE_NUM
            rowTileIdx = tileIdx // COL_TILE_NUM
            colTileIdx = tileIdx % COL_TILE_NUM
            rowStart = rowTileIdx * BASE_ROW_LEN
            colStart = colTileIdx * BASE_COL_LEN
            rowEnd = T.min(rowStart + BASE_ROW_LEN, ROW)
            colEnd = T.min(colStart + BASE_COL_LEN, COL)
            rowCount = rowEnd - rowStart
            colCount = colEnd - colStart
            alignedColCount = T.ceildiv(colCount, ALIGN_ELEMENTS) * ALIGN_ELEMENTS
            slot = tileLoop % BUFFER_NUM
            slotRowOffset = slot * BASE_ROW_LEN

            T.copy(
                x[rowStart:rowEnd, colStart:colEnd],
                aLocal[slotRowOffset:slotRowOffset + rowCount, 0:colCount],
            )
            T.copy(
                x[rowStart:rowEnd, COL + colStart:COL + colEnd],
                bLocal[slotRowOffset:slotRowOffset + rowCount, 0:colCount],
            )

            repeatTimes = T.ceildiv(rowCount * alignedColCount, VL_FP32)
            with T.vf(
                vf_id="SwigluVectorComputeFp16",
                has_barrier=True,
                vfsim_out_dir=VFSIM_OUT_DIR,
            ):
                for _repeat in T.serial(repeatTimes):
                    T.vinst.vlds(aInputReg, aLocal[slotRowOffset:slotRowOffset + rowCount, 0:alignedColCount])
                    T.vinst.vcvt_f16_to_f32(aFp32Reg, aInputReg)
                    T.vinst.vmuls(outFp32Reg, aFp32Reg, scalar=-1.0)
                    T.vinst.vexp(outFp32Reg, outFp32Reg)
                    T.vinst.vadds(outFp32Reg, outFp32Reg, scalar=1.0)
                    T.vinst.vdiv(outFp32Reg, aFp32Reg, outFp32Reg)
                    T.vinst.vlds(bInputReg, bLocal[slotRowOffset:slotRowOffset + rowCount, 0:alignedColCount])
                    T.vinst.vcvt_f16_to_f32(bFp32Reg, bInputReg)
                    T.vinst.vmul(outFp32Reg, outFp32Reg, bFp32Reg)
                    T.vinst.vcvt_f32_to_f16(outReg, outFp32Reg)
                    T.vinst.vsts(outLocal[slotRowOffset:slotRowOffset + rowCount, 0:alignedColCount], outReg)

            T.copy(
                outLocal[slotRowOffset:slotRowOffset + rowCount, 0:colCount],
                y[rowStart:rowEnd, colStart:colEnd],
            )


@T.prim_func
def swi_glu_bf16(
    x: T.Tensor((ROW, COL * 2), dtype_x),
    y: T.Tensor((ROW, COL), dtype_y),
):
    with T.task("swi_glu", grid=(USED_CORE_NUM,), core_type="AIV") as core_id:
        aLocal = T.alloc.ub((BUFFER_NUM * BASE_ROW_LEN, ALIGNED_BASE_COL_LEN), dtype_x)
        bLocal = T.alloc.ub((BUFFER_NUM * BASE_ROW_LEN, ALIGNED_BASE_COL_LEN), dtype_x)
        outLocal = T.alloc.ub((BUFFER_NUM * BASE_ROW_LEN, ALIGNED_BASE_COL_LEN), dtype_y)
        inputTemp = T.alloc.ub((BASE_ROW_LEN, ALIGNED_BASE_COL_LEN), "float32")
        outputTemp = T.alloc.ub((BASE_ROW_LEN, ALIGNED_BASE_COL_LEN), "float32")

        aInputReg = T.alloc.reg((VL_FP32,), "float32")
        bInputReg = T.alloc.reg((VL_FP32,), "float32")
        outFp32Reg = T.alloc.reg((VL_FP32,), "float32")

        tileLoopCount = T.ceildiv(TOTAL_TILE_NUM - core_id, USED_CORE_NUM)
        for tileLoop in T.serial(tileLoopCount):
            tileIdx = core_id + tileLoop * USED_CORE_NUM
            rowTileIdx = tileIdx // COL_TILE_NUM
            colTileIdx = tileIdx % COL_TILE_NUM
            rowStart = rowTileIdx * BASE_ROW_LEN
            colStart = colTileIdx * BASE_COL_LEN
            rowEnd = T.min(rowStart + BASE_ROW_LEN, ROW)
            colEnd = T.min(colStart + BASE_COL_LEN, COL)
            rowCount = rowEnd - rowStart
            colCount = colEnd - colStart
            alignedColCount = T.ceildiv(colCount, ALIGN_ELEMENTS) * ALIGN_ELEMENTS
            slot = tileLoop % BUFFER_NUM
            slotRowOffset = slot * BASE_ROW_LEN

            T.copy(
                x[rowStart:rowEnd, colStart:colEnd],
                aLocal[slotRowOffset:slotRowOffset + rowCount, 0:colCount],
            )
            T.copy(
                x[rowStart:rowEnd, COL + colStart:COL + colEnd],
                bLocal[slotRowOffset:slotRowOffset + rowCount, 0:colCount],
            )

            repeatTimes = T.ceildiv(rowCount * alignedColCount, VL_FP32)
            with T.vf(
                vf_id="SwigluVectorComputeBf16",
                has_barrier=True,
                vfsim_out_dir=VFSIM_OUT_DIR,
            ):
                for _repeat in T.serial(repeatTimes):
                    T.vinst.vlds(aInputReg, aLocal[slotRowOffset:slotRowOffset + rowCount, 0:alignedColCount])
                    T.vinst.vplaceholder(
                        aInputReg,
                        aInputReg,
                        source_op="CAST_BF16_TO_FP32",
                        source_api="AscendC::Cast(CAST_NONE)",
                        reason="bf16_conversion_not_in_vfsimulator",
                    )
                    T.vinst.vmuls(outFp32Reg, aInputReg, scalar=-1.0)
                    T.vinst.vexp(outFp32Reg, outFp32Reg)
                    T.vinst.vadds(outFp32Reg, outFp32Reg, scalar=1.0)
                    T.vinst.vdiv(outFp32Reg, aInputReg, outFp32Reg)
                    T.vinst.vlds(bInputReg, bLocal[slotRowOffset:slotRowOffset + rowCount, 0:alignedColCount])
                    T.vinst.vplaceholder(
                        bInputReg,
                        bInputReg,
                        source_op="CAST_BF16_TO_FP32",
                        source_api="AscendC::Cast(CAST_NONE)",
                        reason="bf16_conversion_not_in_vfsimulator",
                    )
                    T.vinst.vmul(outFp32Reg, outFp32Reg, bInputReg)
                    T.vinst.vplaceholder(
                        outFp32Reg,
                        outFp32Reg,
                        source_op="CAST_FP32_TO_BF16_RINT",
                        source_api="AscendC::Cast(CAST_RINT)",
                        reason="bf16_conversion_not_in_vfsimulator",
                    )
                    T.vinst.vsts(outLocal[slotRowOffset:slotRowOffset + rowCount, 0:alignedColCount], outFp32Reg)

            T.copy(
                outLocal[slotRowOffset:slotRowOffset + rowCount, 0:colCount],
                y[rowStart:rowEnd, colStart:colEnd],
            )


@T.prim_func
def swi_glu_fp32(
    x: T.Tensor((ROW, COL * 2), dtype_x),
    y: T.Tensor((ROW, COL), dtype_y),
):
    with T.task("swi_glu", grid=(USED_CORE_NUM,), core_type="AIV") as core_id:
        aLocal = T.alloc.ub((BUFFER_NUM * BASE_ROW_LEN, ALIGNED_BASE_COL_LEN), dtype_x)
        bLocal = T.alloc.ub((BUFFER_NUM * BASE_ROW_LEN, ALIGNED_BASE_COL_LEN), dtype_x)
        outLocal = T.alloc.ub((BUFFER_NUM * BASE_ROW_LEN, ALIGNED_BASE_COL_LEN), dtype_y)
        tempLocal = T.alloc.ub((BASE_ROW_LEN, ALIGNED_BASE_COL_LEN), "float32")

        aReg = T.alloc.reg((VL_FP32,), "float32")
        bReg = T.alloc.reg((VL_FP32,), "float32")
        outReg = T.alloc.reg((VL_FP32,), "float32")
        oneReg = T.alloc.reg((VL_FP32,), "float32")

        initRepeatTimes = T.ceildiv(BASE_ROW_LEN * ALIGNED_BASE_COL_LEN, VL_FP32)
        with T.vf(
            vf_id="SwigluInitConstantFp32",
            has_barrier=False,
            vfsim_out_dir=VFSIM_OUT_DIR,
        ):
            for _init_repeat in T.serial(initRepeatTimes):
                T.vinst.vdup(oneReg, scalar=1.0)
                T.vinst.vsts(tempLocal, oneReg)

        tileLoopCount = T.ceildiv(TOTAL_TILE_NUM - core_id, USED_CORE_NUM)
        for tileLoop in T.serial(tileLoopCount):
            tileIdx = core_id + tileLoop * USED_CORE_NUM
            rowTileIdx = tileIdx // COL_TILE_NUM
            colTileIdx = tileIdx % COL_TILE_NUM
            rowStart = rowTileIdx * BASE_ROW_LEN
            colStart = colTileIdx * BASE_COL_LEN
            rowEnd = T.min(rowStart + BASE_ROW_LEN, ROW)
            colEnd = T.min(colStart + BASE_COL_LEN, COL)
            rowCount = rowEnd - rowStart
            colCount = colEnd - colStart
            alignedColCount = T.ceildiv(colCount, ALIGN_ELEMENTS) * ALIGN_ELEMENTS
            slot = tileLoop % BUFFER_NUM
            slotRowOffset = slot * BASE_ROW_LEN

            T.copy(
                x[rowStart:rowEnd, colStart:colEnd],
                aLocal[slotRowOffset:slotRowOffset + rowCount, 0:colCount],
            )
            T.copy(
                x[rowStart:rowEnd, COL + colStart:COL + colEnd],
                bLocal[slotRowOffset:slotRowOffset + rowCount, 0:colCount],
            )

            repeatTimes = T.ceildiv(rowCount * alignedColCount, VL_FP32)
            with T.vf(
                vf_id="SwigluVectorComputeFp32",
                has_barrier=True,
                vfsim_out_dir=VFSIM_OUT_DIR,
            ):
                for _repeat in T.serial(repeatTimes):
                    T.vinst.vlds(aReg, aLocal[slotRowOffset:slotRowOffset + rowCount, 0:alignedColCount])
                    T.vinst.vmuls(outReg, aReg, scalar=-1.0)
                    T.vinst.vexp(outReg, outReg)
                    T.vinst.vadds(outReg, outReg, scalar=1.0)
                    T.vinst.vlds(oneReg, tempLocal)
                    T.vinst.vdiv(outReg, oneReg, outReg)
                    T.vinst.vmul(outReg, outReg, aReg)
                    T.vinst.vlds(bReg, bLocal[slotRowOffset:slotRowOffset + rowCount, 0:alignedColCount])
                    T.vinst.vmul(outReg, outReg, bReg)
                    T.vinst.vsts(outLocal[slotRowOffset:slotRowOffset + rowCount, 0:alignedColCount], outReg)

            T.copy(
                outLocal[slotRowOffset:slotRowOffset + rowCount, 0:colCount],
                y[rowStart:rowEnd, colStart:colEnd],
            )


@T.prim_func
def swi_glu_empty(
    x: T.Tensor((ROW, COL * 2), dtype_x),
    y: T.Tensor((ROW, COL), dtype_y),
):
    with T.task("swi_glu_empty", grid=(USED_CORE_NUM,), core_type="AIV"):
        pass
