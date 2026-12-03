"""CANN dav_3510 Reg::And, ZEROING / RegTraitNumOne."""
from core.common.entity import DType
from core.common.vinst import VInst
from ._instruction import lower_masked_instruction


def lower_reg_and(dst, src0, src1, mask, dtype):
    return lower_masked_instruction("Reg::And", VInst.VAND, dst, [src0, src1], mask,
                                    dtype, supported={DType.INT16, DType.INT32})
