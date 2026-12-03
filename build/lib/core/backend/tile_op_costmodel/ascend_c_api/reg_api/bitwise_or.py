"""CANN dav_3510 Reg::Or; VFSim has no VOR instruction entry."""
from core.common.entity import DType
from ._instruction import lower_source_instruction, require_dtype


def lower_reg_or(dst, src0, src1, mask, dtype):
    require_dtype("Reg::Or", dtype, {DType.INT16, DType.INT32})
    return lower_source_instruction("Reg::Or", "VOR", src=[src0, src1, mask], dst=[dst],
                                    config={"mask_merge_mode": "ZEROING", "reg_trait": "RegTraitNumOne"})
