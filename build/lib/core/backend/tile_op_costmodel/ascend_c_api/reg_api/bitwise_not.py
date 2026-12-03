"""CANN dav_3510 Reg::Not; VFSim has no VNOT instruction entry."""
from core.common.entity import DType
from ._instruction import lower_source_instruction, require_dtype


def lower_reg_not(dst, src, mask, dtype):
    require_dtype("Reg::Not", dtype, {DType.INT16, DType.INT32})
    return lower_source_instruction("Reg::Not", "VNOT", src=[src, mask], dst=[dst],
                                    config={"mask_merge_mode": "ZEROING", "reg_trait": "RegTraitNumOne"})
