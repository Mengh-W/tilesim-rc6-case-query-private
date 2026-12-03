# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower scalar-count ``Reg::ShiftRights`` for dav_c310."""

from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_masked_instruction, lower_placeholder_instruction, require_dtype

_SUPPORTED_DTYPES = {
    DType.INT8,
    DType.UINT8,
    DType.INT16,
    DType.INT32,
    DType.INT64,
    DType.UINT64,
}


def lower_reg_shift_rights(
    dst: VfValueEntity, src: VfValueEntity, scalar: VfValueEntity, mask: VfValueEntity, dtype: DType
) -> VfInstEntity:
    require_dtype("Reg::ShiftRights", dtype, _SUPPORTED_DTYPES)
    if dtype in {DType.INT64, DType.UINT64}:
        return lower_placeholder_instruction(
            "Reg::ShiftRights",
            "SHIFT_RIGHTS_B64_IMPL",
            src=[src, scalar, mask],
            dst=[dst],
            config={"shift_kind": "scalar", "mask_merge_mode": "ZEROING"},
            reason="compound_reg_api_requires_sequence_lowering",
        )
    return lower_masked_instruction(
        "Reg::ShiftRights", VInst.VSHRS, dst, [src, scalar], mask, dtype,
        supported=_SUPPORTED_DTYPES,
    )


__all__ = ["lower_reg_shift_rights"]
