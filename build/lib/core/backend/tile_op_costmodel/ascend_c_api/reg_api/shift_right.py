# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower vector-count ``Reg::ShiftRight`` for dav_c310."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_placeholder_instruction, require_dtype

_SUPPORTED_DTYPES = {
    DType.INT8,
    DType.UINT8,
    DType.INT16,
    DType.INT32,
    DType.INT64,
    DType.UINT64,
}


def lower_reg_shift_right(
    dst: VfValueEntity, src: VfValueEntity, shift: VfValueEntity, mask: VfValueEntity, dtype: DType
) -> VfInstEntity:
    require_dtype("Reg::ShiftRight", dtype, _SUPPORTED_DTYPES)
    is_b64 = dtype in {DType.INT64, DType.UINT64}
    return lower_placeholder_instruction(
        "Reg::ShiftRight",
        "SHIFT_RIGHT_B64_IMPL" if is_b64 else "VSHR",
        src=[src, shift, mask],
        dst=[dst],
        config={"shift_kind": "vector", "mask_merge_mode": "ZEROING"},
        reason=(
            "compound_reg_api_requires_sequence_lowering"
            if is_b64 else "instruction_not_supported_by_vfsimulator"
        ),
    )


__all__ = ["lower_reg_shift_right"]
