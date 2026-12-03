# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::Neg`` to the dav_c310 ``vneg`` leaf."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_placeholder_instruction, require_dtype

_SUPPORTED_DTYPES = {DType.INT8, DType.INT16, DType.INT32, DType.INT64, DType.FP16, DType.FP32}


def lower_reg_neg(dst: VfValueEntity, src: VfValueEntity, mask: VfValueEntity, dtype: DType) -> VfInstEntity:
    require_dtype("Reg::Neg", dtype, _SUPPORTED_DTYPES)
    is_b64 = dtype is DType.INT64
    return lower_placeholder_instruction(
        "Reg::Neg",
        "NEG_B64_IMPL" if is_b64 else "VNEG",
        src=[src, mask],
        dst=[dst],
        config={"mask_merge_mode": "ZEROING"},
        reason=(
            "compound_reg_api_requires_sequence_lowering"
            if is_b64 else "instruction_not_supported_by_vfsimulator"
        ),
    )


__all__ = ["lower_reg_neg"]
