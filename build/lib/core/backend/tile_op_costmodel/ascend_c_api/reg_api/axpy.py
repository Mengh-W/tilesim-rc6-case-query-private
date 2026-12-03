# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::Axpy`` to the dav_c310 ``vaxpy`` leaf."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_placeholder_instruction, require_dtype

_SUPPORTED_DTYPES = {DType.FP16, DType.FP32, DType.INT64, DType.UINT64}


def lower_reg_axpy(
    dst: VfValueEntity, src: VfValueEntity, scalar: VfValueEntity, mask: VfValueEntity, dtype: DType
) -> VfInstEntity:
    require_dtype("Reg::Axpy", dtype, _SUPPORTED_DTYPES)
    is_b64 = dtype in {DType.INT64, DType.UINT64}
    return lower_placeholder_instruction(
        "Reg::Axpy",
        "AXPY_B64_IMPL" if is_b64 else "VAXPY",
        src=[dst, src, scalar, mask],
        dst=[dst],
        config={"mask_merge_mode": "ZEROING"},
        reason=(
            "compound_reg_api_requires_sequence_lowering"
            if is_b64 else "instruction_not_supported_by_vfsimulator"
        ),
    )


__all__ = ["lower_reg_axpy"]
