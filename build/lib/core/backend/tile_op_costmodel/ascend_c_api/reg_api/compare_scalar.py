# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::CompareScalar`` comparison modes for dav_c310."""

from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_source_instruction, require_dtype

_SUPPORTED_DTYPES = {
    DType.UINT8,
    DType.INT8,
    DType.INT16,
    DType.INT32,
    DType.FP16,
    DType.BF16,
    DType.FP32,
    DType.INT64,
    DType.UINT64,
}

_MODES = {"EQ", "NE", "GT", "GE", "LT", "LE"}


def lower_reg_compare_scalar(
    dst: VfValueEntity, src: VfValueEntity, scalar: VfValueEntity, mask: VfValueEntity, dtype: DType, *, mode: str
) -> VfInstEntity:
    require_dtype("Reg::CompareScalar", dtype, _SUPPORTED_DTYPES)
    if mode not in _MODES:
        raise NotImplementedError(f"Reg::CompareScalar mode {mode!r} is not modeled")
    is_b64 = dtype in {DType.INT64, DType.UINT64}
    return lower_source_instruction(
        "Reg::CompareScalar",
        f"COMPARE_SCALAR_B64_{mode}_IMPL" if is_b64 else f"VCMPS_{mode}",
        inst=VInst.VCMPVS_EQ if mode == "EQ" and not is_b64 else None,
        src=[src, scalar, mask],
        dst=[dst],
        config={"compare_mode": mode},
        reason=(
            "compound_reg_api_requires_sequence_lowering"
            if is_b64 else "instruction_not_supported_by_vfsimulator"
        ),
    )


__all__ = ["lower_reg_compare_scalar"]
