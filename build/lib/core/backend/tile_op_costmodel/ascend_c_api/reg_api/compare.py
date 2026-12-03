# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::Compare`` comparison modes for dav_c310."""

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

_MODE_TO_INST = {
    "EQ": VInst.VCMP_EQ,
    "NE": VInst.VCMP_NE,
    "GT": VInst.VCMP_GT,
    "GE": VInst.VCMP_GE,
    "LT": VInst.VCMP_LT,
    "LE": VInst.VCMP_LE,
}


def lower_reg_compare(
    dst: VfValueEntity, src0: VfValueEntity, src1: VfValueEntity, mask: VfValueEntity, dtype: DType, *, mode: str
) -> VfInstEntity:
    require_dtype("Reg::Compare", dtype, _SUPPORTED_DTYPES)
    if mode not in _MODE_TO_INST:
        raise NotImplementedError(f"Reg::Compare mode {mode!r} is not modeled")
    is_b64 = dtype in {DType.INT64, DType.UINT64}
    return lower_source_instruction(
        "Reg::Compare",
        f"COMPARE_B64_{mode}_IMPL" if is_b64 else f"VCMP_{mode}",
        inst=None if is_b64 else _MODE_TO_INST[mode],
        src=[src0, src1, mask],
        dst=[dst],
        config={"compare_mode": mode},
        reason=(
            "compound_reg_api_requires_sequence_lowering"
            if is_b64 else "instruction_not_supported_by_vfsimulator"
        ),
    )


__all__ = ["lower_reg_compare"]
