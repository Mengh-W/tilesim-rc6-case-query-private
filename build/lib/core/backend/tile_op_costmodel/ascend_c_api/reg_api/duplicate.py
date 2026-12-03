# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower masked and implicit-full-mask ``Reg::Duplicate`` overloads for dav_c310."""

from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_placeholder_instruction, require_dtype

_SUPPORTED_DTYPES = {
    DType.BOOL,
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


def lower_reg_duplicate(
    dst: VfValueEntity,
    source: VfValueEntity,
    mask: VfValueEntity | None,
    dtype: DType,
    *,
    source_kind: str,
) -> VfInstEntity:
    require_dtype("Reg::Duplicate", dtype, _SUPPORTED_DTYPES)
    operands = [source, *([mask] if mask is not None else [])]
    config = {
        "source_api": "Reg::Duplicate",
        "source_kind": source_kind,
        "reg_trait": "RegTraitNumOne",
        "mask_merge_mode": "ZEROING" if mask is not None else "IMPLICIT_ALL",
    }
    if dtype in {DType.INT64, DType.UINT64}:
        return lower_placeholder_instruction(
            "Reg::Duplicate",
            "DuplicateB64Impl",
            src=operands,
            dst=[dst],
            config=config,
            reason="compound_reg_api_requires_sequence_lowering",
        )
    return VfInstEntity(
        VInst.VDUP.mnemonic,
        src=[value.value_id for value in operands],
        dst=[value.value_id for value in [dst]],
        attrs=config,
    )


__all__ = ["lower_reg_duplicate"]
