# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::CreateMask`` from dav_c310 mask-register implementation."""

from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

_PREDICATE_INST_BY_BYTES = {1: "PSET_B8", 2: "PSET_B16", 4: "PSET_B32"}
_MASK_PATTERNS = {"ALL", "ALLF", "H", "VL1", "VL8", "VL16", "VL32"}


def lower_reg_create_mask(
    mask: VfValueEntity, dtype: DType, *, pattern: str = "ALL"
) -> VfInstEntity:
    if pattern not in _MASK_PATTERNS:
        raise NotImplementedError(f"Reg::CreateMask pattern {pattern!r} is not modeled")
    try:
        source_cce = _PREDICATE_INST_BY_BYTES[dtype.size]
    except KeyError as exc:
        raise NotImplementedError(f"Reg::CreateMask is not modeled for {dtype.name}") from exc
    return VfInstEntity(
        VInst.VPLACEHOLDER.mnemonic,
        dst=[value.value_id for value in [mask]],
        attrs={
            "source_op": source_cce,
            "source_api": "Reg::CreateMask",
            "reason": "predicate_instruction_not_supported_by_vfsimulator",
            "mask_pattern": pattern,
            "reg_trait": "RegTraitNumOne",
        },
    )


__all__ = ["lower_reg_create_mask"]
