# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::UpdateMask`` from dav_c310 ``kernel_reg_compute_maskreg_impl.h``."""

from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfInstEntity, VfValueEntity

_PREDICATE_INST_BY_BYTES = {1: "PLT_B8", 2: "PLT_B16", 4: "PLT_B32"}


def lower_reg_update_mask(mask: VfValueEntity, scalar: VfValueEntity, dtype: DType) -> VfInstEntity:
    """Preserve UpdateMask and its scalar update until vfsimulator supports PLT."""

    try:
        source_cce = _PREDICATE_INST_BY_BYTES[dtype.size]
    except KeyError as exc:
        raise NotImplementedError(f"Reg::UpdateMask is not modeled for {dtype.name}") from exc
    return VfInstEntity(
        VInst.VPLACEHOLDER.mnemonic,
        src=[scalar.value_id],
        dst=[mask.value_id, scalar.value_id],
        attrs={
            "source_op": source_cce,
            "source_api": "Reg::UpdateMask",
            "reason": "predicate_instruction_not_supported_by_vfsimulator",
            "reg_trait": "RegTraitNumOne",
            "updates_scalar": True,
        },
    )


__all__ = ["lower_reg_update_mask"]
