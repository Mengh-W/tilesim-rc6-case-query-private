# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Shared helpers for source-visible dav_c310 Reg API instructions."""

from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfInstEntity, VfValueEntity


_B8_B16_B32_DTYPES = {
    DType.FP8,
    DType.INT8,
    DType.UINT8,
    DType.FP16,
    DType.BF16,
    DType.INT16,
    DType.FP32,
    DType.INT32,
}
_B8_B16_B32_B64_DTYPES = _B8_B16_B32_DTYPES | {DType.INT64, DType.UINT64}


def require_dtype(source_api: str, dtype: DType, supported: set[DType]) -> None:
    """Reject dtype branches not closed by the selected dav_c310 implementation."""

    if not isinstance(dtype, DType) or dtype not in supported:
        dtype_name = dtype.name if isinstance(dtype, DType) else repr(dtype)
        raise NotImplementedError(f"{source_api} is not modeled for {dtype_name}")


def lower_placeholder_instruction(
    source_api: str,
    source_op: str,
    *,
    src: list[VfValueEntity] | None = None,
    dst: list[VfValueEntity] | None = None,
    config: dict | None = None,
    reason: str = "instruction_not_supported_by_vfsimulator",
) -> VfInstEntity:
    """Preserve a source-confirmed leaf and its dependencies as a placeholder."""

    return VfInstEntity(
        VInst.VPLACEHOLDER.mnemonic,
        src=[value.value_id for value in (src or [])],
        dst=[value.value_id for value in (dst or [])],
        attrs={
            "source_op": source_op,
            "source_api": source_api,
            "reason": reason,
            **(config or {}),
        },
    )


def lower_source_instruction(
    source_api: str,
    source_op: str,
    *,
    src: list[VfValueEntity] | None = None,
    dst: list[VfValueEntity] | None = None,
    inst: VInst | None = None,
    config: dict | None = None,
    reason: str = "instruction_not_supported_by_vfsimulator",
) -> VfInstEntity:
    """Lower a source leaf, preserving unsupported leaves as diagnostic placeholders."""

    if inst is None:
        return lower_placeholder_instruction(
            source_api,
            source_op,
            src=src,
            dst=dst,
            config=config,
            reason=reason,
        )
    return VfInstEntity(
        inst.mnemonic,
        src=[value.value_id for value in (src or [])],
        dst=[value.value_id for value in (dst or [])],
        attrs={"source_api": source_api, "source_op": source_op, **(config or {})},
    )


def lower_masked_instruction(
    source_api: str,
    inst: VInst,
    dst: VfValueEntity,
    operands: list[VfValueEntity],
    mask: VfValueEntity,
    dtype: DType,
    *,
    supported: set[DType],
    vfsimulator_supported: bool = True,
) -> VfInstEntity:
    """Lower one ZEROING/RegTraitNumOne Reg API leaf."""

    require_dtype(source_api, dtype, supported)
    config = {
        "source_api": source_api,
        "mask_merge_mode": "ZEROING",
        "reg_trait": "RegTraitNumOne",
    }
    if vfsimulator_supported:
        return VfInstEntity(inst.mnemonic, src=[value.value_id for value in [*operands, mask]],
                            dst=[dst.value_id], attrs=config)
    return lower_placeholder_instruction(
        source_api,
        inst.mnemonic,
        src=[*operands, mask],
        dst=[dst],
        config=config,
    )


__all__ = [
    "_B8_B16_B32_B64_DTYPES",
    "_B8_B16_B32_DTYPES",
    "lower_masked_instruction",
    "lower_placeholder_instruction",
    "lower_source_instruction",
    "require_dtype",
]
