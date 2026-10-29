# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Shared helpers for source-visible dav_c310 Reg API instructions."""

from core.common.entity import DType
from core.common.vinst import VInst
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp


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
    src: list[Value] | None = None,
    dst: list[Value] | None = None,
    config: dict | None = None,
    reason: str = "instruction_not_supported_by_vfsimulator",
) -> VfInstOp:
    """Preserve a source-confirmed leaf and its dependencies as a placeholder."""

    return VfInstOp(
        VInst.VPLACEHOLDER,
        src=list(src or []),
        dst=list(dst or []),
        config={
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
    src: list[Value] | None = None,
    dst: list[Value] | None = None,
    inst: VInst | None = None,
    config: dict | None = None,
    reason: str = "instruction_not_supported_by_vfsimulator",
) -> VfInstOp:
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
    return VfInstOp(
        inst,
        src=list(src or []),
        dst=list(dst or []),
        config={"source_api": source_api, "source_op": source_op, **(config or {})},
    )


def lower_masked_instruction(
    source_api: str,
    inst: VInst,
    dst: Value,
    operands: list[Value],
    mask: Value,
    dtype: DType,
    *,
    supported: set[DType],
    vfsimulator_supported: bool = True,
) -> VfInstOp:
    """Lower one ZEROING/RegTraitNumOne Reg API leaf."""

    require_dtype(source_api, dtype, supported)
    config = {
        "source_api": source_api,
        "mask_merge_mode": "ZEROING",
        "reg_trait": "RegTraitNumOne",
    }
    if vfsimulator_supported:
        return VfInstOp(inst, src=[*operands, mask], dst=[dst], config=config)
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
