# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower the RegTensor and MaskReg overloads of dav_c310 ``Reg::Pack``."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_placeholder_instruction

_TENSOR_PAIRS = {
    (DType.INT16, DType.INT8),
    (DType.INT32, DType.INT16),
    (DType.INT64, DType.INT32),
}


def lower_reg_pack(
    dst: VfValueEntity,
    src: VfValueEntity,
    *,
    src_dtype: DType | None = None,
    dst_dtype: DType | None = None,
    part: str = "LOWEST",
    operand_kind: str = "RegTensor",
) -> VfInstEntity:
    if part not in {"LOWEST", "HIGHEST"}:
        raise NotImplementedError(f"Reg::Pack part {part!r} is not modeled")
    if operand_kind == "MaskReg":
        return lower_placeholder_instruction(
            "Reg::Pack", "PPACK", src=[src], dst=[dst], config={"part": part, "operand_kind": operand_kind}
        )
    if operand_kind != "RegTensor" or (src_dtype, dst_dtype) not in _TENSOR_PAIRS:
        raise NotImplementedError(
            f"Reg::Pack is not modeled for {operand_kind} {src_dtype!r}->{dst_dtype!r}"
        )
    is_b64 = src_dtype in {DType.INT64, DType.UINT64}
    return lower_placeholder_instruction(
        "Reg::Pack",
        "PACK_B64_IMPL" if is_b64 else "VPACK",
        src=[src],
        dst=[dst],
        config={
            "part": part,
            "operand_kind": operand_kind,
            "src_dtype": src_dtype.name,
            "dst_dtype": dst_dtype.name,
        },
        reason=(
            "compound_reg_api_requires_sequence_lowering"
            if is_b64 else "instruction_not_supported_by_vfsimulator"
        ),
    )


__all__ = ["lower_reg_pack"]
