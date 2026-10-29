# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::MulAddDst`` while preserving its in-place dependency."""

from core.common.entity import DType
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import lower_placeholder_instruction, require_dtype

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


def lower_reg_mul_add_dst(
    dst: Value, src0: Value, src1: Value, mask: Value, dtype: DType
) -> VfInstOp:
    require_dtype("Reg::MulAddDst", dtype, _SUPPORTED_DTYPES)
    is_b64 = dtype in {DType.INT64, DType.UINT64}
    return lower_placeholder_instruction(
        "Reg::MulAddDst",
        "MUL_ADD_DST_B64_IMPL" if is_b64 else "VMULA",
        src=[dst, src0, src1, mask],
        dst=[dst],
        config={"mask_merge_mode": "ZEROING" if is_b64 else "MERGING"},
        reason=(
            "compound_reg_api_requires_sequence_lowering"
            if is_b64 else "instruction_not_supported_by_vfsimulator"
        ),
    )


__all__ = ["lower_reg_mul_add_dst"]
