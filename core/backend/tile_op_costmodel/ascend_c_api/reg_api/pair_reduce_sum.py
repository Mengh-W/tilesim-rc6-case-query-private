# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::PairReduceSum`` to the dav_c310 ``vcpadd`` leaf."""

from core.common.entity import DType
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import lower_placeholder_instruction, require_dtype

_SUPPORTED_DTYPES = {DType.FP16, DType.FP32}


def lower_reg_pair_reduce_sum(
    dst: Value, src: Value, mask: Value, dtype: DType
) -> VfInstOp:
    require_dtype("Reg::PairReduceSum", dtype, _SUPPORTED_DTYPES)
    return lower_placeholder_instruction(
        "Reg::PairReduceSum",
        "VCPADD",
        src=[src, mask],
        dst=[dst],
        config={"mask_merge_mode": "ZEROING"},
    )


__all__ = ["lower_reg_pair_reduce_sum"]
