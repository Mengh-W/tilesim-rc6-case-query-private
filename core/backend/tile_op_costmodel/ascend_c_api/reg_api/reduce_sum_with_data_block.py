# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::ReduceSumWithDataBlock`` to ``vcgadd``."""

from core.common.entity import DType
from core.common.vinst import VInst
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import lower_masked_instruction

_SUPPORTED_DTYPES = {DType.FP16, DType.FP32, DType.INT16, DType.INT32}


def lower_reg_reduce_sum_with_data_block(
    dst: Value, src: Value, mask: Value, dtype: DType
) -> VfInstOp:
    return lower_masked_instruction(
        "Reg::ReduceSumWithDataBlock",
        VInst.VCGADD,
        dst,
        [src],
        mask,
        dtype,
        supported=_SUPPORTED_DTYPES,
        vfsimulator_supported=False,
    )


__all__ = ["lower_reg_reduce_sum_with_data_block"]
