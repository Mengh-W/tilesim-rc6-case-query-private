# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::Abs`` for the dav_c310 intrinsic branch."""

from core.backend.tile_op_costmodel.ascend_c_api.reg_api._instruction import (
    lower_masked_instruction,
)
from core.common.entity import DType
from core.common.vinst import VInst
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp


def lower_reg_abs(dst: Value, src: Value, mask: Value, dtype: DType) -> VfInstOp:
    return lower_masked_instruction(
        "Reg::Abs", VInst.VABS, dst, [src], mask, dtype,
        supported={DType.INT8, DType.INT16, DType.INT32, DType.FP16, DType.FP32},
    )


__all__ = ["lower_reg_abs"]
