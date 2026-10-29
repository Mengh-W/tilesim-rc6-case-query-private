# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower the A5 Reg::Relu instruction observed in dav_3510 count kernels."""
from core.common.entity import DType
from core.common.vinst import VInst
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp
from ._instruction import lower_masked_instruction


def lower_reg_relu(dst: Value, src: Value, mask: Value, dtype: DType) -> VfInstOp:
    return lower_masked_instruction(
        "Reg::Relu", VInst.RELU, dst, [src], mask, dtype,
        supported={DType.FP16, DType.FP32},
    )
