# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower the A5 Reg::Relu instruction observed in dav_3510 count kernels."""
from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity
from ._instruction import lower_masked_instruction


def lower_reg_relu(dst: VfValueEntity, src: VfValueEntity, mask: VfValueEntity, dtype: DType) -> VfInstEntity:
    return lower_masked_instruction(
        "Reg::Relu", VInst.RELU, dst, [src], mask, dtype,
        supported={DType.FP16, DType.FP32},
    )
