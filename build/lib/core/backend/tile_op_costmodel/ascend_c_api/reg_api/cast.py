# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::Cast`` from dav_c310 ``kernel_reg_compute_vec_vconv_impl.h``."""

from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import (
    _B8_B16_B32_B64_DTYPES,
    lower_placeholder_instruction,
    require_dtype,
)

_VFSIM_CASTS = {
    (DType.FP16, DType.FP32): VInst.VCVT_F16_TO_F32,
    (DType.FP32, DType.FP16): VInst.VCVT_F32_TO_F16,
    (DType.FP32, DType.INT32): VInst.VCVT_F32_TO_S32,
    (DType.INT32, DType.FP32): VInst.VCVT_S32_TO_F32,
}
_SUPPORTED_CASTS = {
    (DType.INT8, DType.INT16),
    (DType.INT16, DType.INT32),
    (DType.INT32, DType.INT64),
    (DType.FP16, DType.FP32),
    (DType.BF16, DType.FP32),
    (DType.UINT8, DType.FP16),
    (DType.INT8, DType.FP16),
    (DType.INT16, DType.FP32),
    (DType.INT16, DType.UINT8),
    (DType.INT32, DType.INT16),
    (DType.INT64, DType.INT32),
    (DType.INT32, DType.UINT8),
    (DType.FP32, DType.INT16),
    (DType.FP16, DType.UINT8),
    (DType.FP16, DType.INT8),
    (DType.BF16, DType.INT32),
    (DType.FP32, DType.INT64),
    (DType.FP32, DType.FP16),
    (DType.FP32, DType.BF16),
    (DType.FP32, DType.INT32),
    (DType.FP16, DType.INT16),
    (DType.BF16, DType.FP16),
    (DType.FP16, DType.INT32),
    (DType.INT64, DType.FP32),
    (DType.INT16, DType.FP16),
    (DType.INT32, DType.FP32),
    (DType.FP16, DType.BF16),
}


def lower_reg_cast(
    dst: VfValueEntity,
    src: VfValueEntity,
    mask: VfValueEntity,
    src_dtype: DType,
    dst_dtype: DType,
    *,
    round_mode: str = "CAST_NONE",
    sat_mode: str = "NO_SAT",
    layout: str = "ZERO",
) -> VfInstEntity:
    require_dtype("Reg::Cast source", src_dtype, _B8_B16_B32_B64_DTYPES)
    require_dtype("Reg::Cast destination", dst_dtype, _B8_B16_B32_B64_DTYPES)
    if (src_dtype, dst_dtype) not in _SUPPORTED_CASTS:
        raise NotImplementedError(
            f"Reg::Cast is not modeled for {src_dtype.name}->{dst_dtype.name}"
        )
    config = {
        "source_api": "Reg::Cast",
        "src_dtype": src_dtype.name,
        "dst_dtype": dst_dtype.name,
        "round_mode": round_mode,
        "sat_mode": sat_mode,
        "layout": layout,
        "mask_merge_mode": "ZEROING",
    }
    inst = _VFSIM_CASTS.get((src_dtype, dst_dtype))
    if inst is not None:
        return VfInstEntity(inst.mnemonic, src=[value.value_id for value in [src, mask]], dst=[value.value_id for value in [dst]], attrs=config)
    return lower_placeholder_instruction(
        "Reg::Cast", "VCVT", src=[src, mask], dst=[dst], config=config
    )


__all__ = ["lower_reg_cast"]
