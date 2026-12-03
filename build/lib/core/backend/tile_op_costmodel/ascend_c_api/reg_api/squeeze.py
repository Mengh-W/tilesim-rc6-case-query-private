# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Preserve the dav_3510 Extract FP16 Reg::Squeeze NO_STORE_REG leaf."""

from ._instruction import lower_source_instruction


def lower_reg_squeeze_packed_fp16(dst, packed_src, mask):
    # Extract's preceding load returns packed 32-bit words. The C++ cast to
    # a half register is a bit reinterpretation, not a numeric conversion.
    return lower_source_instruction(
        "Reg::Squeeze", "VSQZ", src=[packed_src, mask], dst=[dst],
        config={"gather_mode": "NO_STORE_REG", "source_bitcast_dtype": "FP16"},
        reason="squeeze_not_supported_by_vfsimulator",
    )
