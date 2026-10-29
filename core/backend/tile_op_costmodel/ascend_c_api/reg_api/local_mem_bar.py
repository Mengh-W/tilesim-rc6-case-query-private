# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::LocalMemBar`` from dav_c310 membar implementation."""

from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import lower_placeholder_instruction

_BARRIER_MODES = {
    ("VEC_STORE", "VEC_LOAD"): "VST_VLD",
    ("VEC_LOAD", "VEC_STORE"): "VLD_VST",
    ("VEC_STORE", "VEC_STORE"): "VST_VST",
    ("VEC_STORE", "SCALAR_LOAD"): "VST_LD",
    ("VEC_STORE", "SCALAR_STORE"): "VST_ST",
    ("VEC_LOAD", "SCALAR_STORE"): "VLD_ST",
    ("SCALAR_STORE", "VEC_LOAD"): "ST_VLD",
    ("SCALAR_STORE", "VEC_STORE"): "ST_VST",
    ("SCALAR_LOAD", "VEC_STORE"): "LD_VST",
    ("VEC_ALL", "VEC_ALL"): "VV_ALL",
    ("VEC_ALL", "SCALAR_ALL"): "VS_ALL",
    ("SCALAR_ALL", "VEC_ALL"): "SV_ALL",
}


def lower_reg_local_mem_bar(
    src_mem_type: str,
    dst_mem_type: str,
    *,
    dependencies: list[Value] | None = None,
    tokens: list[Value] | None = None,
) -> VfInstOp:
    try:
        barrier_mode = _BARRIER_MODES[(src_mem_type, dst_mem_type)]
    except KeyError as exc:
        raise NotImplementedError(
            f"Reg::LocalMemBar {src_mem_type}->{dst_mem_type} is not modeled"
        ) from exc
    return lower_placeholder_instruction(
        "Reg::LocalMemBar",
        "MEM_BAR",
        src=list(dependencies or []),
        dst=list(tokens or []),
        config={
            "src_mem_type": src_mem_type,
            "dst_mem_type": dst_mem_type,
            "barrier_mode": barrier_mode,
        },
        reason="barrier_instruction_not_supported_by_vfsimulator",
    )


__all__ = ["lower_reg_local_mem_bar"]
