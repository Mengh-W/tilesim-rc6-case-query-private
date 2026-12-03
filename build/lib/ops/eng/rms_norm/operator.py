# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Architecture dispatcher for engineering RmsNorm models."""

from __future__ import annotations

from typing import Any

from core.arch import ArchFamily, HardwareTarget, resolve_hardware
from core.common.entity import BackendType, OpType
from core.common.op_registry import op_registry
from core.pipeline.basic_operator import OperatorInput
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.rms_norm.a2a3 import EngRmsNorm as EngRmsNormA2A3
from ops.eng.rms_norm.a5 import EngRmsNormA5


_IMPLEMENTATIONS: dict[ArchFamily, type[EngineeringOperator]] = {
    ArchFamily.A2_A3: EngRmsNormA2A3,
    ArchFamily.A5: EngRmsNormA5,
}


def _implementation(target: HardwareTarget) -> type[EngineeringOperator]:
    hardware = resolve_hardware(target)
    try:
        return _IMPLEMENTATIONS[hardware.family]
    except KeyError as exc:
        raise ValueError(f"RmsNorm does not support architecture family {hardware.family.value!r}") from exc

@op_registry.register(OpType.RmsNorm, BackendType.ENG)
class EngRmsNorm(EngineeringOperator):
    """Create the architecture-specific RmsNorm implementation."""

    def __new__(cls, op_input: OperatorInput):
        if cls is EngRmsNorm:
            return _implementation(op_input.target)(op_input)
        return super().__new__(cls)

    @classmethod
    def op_input_convert(cls, op_input: dict[str, Any]) -> OperatorInput:
        implementation = _implementation(op_input["target"])
        return implementation.op_input_convert(op_input)

    def _input_check(self):
        raise AssertionError("RmsNorm dispatcher must return an architecture implementation")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        raise AssertionError("RmsNorm dispatcher must return an architecture implementation")
