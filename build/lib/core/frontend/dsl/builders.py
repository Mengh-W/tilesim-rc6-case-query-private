# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""
from __future__ import annotations

from typing import Any, Callable

from core.frontend.ir.mir.core import MirOp, SourceLoc, Value
from core.frontend.ir.mir.effects import Effect, EffectKind, TensorRegion
from core.frontend.ir.mir.op_defs import get_op_def


class MirOpBuilder:
    """处理 `MirOpBuilder` 的职责。"""

    def __init__(self, region_of: Callable[[Value], TensorRegion]):
        """初始化实例。"""
        self._region_of = region_of

    def build(
        self,
        name: str,
        inputs: list[Value],
        outputs: list[Value],
        attrs: dict[str, Any],
        loc: SourceLoc | None,
    ) -> MirOp:
        """构建当前对象相关内容。"""
        if name == "ts.select":
            attrs = {**attrs, "condition_explicit": len(inputs) == 3}
        normalized_attrs = get_op_def(name).normalize_attrs(attrs)
        effects = self._effects(name, inputs, outputs, normalized_attrs)
        return MirOp(name, inputs=inputs, outputs=outputs, attrs=normalized_attrs, effects=effects, loc=loc)

    def _effects(
        self,
        name: str,
        inputs: list[Value],
        outputs: list[Value],
        attrs: dict[str, Any],
    ) -> list[Effect]:
        """处理 `_effects` 的职责。"""
        if name == "ts.null_op" or (name == "ts.select" and len(inputs) == 3):
            return [
                *(Effect.read(self._region_of(value)) for value in inputs),
                *(Effect.write(self._region_of(value)) for value in outputs),
            ]
        if name == "ts.mmad":
            return [
                Effect.read_write(self._region_of(outputs[0])),
                *(Effect.read(self._region_of(value)) for value in inputs[1:]),
            ]
        if name == "ts.gemm":
            return [
                *(Effect.read(self._region_of(value)) for value in inputs),
                Effect.write(self._region_of(outputs[0])),
            ]
        op_def = get_op_def(name)
        if op_def.effects:
            return self._schema_effects(name, inputs, outputs, attrs)
        return []

    def _schema_effects(
        self,
        name: str,
        inputs: list[Value],
        outputs: list[Value],
        attrs: dict[str, Any],
    ) -> list[Effect]:
        """处理 `_schema_effects` 的职责。"""
        op_def = get_op_def(name)
        operands = {
            **dict(zip(op_def.inputs, inputs)),
            **dict(zip(op_def.outputs, outputs)),
        }
        constructors = {
            EffectKind.READ: Effect.read,
            EffectKind.WRITE: Effect.write,
            EffectKind.READ_WRITE: Effect.read_write,
        }
        effects = []
        for effect in op_def.effects:
            kind = effect.kind
            if effect.operand == "src" and attrs.get("is_reuse_source"):
                kind = EffectKind.READ_WRITE
            if name.startswith("ts.power") and effect.operand in op_def.inputs and attrs.get("is_reuse_source"):
                kind = EffectKind.READ_WRITE
            effects.append(constructors[kind](self._region_of(operands[effect.operand])))
        return effects
