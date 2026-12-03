# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Small TS-MIR construction helpers for external adaptors.

Adaptors often need a tiny temporary representation while parsing foreign IR
text.  Keep that representation local to the adaptor package so TTIR/HIVM/
PyTorch no longer depend on the old frontend IR bridge.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from core.common.entity import CoreType, DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.common.vinst import VInst
from core.frontend.ir.mir.core import ForOp, FuncOp, IfOp, IndexVar, MirNode, MirOp, Module, Symbol, TaskOp, Value, SourceLoc
from core.frontend.ir.mir.effects import Effect, TensorRegion
from core.frontend.ir.mir.op_defs import BUILTIN_OP_DEFS
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp, VfSegment


@dataclass
class RangeRef:
    start: Any
    end: Any
    step: Any = 1

    def shape(self) -> Any:
        if all(isinstance(v, int) for v in (self.start, self.end, self.step)):
            return max(0, (self.end - self.start + self.step - 1) // self.step)
        if self.start == 0 and self.step == 1:
            return self.end
        return f"(({self.end} - {self.start} + {self.step} - 1) // {self.step})"


@dataclass
class VarRef:
    name: str
    value: Any = None

    @property
    def origin_name(self) -> str:
        return self.name


@dataclass
class TensorRef:
    name: str
    shape: list[Any]
    dtype: DType | str
    mem_loc: MemLoc | str
    raw_tensor: "TensorRef | None" = None
    origin_name: str | None = None
    offsets: list[Any] | None = None
    physical_address: dict[str, Any] | None = None
    metadata_zero_based_view: bool = False
    # Original storage coordinates for a compute-only logical reshape.
    dependency_tensor: "TensorRef | None" = None

    def __post_init__(self):
        if self.origin_name is None:
            self.origin_name = self.name


@dataclass
class OpNode:
    op_code: TileOpCode
    inputs: list[Any] = field(default_factory=list)
    outputs: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] | None = None
    loc: SourceLoc | None = None


@dataclass
class ForNode:
    index: VarRef
    body: list["AdaptorNode"] = field(default_factory=list)
    scope_id: str = ""
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class IfNode:
    condition: Any
    then_body: list["AdaptorNode"] = field(default_factory=list)
    else_body: list["AdaptorNode"] = field(default_factory=list)


@dataclass
class TaskNode:
    name: str
    body: list["AdaptorNode"] = field(default_factory=list)
    indices: list[VarRef] = field(default_factory=list)
    core_type: CoreType | str | None = None
    attrs: dict[str, Any] = field(default_factory=dict)


AdaptorNode = OpNode | ForNode | IfNode | TaskNode


_BACKEND_ONLY_ATTRS = {
    "dma_mode",
    "fixpipe_already_inserted",
}


def adaptor_nodes_to_mir(
    name: str,
    nodes: list[AdaptorNode],
    dynamic_shape: dict[str, Any] | None = None,
) -> Module:
    dynamic_shape = dynamic_shape or {}
    func = FuncOp(name=name, body=[_lower_node(node, dynamic_shape) for node in nodes])
    _collect_symbols(func)
    return Module(funcs=[func])


def tensor_to_region(tensor: TensorRef, dynamic_shape: dict[str, Any] | None = None) -> TensorRegion:
    dynamic_shape = dynamic_shape or {}
    base = _raw_base_name(tensor)
    offsets = []
    sizes = []
    for dim in tensor.shape:
        if isinstance(dim, RangeRef):
            offsets.append(_expr_to_obj(dim.start, dynamic_shape))
            sizes.append(_expr_to_obj(dim.shape(), dynamic_shape))
        else:
            offsets.append(0)
            sizes.append(_expr_to_obj(dim, dynamic_shape))
    current = tensor
    while current.offsets is None and current.raw_tensor is not None:
        current = current.raw_tensor
    if current.offsets is not None and len(current.offsets) == len(offsets):
        offsets = [_expr_to_obj(value, dynamic_shape) for value in current.offsets]
    physical = tensor
    while physical.physical_address is None and physical.raw_tensor is not None:
        physical = physical.raw_tensor
    attrs = dict(physical.physical_address or {})
    if tensor.dependency_tensor is not None:
        dependency = tensor_to_region(tensor.dependency_tensor, dynamic_shape)
        if dependency.base != base or dependency.mem_loc != _mem_loc(tensor.mem_loc):
            raise ValueError("Logical reshape changed storage identity")
        attrs["hivm_dependency_view"] = dependency.attrs.get("hivm_dependency_view", {
            "offsets": dependency.offsets, "sizes": dependency.sizes,
        })
    return TensorRegion(
        base=base,
        offsets=tuple(offsets),
        sizes=tuple(sizes),
        mem_loc=_mem_loc(tensor.mem_loc),
        dtype=_dtype(tensor.dtype),
        attrs=attrs,
    )


def _lower_node(node: AdaptorNode, dynamic_shape: dict[str, Any]) -> MirNode:
    if isinstance(node, MirOp):
        return node
    if isinstance(node, OpNode):
        return _lower_op(node, dynamic_shape)
    if isinstance(node, TaskNode):
        core_type = _normalize_core_type(node.core_type) or _infer_task_core_type(node)
        return TaskOp(
            name=node.name,
            indices=[IndexVar(v.origin_name, _expr_to_obj(v.value, dynamic_shape)) for v in node.indices],
            ranges=[_range_end(v.value, dynamic_shape) for v in node.indices],
            body=[_lower_node(child, dynamic_shape) for child in node.body],
            attrs={**node.attrs, "core_type": core_type.name.lower()},
        )
    if isinstance(node, ForNode):
        range_ref = node.index.value
        return ForOp(
            index=IndexVar(node.index.origin_name, _expr_to_obj(range_ref, dynamic_shape)),
            start=_expr_to_obj(range_ref.start, dynamic_shape) if isinstance(range_ref, RangeRef) else 0,
            end=_expr_to_obj(range_ref.end, dynamic_shape) if isinstance(range_ref, RangeRef)
            else _expr_to_obj(range_ref, dynamic_shape),
            step=_expr_to_obj(range_ref.step, dynamic_shape) if isinstance(range_ref, RangeRef) else 1,
            body=[_lower_node(child, dynamic_shape) for child in node.body],
            attrs={"scope_id": node.scope_id, **node.attrs},
        )
    if isinstance(node, IfNode):
        return IfOp(
            condition=_expr_to_obj(node.condition, dynamic_shape),
            then_body=[_lower_node(child, dynamic_shape) for child in node.then_body],
            else_body=[_lower_node(child, dynamic_shape) for child in node.else_body],
        )
    raise TypeError(f"Unsupported adaptor node for TS-MIR lowering: {type(node).__name__}")


def _lower_op(node: OpNode, dynamic_shape: dict[str, Any]) -> MirOp:
    op_name = f"ts.{node.op_code.value}"
    if op_name not in BUILTIN_OP_DEFS:
        canonical = BUILTIN_OP_DEFS.get(op_name.lower())
        if canonical is not None and canonical.op_code == node.op_code:
            op_name = canonical.name
    attrs = _normalize_attrs(op_name, _default_attrs(op_name, node))
    inputs = [_value_from_obj(obj, dynamic_shape) for obj in node.inputs]
    outputs = [_value_from_obj(obj, dynamic_shape) for obj in node.outputs]
    return MirOp(
        op=op_name,
        inputs=inputs,
        outputs=outputs,
        attrs=attrs,
        effects=_build_effects(op_name, node.inputs, node.outputs, dynamic_shape),
        loc=node.loc,
    )


def _default_attrs(op_name: str, node: OpNode) -> dict[str, Any]:
    attrs = dict(node.attrs or {})
    if op_name == "ts.select":
        attrs["condition_explicit"] = len(node.inputs) == 3
    if op_name == "ts.alloc" and node.outputs and isinstance(node.outputs[0], TensorRef):
        tensor = node.outputs[0]
        attrs.setdefault("mem_loc", _mem_loc(tensor.mem_loc).value)
        attrs.setdefault("shape", [
            dim.shape() if isinstance(dim, RangeRef) else dim
            for dim in tensor.shape
        ])
        dtype = _dtype(tensor.dtype)
        attrs.setdefault("dtype", dtype.desc if isinstance(dtype, DType) else str(dtype))
    return attrs


def _normalize_attrs(op_name: str, attrs: dict[str, Any] | None) -> dict[str, Any]:
    normalized = dict(attrs or {})
    for key in _BACKEND_ONLY_ATTRS:
        normalized.pop(key, None)
    if "reduce_axis" in normalized and "axis" not in normalized:
        axis = normalized.pop("reduce_axis")
        # axis 仅用于 MIR 校验：真实归约语义（除数 reduce_count、输出形状
        # _output_shape）由展开携带，成本模型不消费 axis。展开常把原始
        # dim（None 或元组）直接塞进来，这里统一归一成合法 int，
        # 不影响任何成本（含 MTE3）。
        if isinstance(axis, (list, tuple)):
            axis = axis[0] if axis else 0
        elif axis is None:
            axis = 0
        normalized["axis"] = axis
    if op_name in {"ts.reduce_sum", "ts.reduce_max", "ts.reduce_min", "ts.broadcast"} and "axis" not in normalized:
        normalized["axis"] = 0
    op_def = BUILTIN_OP_DEFS.get(op_name)
    if op_def is None:
        return normalized
    # Drop attrs unknown to the op schema. The PyTorch adaptor may carry
    # expansion-internal / proxy metadata (e.g. _output_shape, _output_dtype,
    # semantic, conv stride/padding) that is irrelevant to the THEO costmodel,
    # which reads shapes from operands. Keeping only known attrs lets the
    # foreign-IR expansion sub-ops lower cleanly. (adaptor_nodes_to_mir is used
    # only by the PyTorch adaptor, so this does not affect the DSL path.)
    known = set(op_def.attrs.keys())
    for key in [k for k in normalized if k not in known]:
        normalized.pop(key)
    return op_def.normalize_attrs(normalized)


def _build_effects(
    op_name: str,
    inputs: list[Any],
    outputs: list[Any],
    dynamic_shape: dict[str, Any],
) -> list[Effect]:
    op_def = BUILTIN_OP_DEFS.get(op_name)
    if op_def is None:
        return []

    if op_name == "ts.null_op" or (op_name == "ts.select" and len(inputs) == 3):
        # Unlike fixed-arity ops, all tensor operands carry dependencies.
        # Scalar/loop operands have no tensor memory region.
        return [
            *(Effect.read(tensor_to_region(obj, dynamic_shape))
              for obj in inputs if isinstance(obj, TensorRef)),
            *(Effect.write(tensor_to_region(obj, dynamic_shape))
              for obj in outputs if isinstance(obj, TensorRef)),
        ]

    operands: dict[str, TensorRef] = {}
    for name, obj in zip(op_def.inputs, inputs):
        if isinstance(obj, TensorRef):
            operands[name] = obj
    for name, obj in zip(op_def.outputs, outputs):
        if isinstance(obj, TensorRef):
            operands[name] = obj

    effects = []
    for effect_def in op_def.effects:
        tensor = operands.get(effect_def.operand)
        if tensor is None:
            continue
        region = tensor_to_region(tensor, dynamic_shape)
        if effect_def.kind.value == "read":
            effects.append(Effect.read(region))
        elif effect_def.kind.value == "write":
            effects.append(Effect.write(region))
        elif effect_def.kind.value == "read_write":
            effects.append(Effect.read_write(region))
    return effects


def _value_from_obj(obj: Any, dynamic_shape: dict[str, Any]) -> Value:
    attrs: dict[str, Any] = {}
    if isinstance(obj, TensorRef):
        region = tensor_to_region(obj, dynamic_shape)
        attrs = {
            "shape": [
                _expr_to_obj(dim.shape(), dynamic_shape) if isinstance(dim, RangeRef)
                else _expr_to_obj(dim, dynamic_shape)
                for dim in obj.shape
            ],
            "dtype": _dtype(obj.dtype),
            "mem_loc": _mem_loc(obj.mem_loc),
            "region": {
                "offsets": list(region.offsets),
                "sizes": list(region.sizes),
                "attrs": dict(region.attrs),
            },
            "raw_shape": list(region.sizes),
        }
    return Value(
        name=getattr(obj, "name", str(obj)),
        type=type(obj).__name__,
        origin_name=getattr(obj, "origin_name", None),
        attrs=attrs,
    )


def _infer_task_core_type(task: TaskNode) -> CoreType:
    core_set = set()
    for op in _return_ops(task.body):
        if op.op_code == TileOpCode.COPY:
            continue
        try:
            core_type = op.op_code.get_core_type()
        except Exception:
            core_type = None
        if core_type is not None:
            core_set.add(core_type)
    if CoreType.AIC in core_set and CoreType.AIV in core_set:
        return CoreType.MIX
    if CoreType.AIC in core_set:
        return CoreType.AIC
    if CoreType.AIV in core_set:
        return CoreType.AIV
    return CoreType.MIX


def _return_ops(nodes: list[AdaptorNode]) -> list[OpNode]:
    ret = []
    for node in nodes:
        if isinstance(node, OpNode):
            ret.append(node)
        elif isinstance(node, TaskNode):
            ret.extend(_return_ops(node.body))
        elif isinstance(node, ForNode):
            ret.extend(_return_ops(node.body))
        elif isinstance(node, IfNode):
            ret.extend(_return_ops(node.then_body))
            ret.extend(_return_ops(node.else_body))
    return ret


def _normalize_core_type(core_type: CoreType | str | None) -> CoreType | None:
    if core_type is None:
        return None
    if isinstance(core_type, CoreType):
        return core_type
    normalized = str(core_type).upper()
    for item in CoreType:
        if item.name == normalized or item.desc.upper() == normalized:
            return item
    return None


def _raw_base_name(tensor: TensorRef) -> str:
    cur = tensor
    while cur.raw_tensor is not None:
        cur = cur.raw_tensor
    return cur.origin_name


def _range_end(value: Any, dynamic_shape: dict[str, Any]) -> Any:
    if isinstance(value, RangeRef):
        return _expr_to_obj(value.end, dynamic_shape)
    return _expr_to_obj(value, dynamic_shape)


def _expr_to_obj(expr: Any, dynamic_shape: dict[str, Any] | None = None) -> Any:
    dynamic_shape = dynamic_shape or {}
    if isinstance(expr, RangeRef):
        return (
            _expr_to_obj(expr.start, dynamic_shape),
            _expr_to_obj(expr.end, dynamic_shape),
            _expr_to_obj(expr.step, dynamic_shape),
        )
    if isinstance(expr, VarRef):
        return dynamic_shape.get(expr.name, expr.name)
    if isinstance(expr, str):
        return dynamic_shape.get(expr, expr)
    return expr


def _mem_loc(mem_loc: MemLoc | str) -> MemLoc:
    return mem_loc if isinstance(mem_loc, MemLoc) else MemLoc.from_str(str(mem_loc))


def _dtype(dtype: DType | str) -> DType | str:
    if isinstance(dtype, DType):
        return dtype
    try:
        return DType.from_str(str(dtype))
    except Exception:
        return str(dtype)


def _collect_symbols(func: FuncOp):
    seen = set()
    symbols = []

    def visit_expr(expr: Any):
        if isinstance(expr, str) and expr not in seen:
            seen.add(expr)
            symbols.append(Symbol(expr))

    def visit_node(node: MirNode):
        if isinstance(node, TaskOp):
            for value in node.ranges:
                visit_expr(value)
            for child in node.body:
                visit_node(child)
        elif isinstance(node, ForOp):
            visit_expr(node.start)
            visit_expr(node.end)
            visit_expr(node.step)
            for child in node.body:
                visit_node(child)
        elif isinstance(node, MirOp):
            for effect in node.effects:
                for offset in effect.region.offsets:
                    visit_expr(offset)
                for size in effect.region.sizes:
                    visit_expr(size)

    for node in func.body:
        visit_node(node)
    func.symbols.extend(symbols)


__all__ = [
    "AdaptorNode",
    "ForNode",
    "OpNode",
    "RangeRef",
    "TaskNode",
    "TensorRef",
    "VarRef",
    "adaptor_nodes_to_mir",
    "tensor_to_region",
]
