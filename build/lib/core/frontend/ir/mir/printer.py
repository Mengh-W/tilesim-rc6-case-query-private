# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 printer 相关实现。"""
from __future__ import annotations

from core.frontend.ir.mir.core import ForOp, FuncOp, IfOp, MirNode, MirOp, Module, TaskOp, WhileOp
from core.frontend.ir.mir.scalar import ScalarAssign, ScalarSnapshot


def module_to_text(module: Module) -> str:
    """处理 `module_to_text` 的职责。"""
    lines = ["module {"]
    for func in module.funcs:
        lines.extend(_func_to_lines(func, indent=2))
    lines.append("}")
    return "\n".join(lines)


def _func_to_lines(func: FuncOp, indent: int) -> list[str]:
    """处理 `_func_to_lines` 的职责。"""
    pad = " " * indent
    lines = [f"{pad}ts.func @{func.name} {{"]
    for node in func.body:
        lines.extend(_node_to_lines(node, indent + 2))
    lines.append(f"{pad}}}")
    return lines


def _node_to_lines(node: MirNode, indent: int) -> list[str]:
    """处理 `_node_to_lines` 的职责。"""
    pad = " " * indent
    if isinstance(node, MirOp):
        inputs = ", ".join(value.name for value in node.inputs)
        outputs = ", ".join(value.name for value in node.outputs)
        arrow = f" -> {outputs}" if outputs else ""
        scalar = ""
        if isinstance(node.scalar_effect, ScalarAssign):
            effect = node.scalar_effect
            scalar = f" [scalar.assign {effect.result} = {effect.expression}]"
        elif isinstance(node.scalar_effect, ScalarSnapshot):
            effect = node.scalar_effect
            scalar = (f" [scalar.snapshot {effect.result} = {effect.source}"
                      f" start={effect.start} count={effect.count}]")
        return [f"{pad}{node.op} {inputs}{arrow}{scalar}"]
    if isinstance(node, TaskOp):
        indices = ", ".join(index.name for index in node.indices)
        ranges = ", ".join(str(value) for value in node.ranges)
        lines = [f"{pad}ts.task @{node.name}({indices}) ranges=[{ranges}] {{"]
        for child in node.body:
            lines.extend(_node_to_lines(child, indent + 2))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(node, WhileOp):
        control = node.control
        bindings = ", ".join(f"{name}={value}" for name, value in
                             zip(control.before_names, control.initial))
        results = ", ".join(control.results)
        lines = [f"{pad}ts.while ({bindings}) -> ({results}) "
                 f"max_iterations={control.max_iterations} {{", f"{pad}  before {{"]
        for child in node.body[:control.before_count]:
            lines.extend(_node_to_lines(child, indent + 4))
        forwarded = ", ".join(map(str, control.forwarded))
        lines.extend([f"{pad}    ts.condition {control.condition} forward=({forwarded})",
                      f"{pad}  }}", f"{pad}  after ({', '.join(control.after_names)}) {{"])
        for child in node.body[control.before_count:]:
            lines.extend(_node_to_lines(child, indent + 4))
        lines.extend([f"{pad}    ts.yield ({', '.join(map(str, control.yields))})",
                      f"{pad}  }}", f"{pad}}}"])
        return lines
    if isinstance(node, ForOp):
        carries = ""
        if node.scalar_carries:
            bindings = ", ".join(f"{c.name}={c.initial} -> {c.result}" for c in node.scalar_carries)
            carries = f" carries=({bindings})"
        lines = [f"{pad}ts.for {node.index.name} in [{node.start}, {node.end}, {node.step}]{carries} {{"]
        for child in node.body:
            lines.extend(_node_to_lines(child, indent + 2))
        if node.scalar_carries:
            yielded = ", ".join(str(c.yielded) for c in node.scalar_carries)
            lines.append(f"{pad}  ts.yield ({yielded})")
        lines.append(f"{pad}}}")
        return lines
    if isinstance(node, IfOp):
        lines = [f"{pad}ts.if {node.condition} {{"]
        for child in node.then_body:
            lines.extend(_node_to_lines(child, indent + 2))
        if node.else_body:
            lines.append(f"{pad}}} else {{")
            for child in node.else_body:
                lines.extend(_node_to_lines(child, indent + 2))
        lines.append(f"{pad}}}")
        return lines
    raise TypeError(f"Unsupported MIR node for printing: {type(node).__name__}")

