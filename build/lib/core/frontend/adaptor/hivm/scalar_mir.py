"""Translate the HiVM parser's temporary protocol to typed public MIR."""
from dataclasses import fields, replace
from core.frontend.ir.mir.core import MirOp, ForOp, WhileOp
from core.frontend.ir.mir.scalar import ScalarAssign, ScalarSnapshot, ScalarCarry, WhileControl


def normalize_scalar_control(module):
    def visit(node):
        for name in ('body', 'then_body', 'else_body'):
            if hasattr(node, name):
                setattr(node, name, [visit(child) for child in getattr(node, name)])
        if isinstance(node, MirOp):
            assignment = node.attrs.pop('hivm_scalar_assign', None)
            snapshot = node.attrs.pop('hivm_metadata_copy', None)
            if assignment is not None and snapshot is not None:
                raise ValueError('Conflicting scalar effects')
            if assignment is not None:
                node = replace(node, scalar_effect=ScalarAssign(**assignment))
            if snapshot is not None:
                node = replace(node, scalar_effect=ScalarSnapshot(**snapshot))
        if isinstance(node, ForOp):
            if 'hivm_scalar_carries' in node.attrs:
                carries = node.attrs.pop('hivm_scalar_carries')
                node = replace(node, scalar_carries=tuple(
                    ScalarCarry(x['name'], x['init'], x['yield'], x['result']) for x in carries))
            spec = node.attrs.pop('hivm_scalar_while', None)
            if spec is not None:
                spec = {key: tuple(value) if isinstance(value, list) else value for key, value in spec.items()}
                node = WhileOp(**{f.name: getattr(node, f.name) for f in fields(ForOp)}, control=WhileControl(**spec))
        return node
    for func in module.funcs:
        func.body = [visit(node) for node in func.body]
