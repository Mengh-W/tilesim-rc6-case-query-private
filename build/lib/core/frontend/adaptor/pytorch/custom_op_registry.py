"""
Registry for PyTorch custom op lowering hints.

The export frontend uses this registry after torch.export captures a graph:
1. Decompose custom ops with a user-provided PyTorch reference.
2. Fall back to user/export decomposition tables.
"""

from __future__ import annotations

from typing import Callable


_CUSTOM_OP_REFERENCES: dict[str, Callable] = {}


def register_custom_op_reference(target, reference: Callable):
    """Register a PyTorch reference implementation for a custom op target.

    Args:
        target: An OpOverload such as torch.ops.my_ns.foo.default, or a
            target string such as "my_ns.foo.default".
        reference: A PyTorch function with the same tensor/scalar signature.
    """
    if not callable(reference):
        raise TypeError("reference must be callable")
    _CUSTOM_OP_REFERENCES[_target_key(target)] = reference
    return reference


def get_custom_op_reference(target):
    return _CUSTOM_OP_REFERENCES.get(_target_key(target))


def normalize_custom_op_references(custom_op_references: dict | None) -> dict:
    if not custom_op_references:
        return {}
    return {_target_key(target): reference for target, reference in custom_op_references.items()}


def _target_key(target) -> str:
    if hasattr(target, "name") and callable(target.name):
        try:
            name = target.name().replace("::", ".")
            overload = getattr(target, "_overloadname", "")
            if overload and not name.endswith(f".{overload}"):
                return f"{name}.{overload}"
            return name
        except Exception:
            pass
    return str(target).replace("torch.ops.", "")
