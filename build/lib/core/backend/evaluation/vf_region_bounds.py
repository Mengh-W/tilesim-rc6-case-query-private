"""Conservative enclosing regions for opted-in VF-local loop accesses."""

from __future__ import annotations

import ast
from collections.abc import Callable
from core.frontend.ir.mir.effects import TensorRegion


def bound_vf_region(region: TensorRegion, resolve: Callable) -> tuple | None:
    contexts = region.attrs.get("vf_loop_contexts")
    if not contexts:
        return None

    def interval(value, bounds):
        if type(value) is int:
            return value, value
        if not isinstance(value, str):
            return None
        try:
            node = ast.parse(value, mode="eval").body
        except (SyntaxError, ValueError):
            return None

        def visit(n):
            names = {x.id for x in ast.walk(n) if isinstance(x, ast.Name)}
            if not names.intersection(bounds):
                result = resolve(ast.unparse(n))
                return (result, result) if type(result) is int else None
            if isinstance(n, ast.Name):
                return bounds.get(n.id)
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                v = visit(n.operand)
                return (-v[1], -v[0]) if v else None
            if not isinstance(n, ast.BinOp):
                return None
            a, b = visit(n.left), visit(n.right)
            if a is None or b is None:
                return None
            if isinstance(n.op, ast.Add):
                return a[0] + b[0], a[1] + b[1]
            if isinstance(n.op, ast.Sub):
                return a[0] - b[1], a[1] - b[0]
            if isinstance(n.op, ast.Mult):
                values = [x * y for x in a for y in b]
                return min(values), max(values)
            if isinstance(n.op, ast.FloorDiv) and b[0] == b[1] and b[0] > 0:
                return a[0] // b[0], a[1] // b[0]
            if isinstance(n.op, ast.Mod) and b[0] == b[1] and b[0] > 0:
                modulus = b[0]
                if a[0] // modulus == a[1] // modulus:
                    return a[0] % modulus, a[1] % modulus
                return 0, modulus - 1
            return None

        return visit(node)

    regions = []
    for context in contexts:

        def names(value):
            try:
                return {
                    n.id
                    for n in ast.walk(ast.parse(str(value), mode="eval"))
                    if isinstance(n, ast.Name)
                }
            except (SyntaxError, ValueError):
                return set()

        # Repeating an access does not enlarge its footprint when the loop
        # index is absent. Such loops may use VF-only constants at runtime.
        needed = set().union(*(names(v) for v in region.offsets + region.sizes))
        changed = True
        while changed:
            previous = set(needed)
            for name, count in context:
                if name in needed:
                    needed.update(names(count))
            changed = needed != previous
        bounds = {}
        for name, count in context:
            if name not in needed:
                continue
            extent = interval(count, bounds)
            if extent is None or extent[0] <= 0:
                return None
            bounds[name] = (0, extent[1] - 1)
        spans = []
        for offset, size in zip(region.offsets, region.sizes):
            lo, length = interval(offset, bounds), interval(size, bounds)
            if lo is None or length is None or length[0] < 0:
                return None
            spans.append((lo[0], lo[1] + length[1]))
        regions.append(spans)
    offsets = tuple(min(r[i][0] for r in regions) for i in range(region.rank))
    sizes = tuple(
        max(r[i][1] for r in regions) - offsets[i] for i in range(region.rank)
    )
    return offsets, sizes
