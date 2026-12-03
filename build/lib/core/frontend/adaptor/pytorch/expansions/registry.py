"""
Composite op expansion registry.

Use @register_expansion("op_name") to register new expansion functions.
Each expansion function receives (node, inputs, output, dtype_expr, shape_expr)
and must return a SubOpBuilder.
"""

# op_name -> expansion_function
EXPANSIONS = {}


def register_expansion(op_name: str):
    """Decorator: register a composite op expansion function."""
    def decorator(fn):
        if op_name in EXPANSIONS:
            raise ValueError(f"Duplicate expansion registration for '{op_name}'")
        EXPANSIONS[op_name] = fn
        return fn
    return decorator
