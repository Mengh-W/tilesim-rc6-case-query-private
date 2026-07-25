"""Pooling backward expansions used for opt-in latency refinement."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import output_dtype, output_shape


@register_expansion("avg_pool3d_backward")
def expand_avg_pool3d_backward(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Approximate AvgPool3dBackward as clear + scale + window distribute + scatter write."""
    grad_shape = node.input_shapes[0] if node.input_shapes else shape_expr
    grad_dtype = node.input_dtypes[0] if node.input_dtypes else dtype_expr
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)

    zero = "avg_pool3d_backward_zero"
    scaled = "avg_pool3d_backward_scaled"
    distributed = "avg_pool3d_backward_distributed"

    return [
        (TileOpCode.VEC_DUP, zero, [],
         {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.MULS, scaled, [inputs[0]],
         {"scalar": 1.0, "_output_shape": grad_shape, "_output_dtype": grad_dtype}, MemLoc.GM),
        (TileOpCode.EXPAND, distributed, [scaled],
         {"_output_shape": out_shape, "_output_dtype": grad_dtype}, MemLoc.GM),
        (TileOpCode.INDEX_PUT, output, [zero, distributed],
         {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
    ]
