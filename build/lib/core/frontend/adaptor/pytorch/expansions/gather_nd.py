"""GatherND-style expansion backed by the existing GATHER TileOpCode."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("gather_nd")
def expand_gather_nd(node, inputs, output, dtype_expr, shape_expr) -> list:
    kwargs = getattr(node, "kwargs", {}) or {}
    config = {
        "gather_mode": "nd",
        "_output_shape": shape_expr,
        "_output_dtype": dtype_expr,
    }
    if "boundary_mode" in kwargs:
        config["boundary_mode"] = kwargs["boundary_mode"]
    if "index_rank" in kwargs:
        config["index_rank"] = kwargs["index_rank"]
    return [
        (TileOpCode.GATHER, output, inputs, config, MemLoc.GM),
    ]
