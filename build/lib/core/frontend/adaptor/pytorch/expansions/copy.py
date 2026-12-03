"""
copy_ expansion: pure data movement (GM -> UB -> GM).

aten::copy_ records (dst, src) as inputs. The semantics is a pure
data copy: read src from GM, then write to dst in GM. In tilesim's
theoretical optimal pipeline, this is represented as:
  - NULL_OP: bring src data into UB (MTE2: GM -> UB)
  - STORE:   write UB data to GM (MTE3: UB -> GM)

The actual data movement cost is determined by the pipeline based
on the tensor sizes; NULL_OP and STORE are markers describing the
data flow.
"""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("copy_")
def expand_copy_(node, inputs, output, dtype_expr, shape_expr) -> list:
    # copy_ records (dst, src); src is the last input.
    src = inputs[-1]
    ub_name = f"_ub_{output}"
    return [
        (TileOpCode.NULL_OP, ub_name, [src], {}, MemLoc.UB),
        (TileOpCode.STORE, ub_name),
    ]
