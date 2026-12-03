"""Expansion for ``aten.expand_as``.

The second tensor contributes only the target shape.  PyTorch implements the
result as an ``as_strided`` view with zero strides on broadcast dimensions, so
no standalone materialization is charged here.
"""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import input_dtype, input_shape, output_dtype, output_shape
from .registry import register_expansion


def _is_broadcastable_to(source_shape, target_shape) -> bool:
    if len(source_shape) > len(target_shape):
        return False
    padded = (1,) * (len(target_shape) - len(source_shape)) + tuple(source_shape)
    return all(src == 1 or src == dst for src, dst in zip(padded, target_shape))


@register_expansion("expand_as")
def expand_expand_as(node, inputs, output, dtype_expr, shape_expr) -> list:
    if len(inputs) != 2:
        raise ValueError("aten.expand_as expects self and other tensors")

    source_shape = input_shape(node, 0, fallback=shape_expr)
    target_shape = input_shape(node, 1, fallback=None)
    out_shape = output_shape(node, fallback=target_shape)
    if source_shape is None or target_shape is None or out_shape is None:
        raise ValueError("aten.expand_as requires concrete source and target shapes")
    if tuple(out_shape) != tuple(target_shape):
        raise ValueError(
            f"aten.expand_as output must match other.shape={target_shape}, got {out_shape}"
        )
    if not _is_broadcastable_to(source_shape, target_shape):
        raise ValueError(
            f"aten.expand_as cannot broadcast source {source_shape} to target {target_shape}"
        )

    source_dtype = input_dtype(node, 0, fallback=dtype_expr)
    out_dtype = output_dtype(node, fallback=source_dtype)
    if out_dtype != source_dtype:
        raise ValueError(
            f"aten.expand_as output dtype must match self dtype {source_dtype}, got {out_dtype}"
        )
    return [(
        TileOpCode.VIEW,
        output,
        [inputs[0]],
        {"_output_shape": tuple(target_shape), "_output_dtype": out_dtype},
        MemLoc.GM,
    )]
