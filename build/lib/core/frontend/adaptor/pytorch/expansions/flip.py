"""Expansion for ``aten.flip`` as an indexed full-tensor movement."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import input_dtype, input_shape, output_dtype, output_shape
from .registry import register_expansion


def _normalize_dims(node, rank: int) -> tuple[int, ...]:
    kwargs = getattr(node, "kwargs", {}) or {}
    dims = kwargs.get("dims")
    if dims is None:
        args = kwargs.get("_args") or []
        # The three frontends preserve the same argument in different forms:
        # export: dims=[1], symbolic FX: _args=[1], concrete trace:
        # _args=[None, [1]] (the leading None is the tensor placeholder).
        dims = next((arg for arg in args if arg is not None), None)
    if isinstance(dims, int):
        dims = (dims,)
    elif isinstance(dims, (list, tuple)):
        dims = tuple(dims)
    else:
        raise ValueError("aten.flip requires a concrete dims list")

    effective_rank = max(rank, 1)  # PyTorch treats a scalar as one-dimensional for dim validation.
    normalized = tuple(
        int(dim) + effective_rank if int(dim) < 0 else int(dim) for dim in dims
    )
    if any(dim < 0 or dim >= effective_rank for dim in normalized):
        raise ValueError(f"aten.flip dims {tuple(dims)} are out of range for rank {rank}")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"aten.flip dims must not contain duplicates, got {tuple(dims)}")
    return normalized


@register_expansion("flip")
def expand_flip(node, inputs, output, dtype_expr, shape_expr) -> list:
    if len(inputs) != 1:
        raise ValueError("aten.flip expects exactly one tensor input")

    source_shape = input_shape(node, 0, fallback=shape_expr)
    out_shape = output_shape(node, fallback=shape_expr)
    if source_shape is None or out_shape is None:
        raise ValueError("aten.flip requires concrete input and output shapes")
    if tuple(out_shape) != tuple(source_shape):
        raise ValueError(
            f"aten.flip must preserve shape {source_shape}, got output {out_shape}"
        )

    source_dtype = input_dtype(node, 0, fallback=dtype_expr)
    out_dtype = output_dtype(node, fallback=source_dtype)
    if out_dtype != source_dtype:
        raise ValueError(
            f"aten.flip output dtype must match input dtype {source_dtype}, got {out_dtype}"
        )

    dims = _normalize_dims(node, len(source_shape))
    return [(
        TileOpCode.GATHER,
        output,
        [inputs[0]],
        {
            "dims": dims,
            "_output_shape": tuple(out_shape),
            "_output_dtype": out_dtype,
            "source_op": "aten.flip",
        },
        MemLoc.GM,
    )]
