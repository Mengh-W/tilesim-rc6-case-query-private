"""Expansion for ``aten.diag`` construction and extraction branches."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import input_dtype, input_shape, output_dtype, output_shape
from .registry import register_expansion


def _diagonal(node) -> int:
    kwargs = getattr(node, "kwargs", {}) or {}
    diagonal = kwargs.get("diagonal")
    if diagonal is None:
        args = kwargs.get("_args") or []
        diagonal = args[0] if args else 0
    if isinstance(diagonal, bool) or not isinstance(diagonal, int):
        raise ValueError("aten.diag requires a concrete integer diagonal")
    return int(diagonal)


@register_expansion("diag")
def expand_diag(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Model 1D input as full-matrix construction and 2D input as gather.

    CANN dispatches these two rank branches to DiagFlat and DiagV2.  DiagFlat
    visits every output position (diagonal values from the input, zero
    elsewhere), so its workload is the full output matrix rather than only the
    input diagonal length.  DiagV2 gathers only the selected diagonal.
    """
    if len(inputs) != 1:
        raise ValueError("aten.diag expects exactly one tensor input")

    source_shape = input_shape(node, 0, fallback=None)
    out_shape = output_shape(node, fallback=shape_expr)
    if source_shape is None or out_shape is None:
        raise ValueError("aten.diag requires concrete input and output shapes")

    source_dtype = input_dtype(node, 0, fallback=dtype_expr)
    out_dtype = output_dtype(node, fallback=source_dtype)
    if out_dtype != source_dtype:
        raise ValueError(
            f"aten.diag output dtype must match input dtype {source_dtype}, got {out_dtype}"
        )

    diagonal = _diagonal(node)
    rank = len(source_shape)
    attrs = {
        "diagonal": diagonal,
        "input_rank": rank,
        "_output_shape": tuple(out_shape),
        "_output_dtype": out_dtype,
        "source_op": "aten.diag",
    }

    if rank == 1:
        expected_side = int(source_shape[0]) + abs(diagonal)
        expected = (expected_side, expected_side)
        if tuple(out_shape) != expected:
            raise ValueError(
                f"aten.diag 1D input expects output shape {expected}, got {tuple(out_shape)}"
            )
        attrs.update({
            "diag_mode": "construct",
            "semantic": "fill full output; write input on the selected diagonal",
        })
        # INDEX_PUT's full-output workload proxy matches CANN DiagFlat's fused
        # SIMT full-matrix fill (including its diagonal input reads).
        return [(TileOpCode.INDEX_PUT, output, [inputs[0]], attrs, MemLoc.GM)]

    if rank == 2:
        rows, cols = (int(source_shape[0]), int(source_shape[1]))
        expected_len = (
            max(min(rows, cols - diagonal), 0)
            if diagonal >= 0
            else max(min(rows + diagonal, cols), 0)
        )
        expected = (expected_len,)
        if tuple(out_shape) != expected:
            raise ValueError(
                f"aten.diag 2D input expects output shape {expected}, got {tuple(out_shape)}"
            )
        attrs.update({
            "diag_mode": "extract",
            "semantic": "gather the selected matrix diagonal",
        })
        return [(TileOpCode.GATHER, output, [inputs[0]], attrs, MemLoc.GM)]

    raise ValueError(f"aten.diag supports only 1D or 2D input, got rank {rank}")
