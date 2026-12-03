"""ReplicationPad3d expansions using clamped indices plus gather/scatter."""

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


def _padding(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    value = kwargs.get("padding", kwargs.get("pad"))
    if value is None:
        args = kwargs.get("_args") or []
        value = args[0] if args else None
    if isinstance(value, int):
        return (value,) * 6
    if isinstance(value, (list, tuple)) and len(value) == 6:
        return tuple(value)
    raise ValueError(f"replication_pad3d expects int or 6-value padding, got {value!r}")


def _input_spatial_shape(node):
    input_shapes = getattr(node, "input_shapes", None) or []
    if not input_shapes or len(input_shapes[0]) < 4:
        raise ValueError("replication_pad3d expansion requires a 4D or 5D input shape")
    shape = tuple(input_shapes[0])
    return shape[-3], shape[-2], shape[-1]


def _backward_self_spatial_shape(node):
    input_shapes = getattr(node, "input_shapes", None) or []
    if len(input_shapes) < 2 or len(input_shapes[1]) < 4:
        raise ValueError("replication_pad3d_backward expects grad_output and a 4D or 5D self tensor")
    shape = tuple(input_shapes[1])
    return shape[-3], shape[-2], shape[-1]


def _axis_ops(axis: str, source_len: int, offset: int, output_shape):
    coord = f"rp3d_{axis}_coord"
    shifted = f"rp3d_{axis}_shifted"
    capped = f"rp3d_{axis}_capped"
    clamped = f"rp3d_{axis}_clamped"
    return [
        (
            TileOpCode.RANGE,
            coord,
            [],
            {"axis": axis, "_output_shape": output_shape, "_output_dtype": DType.INT32},
            MemLoc.GM,
        ),
        (
            TileOpCode.SUBS,
            shifted,
            [coord],
            {"scalar": offset, "_output_shape": output_shape, "_output_dtype": DType.INT32},
            MemLoc.GM,
        ),
        (
            TileOpCode.MINS,
            capped,
            [shifted],
            {"scalar": source_len - 1, "_output_shape": output_shape, "_output_dtype": DType.INT32},
            MemLoc.GM,
        ),
        (
            TileOpCode.MAXS,
            clamped,
            [capped],
            {"scalar": 0, "_output_shape": output_shape, "_output_dtype": DType.INT32},
            MemLoc.GM,
        ),
    ]


def _backward_axis_ops(axis: str, source_len: int, offset: int, grad_shape):
    coord = f"rp3d_backward_{axis}_coord"
    shifted = f"rp3d_backward_{axis}_shifted"
    capped = f"rp3d_backward_{axis}_capped"
    clamped = f"rp3d_backward_{axis}_clamped"
    return [
        (
            TileOpCode.RANGE,
            coord,
            [],
            {"axis": axis, "_output_shape": grad_shape, "_output_dtype": DType.INT32},
            MemLoc.GM,
        ),
        (
            TileOpCode.SUBS,
            shifted,
            [coord],
            {"scalar": offset, "_output_shape": grad_shape, "_output_dtype": DType.INT32},
            MemLoc.GM,
        ),
        (
            TileOpCode.MINS,
            capped,
            [shifted],
            {"scalar": source_len - 1, "_output_shape": grad_shape, "_output_dtype": DType.INT32},
            MemLoc.GM,
        ),
        (
            TileOpCode.MAXS,
            clamped,
            [capped],
            {"scalar": 0, "_output_shape": grad_shape, "_output_dtype": DType.INT32},
            MemLoc.GM,
        ),
    ]


@register_expansion("replication_pad3d")
def expand_replication_pad3d(node, inputs, output, dtype_expr, shape_expr) -> list:
    left, _right, top, _bottom, front, _back = _padding(node)
    depth, height, width = _input_spatial_shape(node)

    ops = []
    ops.extend(_axis_ops("d", depth, front, shape_expr))
    ops.extend(_axis_ops("h", height, top, shape_expr))
    ops.extend(_axis_ops("w", width, left, shape_expr))
    ops.append((
        TileOpCode.GATHER,
        output,
        [inputs[0], "rp3d_d_clamped", "rp3d_h_clamped", "rp3d_w_clamped"],
        {
            "gather_mode": "nd",
            "boundary_mode": "replicate",
            "index_rank": 3,
            "_output_shape": shape_expr,
            "_output_dtype": dtype_expr,
        },
        MemLoc.GM,
    ))
    return ops


@register_expansion("replication_pad3d_backward")
def expand_replication_pad3d_backward(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Scatter-add grad_output into grad_input using forward replication indices."""
    if len(inputs) < 2:
        raise ValueError("replication_pad3d_backward expects grad_output and self tensors")

    left, _right, top, _bottom, front, _back = _padding(node)
    depth, height, width = _backward_self_spatial_shape(node)
    grad_shape = tuple(node.input_shapes[0])

    ops = [
        (
            TileOpCode.VEC_DUP,
            "rp3d_backward_zero",
            [],
            {"scalar": 0.0, "_output_shape": shape_expr, "_output_dtype": dtype_expr},
            MemLoc.GM,
        ),
    ]
    ops.extend(_backward_axis_ops("d", depth, front, grad_shape))
    ops.extend(_backward_axis_ops("h", height, top, grad_shape))
    ops.extend(_backward_axis_ops("w", width, left, grad_shape))
    ops.append((
        TileOpCode.INDEX_PUT,
        output,
        [
            "rp3d_backward_zero",
            inputs[0],
            "rp3d_backward_d_clamped",
            "rp3d_backward_h_clamped",
            "rp3d_backward_w_clamped",
        ],
        {
            "accumulate": True,
            "index_mode": "nd",
            "index_rank": 3,
            "boundary_mode": "replicate",
            "semantic": "scatter-add grad_output into grad_input by forward replication indices",
            "_output_shape": shape_expr,
            "_output_dtype": dtype_expr,
        },
        MemLoc.GM,
    ))
    return ops
