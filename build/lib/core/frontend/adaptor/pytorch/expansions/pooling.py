"""Pooling expansions used for opt-in latency refinement."""

import math
from collections import Counter

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_shape, output_dtype, output_shape


def _arg(node, name, pos, default=None):
    kwargs = getattr(node, "kwargs", {}) or {}
    if name in kwargs:
        return kwargs[name]
    args = kwargs.get("_args") or []
    if pos < len(args):
        return args[pos]
    return default


def _triple(value, default):
    if value is None or value == []:
        value = default
    if isinstance(value, int):
        return (value, value, value)
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return _triple(default, (1, 1, 1))
        if len(value) == 1:
            return (value[0], value[0], value[0])
        if len(value) == 3:
            return tuple(value)
    return default


def _pair(value, default):
    if value is None or value == []:
        value = default
    if isinstance(value, int):
        return (value, value)
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return _pair(default, (1, 1))
        if len(value) == 1:
            return (value[0], value[0])
        if len(value) == 2:
            return tuple(value)
    return default


def _adaptive_pool1d_output_size(node) -> int:
    """Read aten.adaptive_avg_pool1d's explicit int[1] output_size."""
    output_size = _arg(node, "output_size", 1, default=None)
    if isinstance(output_size, int) and not isinstance(output_size, bool):
        value = output_size
    elif isinstance(output_size, (list, tuple)) and len(output_size) == 1:
        value = output_size[0]
    else:
        raise ValueError(
            "aten.adaptive_avg_pool1d expects output_size as a positive int or int[1]"
        )
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(
            f"aten.adaptive_avg_pool1d expects positive output_size, got {output_size!r}"
        )
    return value


def _adaptive_pool1d_window_histogram(input_size: int, output_size: int) -> list[tuple[int, int]]:
    """Return ``(window_size, count)`` groups for exact adaptive boundaries.

    PyTorch/CANN use ``start=floor(i*L/O)`` and
    ``end=ceil((i+1)*L/O)``.  Repeated or overlapping reads are therefore
    charged once per output window, including the upsampling case ``O > L``.
    """
    sizes = Counter(
        ((index + 1) * input_size + output_size - 1) // output_size
        - (index * input_size) // output_size
        for index in range(output_size)
    )
    return sorted(sizes.items())


@register_expansion("adaptive_avg_pool1d")
def expand_adaptive_avg_pool1d(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Model adaptive 1D average pooling with exact window-work geometry.

    Window order is irrelevant to theoretical cost, so windows of equal size
    are grouped.  A zero-cost VIEW exposes the logical (possibly overlapping)
    windows, REDUCE_SUM charges every source element consumed by every window,
    and DIVS charges one normalization per output element.
    """
    if len(inputs) != 1:
        raise ValueError("aten.adaptive_avg_pool1d expects one input tensor")

    in_shape = input_shape(node, fallback=shape_expr)
    if in_shape is None or len(in_shape) not in (2, 3):
        raise ValueError(
            f"aten.adaptive_avg_pool1d expects [C, L] or [N, C, L], got {in_shape!r}"
        )
    if not all(isinstance(dim, int) and not isinstance(dim, bool) and dim > 0 for dim in in_shape):
        raise ValueError(
            f"aten.adaptive_avg_pool1d requires positive concrete dimensions, got {in_shape!r}"
        )

    out_size = _adaptive_pool1d_output_size(node)
    out_shape = output_shape(node, fallback=(*in_shape[:-1], out_size))
    expected_shape = (*in_shape[:-1], out_size)
    if tuple(out_shape) != expected_shape:
        raise ValueError(
            "aten.adaptive_avg_pool1d output shape does not match output_size: "
            f"expected {expected_shape}, got {out_shape}"
        )
    out_dtype = output_dtype(node, fallback=dtype_expr)

    outer = math.prod(in_shape[:-1])
    groups = _adaptive_pool1d_window_histogram(in_shape[-1], out_size)
    if len(groups) > 2:
        raise ValueError(
            f"unexpected adaptive_avg_pool1d window-size groups: {groups!r}"
        )

    prefix = f"{output}_adaptive_avg_pool1d"
    ops = []
    normalized_groups = []
    for window_size, window_count in groups:
        windows = f"{prefix}_windows_k{window_size}"
        sums = f"{prefix}_sums_k{window_size}"
        means = f"{prefix}_means_k{window_size}"
        window_shape = (outer, window_count, window_size)
        group_shape = (outer, window_count)
        ops.extend([
            (TileOpCode.VIEW, windows, [inputs[0]],
             {"_output_shape": window_shape, "_output_dtype": out_dtype}, MemLoc.GM),
            (TileOpCode.REDUCE_SUM, sums, [windows],
             {"reduce_axis": -1, "keepdim": False, "independent_reductions": True,
              "_output_shape": group_shape, "_output_dtype": out_dtype}, MemLoc.GM),
            (TileOpCode.DIVS, means, [sums],
             {"scalar": window_size, "_output_shape": group_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        ])
        normalized_groups.append(means)

    if len(normalized_groups) == 1:
        ops.append((
            TileOpCode.VIEW,
            output,
            [normalized_groups[0]],
            {"_output_shape": out_shape, "_output_dtype": out_dtype},
            MemLoc.GM,
        ))
    else:
        ops.append((
            TileOpCode.ASSEMBLE,
            output,
            normalized_groups,
            {"axis": -1, "_output_shape": out_shape, "_output_dtype": out_dtype},
            MemLoc.GM,
        ))
    return ops


@register_expansion("avg_pool2d")
def expand_avg_pool2d(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Approximate AvgPool2d as window reduce_sum followed by divisor scaling."""
    if not inputs:
        raise ValueError("avg_pool2d expects an input tensor")

    kernel = _pair(_arg(node, "kernel_size", 1, default=(1, 1)), (1, 1))
    stride = _pair(_arg(node, "stride", 2, default=kernel), kernel)
    padding = _pair(_arg(node, "padding", 3, default=(0, 0)), (0, 0))
    ceil_mode = bool(_arg(node, "ceil_mode", 4, default=False))
    count_include_pad = bool(_arg(node, "count_include_pad", 5, default=True))
    divisor_override = _arg(node, "divisor_override", 6, default=None)
    divisor = divisor_override if divisor_override not in (None, 0) else math.prod(kernel)

    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    window_sum = "avg_pool2d_window_sum"

    common_attrs = {
        "kernel_size": kernel,
        "stride": stride,
        "padding": padding,
        "ceil_mode": ceil_mode,
        "count_include_pad": count_include_pad,
        "divisor_override": divisor_override,
        "_output_shape": out_shape,
        "_output_dtype": out_dtype,
    }

    return [
        (TileOpCode.REDUCE_SUM, window_sum, [inputs[0]],
         {**common_attrs, "semantic": "sum over each 2D pooling window"}, MemLoc.GM),
        (TileOpCode.DIVS, output, [window_sum],
         {**common_attrs, "scalar": divisor, "semantic": "divide by pooling divisor"}, MemLoc.GM),
    ]


@register_expansion("adaptive_avg_pool2d")
def expand_adaptive_avg_pool2d(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Approximate AdaptiveAvgPool2d as window reduce_sum + divisor scaling.

    自适应窗口非均匀（按输出 size 反推），divisor 取代表性窗口面积（仅语义，
    成本不消费 scalar，DIVS 按输出体量计费）。
    """
    if not inputs:
        raise ValueError("adaptive_avg_pool2d expects an input tensor")

    input_shape = node.input_shapes[0] if node.input_shapes else node.output_shapes[0]
    in_h = input_shape[-2] if len(input_shape) >= 2 else 1
    in_w = input_shape[-1] if len(input_shape) >= 1 else 1
    output_size = _arg(node, "output_size", 1, default=None)
    if isinstance(output_size, int):
        out_h = out_w = output_size
    elif isinstance(output_size, (list, tuple)):
        out_h = output_size[0] if output_size[0] is not None else in_h
        out_w = output_size[1] if len(output_size) > 1 and output_size[1] is not None else in_w
    else:
        out_h = out_w = 1
    out_h = max(1, int(out_h))
    out_w = max(1, int(out_w))
    divisor = max(1, math.ceil(in_h / out_h)) * max(1, math.ceil(in_w / out_w))

    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    window_sum = "adaptive_avg_pool2d_window_sum"
    common_attrs = {
        "output_size": output_size,
        "_output_shape": out_shape,
        "_output_dtype": out_dtype,
    }

    return [
        (TileOpCode.REDUCE_SUM, window_sum, [inputs[0]],
         {**common_attrs, "semantic": "sum over each adaptive 2D pooling window (non-uniform)"}, MemLoc.GM),
        (TileOpCode.DIVS, output, [window_sum],
         {**common_attrs, "scalar": divisor, "semantic": "divide by representative adaptive window area"}, MemLoc.GM),
    ]


@register_expansion("adaptive_max_pool2d")
def expand_adaptive_max_pool2d(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Approximate AdaptiveMaxPool2d as a windowed max reduction.

    The adaptive H/W windows are non-uniform in general.  The reduction
    costmodel is data-volume based, so the exact per-window bounds are carried
    as semantic attrs while the TileOp uses the existing REDUCE_MAX proxy.
    """
    if not inputs:
        raise ValueError("adaptive_max_pool2d expects an input tensor")

    output_size = _arg(node, "output_size", 1, default=None)
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    common_attrs = {
        "output_size": output_size,
        "_output_shape": out_shape,
        "_output_dtype": out_dtype,
    }

    return [
        (TileOpCode.REDUCE_MAX, output, [inputs[0]],
         {**common_attrs, "semantic": "max over each adaptive 2D pooling window (non-uniform)"}, MemLoc.GM),
    ]


@register_expansion("avg_pool3d")
def expand_avg_pool3d(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Approximate AvgPool3d as window reduce_sum followed by divisor scaling."""
    if not inputs:
        raise ValueError("avg_pool3d expects an input tensor")

    kernel = _triple(_arg(node, "kernel_size", 1, default=(1, 1, 1)), (1, 1, 1))
    stride = _triple(_arg(node, "stride", 2, default=kernel), kernel)
    padding = _triple(_arg(node, "padding", 3, default=(0, 0, 0)), (0, 0, 0))
    ceil_mode = bool(_arg(node, "ceil_mode", 4, default=False))
    count_include_pad = bool(_arg(node, "count_include_pad", 5, default=True))
    divisor_override = _arg(node, "divisor_override", 6, default=None)
    divisor = divisor_override if divisor_override not in (None, 0) else math.prod(kernel)

    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    window_sum = "avg_pool3d_window_sum"

    common_attrs = {
        "kernel_size": kernel,
        "stride": stride,
        "padding": padding,
        "ceil_mode": ceil_mode,
        "count_include_pad": count_include_pad,
        "divisor_override": divisor_override,
        "_output_shape": out_shape,
        "_output_dtype": out_dtype,
    }

    return [
        (TileOpCode.REDUCE_SUM, window_sum, [inputs[0]],
         {**common_attrs, "semantic": "sum over each 3D pooling window"}, MemLoc.GM),
        (TileOpCode.DIVS, output, [window_sum],
         {**common_attrs, "scalar": divisor, "semantic": "divide by pooling divisor"}, MemLoc.GM),
    ]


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


@register_expansion("adaptive_max_pool3d_backward")
def expand_adaptive_max_pool3d_backward(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Approximate AdaptiveMaxPool3dBackward as index decode + select + scatter accumulation."""
    if len(inputs) < 3:
        raise ValueError("adaptive_max_pool3d_backward expects grad_output, self, and indices tensors")

    grad_shape = node.input_shapes[0] if node.input_shapes else shape_expr
    index_shape = node.input_shapes[2] if len(getattr(node, "input_shapes", []) or []) > 2 else grad_shape
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)

    zero = "adaptive_max_pool3d_backward_zero"
    indices_fp32 = "adaptive_max_pool3d_backward_indices_fp32"
    index_d = "adaptive_max_pool3d_backward_index_d"
    index_h_rem = "adaptive_max_pool3d_backward_index_h_rem"
    index_h = "adaptive_max_pool3d_backward_index_h"
    index_w_div = "adaptive_max_pool3d_backward_index_w_div"
    index_w_scaled = "adaptive_max_pool3d_backward_index_w_scaled"
    index_w = "adaptive_max_pool3d_backward_index_w"
    local_d = "adaptive_max_pool3d_backward_local_d"
    local_h = "adaptive_max_pool3d_backward_local_h"
    local_w = "adaptive_max_pool3d_backward_local_w"
    kernel_d = "adaptive_max_pool3d_backward_kernel_d"
    kernel_h = "adaptive_max_pool3d_backward_kernel_h"
    kernel_dh = "adaptive_max_pool3d_backward_kernel_dh"
    kernel_index = "adaptive_max_pool3d_backward_kernel_index"
    kernel_range = "adaptive_max_pool3d_backward_kernel_range"
    mask = "adaptive_max_pool3d_backward_mask"
    selected_grad = "adaptive_max_pool3d_backward_selected_grad"

    return [
        (TileOpCode.VEC_DUP, zero, [],
         {"scalar": 0.0, "_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.CAST, indices_fp32, [inputs[2]],
         {"_output_shape": index_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
        (TileOpCode.DIVS, index_d, [indices_fp32],
         {"semantic": "floor(index / (H * W))", "_output_shape": index_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
        (TileOpCode.MULS, index_h_rem, [index_d],
         {"semantic": "index_d * (H * W)", "_output_shape": index_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
        (TileOpCode.SUB, index_h_rem, [indices_fp32, index_h_rem],
         {"semantic": "index - index_d * (H * W)", "_output_shape": index_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
        (TileOpCode.DIVS, index_h, [index_h_rem],
         {"semantic": "floor((index % (H * W)) / W)", "_output_shape": index_shape, "_output_dtype": DType.FP32},
         MemLoc.GM),
        (TileOpCode.DIVS, index_w_div, [indices_fp32],
         {"semantic": "floor(index / W)", "_output_shape": index_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
        (TileOpCode.MULS, index_w_scaled, [index_w_div],
         {"semantic": "floor(index / W) * W", "_output_shape": index_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
        (TileOpCode.SUB, index_w, [indices_fp32, index_w_scaled],
         {"semantic": "index % W", "_output_shape": index_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
        (TileOpCode.SUBS, local_d, [index_d],
         {"semantic": "index_d - adaptive_window_start_d", "_output_shape": index_shape, "_output_dtype": DType.FP32},
         MemLoc.GM),
        (TileOpCode.SUBS, local_h, [index_h],
         {"semantic": "index_h - adaptive_window_start_h", "_output_shape": index_shape, "_output_dtype": DType.FP32},
         MemLoc.GM),
        (TileOpCode.SUBS, local_w, [index_w],
         {"semantic": "index_w - adaptive_window_start_w", "_output_shape": index_shape, "_output_dtype": DType.FP32},
         MemLoc.GM),
        (TileOpCode.MULS, kernel_d, [local_d],
         {"semantic": "local_d * max_kh * max_kw", "_output_shape": index_shape, "_output_dtype": DType.FP32},
         MemLoc.GM),
        (TileOpCode.MULS, kernel_h, [local_h],
         {"semantic": "local_h * max_kw", "_output_shape": index_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
        (TileOpCode.ADD, kernel_dh, [kernel_d, kernel_h],
         {"semantic": "local_d * max_kh * max_kw + local_h * max_kw",
          "_output_shape": index_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
        (TileOpCode.ADD, kernel_index, [kernel_dh, local_w],
         {"semantic": "index inside adaptive pooling window", "_output_shape": index_shape, "_output_dtype": DType.FP32},
         MemLoc.GM),
        (TileOpCode.RANGE, kernel_range, [],
         {"semantic": "generated adaptive pooling window-local kernelIdx",
          "_output_shape": out_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
        (TileOpCode.EQUAL, mask, [kernel_range, kernel_index],
         {"semantic": "Compare generated kernel index with argmax-local index",
          "_output_shape": out_shape, "_output_dtype": DType.BOOL}, MemLoc.GM),
        (TileOpCode.SELECT, selected_grad, [mask, inputs[0], zero],
         {"semantic": "keep grad_output only at selected max positions",
          "_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.INDEX_PUT, output, [zero, selected_grad, inputs[2]],
         {"accumulate": True, "semantic": "scatter-add selected grad_output into grad_input by argmax indices",
          "_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
    ]
