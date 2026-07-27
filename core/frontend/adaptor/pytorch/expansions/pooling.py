"""Pooling backward expansions used for opt-in latency refinement."""

from core.common.entity import DType, MemLoc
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
