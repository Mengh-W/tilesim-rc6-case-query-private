"""Approximate ACLNN WeightQuantBatchMatmul expansion."""

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import input_shape, output_dtype, output_shape
from .registry import register_expansion


_NULL_NAMES = {None, "None", "none", "nullptr", "NULL", "null"}


def _arg_or_kwarg(node, names, arg_indices, default=None):
    kwargs = getattr(node, "kwargs", {}) or {}
    for name in names:
        if name in kwargs:
            return kwargs[name]
    args = kwargs.get("_args") or []
    for idx in arg_indices:
        if len(args) > idx:
            return args[idx]
    return default


def _is_tensor_name(value) -> bool:
    return value not in _NULL_NAMES


def _is_nonzero_scalar(value) -> bool:
    try:
        return abs(float(value)) > 0.0
    except (TypeError, ValueError):
        return value is not None


def _is_not_one_scalar(value) -> bool:
    try:
        return abs(float(value) - 1.0) > 0.0
    except (TypeError, ValueError):
        return value is not None


def _shape_at(shapes, idx: int):
    return tuple(shapes[idx]) if idx < len(shapes) and shapes[idx] is not None else ()


def _last2_after_transpose(shape, transpose: bool):
    if not shape or len(shape) < 2:
        return shape
    return (*shape[:-2], shape[-1], shape[-2]) if transpose else tuple(shape)


def _m_dim(x1_shape, transpose_x1: bool):
    if not x1_shape or len(x1_shape) < 2:
        return None
    return x1_shape[-1] if transpose_x1 else x1_shape[-2]


def _resolve_inputs(inputs):
    if len(inputs) < 2:
        raise ValueError("weight_quant_batch_matmul expects x1 and x2 inputs")

    def at(idx):
        return inputs[idx] if len(inputs) > idx and _is_tensor_name(inputs[idx]) else None

    return {
        "x1": inputs[0],
        "x2": inputs[1],
        "diagonalMatrix": at(2),
        "deqOffset": at(3),
        "deqScale": at(4),
        "addOffset": at(5),
        "mulScale": at(6),
        "bias": at(7),
    }


@register_expansion("weight_quant_batch_matmul")
def expand_weight_quant_batch_matmul(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Approximate dequantize-weight matmul from aclnnWeightQuantBatchMatmul."""
    tensors = _resolve_inputs(inputs)
    x1 = tensors["x1"]
    x2 = tensors["x2"]
    bias = tensors["bias"]
    add_offset = tensors["addOffset"]
    mul_scale = tensors["mulScale"]
    deq_offset = tensors["deqOffset"]
    deq_scale = tensors["deqScale"]

    input_shapes = getattr(node, "input_shapes", []) or []
    x1_shape = input_shape(node, 0)
    x2_shape = input_shape(node, 1)
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    transpose_x1 = bool(_arg_or_kwarg(node, ("transposeX1", "transpose_x1", "adjX1"), (8, 0), False))
    transpose_x2 = bool(_arg_or_kwarg(node, ("transposeX2", "transpose_x2", "adjX2"), (9, 1), False))
    antiquant_scale = _arg_or_kwarg(node, ("antiquantScale", "antiquant_scale"), (10, 2), 1.0)
    antiquant_offset = _arg_or_kwarg(node, ("antiquantOffset", "antiquant_offset"), (11, 3), 0.0)
    m_value = _m_dim(x1_shape, transpose_x1)
    fixpipe_branch = isinstance(m_value, int) and m_value <= 64 and deq_offset is not None and deq_scale is not None

    raw_rhs_shape = _shape_at(input_shapes, 1) or x2_shape
    rhs_shape = _last2_after_transpose(raw_rhs_shape, transpose_x2)
    lhs_shape = _last2_after_transpose(_shape_at(input_shapes, 0) or x1_shape, transpose_x1)
    attrs = {
        "transposeX1": transpose_x1,
        "transposeX2": transpose_x2,
        "antiquantScale": antiquant_scale,
        "antiquantOffset": antiquant_offset,
        "fixpipe_branch": fixpipe_branch,
        "_output_shape": out_shape,
        "_output_dtype": out_dtype,
    }

    ops = []
    lhs = x1
    if transpose_x1:
        lhs = "weight_quant_batch_matmul_x1_t"
        ops.append((TileOpCode.TRANSPOSE, lhs, [x1],
                    {**attrs, "semantic": "transpose x1 last two dims", "_output_shape": lhs_shape},
                    MemLoc.GM))

    rhs = "weight_quant_batch_matmul_x2_fp32"
    ops.append((TileOpCode.CAST, rhs, [x2],
                {**attrs, "semantic": "cast int8 x2 to fp32 before antiquant",
                 "_output_shape": raw_rhs_shape, "_output_dtype": DType.FP32},
                MemLoc.GM))

    if transpose_x2:
        transposed_rhs = "weight_quant_batch_matmul_x2_t_fp32"
        ops.append((TileOpCode.TRANSPOSE, transposed_rhs, [rhs],
                    {**attrs, "semantic": "transpose x2 last two dims after cast",
                     "_output_shape": rhs_shape, "_output_dtype": DType.FP32},
                    MemLoc.GM))
        rhs = transposed_rhs

    if fixpipe_branch:
        rhs_add = "weight_quant_batch_matmul_deq_offset"
        ops.append((TileOpCode.ADD, rhs_add, [rhs, deq_offset],
                    {**attrs, "semantic": "approximate fixpipe deqOffset add; packed details not modeled",
                     "_output_shape": rhs_shape, "_output_dtype": DType.FP32},
                    MemLoc.GM))
        rhs = "weight_quant_batch_matmul_deq_scale"
        ops.append((TileOpCode.MUL, rhs, [rhs_add, deq_scale],
                    {**attrs, "semantic": "approximate fixpipe deqScale multiply; uint64 packing not modeled",
                     "_output_shape": rhs_shape, "_output_dtype": DType.FP32},
                    MemLoc.GM))
    else:
        if _is_nonzero_scalar(antiquant_offset):
            rhs_add = "weight_quant_batch_matmul_antiquant_offset"
            ops.append((TileOpCode.ADDS, rhs_add, [rhs],
                        {**attrs, "scalar": antiquant_offset,
                         "semantic": "x2 + antiquantOffset", "_output_shape": rhs_shape,
                         "_output_dtype": DType.FP32},
                        MemLoc.GM))
            rhs = rhs_add
        if _is_not_one_scalar(antiquant_scale):
            rhs_mul = "weight_quant_batch_matmul_antiquant_scale"
            ops.append((TileOpCode.MULS, rhs_mul, [rhs],
                        {**attrs, "scalar": antiquant_scale,
                         "semantic": "(x2 + antiquantOffset) * antiquantScale",
                         "_output_shape": rhs_shape, "_output_dtype": DType.FP32},
                        MemLoc.GM))
            rhs = rhs_mul

    rhs_fp16 = "weight_quant_batch_matmul_x2_dequant_fp16"
    ops.append((TileOpCode.CAST, rhs_fp16, [rhs],
                {**attrs, "semantic": "cast dequantized x2 to fp16 before matmul",
                 "_output_shape": rhs_shape, "_output_dtype": DType.FP16},
                MemLoc.GM))
    rhs = rhs_fp16

    if add_offset is not None:
        rhs_add_offset = "weight_quant_batch_matmul_add_offset"
        ops.append((TileOpCode.ADD, rhs_add_offset, [rhs, add_offset],
                    {**attrs, "semantic": "optional addOffset on dequantized x2",
                     "_output_shape": rhs_shape, "_output_dtype": DType.FP16},
                    MemLoc.GM))
        rhs = rhs_add_offset
    if mul_scale is not None:
        rhs_mul_scale = "weight_quant_batch_matmul_mul_scale"
        ops.append((TileOpCode.MUL, rhs_mul_scale, [rhs, mul_scale],
                    {**attrs, "semantic": "optional mulScale on dequantized x2",
                     "_output_shape": rhs_shape, "_output_dtype": DType.FP16},
                    MemLoc.GM))
        rhs = rhs_mul_scale

    gemm_out = output if bias is None and out_dtype == DType.FP16 else "weight_quant_batch_matmul_gemm"
    ops.append((TileOpCode.GEMM, gemm_out, [lhs, rhs],
                {**attrs, "semantic": "matmul/batchmatmul x1 @ antiquant(x2)",
                 "_output_shape": out_shape, "_output_dtype": DType.FP16},
                MemLoc.L0C))
    current = gemm_out

    if bias is not None:
        current = output if out_dtype == DType.FP16 else "weight_quant_batch_matmul_bias"
        ops.append((TileOpCode.ADD, current, [gemm_out, bias],
                    {**attrs, "semantic": "add broadcast bias after matmul",
                     "_output_shape": out_shape, "_output_dtype": DType.FP16},
                    MemLoc.GM))

    if current != output:
        ops.append((TileOpCode.CAST, output, [current],
                    {**attrs, "semantic": "cast to output dtype", "_output_shape": out_shape,
                     "_output_dtype": out_dtype},
                    MemLoc.GM))

    return ops
