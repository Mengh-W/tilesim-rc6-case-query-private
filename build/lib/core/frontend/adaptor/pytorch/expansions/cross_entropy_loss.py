"""CrossEntropyLoss expansion for 2D logits and index targets."""

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import input_shape, output_dtype, output_shape, reduced_shape
from .registry import register_expansion


def _reduction(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    reduction = kwargs.get("reduction")
    if reduction is None:
        args = kwargs.get("_args") or ()
        reduction = args[2] if len(args) > 2 else "mean"
    if isinstance(reduction, int):
        return ["none", "mean", "sum"][reduction] if 0 <= reduction <= 2 else "mean"
    return reduction or "mean"


def _label_smoothing(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    value = kwargs.get("label_smoothing")
    if value is None:
        args = kwargs.get("_args") or ()
        value = args[4] if len(args) > 4 else 0.0
    return float(value or 0.0)


def _is_low_precision(dtype):
    return dtype in {DType.FP16, DType.BF16, "float16", "fp16", "bfloat16", "bf16"}


def _num_samples(shape):
    return shape[0] if shape and len(shape) >= 1 and shape[0] not in (None, -1) else 1


@register_expansion("cross_entropy_loss")
def expand_cross_entropy_loss(node, inputs, output, dtype_expr, shape_expr) -> list:
    in_shape = input_shape(node, 0, fallback=shape_expr)
    target_shape = input_shape(node, 1, fallback=(_num_samples(in_shape),))
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    input_dtypes = getattr(node, "input_dtypes", None) or []
    input_dtype = input_dtypes[0] if input_dtypes else dtype_expr
    promote_to_fp32 = _is_low_precision(input_dtype)
    compute_dtype = DType.FP32 if promote_to_fp32 else input_dtype
    compute_src = "cross_entropy_compute_input" if promote_to_fp32 else inputs[0]
    loss_out = output
    needs_final_cast = promote_to_fp32 and out_dtype not in (None, DType.FP32, "float32", "fp32")
    if needs_final_cast:
        loss_out = "cross_entropy_loss_compute"

    class_axis = 1 if in_shape and len(in_shape) >= 2 else -1
    stat_shape = reduced_shape(in_shape, class_axis, keepdim=True) if in_shape else None
    per_sample_shape = target_shape
    reduction = _reduction(node)
    label_smoothing = _label_smoothing(node)
    has_weight = len(inputs) > 2 and inputs[2] not in (None, "None")

    row_max = "cross_entropy_row_max"
    row_max_bc = "cross_entropy_row_max_bc"
    shifted = "cross_entropy_shifted"
    exp = "cross_entropy_exp"
    row_sum = "cross_entropy_row_sum"
    log_row_sum = "cross_entropy_log_row_sum"
    lse = "cross_entropy_lse"
    lse_bc = "cross_entropy_lse_bc"
    log_prob = "cross_entropy_log_prob"
    target_log_prob = "cross_entropy_target_log_prob"
    nll = "cross_entropy_nll"

    ops = []
    if promote_to_fp32:
        ops.append((
            TileOpCode.CAST,
            compute_src,
            [inputs[0]],
            {"_output_shape": in_shape, "_output_dtype": DType.FP32},
            MemLoc.GM,
        ))

    ops.extend([
        (TileOpCode.REDUCE_MAX, row_max, [compute_src],
         {"reduce_axis": class_axis, "_output_shape": stat_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.BROADCAST, row_max_bc, [row_max],
         {"broadcast_shape": in_shape, "_output_shape": in_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.SUB, shifted, [compute_src, row_max_bc],
         {"_output_shape": in_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.EXP, exp, [shifted],
         {"_output_shape": in_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, row_sum, [exp],
         {"reduce_axis": class_axis, "_output_shape": stat_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.LOG, log_row_sum, [row_sum],
         {"_output_shape": stat_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.ADD, lse, [log_row_sum, row_max],
         {"semantic": "logsumexp(input, axis=class)", "_output_shape": stat_shape, "_output_dtype": compute_dtype},
         MemLoc.GM),
        (TileOpCode.BROADCAST, lse_bc, [lse],
         {"broadcast_shape": in_shape, "_output_shape": in_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.SUB, log_prob, [compute_src, lse_bc],
         {"semantic": "log_softmax(input, axis=class)", "_output_shape": in_shape, "_output_dtype": compute_dtype},
         MemLoc.GM),
        (TileOpCode.GATHER, target_log_prob, [log_prob, inputs[1]],
         {"gather_mode": "class_index", "axis": class_axis, "_output_shape": per_sample_shape,
          "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.MULS, nll, [target_log_prob],
         {"scalar": -1, "_output_shape": per_sample_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
    ])

    elem_loss = nll
    weight_sum = None
    if has_weight:
        weight_by_target = "cross_entropy_weight_by_target"
        weighted_nll = "cross_entropy_weighted_nll"
        ops.extend([
            (TileOpCode.GATHER, weight_by_target, [inputs[2], inputs[1]],
             {"gather_mode": "class_weight", "_output_shape": per_sample_shape, "_output_dtype": DType.FP32},
             MemLoc.GM),
            (TileOpCode.MUL, weighted_nll, [nll, weight_by_target],
             {"_output_shape": per_sample_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        ])
        elem_loss = weighted_nll
        weight_sum = "cross_entropy_weight_sum"

    if label_smoothing > 0.0:
        smooth_src = log_prob
        if has_weight:
            weight_bc = "cross_entropy_weight_bc"
            weighted_log_prob = "cross_entropy_weighted_log_prob"
            ops.extend([
                (TileOpCode.BROADCAST, weight_bc, [inputs[2]],
                 {"broadcast_shape": in_shape, "_output_shape": in_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
                (TileOpCode.MUL, weighted_log_prob, [log_prob, weight_bc],
                 {"_output_shape": in_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
            ])
            smooth_src = weighted_log_prob
        smooth_sum = "cross_entropy_smooth_sum"
        smooth_loss = "cross_entropy_smooth_loss"
        hard_scaled = "cross_entropy_hard_scaled"
        smooth_scaled = "cross_entropy_smooth_scaled"
        smoothed = "cross_entropy_smoothed"
        class_count = in_shape[class_axis] if in_shape and len(in_shape) > class_axis else 1
        ops.extend([
            (TileOpCode.REDUCE_SUM, smooth_sum, [smooth_src],
             {"reduce_axis": class_axis, "_output_shape": per_sample_shape, "_output_dtype": compute_dtype},
             MemLoc.GM),
            (TileOpCode.MULS, smooth_loss, [smooth_sum],
             {"scalar": -1.0 / class_count, "_output_shape": per_sample_shape, "_output_dtype": compute_dtype},
             MemLoc.GM),
            (TileOpCode.MULS, hard_scaled, [elem_loss],
             {"scalar": 1.0 - label_smoothing, "_output_shape": per_sample_shape, "_output_dtype": compute_dtype},
             MemLoc.GM),
            (TileOpCode.MULS, smooth_scaled, [smooth_loss],
             {"scalar": label_smoothing, "_output_shape": per_sample_shape, "_output_dtype": compute_dtype},
             MemLoc.GM),
            (TileOpCode.ADD, smoothed, [hard_scaled, smooth_scaled],
             {"_output_shape": per_sample_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        ])
        elem_loss = smoothed

    if reduction == "none":
        if elem_loss != loss_out:
            ops.append((TileOpCode.COPY, loss_out, [elem_loss],
                        {"_output_shape": out_shape, "_output_dtype": compute_dtype}, MemLoc.GM))
    else:
        loss_sum = loss_out if reduction == "sum" and not needs_final_cast else "cross_entropy_loss_sum"
        ops.append((TileOpCode.REDUCE_SUM, loss_sum, [elem_loss],
                    {"reduce_axis": None, "_output_shape": out_shape, "_output_dtype": compute_dtype}, MemLoc.GM))
        if reduction == "mean":
            if has_weight:
                ops.append((TileOpCode.REDUCE_SUM, weight_sum, [weight_by_target],
                            {"reduce_axis": None, "_output_shape": out_shape, "_output_dtype": DType.FP32}, MemLoc.GM))
                ops.append((TileOpCode.DIV, loss_out, [loss_sum, weight_sum],
                            {"_output_shape": out_shape, "_output_dtype": compute_dtype}, MemLoc.GM))
            else:
                ops.append((TileOpCode.DIVS, loss_out, [loss_sum],
                            {"scalar": _num_samples(in_shape), "_output_shape": out_shape,
                             "_output_dtype": compute_dtype}, MemLoc.GM))

    if needs_final_cast:
        ops.append((TileOpCode.CAST, output, [loss_out],
                    {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM))
    return ops
