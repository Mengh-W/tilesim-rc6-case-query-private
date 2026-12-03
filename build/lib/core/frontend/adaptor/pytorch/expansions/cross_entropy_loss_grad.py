"""CrossEntropyLossGrad expansion for 2D log-probabilities and index targets."""

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import input_shape, output_dtype, output_shape
from .registry import register_expansion


def _reduction(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    reduction = kwargs.get("reduction", kwargs.get("reductionOptional"))
    if reduction is None:
        args = kwargs.get("_args") or ()
        reduction = args[4] if len(args) > 4 else "mean"
    if isinstance(reduction, int):
        return ["none", "mean", "sum"][reduction] if 0 <= reduction <= 2 else "mean"
    return reduction or "mean"


def _label_smoothing(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    value = kwargs.get("label_smoothing", kwargs.get("labelSmoothing"))
    if value is None:
        args = kwargs.get("_args") or ()
        value = args[6] if len(args) > 6 else 0.0
    return float(value or 0.0)


def _is_low_precision(dtype):
    return dtype in {DType.FP16, DType.BF16, "float16", "fp16", "bfloat16", "bf16"}


def _num_samples(shape):
    return shape[0] if shape and len(shape) >= 1 and shape[0] not in (None, -1) else 1


@register_expansion("cross_entropy_loss_grad")
def expand_cross_entropy_loss_grad(node, inputs, output, dtype_expr, shape_expr) -> list:
    log_prob_shape = input_shape(node, 1, fallback=shape_expr)
    target_shape = input_shape(node, 2, fallback=(_num_samples(log_prob_shape),))
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    input_dtypes = getattr(node, "input_dtypes", None) or []
    grad_dtype = input_dtypes[0] if input_dtypes else dtype_expr
    log_prob_dtype = input_dtypes[1] if len(input_dtypes) > 1 else dtype_expr
    promote_to_fp32 = _is_low_precision(grad_dtype) or _is_low_precision(log_prob_dtype)
    compute_dtype = DType.FP32 if promote_to_fp32 else log_prob_dtype
    grad_src = "cross_entropy_grad_loss_compute" if promote_to_fp32 else inputs[0]
    log_prob_src = "cross_entropy_grad_log_prob_compute" if promote_to_fp32 else inputs[1]
    grad_out = output
    needs_final_cast = promote_to_fp32 and out_dtype not in (None, DType.FP32, "float32", "fp32")
    if needs_final_cast:
        grad_out = "cross_entropy_grad_compute_out"

    class_axis = 1 if log_prob_shape and len(log_prob_shape) >= 2 else -1
    reduction = _reduction(node)
    label_smoothing = _label_smoothing(node)
    has_weight = len(inputs) > 3 and inputs[3] not in (None, "None")

    ops = []
    if promote_to_fp32:
        ops.extend([
            (TileOpCode.CAST, grad_src, [inputs[0]],
             {"_output_shape": input_shape(node, 0), "_output_dtype": DType.FP32}, MemLoc.GM),
            (TileOpCode.CAST, log_prob_src, [inputs[1]],
             {"_output_shape": log_prob_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
        ])

    exp_prob = "cross_entropy_grad_exp_log_prob"
    ops.append((TileOpCode.EXP, exp_prob, [log_prob_src],
                {"_output_shape": log_prob_shape, "_output_dtype": compute_dtype}, MemLoc.GM))

    if reduction == "none":
        loss_out_grad = grad_src
        if label_smoothing:
            scaled = "cross_entropy_grad_loss_out_scaled"
            ops.append((TileOpCode.MULS, scaled, [loss_out_grad],
                        {"scalar": 1.0 - label_smoothing, "_output_shape": target_shape,
                         "_output_dtype": compute_dtype}, MemLoc.GM))
            loss_out_grad = scaled
    else:
        grad_per_sample = "cross_entropy_grad_loss_bc"
        ops.append((TileOpCode.BROADCAST, grad_per_sample, [grad_src],
                    {"broadcast_shape": target_shape, "_output_shape": target_shape,
                     "_output_dtype": compute_dtype}, MemLoc.GM))
        loss_out_grad = grad_per_sample
        if label_smoothing:
            scaled = "cross_entropy_grad_loss_out_scaled"
            ops.append((TileOpCode.MULS, scaled, [loss_out_grad],
                        {"scalar": 1.0 - label_smoothing, "_output_shape": target_shape,
                         "_output_dtype": compute_dtype}, MemLoc.GM))
            loss_out_grad = scaled

    weight_by_target = None
    if has_weight:
        weight_by_target = "cross_entropy_grad_weight_by_target"
        ops.append((TileOpCode.GATHER, weight_by_target, [inputs[3], inputs[2]],
                    {"gather_mode": "class_weight", "_output_shape": target_shape, "_output_dtype": DType.FP32},
                    MemLoc.GM))

    if reduction == "mean":
        if has_weight:
            denom = "cross_entropy_grad_weight_sum"
            normalized = "cross_entropy_grad_loss_normalized"
            ops.extend([
                (TileOpCode.REDUCE_SUM, denom, [weight_by_target],
                 {"reduce_axis": None, "_output_shape": (), "_output_dtype": DType.FP32}, MemLoc.GM),
                (TileOpCode.DIV, normalized, [loss_out_grad, denom],
                 {"_output_shape": target_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
            ])
            loss_out_grad = normalized
        else:
            normalized = "cross_entropy_grad_loss_normalized"
            ops.append((TileOpCode.DIVS, normalized, [loss_out_grad],
                        {"scalar": _num_samples(log_prob_shape), "_output_shape": target_shape,
                         "_output_dtype": compute_dtype}, MemLoc.GM))
            loss_out_grad = normalized

    nll_grad = loss_out_grad
    if has_weight:
        weighted = "cross_entropy_grad_nll_weighted"
        ops.append((TileOpCode.MUL, weighted, [loss_out_grad, weight_by_target],
                    {"_output_shape": target_shape, "_output_dtype": compute_dtype}, MemLoc.GM))
        nll_grad = weighted

    nll_grad_bc = "cross_entropy_grad_nll_bc"
    exp_scaled = "cross_entropy_grad_exp_scaled"
    one_hot = "cross_entropy_grad_one_hot"
    ops.extend([
        (TileOpCode.BROADCAST, nll_grad_bc, [nll_grad],
         {"broadcast_shape": log_prob_shape, "_output_shape": log_prob_shape, "_output_dtype": compute_dtype},
         MemLoc.GM),
        (TileOpCode.MUL, exp_scaled, [exp_prob, nll_grad_bc],
         {"semantic": "exp(log_prob) * nll_loss_grad", "_output_shape": log_prob_shape,
          "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.VEC_DUP, one_hot, [],
         {"scalar": 0, "_output_shape": log_prob_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.INDEX_PUT, one_hot, [one_hot, nll_grad, inputs[2]],
         {"scatter_mode": "class_index", "axis": class_axis, "accumulate": False,
          "semantic": "one-hot tensor carrying nll_loss_grad at target positions",
          "_output_shape": log_prob_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.SUB, grad_out, [exp_scaled, one_hot],
         {"semantic": "CrossEntropyLossGrad without exact ignore_index/zloss smoothing branches",
          "_output_shape": out_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
    ])

    if needs_final_cast:
        ops.append((TileOpCode.CAST, output, [grad_out],
                    {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM))
    return ops
