"""ATen softplus expansion with explicit beta and threshold semantics."""

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


def _softplus_attrs(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    # tracer 的 _args 第一位是 self 张量占位（None），标量参数从后随位置开始；
    # 过滤 None 后取前两个实数作为 beta/threshold，缺失时回 PyTorch 默认值。
    positional = [a for a in (kwargs.get("_args") or []) if a is not None]
    beta = kwargs.get("beta")
    if beta is None:
        beta = positional[0] if positional else 1.0
    threshold = kwargs.get("threshold")
    if threshold is None:
        threshold = positional[1] if len(positional) > 1 else 20.0
    return float(beta), float(threshold)


@register_expansion("softplus")
def expand_softplus(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Model ``where(beta*x > threshold, x, log1p(exp(beta*x))/beta)``.

    FP16/BF16 uses FP32 intermediates, matching the stable CANN implementation's
    compute precision.  Keeping beta and threshold on scalar/compare TileOps makes
    both semantic branch parameters visible in MIR and to the cost model.
    """
    if not inputs:
        raise ValueError("aten.softplus requires one tensor input")
    beta, threshold = _softplus_attrs(node)
    if beta <= 0:
        raise ValueError(f"aten.softplus beta must be positive, got {beta}")

    compute_dtype = DType.FP32 if dtype_expr in {DType.FP16, DType.BF16} else dtype_expr
    attrs = {"_output_shape": shape_expr, "_output_dtype": compute_dtype}
    source = inputs[0]
    result = output
    ops = []
    if compute_dtype != dtype_expr:
        source = f"{output}_softplus_fp32_input"
        result = f"{output}_softplus_fp32_output"
        ops.append((TileOpCode.CAST, source, [inputs[0]], attrs, MemLoc.GM))

    scaled = f"{output}_softplus_scaled"
    positive = f"{output}_softplus_positive"
    negative = f"{output}_softplus_negative"
    neg_positive = f"{output}_softplus_neg_positive"
    pos_exp = f"{output}_softplus_pos_exp"
    pos_plus_one = f"{output}_softplus_pos_plus_one"
    pos_log = f"{output}_softplus_pos_log"
    pos_result = f"{output}_softplus_pos_result"
    neg_exp = f"{output}_softplus_neg_exp"
    neg_plus_one = f"{output}_softplus_neg_plus_one"
    neg_log = f"{output}_softplus_neg_log"
    joined = f"{output}_softplus_joined"
    centered = f"{output}_softplus_centered"
    smooth = f"{output}_softplus_smooth"
    mask = f"{output}_softplus_threshold_mask"
    ops.extend([
        (TileOpCode.MULS, scaled, [source], {**attrs, "scalar": beta}, MemLoc.GM),
        (TileOpCode.MAXS, positive, [scaled], {**attrs, "scalar": 0.0}, MemLoc.GM),
        (TileOpCode.MINS, negative, [scaled], {**attrs, "scalar": 0.0}, MemLoc.GM),
        (TileOpCode.MULS, neg_positive, [positive], {**attrs, "scalar": -1.0}, MemLoc.GM),
        (TileOpCode.EXP, pos_exp, [neg_positive], attrs, MemLoc.GM),
        (TileOpCode.ADDS, pos_plus_one, [pos_exp], {**attrs, "scalar": 1.0}, MemLoc.GM),
        (TileOpCode.LOG, pos_log, [pos_plus_one], attrs, MemLoc.GM),
        (TileOpCode.ADD, pos_result, [pos_log, positive], attrs, MemLoc.GM),
        (TileOpCode.EXP, neg_exp, [negative], attrs, MemLoc.GM),
        (TileOpCode.ADDS, neg_plus_one, [neg_exp], {**attrs, "scalar": 1.0}, MemLoc.GM),
        (TileOpCode.LOG, neg_log, [neg_plus_one], attrs, MemLoc.GM),
        (TileOpCode.ADD, joined, [pos_result, neg_log], attrs, MemLoc.GM),
        (TileOpCode.ADDS, centered, [joined],
         {**attrs, "scalar": -0.6931471805599453}, MemLoc.GM),
        (TileOpCode.DIVS, smooth, [centered], {**attrs, "scalar": beta}, MemLoc.GM),
        (TileOpCode.GREATER_EQUAL, mask, [scaled], {**attrs, "scalar": threshold}, MemLoc.GM),
        (TileOpCode.SELECT, result, [mask, source, smooth],
         {**attrs, "beta": beta, "threshold": threshold}, MemLoc.GM),
    ])
    if compute_dtype != dtype_expr:
        ops.append((TileOpCode.CAST, output, [result],
                    {"_output_shape": shape_expr, "_output_dtype": dtype_expr}, MemLoc.GM))
    return ops
