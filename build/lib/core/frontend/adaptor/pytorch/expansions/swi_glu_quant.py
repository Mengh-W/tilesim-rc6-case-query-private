"""Approximate ACLNN SwiGluQuantV2 expansion."""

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


def _present(value) -> bool:
    return value not in _NULL_NAMES


def _dtype_name(dtype) -> str:
    if dtype is None:
        return ""
    if isinstance(dtype, DType):
        return dtype.desc.lower()
    return str(dtype).split(".")[-1].lower()


def _low_precision(dtype) -> bool:
    return _dtype_name(dtype) in {"float16", "fp16", "bfloat16", "bf16"}


def _output_names(node, output):
    names = getattr(node, "outputs", None) or []
    if len(names) >= 2:
        return names[0], names[1]
    if isinstance(output, (list, tuple)) and len(output) >= 2:
        return output[0], output[1]
    return output, f"{output}_scale"


def _half_last_dim(shape):
    if shape is None:
        return None
    shape = tuple(shape)
    if not shape:
        return shape
    last = shape[-1]
    half = last // 2 if isinstance(last, int) and last not in (-1, 0) else last
    return tuple(shape[:-1]) + (half,)


def _scale_shape(x_shape):
    if x_shape is None or len(x_shape) <= 1:
        return ()
    return tuple(x_shape[:-1])


def _quant_mode(node):
    mode = _arg_or_kwarg(node, ("quantModeOptional", "quant_mode", "quantMode"), (5, 1), "dynamic")
    return str(mode or "dynamic").strip("\"'")


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes"}
    return bool(value)


def _dst_type_scale(dst_type):
    return 7.0 if dst_type in (29, "29", "int4", "INT4", "DT_INT4") else 127.0


def _maybe_group_select(name, tensor, group, out_shape, out_dtype, attrs):
    if not _present(tensor):
        return [], None
    selected = f"swi_glu_quant_{name}_selected"
    ops = []
    if _present(group):
        ops.append((
            TileOpCode.GATHER,
            selected,
            [tensor, group],
            {
                **attrs,
                "gather_mode": "row_to_group",
                "semantic": f"select {name} by groupIndexOptional; groupListType is approximate",
                "_output_shape": out_shape,
                "_output_dtype": out_dtype,
            },
            MemLoc.GM,
        ))
    else:
        selected = tensor
    broadcast = f"swi_glu_quant_{name}_bc"
    ops.append((
        TileOpCode.BROADCAST,
        broadcast,
        [selected],
        {
            **attrs,
            "broadcast_shape": out_shape,
            "semantic": f"broadcast {name} to activation shape",
            "_output_shape": out_shape,
            "_output_dtype": out_dtype,
        },
        MemLoc.GM,
    ))
    return ops, broadcast


@register_expansion("swi_glu_quant_v2")
@register_expansion("swi_glu_quant")
def expand_swi_glu_quant_v2(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Approximate aclnnSwiGluQuantV2 as SwiGLU plus static/dynamic quantization."""
    if len(inputs) < 1:
        raise ValueError("swi_glu_quant_v2 expects input x")

    x = inputs[0]
    smooth = inputs[1] if len(inputs) > 1 else None
    offsets = inputs[2] if len(inputs) > 2 else None
    group = inputs[3] if len(inputs) > 3 else None

    x_shape = input_shape(node, 0, fallback=shape_expr)
    y_shape = output_shape(node, 0, fallback=_half_last_dim(x_shape))
    scale_shape = output_shape(node, 1, fallback=_scale_shape(x_shape))
    y_dtype = output_dtype(node, 0, fallback=dtype_expr)
    scale_dtype = output_dtype(node, 1, fallback=DType.FP32)
    input_dtypes = getattr(node, "input_dtypes", None) or []
    x_dtype = input_dtypes[0] if input_dtypes else dtype_expr
    compute_dtype = DType.FP32 if _low_precision(x_dtype) else x_dtype
    y_out, scale_out = _output_names(node, output)

    activate_left = _as_bool(_arg_or_kwarg(node, ("activateLeft", "activate_left"), (4, 0), False))
    quant_mode = _quant_mode(node)
    group_list_type = _arg_or_kwarg(node, ("groupListType", "group_list_type"), (6, 2), 0)
    dst_type = _arg_or_kwarg(node, ("dstType", "dst_type"), (7, 3), 2)
    dynamic = quant_mode == "dynamic"
    dst_type_scale = _dst_type_scale(dst_type)

    attrs = {
        "activateLeft": activate_left,
        "quantMode": quant_mode,
        "groupListType": group_list_type,
        "dstType": dst_type,
        "hasSmoothScales": _present(smooth),
        "hasOffsets": _present(offsets),
        "hasGroupIndex": _present(group),
        "_output_shape": y_shape,
        "_output_dtype": compute_dtype,
    }

    a_slice = "left" if activate_left else "right"
    b_slice = "right" if activate_left else "left"
    a = "swi_glu_quant_a"
    b = "swi_glu_quant_b"
    a_compute = "swi_glu_quant_a_fp32" if _low_precision(x_dtype) else a
    b_compute = "swi_glu_quant_b_fp32" if _low_precision(x_dtype) else b
    neg_a = "swi_glu_quant_neg_a"
    exp_neg_a = "swi_glu_quant_exp_neg_a"
    sigmoid_den = "swi_glu_quant_sigmoid_den"
    swish = "swi_glu_quant_swish"
    act = "swi_glu_quant_act"

    ops = [
        (TileOpCode.VIEW, a, [x],
         {**attrs, "slice": a_slice, "semantic": f"A = x.{a_slice}_half(last_dim)"}, MemLoc.GM),
        (TileOpCode.VIEW, b, [x],
         {**attrs, "slice": b_slice, "semantic": f"B = x.{b_slice}_half(last_dim)"}, MemLoc.GM),
    ]
    if _low_precision(x_dtype):
        ops.extend([
            (TileOpCode.CAST, a_compute, [a],
             {**attrs, "_output_dtype": DType.FP32, "semantic": "promote A to fp32"}, MemLoc.GM),
            (TileOpCode.CAST, b_compute, [b],
             {**attrs, "_output_dtype": DType.FP32, "semantic": "promote B to fp32"}, MemLoc.GM),
        ])

    ops.extend([
        (TileOpCode.MULS, neg_a, [a_compute],
         {**attrs, "scalar": -1.0, "semantic": "-A"}, MemLoc.GM),
        (TileOpCode.EXP, exp_neg_a, [neg_a],
         {**attrs, "semantic": "exp(-A)"}, MemLoc.GM),
        (TileOpCode.ADDS, sigmoid_den, [exp_neg_a],
         {**attrs, "scalar": 1.0, "semantic": "1 + exp(-A)"}, MemLoc.GM),
        (TileOpCode.DIV, swish, [a_compute, sigmoid_den],
         {**attrs, "semantic": "Swish(A) = A / (1 + exp(-A))"}, MemLoc.GM),
        (TileOpCode.MUL, act, [swish, b_compute],
         {**attrs, "semantic": "Act = Swish(A) * B"}, MemLoc.GM),
    ])

    smooth_ops, smooth_bc = _maybe_group_select("smooth_scales", smooth, group, y_shape, DType.FP32, attrs)
    ops.extend(smooth_ops)
    y_tmp = act
    if smooth_bc is not None:
        y_tmp = "swi_glu_quant_y_tmp"
        ops.append((TileOpCode.MUL, y_tmp, [act, smooth_bc],
                    {**attrs, "semantic": "Y_tmp = Act * smooth_scales"}, MemLoc.GM))

    if dynamic:
        abs_tmp = "swi_glu_quant_abs"
        row_max = "swi_glu_quant_row_max"
        row_max_safe = "swi_glu_quant_row_max_safe"
        scale_bc = "swi_glu_quant_scale_bc"
        scaled = "swi_glu_quant_scaled"
        rounded = "swi_glu_quant_rounded"
        ops.extend([
            (TileOpCode.ABS, abs_tmp, [y_tmp],
             {**attrs, "semantic": "abs(Y_tmp)"}, MemLoc.GM),
            (TileOpCode.REDUCE_MAX, row_max, [abs_tmp],
             {**attrs, "reduce_axis": -1, "_output_shape": scale_shape, "_output_dtype": scale_dtype,
              "semantic": "row_max(abs(Y_tmp))"}, MemLoc.GM),
            (TileOpCode.MAXS, row_max_safe, [row_max],
             {**attrs, "scalar": 1e-8, "_output_shape": scale_shape, "_output_dtype": scale_dtype,
              "semantic": "avoid zero dynamic scale denominator"}, MemLoc.GM),
            (TileOpCode.DIVS, scale_out, [row_max_safe],
             {**attrs, "scalar": dst_type_scale, "_output_shape": scale_shape, "_output_dtype": scale_dtype,
              "semantic": "scaleOut = dstTypeScale / row_max"}, MemLoc.GM),
            (TileOpCode.BROADCAST, scale_bc, [scale_out],
             {**attrs, "broadcast_shape": y_shape, "_output_shape": y_shape, "_output_dtype": scale_dtype,
              "semantic": "broadcast dynamic scale"}, MemLoc.GM),
            (TileOpCode.MUL, scaled, [y_tmp, scale_bc],
             {**attrs, "semantic": "Y_tmp * scaleOut"}, MemLoc.GM),
            (TileOpCode.ROUND, rounded, [scaled],
             {**attrs, "semantic": "round before integer quantized cast"}, MemLoc.GM),
            (TileOpCode.CAST, y_out, [rounded],
             {**attrs, "_output_shape": y_shape, "_output_dtype": y_dtype,
              "semantic": "cast to dstType quantized output"}, MemLoc.GM),
        ])
        return ops

    offset_ops, offsets_bc = _maybe_group_select("offsets", offsets, group, y_shape, DType.FP32, attrs)
    ops.extend(offset_ops)
    static_tmp = y_tmp
    if offsets_bc is not None:
        static_tmp = "swi_glu_quant_static_tmp"
        ops.append((TileOpCode.ADD, static_tmp, [y_tmp, offsets_bc],
                    {**attrs, "semantic": "Y_tmp + offsets"}, MemLoc.GM))

    rounded = "swi_glu_quant_static_rounded"
    ops.extend([
        (TileOpCode.ROUND, rounded, [static_tmp],
         {**attrs, "semantic": "round static quant value"}, MemLoc.GM),
        (TileOpCode.CAST, y_out, [rounded],
         {**attrs, "_output_shape": y_shape, "_output_dtype": y_dtype,
          "semantic": "cast static quantized output"}, MemLoc.GM),
        (TileOpCode.VEC_DUP, scale_out, [],
         {**attrs, "scalar": 0.0, "_output_shape": scale_shape, "_output_dtype": scale_dtype,
          "semantic": "static mode writes zero scaleOut"}, MemLoc.GM),
    ])
    return ops
