"""RMSNorm expansion for ``aten.rms_norm`` and the legacy ``rmsnorm`` name."""

import math

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_dtype, input_shape, output_dtype, output_shape, reduced_shape


_DTYPE_EPS = {
    DType.FP16: 2.0**-10,
    DType.BF16: 2.0**-7,
    DType.FP32: 2.0**-23,
}


def _is_aten_rms_norm(node) -> bool:
    kwargs = getattr(node, "kwargs", {}) or {}
    return str(kwargs.get("_aten_target", "")).startswith("aten.rms_norm")


def _eps(node, source_dtype) -> float:
    kwargs = getattr(node, "kwargs", {}) or {}
    for name in ("eps", "epsilon"):
        value = kwargs.get(name)
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"rms_norm requires a concrete numeric {name}")
            return float(value)

    # torch.nn.functional.rms_norm defaults to torch.finfo(input.dtype).eps.
    # Keep the legacy custom-op default compatible with aclnnRmsNorm.
    if _is_aten_rms_norm(node):
        try:
            return _DTYPE_EPS[source_dtype]
        except KeyError as exc:
            raise ValueError(f"aten.rms_norm unsupported input dtype {source_dtype}") from exc
    return 1e-6


def _normalized_shape(node, in_shape, inputs) -> tuple[int, ...]:
    kwargs = getattr(node, "kwargs", {}) or {}
    shape = kwargs.get("normalized_shape")
    if shape is None and len(inputs) > 1:
        shape = input_shape(node, 1)
    if shape is None:
        shape = in_shape[-1:] if in_shape else ()
    if isinstance(shape, int):
        shape = (shape,)
    if not isinstance(shape, (tuple, list)) or not shape:
        raise ValueError("rms_norm requires a concrete non-empty normalized_shape")
    if any(isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 for dim in shape):
        raise ValueError(f"rms_norm invalid normalized_shape {shape!r}")
    shape = tuple(int(dim) for dim in shape)
    if len(shape) > len(in_shape) or tuple(in_shape[-len(shape):]) != shape:
        raise ValueError(
            f"rms_norm normalized_shape {shape} must match input suffix {tuple(in_shape)}"
        )
    return shape


def _rstd_output(node):
    outputs = getattr(node, "outputs", []) or []
    return outputs[1] if len(outputs) > 1 else None


@register_expansion("rms_norm")
@register_expansion("rmsnorm")
def expand_rms_norm(node, inputs, output, dtype_expr, shape_expr) -> list:
    if not inputs or len(inputs) > 2:
        raise ValueError("rms_norm expects x and an optional weight tensor")

    in_shape = input_shape(node, 0, fallback=shape_expr)
    out_shape = output_shape(node, fallback=in_shape)
    if not in_shape or tuple(out_shape) != tuple(in_shape):
        raise ValueError(
            f"rms_norm must preserve a non-empty input shape, got {in_shape!r} -> {out_shape!r}"
        )

    source_dtype = input_dtype(node, 0, fallback=dtype_expr)
    out_dtype = output_dtype(node, fallback=source_dtype)
    if source_dtype not in _DTYPE_EPS:
        raise ValueError(f"rms_norm unsupported input dtype {source_dtype}")
    if out_dtype not in _DTYPE_EPS:
        raise ValueError(f"rms_norm unsupported output dtype {out_dtype}")

    normalized_shape = _normalized_shape(node, in_shape, inputs)
    axes = tuple(range(len(in_shape) - len(normalized_shape), len(in_shape)))
    public_stat_shape = output_shape(
        node, 1, fallback=reduced_shape(in_shape, axes, keepdim=True))
    elements_per_row = math.prod(normalized_shape)
    outer_rows = math.prod(in_shape) // elements_per_row
    flat_shape = (outer_rows, elements_per_row)
    stat_shape = (outer_rows, 1)
    compute_dtype = DType.FP32
    eps = _eps(node, source_dtype)
    prefix = f"{output}_rms_norm"
    flat_x = f"{prefix}_flat_x"
    compute_x = f"{prefix}_compute_x"
    squared = f"{prefix}_squared"
    square_sum = f"{prefix}_square_sum"
    mean_square = f"{prefix}_mean_square"
    mean_square_eps = f"{prefix}_mean_square_eps"
    rstd = f"{prefix}_rstd"
    public_rstd = _rstd_output(node)
    rstd_bc = f"{prefix}_rstd_bc"
    normalized = f"{prefix}_normalized"
    flat_weight = f"{prefix}_flat_weight"
    compute_weight = f"{prefix}_compute_weight"
    weighted = f"{prefix}_weighted"
    viewed = f"{prefix}_viewed"
    geometry = {
        "source_op": "aten.rms_norm" if _is_aten_rms_norm(node) else "rmsnorm",
        "normalized_shape": normalized_shape,
        "elements_per_row": elements_per_row,
        "outer_rows": outer_rows,
        "eps": eps,
    }

    # Flatten all normalized suffix dimensions so reduce_axis=-1 carries the
    # exact row geometry into both plain and MicroAPI costmodels.
    ops = [(
        TileOpCode.VIEW, flat_x, [inputs[0]],
        {**geometry, "_output_shape": flat_shape, "_output_dtype": source_dtype},
        MemLoc.GM,
    )]
    x_name = flat_x
    if source_dtype != compute_dtype:
        ops.append((
            TileOpCode.CAST, compute_x, [x_name],
            {**geometry, "_output_shape": flat_shape, "_output_dtype": compute_dtype},
            MemLoc.GM,
        ))
        x_name = compute_x

    ops.extend([
        (TileOpCode.MUL, squared, [x_name, x_name],
         {**geometry, "_output_shape": flat_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, square_sum, [squared],
         {**geometry, "reduce_axis": -1, "keepdim": True,
          "independent_reductions": True, "_output_shape": stat_shape,
          "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.DIVS, mean_square, [square_sum],
         {**geometry, "scalar": elements_per_row, "_output_shape": stat_shape,
          "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.ADDS, mean_square_eps, [mean_square],
         {**geometry, "scalar": eps, "_output_shape": stat_shape,
          "_output_dtype": compute_dtype}, MemLoc.GM),
        # The RSQRT costmodel is source-shaped for A2/A3: VSQRT + one broadcast + VDIV.
        (TileOpCode.RSQRT, rstd, [mean_square_eps],
         {**geometry, "_output_shape": stat_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
    ])
    if public_rstd is not None:
        ops.append((
            TileOpCode.VIEW, public_rstd, [rstd],
            {**geometry, "_output_shape": public_stat_shape,
             "_output_dtype": compute_dtype}, MemLoc.GM,
        ))
    ops.extend([
        (TileOpCode.BROADCAST, rstd_bc, [rstd],
         {**geometry, "broadcast_shape": flat_shape, "_output_shape": flat_shape,
          "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.MUL, normalized, [x_name, rstd_bc],
         {**geometry, "_output_shape": flat_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
    ])

    result = normalized
    if len(inputs) == 2:
        weight_shape = input_shape(node, 1, fallback=normalized_shape)
        if tuple(weight_shape) != normalized_shape:
            raise ValueError(
                f"rms_norm weight shape {tuple(weight_shape)} must equal {normalized_shape}"
            )
        weight_dtype = input_dtype(node, 1, fallback=source_dtype)
        ops.append((
            TileOpCode.VIEW, flat_weight, [inputs[1]],
            {**geometry, "_output_shape": (elements_per_row,),
             "_output_dtype": weight_dtype}, MemLoc.GM,
        ))
        weight_name = flat_weight
        if weight_dtype != compute_dtype:
            ops.append((
                TileOpCode.CAST, compute_weight, [weight_name],
                {**geometry, "_output_shape": (elements_per_row,),
                 "_output_dtype": compute_dtype}, MemLoc.GM,
            ))
            weight_name = compute_weight
        ops.append((
            TileOpCode.MUL, weighted, [normalized, weight_name],
            {**geometry, "_output_shape": flat_shape, "_output_dtype": compute_dtype},
            MemLoc.GM,
        ))
        result = weighted

    view_output = output if out_dtype == compute_dtype else viewed
    ops.append((
        TileOpCode.VIEW, view_output, [result],
        {**geometry, "_output_shape": out_shape, "_output_dtype": compute_dtype},
        MemLoc.GM,
    ))
    if out_dtype != compute_dtype:
        ops.append((
            TileOpCode.CAST, output, [viewed],
            {**geometry, "_output_shape": out_shape, "_output_dtype": out_dtype},
            MemLoc.GM,
        ))
    return ops
