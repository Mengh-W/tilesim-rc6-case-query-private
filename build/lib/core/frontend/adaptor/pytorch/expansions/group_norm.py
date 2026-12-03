"""GroupNorm expansion for the audited no-affine ATen path."""

import math

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import input_dtype, input_shape, output_dtype, output_shape
from .registry import register_expansion


def _num_groups(node) -> int:
    kwargs = getattr(node, "kwargs", {}) or {}
    groups = kwargs.get("num_groups")
    if groups is None:
        args = kwargs.get("_args") or []
        groups = args[0] if args else None
    if isinstance(groups, bool) or not isinstance(groups, int) or groups <= 0:
        raise ValueError("aten.group_norm requires a concrete positive num_groups")
    return int(groups)


def _eps(node) -> float:
    kwargs = getattr(node, "kwargs", {}) or {}
    eps = kwargs.get("eps", 1e-5)
    if not isinstance(eps, (int, float)) or isinstance(eps, bool) or eps <= 0:
        raise ValueError("aten.group_norm requires a concrete positive eps")
    return float(eps)


@register_expansion("group_norm")
def expand_group_norm(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Normalize each ``(N, group)`` row over ``C/group * spatial`` values.

    The current Golden uses no affine tensors.  Reject optional tensor inputs
    rather than guessing whether a filtered second operand is weight or bias.
    """
    if len(inputs) != 1:
        raise ValueError(
            "aten.group_norm affine tensor inputs require explicit optional-input "
            "role metadata; the audited golden path has only input"
        )

    in_shape = input_shape(node, 0, fallback=shape_expr)
    out_shape = output_shape(node, fallback=in_shape)
    if in_shape is None or len(in_shape) < 2:
        raise ValueError(f"aten.group_norm expects [N, C, *spatial], got {in_shape!r}")
    if tuple(out_shape) != tuple(in_shape):
        raise ValueError(
            f"aten.group_norm must preserve shape {tuple(in_shape)}, got {tuple(out_shape)}"
        )

    groups = _num_groups(node)
    batch = int(in_shape[0])
    channels = int(in_shape[1])
    if channels <= 0 or channels % groups != 0:
        raise ValueError(
            f"aten.group_norm requires C ({channels}) divisible by num_groups ({groups})"
        )
    spatial = math.prod(int(dim) for dim in in_shape[2:]) or 1
    elements_per_group = channels // groups * spatial
    if batch <= 0 or elements_per_group <= 0:
        raise ValueError("aten.group_norm empty normalization groups are not modeled")

    source_dtype = input_dtype(node, 0, fallback=dtype_expr)
    out_dtype = output_dtype(node, fallback=source_dtype)
    if out_dtype != source_dtype:
        raise ValueError(
            f"aten.group_norm output dtype must match input dtype {source_dtype}, got {out_dtype}"
        )
    if source_dtype not in {DType.FP16, DType.BF16, DType.FP32}:
        raise ValueError(f"aten.group_norm unsupported input dtype {source_dtype}")

    compute_dtype = DType.FP32
    flat_shape = (batch, groups, elements_per_group)
    stat_shape = (batch, groups, 1)
    prefix = f"{output}_group_norm"
    flat = f"{prefix}_flat"
    compute = f"{prefix}_compute"
    squared = f"{prefix}_squared"
    sum_name = f"{prefix}_sum"
    square_sum = f"{prefix}_square_sum"
    mean = f"{prefix}_mean"
    mean_square = f"{prefix}_mean_square"
    mean_squared = f"{prefix}_mean_squared"
    variance = f"{prefix}_variance"
    variance_nonnegative = f"{prefix}_variance_nonnegative"
    variance_eps = f"{prefix}_variance_eps"
    rstd = f"{prefix}_rstd"
    mean_bc = f"{prefix}_mean_bc"
    centered = f"{prefix}_centered"
    rstd_bc = f"{prefix}_rstd_bc"
    normalized = f"{prefix}_normalized"
    shifted = f"{prefix}_shifted"
    normalized_view = f"{prefix}_normalized_view"
    eps = _eps(node)
    geometry = {
        "num_groups": groups,
        "elements_per_group": elements_per_group,
        "source_op": "aten.group_norm",
    }
    reduce_attrs = {
        **geometry,
        "reduce_axis": -1,
        "keepdim": True,
        "independent_reductions": True,
        "_output_shape": stat_shape,
        "_output_dtype": compute_dtype,
    }

    ops = [
        (TileOpCode.VIEW, flat, [inputs[0]],
         {**geometry, "_output_shape": flat_shape, "_output_dtype": source_dtype}, MemLoc.GM),
    ]
    compute_input = flat
    if source_dtype != compute_dtype:
        ops.append((TileOpCode.CAST, compute, [flat],
                    {**geometry, "_output_shape": flat_shape, "_output_dtype": compute_dtype}, MemLoc.GM))
        compute_input = compute

    # CANN accumulates sum(x) and sum(x^2) for each group, then derives
    # variance = E[x^2] - E[x]^2 before the normalization pass.
    ops.extend([
        (TileOpCode.REDUCE_SUM, sum_name, [compute_input], dict(reduce_attrs), MemLoc.GM),
        (TileOpCode.MUL, squared, [compute_input, compute_input],
         {**geometry, "_output_shape": flat_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, square_sum, [squared], dict(reduce_attrs), MemLoc.GM),
        (TileOpCode.DIVS, mean, [sum_name],
         {**geometry, "scalar": elements_per_group, "_output_shape": stat_shape,
          "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.DIVS, mean_square, [square_sum],
         {**geometry, "scalar": elements_per_group, "_output_shape": stat_shape,
          "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.MUL, mean_squared, [mean, mean],
         {**geometry, "_output_shape": stat_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.SUB, variance, [mean_square, mean_squared],
         {**geometry, "_output_shape": stat_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.MAXS, variance_nonnegative, [variance],
         {**geometry, "scalar": 0.0, "_output_shape": stat_shape,
          "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.ADDS, variance_eps, [variance_nonnegative],
         {**geometry, "scalar": eps, "eps": eps, "_output_shape": stat_shape,
          "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.RSQRT, rstd, [variance_eps],
         {**geometry, "eps": eps, "_output_shape": stat_shape,
          "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.BROADCAST, mean_bc, [mean],
         {**geometry, "broadcast_shape": flat_shape, "_output_shape": flat_shape,
          "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.SUB, centered, [compute_input, mean_bc],
         {**geometry, "_output_shape": flat_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.BROADCAST, rstd_bc, [rstd],
         {**geometry, "broadcast_shape": flat_shape, "_output_shape": flat_shape,
          "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.MUL, normalized, [centered, rstd_bc],
         {**geometry, "_output_shape": flat_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.ADDS, shifted, [normalized],
         {**geometry, "scalar": 0.0, "affine": "beta=None -> 0", "_output_shape": flat_shape,
          "_output_dtype": compute_dtype}, MemLoc.GM),
    ])

    view_output = output if out_dtype == compute_dtype else normalized_view
    ops.append((TileOpCode.VIEW, view_output, [shifted],
                {**geometry, "_output_shape": tuple(out_shape),
                 "_output_dtype": compute_dtype}, MemLoc.GM))
    if out_dtype != compute_dtype:
        ops.append((TileOpCode.CAST, output, [normalized_view],
                    {**geometry, "_output_shape": tuple(out_shape),
                     "_output_dtype": out_dtype}, MemLoc.GM))
    return ops
