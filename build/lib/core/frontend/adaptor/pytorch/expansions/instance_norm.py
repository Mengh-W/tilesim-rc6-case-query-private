"""InstanceNorm expansion for the audited input-statistics path.

PyTorch ``instance_norm`` normalizes every ``(N, C)`` plane independently
over all spatial dimensions.  Flattening the spatial dimensions first keeps
that reduction geometry explicit for the theoretical cost model.
"""

import math

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import input_shape, output_dtype, output_shape
from .registry import register_expansion


def _use_input_stats(node) -> bool:
    kwargs = getattr(node, "kwargs", {}) or {}
    if "use_input_stats" in kwargs:
        return bool(kwargs["use_input_stats"])
    args = list(kwargs.get("_args") or [])
    return bool(args[0]) if args else True


def _eps(node) -> float:
    kwargs = getattr(node, "kwargs", {}) or {}
    if "eps" in kwargs:
        return float(kwargs["eps"])
    args = list(kwargs.get("_args") or [])
    return float(args[2]) if len(args) > 2 else 1e-5


@register_expansion("instance_norm")
def expand_instance_norm(node, inputs, output, dtype_expr, shape_expr) -> list:
    if not _use_input_stats(node):
        raise ValueError(
            "aten.instance_norm with running statistics is not modeled by the "
            "audited input-statistics expansion"
        )
    if len(inputs) != 1:
        raise ValueError(
            "aten.instance_norm affine/running-stat tensor inputs require explicit "
            "optional-input role metadata; the audited golden path has only x"
        )

    in_shape = input_shape(node, fallback=shape_expr)
    if in_shape is None or len(in_shape) < 3:
        raise ValueError(
            f"aten.instance_norm expects [N, C, *spatial], got {in_shape!r}"
        )

    out_shape = output_shape(node, fallback=in_shape)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    spatial = math.prod(in_shape[2:])
    flat_shape = (in_shape[0], in_shape[1], spatial)
    stat_shape = (in_shape[0], in_shape[1], 1)
    prefix = f"{output}_instance_norm"
    flat = f"{prefix}_flat"
    sum_name = f"{prefix}_sum"
    mean = f"{prefix}_mean"
    mean_bc = f"{prefix}_mean_bc"
    centered = f"{prefix}_centered"
    squared = f"{prefix}_squared"
    var_sum = f"{prefix}_var_sum"
    var = f"{prefix}_var"
    var_eps = f"{prefix}_var_eps"
    rstd = f"{prefix}_rstd"
    rstd_bc = f"{prefix}_rstd_bc"
    normalized = f"{prefix}_normalized"
    reduce_attrs = {
        "reduce_axis": -1,
        "keepdim": True,
        "independent_reductions": True,
        "_output_shape": stat_shape,
        "_output_dtype": out_dtype,
    }

    return [
        (TileOpCode.VIEW, flat, [inputs[0]],
         {"_output_shape": flat_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, sum_name, [flat], dict(reduce_attrs), MemLoc.GM),
        (TileOpCode.DIVS, mean, [sum_name],
         {"scalar": spatial, "_output_shape": stat_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.BROADCAST, mean_bc, [mean],
         {"broadcast_shape": flat_shape, "_output_shape": flat_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.SUB, centered, [flat, mean_bc],
         {"_output_shape": flat_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.MUL, squared, [centered, centered],
         {"_output_shape": flat_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, var_sum, [squared], dict(reduce_attrs), MemLoc.GM),
        (TileOpCode.DIVS, var, [var_sum],
         {"scalar": spatial, "_output_shape": stat_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.ADDS, var_eps, [var],
         {"scalar": _eps(node), "_output_shape": stat_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.RSQRT, rstd, [var_eps],
         {"_output_shape": stat_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.BROADCAST, rstd_bc, [rstd],
         {"broadcast_shape": flat_shape, "_output_shape": flat_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.MUL, normalized, [centered, rstd_bc],
         {"_output_shape": flat_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.VIEW, output, [normalized],
         {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
    ]
