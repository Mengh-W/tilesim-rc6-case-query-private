"""RMSNorm expansion: y = x * rsqrt(mean(x^2) + eps) * gamma."""

import math

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_shape, output_dtype, output_shape, reduced_shape


def _eps(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    if "epsilon" in kwargs:
        return kwargs["epsilon"]
    if "eps" in kwargs:
        return kwargs["eps"]
    args = kwargs.get("_args") or []
    for arg in reversed(args):
        if isinstance(arg, (int, float)):
            return arg
    return 1e-6


def _gamma_shape(node, in_shape):
    fallback = in_shape[-1:] if in_shape else ()
    shape = input_shape(node, 1, fallback=fallback)
    return tuple(shape or fallback)


def _reduce_axes(in_shape, gamma_shape):
    rank = len(in_shape)
    gamma_rank = len(gamma_shape)
    if gamma_rank == 0:
        return (-1,)
    return tuple(range(rank - gamma_rank, rank))


def _rstd_output(node):
    outputs = getattr(node, "outputs", []) or []
    return outputs[1] if len(outputs) > 1 else "rmsnorm_rstd"


@register_expansion("rmsnorm")
def expand_rms_norm(node, inputs, output, dtype_expr, shape_expr) -> list:
    if len(inputs) < 2:
        raise ValueError("rmsnorm expansion requires x and gamma inputs")

    pow_name = "rmsnorm_pow"
    sum_name = "rmsnorm_sum"
    mean_name = "rmsnorm_mean"
    eps_name = "rmsnorm_mean_eps"
    rstd_name = _rstd_output(node)
    rstd_bc_name = "rmsnorm_rstd_bc"
    normed_name = "rmsnorm_normed"
    in_shape = input_shape(node, fallback=shape_expr)
    gamma_shape = _gamma_shape(node, in_shape)
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    rstd_dtype = output_dtype(node, 1, fallback=DType.FP32)
    axes = _reduce_axes(in_shape, gamma_shape)
    stat_shape = output_shape(node, 1, fallback=reduced_shape(in_shape, axes, keepdim=True))
    n = math.prod(gamma_shape) if gamma_shape else (in_shape[-1] if in_shape else 1)
    return [
        (TileOpCode.MUL, pow_name, [inputs[0], inputs[0]], {"_output_shape": in_shape, "_output_dtype": rstd_dtype}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, sum_name, [pow_name], {"reduce_axis": axes, "_output_shape": stat_shape, "_output_dtype": rstd_dtype}, MemLoc.GM),
        (TileOpCode.DIVS, mean_name, [sum_name], {"scalar": n, "_output_shape": stat_shape, "_output_dtype": rstd_dtype}, MemLoc.GM),
        (TileOpCode.ADDS, eps_name, [mean_name], {"scalar": _eps(node), "_output_shape": stat_shape, "_output_dtype": rstd_dtype}, MemLoc.GM),
        (TileOpCode.RSQRT, rstd_name, [eps_name], {"_output_shape": stat_shape, "_output_dtype": rstd_dtype}, MemLoc.GM),
        (TileOpCode.BROADCAST, rstd_bc_name, [rstd_name], {"broadcast_shape": in_shape, "_output_shape": in_shape, "_output_dtype": rstd_dtype}, MemLoc.GM),
        (TileOpCode.MUL, normed_name, [inputs[0], rstd_bc_name], {"_output_shape": in_shape, "_output_dtype": rstd_dtype}, MemLoc.GM),
        (TileOpCode.MUL, output, [normed_name, inputs[1]], {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
    ]
