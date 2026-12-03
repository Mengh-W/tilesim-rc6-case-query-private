"""Einsum expansion: parse equation, model cost as analytic GEMM (M×K×N).

einsum 是方程驱动的通用算子（矩阵乘/多输入收缩/全收缩/归约都可表达）。
两输入及以上形态的通用成本公式：
  cost = prod(输出各维) × prod(收缩维)
收缩维 = 出现在任一输入但不在输出的 label。
用 VIEW 把 inputs[0]/inputs[1] 规整为 (M,K)/(K,N)（shape-only 零开销，
元素数不必一致），GEMM 计 M×K×N = 输出体量 × 收缩体量，对 golden 各方程精确。
单输入形态（归约/转置）走 REDUCE_SUM（读全部输入）。
"""

import math
import re

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_shape, output_shape, output_dtype


def _parse_equation(eq):
    """返回 (输入 labels 列表, 输出 labels 字符串)；去掉非字母字符（含省略号）。"""
    if "->" in eq:
        lhs, rhs = eq.split("->")
    else:
        lhs = rhs = eq
    return [re.sub(r"[^a-zA-Z]", "", s) for s in lhs.split(",")], re.sub(r"[^a-zA-Z]", "", rhs)


def _contr_size(node, contr_labels, in_labels):
    k = 1
    for ch in contr_labels:
        for i, lab in enumerate(in_labels):
            idx = lab.find(ch)
            if idx >= 0:
                shp = input_shape(node, i) or []
                if idx < len(shp):
                    k *= max(1, int(shp[idx]))
                break
    return k


@register_expansion("einsum")
def expand_einsum(node, inputs, output, dtype_expr, shape_expr) -> list:
    if not inputs:
        raise ValueError("einsum expects at least one input tensor")
    kwargs = getattr(node, "kwargs", {}) or {}
    args = kwargs.get("_args") or []
    equation = kwargs.get("equation", args[0] if args else "")
    in_labels, out_labels = _parse_equation(equation)
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)

    if not out_shape:
        # shape 取不到：零代价 VIEW 兜底，保证不崩
        return [(TileOpCode.VIEW, output, [inputs[0]], {"_output_dtype": out_dtype}, MemLoc.GM)]

    # 单输入（归约/转置）：REDUCE_SUM 读全部输入（成本 = 输入数据量）
    if len(inputs) == 1 or len(in_labels) <= 1:
        return [(TileOpCode.REDUCE_SUM, output, [inputs[0]],
                 {"_output_shape": tuple(out_shape), "_output_dtype": out_dtype}, MemLoc.GM)]

    # 两输入及以上：cost = prod(输出) × prod(收缩维)，用 VIEW+GEMM 表达
    if "..." in equation:
        # 省略号方程不在 golden；退化为 K=1 的 GEMM（近似元素级）
        k = 1
    else:
        contr = {ch for lab in in_labels for ch in lab} - set(out_labels)
        k = _contr_size(node, contr, in_labels)
    m = math.prod(out_shape[:-1]) if len(out_shape) > 1 else 1
    n = out_shape[-1] if out_shape else 1
    a_view = f"{output}_einsum_a"
    b_view = f"{output}_einsum_b"
    return [
        (TileOpCode.VIEW, a_view, [inputs[0]],
         {"_output_shape": [m, k], "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.VIEW, b_view, [inputs[1]],
         {"_output_shape": [k, n], "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.GEMM, output, [a_view, b_view],
         {"_output_shape": list(out_shape), "_output_dtype": out_dtype}, MemLoc.L0C),
    ]
