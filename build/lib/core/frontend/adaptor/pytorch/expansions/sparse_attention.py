"""Expansion for compact sparse-attention workload hints."""

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode

from ._shape import output_dtype, output_shape
from .registry import register_expansion


def _int_attr(kwargs, name):
    return int(kwargs[name])


@register_expansion("sparse_attention_semantic")
def expand_sparse_attention(node, inputs, output, dtype_expr, shape_expr):
    kwargs = getattr(node, "kwargs", {}) or {}
    rows = _int_attr(kwargs, "rows")
    width = _int_attr(kwargs, "width")
    qk_dim = _int_attr(kwargs, "qk_dim")
    value_dim = _int_attr(kwargs, "value_dim")
    qk_macs = _int_attr(kwargs, "qk_macs")
    pv_macs = _int_attr(kwargs, "pv_macs")
    dtype = output_dtype(node, 0, fallback=dtype_expr)

    q2d, k2d, qk = "sparse_q2d", "sparse_k2d", "sparse_qk"
    scaled, mx, mxbc = "sparse_scaled", "sparse_max", "sparse_max_bc"
    shifted, ex = "sparse_shift", "sparse_exp"
    total, totalbc, probs = "sparse_sum", "sparse_sum_bc", "sparse_probs"
    v2d, pv = "sparse_v2d", "sparse_pv"
    matrix_shape = [rows, width]
    ops = [
        (TileOpCode.VIEW, q2d, [inputs[0]], {
            "_output_shape": [rows, qk_dim], "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.VIEW, k2d, [inputs[1]], {
            "_output_shape": [qk_dim, width], "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.GEMM, qk, [q2d, k2d], {
            "_output_shape": matrix_shape, "_output_dtype": dtype,
            "semantic_macs": qk_macs,
        }, MemLoc.L0C),
        (TileOpCode.MULS, scaled, [qk], {
            "scalar": kwargs.get("scale", 1.0),
            "_output_shape": matrix_shape, "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.REDUCE_MAX, mx, [scaled], {
            "reduce_axis": -1, "_output_shape": [rows, 1], "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.BROADCAST, mxbc, [mx], {
            "broadcast_shape": matrix_shape, "_output_shape": matrix_shape,
            "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.SUB, shifted, [scaled, mxbc], {
            "_output_shape": matrix_shape, "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.EXP, ex, [shifted], {
            "_output_shape": matrix_shape, "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, total, [ex], {
            "reduce_axis": -1, "_output_shape": [rows, 1], "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.BROADCAST, totalbc, [total], {
            "broadcast_shape": matrix_shape, "_output_shape": matrix_shape,
            "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.DIV, probs, [ex, totalbc], {
            "_output_shape": matrix_shape, "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.VIEW, v2d, [inputs[2]], {
            "_output_shape": [width, value_dim], "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.GEMM, pv, [probs, v2d], {
            "_output_shape": [rows, value_dim], "_output_dtype": dtype,
            "semantic_macs": pv_macs,
        }, MemLoc.L0C),
        (TileOpCode.VIEW, output, [pv], {
            "_output_shape": output_shape(node, 0, fallback=shape_expr),
            "_output_dtype": dtype,
        }, MemLoc.GM),
    ]

    if not kwargs.get("emit_aux", False):
        return ops
    outputs = list(getattr(node, "outputs", []) or [])
    for idx, source in ((1, mx), (2, total)):
        if idx >= len(outputs):
            continue
        aux_dtype = output_dtype(node, idx, fallback=DType.FP32)
        opcode = TileOpCode.VIEW if aux_dtype == dtype else TileOpCode.CAST
        ops.append((opcode, outputs[idx], [source], {
            "_output_shape": output_shape(node, idx), "_output_dtype": aux_dtype,
        }, MemLoc.GM))
    if len(outputs) > 3:
        ops.append((TileOpCode.VIEW, outputs[3], [pv], {
            "_output_shape": output_shape(node, 3),
            "_output_dtype": output_dtype(node, 3, fallback=dtype),
        }, MemLoc.GM))
    return ops


@register_expansion("sparse_attention_bwd_semantic")
def expand_sparse_attention_bwd(node, inputs, output, dtype_expr, shape_expr):
    kwargs = getattr(node, "kwargs", {}) or {}
    rows = _int_attr(kwargs, "rows")
    width = _int_attr(kwargs, "width")
    dim = _int_attr(kwargs, "dim")
    gemm_macs = _int_attr(kwargs, "gemm_macs")
    dtype = output_dtype(node, 0, fallback=dtype_expr)
    matrix_shape, row_shape = [rows, width], [rows, dim]

    def gemm(name, left, right, shape):
        return (TileOpCode.GEMM, name, [left, right], {
            "_output_shape": shape, "_output_dtype": dtype,
            "semantic_macs": gemm_macs,
        }, MemLoc.L0C)

    ops = [
        (TileOpCode.VIEW, "bs_q", [inputs[0]], {
            "_output_shape": row_shape, "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.VIEW, "bs_k", [inputs[1]], {
            "_output_shape": [width, dim], "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.VIEW, "bs_kt", [inputs[1]], {
            "_output_shape": [dim, width], "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.VIEW, "bs_vt", [inputs[2]], {
            "_output_shape": [dim, width], "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.VIEW, "bs_dy", [inputs[3]], {
            "_output_shape": row_shape, "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.MULS, "bs_q_scaled", ["bs_q"], {
            "scalar": kwargs.get("scale", 1.0),
            "_output_shape": row_shape, "_output_dtype": dtype,
        }, MemLoc.GM),
        gemm("bs_qk", "bs_q_scaled", "bs_kt", matrix_shape),
        (TileOpCode.EXP, "bs_p_exp", ["bs_qk"], {
            "_output_shape": matrix_shape, "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, "bs_p_sum", ["bs_p_exp"], {
            "reduce_axis": -1, "_output_shape": [rows, 1], "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.BROADCAST, "bs_p_sum_bc", ["bs_p_sum"], {
            "broadcast_shape": matrix_shape, "_output_shape": matrix_shape,
            "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.DIV, "bs_p", ["bs_p_exp", "bs_p_sum_bc"], {
            "_output_shape": matrix_shape, "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.MUL, "bs_delta_mul", ["bs_dy", "bs_q"], {
            "_output_shape": row_shape, "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, "bs_delta", ["bs_delta_mul"], {
            "reduce_axis": -1, "_output_shape": [rows, 1], "_output_dtype": dtype,
        }, MemLoc.GM),
        gemm("bs_dp", "bs_dy", "bs_vt", matrix_shape),
        (TileOpCode.BROADCAST, "bs_delta_bc", ["bs_delta"], {
            "broadcast_shape": matrix_shape, "_output_shape": matrix_shape,
            "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.SUB, "bs_dp_centered", ["bs_dp", "bs_delta_bc"], {
            "_output_shape": matrix_shape, "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.MUL, "bs_ds", ["bs_p", "bs_dp_centered"], {
            "_output_shape": matrix_shape, "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.VIEW, "bs_pt", ["bs_p"], {
            "_output_shape": [width, rows], "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.VIEW, "bs_dst", ["bs_ds"], {
            "_output_shape": [width, rows], "_output_dtype": dtype,
        }, MemLoc.GM),
        gemm("bs_dv", "bs_pt", "bs_dy", [width, dim]),
        gemm("bs_dq_raw", "bs_ds", "bs_k", row_shape),
        gemm("bs_dk_raw", "bs_dst", "bs_q", [width, dim]),
        (TileOpCode.MULS, "bs_dq", ["bs_dq_raw"], {
            "scalar": kwargs.get("scale", 1.0),
            "_output_shape": row_shape, "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.MULS, "bs_dk", ["bs_dk_raw"], {
            "scalar": kwargs.get("scale", 1.0),
            "_output_shape": [width, dim], "_output_dtype": dtype,
        }, MemLoc.GM),
        (TileOpCode.VIEW, output, ["bs_dq"], {
            "_output_shape": output_shape(node, 0, fallback=shape_expr),
            "_output_dtype": dtype,
        }, MemLoc.GM),
    ]
    outputs = list(getattr(node, "outputs", []) or [])
    for idx, source in ((1, "bs_dk"), (2, "bs_dv")):
        if idx >= len(outputs):
            continue
        ops.append((TileOpCode.VIEW, outputs[idx], [source], {
            "_output_shape": output_shape(node, idx),
            "_output_dtype": output_dtype(node, idx, fallback=dtype),
        }, MemLoc.GM))
    return ops
