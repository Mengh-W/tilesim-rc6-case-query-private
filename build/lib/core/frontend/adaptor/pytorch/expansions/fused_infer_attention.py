"""npu_fused_infer_attention_score expansion (torch-IR 路).

把不透明的 npu attention 节点展成标准 attention:
  GEMM(Q·Kᵀ) -> softmax(reduce_max/broadcast/sub/exp/reduce_sum/broadcast/div) -> GEMM(P·V)
shape 从 node.input_shapes(query/key/value) + kwargs(num_heads) 推, layout 靠 shape 判别.
GQA repeat_interleave / masked_fill 已在 op_mapper 映射成 VIEW(零代价), 这里不重复处理.
"""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_shape, output_shape, output_dtype


def _attn_geom(node):
    q = input_shape(node, 0)         # query
    k = input_shape(node, 1)         # key
    v = input_shape(node, 2)         # value
    kwargs = getattr(node, "kwargs", {}) or {}
    nh = kwargs.get("num_heads", 1) or 1
    try:
        n1 = int(nh)
    except (TypeError, ValueError):
        # torch.export 下 num_heads 可能不是字面量而是符号 Node，无法在估算期 concretize
        # -> 降级为 1（几何退化，由下方兜底单 GEMM 处理）
        n1 = 1
    # layout 判别: 3D=BSH; 4D 里等于 num_heads 的那维是 head 轴
    if q is None or len(q) == 0:
        return None
    if len(q) == 3:                   # BSH [B,S,H], H=n1*d
        b, s1, h = q; d = h // n1
        s2 = k[1] if len(k) == 3 else k[1]
    elif len(q) == 4:
        if q[1] == n1:                # BNSD [B,N,S,D]
            b, _, s1, d = q; s2 = k[2]
        else:                         # BSND [B,S,N,D]
            b, s1, _, d = q; s2 = k[1]
    else:
        return None
    try:
        s1 = int(s1); d = int(d); s2 = int(s2); b = int(q[0])
    except (TypeError, ValueError):
        # 动态形状（符号维度）无法 concretize -> 几何未知，降级兜底
        return None
    return b * s1 * n1, s2, d          # S1_total, S2, D


@register_expansion("npu_fused_infer_attention_score")
def expand_fia(node, inputs, output, dtype_expr, shape_expr):
    geom = _attn_geom(node)
    out_dtype = output_dtype(node, 0, fallback=dtype_expr)
    if geom is None:                  # 取不到 shape, 兜底单 GEMM
        return [(TileOpCode.GEMM, output, [inputs[0], inputs[1]], {"_output_dtype": out_dtype}, MemLoc.L0C)]
    S1, S2, D = geom
    qk = "fia_qk"; mx = "fia_max"; mxbc = "fia_max_bc"; sh = "fia_shift"; ex = "fia_exp"
    sm = "fia_sum"; smbc = "fia_sum_bc"
    return [
        (TileOpCode.VIEW, "fia_q2d", [inputs[0]], {"_output_shape": [S1, D], "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.VIEW, "fia_k2d", [inputs[1]], {"_output_shape": [D, S2], "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.GEMM, qk, ["fia_q2d", "fia_k2d"], {"_output_shape": [S1, S2], "_output_dtype": out_dtype}, MemLoc.L0C),
        # softmax over S2
        (TileOpCode.REDUCE_MAX, mx, [qk], {"reduce_axis": -1, "_output_shape": [S1, 1], "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.BROADCAST, mxbc, [mx], {"broadcast_shape": [S1, S2], "_output_shape": [S1, S2], "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.SUB, sh, [qk, mxbc], {"_output_shape": [S1, S2], "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.EXP, ex, [sh], {"_output_shape": [S1, S2], "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, sm, [ex], {"reduce_axis": -1, "_output_shape": [S1, 1], "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.BROADCAST, smbc, [sm], {"broadcast_shape": [S1, S2], "_output_shape": [S1, S2], "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.DIV, "fia_probs", [ex, smbc], {"_output_shape": [S1, S2], "_output_dtype": out_dtype}, MemLoc.GM),
        # P·V
        (TileOpCode.VIEW, "fia_v2d", [inputs[2]], {"_output_shape": [S2, D], "_output_dtype": out_dtype}, MemLoc.L0C),
        (TileOpCode.GEMM, output, ["fia_probs", "fia_v2d"], {"_output_shape": [S1, D], "_output_dtype": out_dtype}, MemLoc.L0C),
    ]
