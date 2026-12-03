"""grouped_mm expansion (方案B).

torch._grouped_mm(mat_a, mat_b, offs=, bias=, out_dtype=) -> Tensor
  - mat_a: [M, K] (2D, 按 offs 切组) 或 [G, M, K] (3D)
  - mat_b: [G, K, N]
  - output: [M, N]

总计算量 = Σ_g (M_g × K × N) = M × K × N, 与一个 [M,K]@[K,N] GEMM 等价.
GEMM costmodel 要求 2D 操作数, 故先用 COPY 把 mat_b[G,K,N] 降到 2D 视图 [K,N].
offs/bias/out_dtype 不影响 roofline 计算量, 不参与展开.
"""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_shape, output_shape, output_dtype


def _expand_grouped_mm(node, inputs, output, dtype_expr, shape_expr):
    a_shape = input_shape(node, 0)            # mat_a: [M,K] 或 [G,M,K]
    b_shape = input_shape(node, 1)            # mat_b: [G,K,N]
    out_shape = output_shape(node, 0, fallback=shape_expr)   # [M,N]
    out_dtype = output_dtype(node, 0, fallback=dtype_expr)
    if a_shape is None or b_shape is None:
        # 兜底: 至少让 GEMM 跑起来 (K/N 取不到时不强制 shape, 用默认)
        return [
            (TileOpCode.GEMM, output, [inputs[0], inputs[1]], {"_output_dtype": out_dtype}, MemLoc.L0C),
        ]
    k = a_shape[-1]
    n = b_shape[-1]
    return [
        # mat_b [G,K,N] -> 2D 视图 [K,N] (GEMM costmodel 要求右操作数 2D). 用 VIEW 纯改shape零开销.
        (TileOpCode.VIEW, "_gmm_b2d", [inputs[1]],
         {"_output_shape": [k, n], "_output_dtype": out_dtype}, MemLoc.GM),
        # 分组 GEMM ≡ 一个 [M,K] @ [K,N] -> [M,N]
        (TileOpCode.GEMM, output, [inputs[0], "_gmm_b2d"],
         {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.L0C),
    ]


# trace 出来的 aten 名是 _grouped_mm (带下划线); grouped_mm 是 Python 别名, 两个都注册.
register_expansion("_grouped_mm")(_expand_grouped_mm)
register_expansion("grouped_mm")(_expand_grouped_mm)
