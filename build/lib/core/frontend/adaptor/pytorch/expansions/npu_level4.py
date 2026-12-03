"""level4 torch_npu 算子的 cost-model expansion（torch-IR 路）。

参考 CLionProjects 的 Ascend C 语义（本地仅 arch35，用主逻辑近似），把下列 npu 自定义
算子展成标准 tile 原语，使 level4 各 case 的 .json 能预测出合理时延：

  npu_ffn                           -> 2×GEMM + SwiGLU
  npu_swiglu                        -> SwiGLU 逐元素
  npu_dynamic_quant                 -> ROWMAX + scale + CAST(int8)
  npu_quant_matmul                  -> GEMM + dequant
  npu_weight_quant_batchmatmul      -> dequant(CAST) + GEMM + (bias)
  npu_lightning_indexer             -> GEMM + ReLU + weight/reduce + TOPK
  npu_fusion_attention              -> 2×GEMM + softmax
  npu_sparse_flash_attention        -> 2×GEMM + softmax
  npu_grouped_matmul_swiglu_quant_v2-> GEMM + SwiGLU + quant
  npu_format_cast                   -> layout 重排(VIEW, ~0 计算)

说明：
- op_mapper 用带 npu_ 前缀的 canonical 名查找，故所有注册名都带 npu_ 前缀；
  已有的 `weight_quant_batch_matmul`（无前缀）对不上 `npu_weight_quant_batchmatmul`，
  这里单独注册带前缀版本。
- attention 类（fusion/sparse）直接复用 fused_infer_attention 的几何推导。
- 全部用形状兜底：取不到形状时退化为单个 GEMM/VIEW，保证不崩、仍能预测时间。
"""

import math

from core.common.entity import MemLoc, DType
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion, EXPANSIONS
from ._shape import input_shape, output_shape, output_dtype, input_dtype


def _reg(name):
    """安全注册：若服务器已同步过同名，跳过，避免 register_expansion 抛 ValueError。"""
    def deco(fn):
        if name not in EXPANSIONS:
            register_expansion(name)(fn)
        return fn
    return deco


def _gemm(out_name, lhs, rhs, m, n, od, k_loc=MemLoc.L0C):
    return (TileOpCode.GEMM, out_name, [lhs, rhs],
            {"_output_shape": [m, n], "_output_dtype": od}, k_loc)


def _gemm_dims(a_shape, b_shape):
    """推 (M, N)。a:[...,M,K]，b:[...,K,N]（标准）或 [...,N,K]（转置）。

    M 折叠 a 的全部前导维（兼容 3D/4D/5D 批量 GEMM 与 MOE 的 [E,K,N] 权重）；
    N 由 b 的 K 位置决定：K 在次末维 -> 末维是 N（标准），K 在末维 -> 次末维是 N（转置）。
    后端 GEMM 契约只校验 a 末维==K、b 的 K 在末两维之一、C 的 prod(前维)==M 且末维==N，
    因此本函数给出的 (M, N) 配合 2D reshape 即可覆盖所有 batch / packed / 转置布局。
    """
    if a_shape is None or b_shape is None:
        return None, None
    M = math.prod(a_shape[:-1])
    K = a_shape[-1]
    if len(b_shape) >= 2 and b_shape[-2] == K:
        N = b_shape[-1]                      # 标准 [...,K,N]
    elif len(b_shape) >= 2 and b_shape[-1] == K:
        N = b_shape[-2]                      # 转置 [...,N,K]
    else:
        N = b_shape[0]                       # 退化（1D）
    return M, N


def _reshape(out_name, src, new_shape, od, mem=MemLoc.GM):
    """VIEW 重排：把 src 折叠/变形为 2D new_shape，供 GEMM 等需要规整形状的算子使用。"""
    return (TileOpCode.VIEW, out_name, [src],
            {"_output_shape": list(new_shape), "_output_dtype": od}, mem)


# ── npu_ffn -> 2×GEMM + SwiGLU ──
# npu_ffn(x[M,K], weight1[K,H1], weight2[H2,K], activation, ...) -> [M,K]
# GEMM1: x[M,K] @ W1[K,H1] -> [M,H1]; SwiGLU(逐元素); GEMM2: [M,H2] @ W2[H2,K] -> [M,K]

@_reg("npu_ffn")
def expand_npu_ffn(node, inputs, output, dtype_expr, shape_expr):
    x = input_shape(node, 0)
    w1 = input_shape(node, 1)
    w2 = input_shape(node, 2)
    od = output_dtype(node, 0, fallback=dtype_expr)
    out = output_shape(node, 0, fallback=shape_expr)
    if x is None or w1 is None or w2 is None:
        return [_gemm(output, inputs[0], inputs[1], (x or (1, 1))[0], (w1 or (1, 1))[-1], od)]
    # 参考实现: out1 = x[M,K1] @ w1[K1,N1]; act; out2 = act[M,N1] @ w2[N1,N2] -> [M,N2]
    # w1/w2 可为 2D [K1,N1]/[N1,N2] 或 MOE 的 3D [E,K1,N1]/[E,N1,N2]。
    M = math.prod(x[:-1])
    K1 = x[-1]
    # GEMM1: x[M,K1] @ w1[K1,N1] -> [M,N1]（w1 标准 [K1,N1] 或 MOE [E,K1,N1]）。
    N1 = w1[-1] if (len(w1) >= 2 and w1[-2] == K1) else (w1[1] if len(w1) >= 3 else w1[0])
    # GEMM2 的收缩维 = 激活后隐藏维 = w2 的对应维：
    #   非门控(geglu/swiglu/reglu 之外): w2=[N1,N2] -> w2[0]=N1；
    #   门控激活会把 N1 对半切: w2=[N1/2,N2] -> w2[0]=N1/2。
    #   用 w2 的收缩维(2D 取 w2[0]、MOE 3D 取 w2[1])作为激活后维度，可同时覆盖两种情形。
    H_act = w2[1] if len(w2) >= 3 else w2[0]
    N2 = w2[-1]
    # int8 权重量化场景: 先反量化(dequant)成 fp16 再算 GEMM（CAST 即 vconv 反量化代价）。
    w1d = input_dtype(node, 1)
    w2d = input_dtype(node, 2)
    w1n = f"{output}_ffn_w1"
    w2n = f"{output}_ffn_w2"
    ops = []
    if w1d == DType.INT8:
        ops.append((TileOpCode.CAST, w1n, [inputs[1]],
                    {"_output_shape": list(w1), "_output_dtype": DType.FP16}, MemLoc.GM))
    else:
        w1n = inputs[1]
    if w2d == DType.INT8:
        ops.append((TileOpCode.CAST, w2n, [inputs[2]],
                    {"_output_shape": list(w2), "_output_dtype": DType.FP16}, MemLoc.GM))
    else:
        w2n = inputs[2]
    g1 = f"{output}_ffn_g1"
    e = f"{output}_ffn_e"
    sig = f"{output}_ffn_sig"
    sw = f"{output}_ffn_sw"
    g2 = output if (len(inputs) <= 7 or inputs[7] is None) else f"{output}_ffn_g2"
    ops += [
        _gemm(g1, inputs[0], w1n, M, N1, od),
        (TileOpCode.EXP, e, [g1], {"_output_shape": [M, H_act], "_output_dtype": od}, MemLoc.GM),
        (TileOpCode.ADDS, sig, [e], {"scalar": 1, "_output_shape": [M, H_act], "_output_dtype": od}, MemLoc.GM),
        (TileOpCode.DIV, sw, [e, sig], {"_output_shape": [M, H_act], "_output_dtype": od}, MemLoc.GM),
        (TileOpCode.MUL, f"{output}_ffn_act", [g1, sw], {"_output_shape": [M, H_act], "_output_dtype": od}, MemLoc.GM),
        _gemm(g2, f"{output}_ffn_act", w2n, M, N2, od),
    ]
    if g2 != output:
        ops.append((TileOpCode.CAST, output, [g2], {"_output_shape": list(out) if out else [M, N2], "_output_dtype": od}, MemLoc.GM))
    return ops


# ── npu_swiglu -> 逐元素 SwiGLU ──
# npu_swiglu(x[...,2D], dim=-1) -> [...,D]
# a, b = split(x, 2, dim); out = a * sigmoid(a) * b.
# VIEW 的 offsets/sizes 显式表达两个半区；计算链对齐 A2/A3 Ascend C 源码。

@_reg("npu_swiglu")
def expand_npu_swiglu(node, inputs, output, dtype_expr, shape_expr):
    if not inputs:
        raise ValueError("npu_swiglu expects one tensor input")
    x = input_shape(node, 0)
    if not x:
        raise ValueError("npu_swiglu requires a known input shape")
    kwargs = getattr(node, "kwargs", {}) or {}
    args = list(kwargs.get("_args") or [])
    dim = kwargs.get("dim", args[0] if args else -1)
    if not isinstance(dim, int):
        raise ValueError(f"npu_swiglu dim must be an integer, got {dim!r}")
    rank = len(x)
    dim = dim + rank if dim < 0 else dim
    if dim < 0 or dim >= rank:
        raise ValueError(f"npu_swiglu dim {dim} is out of range for rank {rank}")
    if x[dim] % 2:
        raise ValueError(f"npu_swiglu split dimension must be even, got {x[dim]}")

    half_shape = list(x)
    half_shape[dim] //= 2
    captured_output = output_shape(node, 0, fallback=shape_expr)
    if captured_output is not None and tuple(captured_output) != tuple(half_shape):
        raise ValueError(
            f"npu_swiglu output shape {tuple(captured_output)} does not match "
            f"split shape {tuple(half_shape)}"
        )
    od = output_dtype(node, 0, fallback=dtype_expr)
    attrs = {"_output_shape": half_shape, "_output_dtype": od}
    offsets_a = [0] * rank
    offsets_b = [0] * rank
    offsets_b[dim] = half_shape[dim]
    gate = f"{output}_sw_gate"
    up = f"{output}_sw_up"
    neg_gate = f"{output}_sw_neg_gate"
    exp_neg = f"{output}_sw_exp_neg"
    denom = f"{output}_sw_denom"
    one = f"{output}_sw_one"
    sigmoid = f"{output}_sw_sigmoid"
    silu = f"{output}_sw_silu"
    return [
        (TileOpCode.VIEW, gate, [inputs[0]],
         {**attrs, "offsets": offsets_a, "sizes": half_shape}, MemLoc.GM),
        (TileOpCode.VIEW, up, [inputs[0]],
         {**attrs, "offsets": offsets_b, "sizes": half_shape}, MemLoc.GM),
        (TileOpCode.MULS, neg_gate, [gate], {**attrs, "scalar": -1.0}, MemLoc.GM),
        (TileOpCode.EXP, exp_neg, [neg_gate], attrs, MemLoc.GM),
        (TileOpCode.ADDS, denom, [exp_neg], {**attrs, "scalar": 1.0}, MemLoc.GM),
        (TileOpCode.VEC_DUP, one, [], {**attrs, "scalar": 1.0}, MemLoc.GM),
        (TileOpCode.DIV, sigmoid, [one, denom], attrs, MemLoc.GM),
        (TileOpCode.MUL, silu, [gate, sigmoid], attrs, MemLoc.GM),
        (TileOpCode.MUL, output, [silu, up], attrs, MemLoc.GM),
    ]


# ── npu_dynamic_quant -> ABS + ROWMAX + scale + CAST(int8) ──
# npu_dynamic_quant(x[M,D], dst_type=int8) -> (q[M,D], scale[M])
# q = round(x / (absmax/127)); absmax = max(|x|, 行)——先 ABS 再 REDUCE_MAX。

@_reg("npu_dynamic_quant")
def expand_npu_dynamic_quant(node, inputs, output, dtype_expr, shape_expr):
    s = output_shape(node, 0, fallback=shape_expr)
    od = output_dtype(node, 0, fallback=dtype_expr)
    compute_dtype = input_dtype(node, 0, fallback=dtype_expr)
    if s is None:
        s = input_shape(node, 0)
    if s is None:
        return [(TileOpCode.VIEW, output, [inputs[0]], {"_output_dtype": od}, MemLoc.GM)]
    red = list(s)
    if len(red) >= 2:
        red[-1] = 1
    mx = f"{output}_dq_max"
    mxbc = f"{output}_dq_maxbc"
    div = f"{output}_dq_div"
    return [
        (TileOpCode.ABS, f"{output}_dq_abs", [inputs[0]], {"_output_shape": list(s), "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.REDUCE_MAX, mx, [f"{output}_dq_abs"], {"reduce_axis": -1, "_output_shape": red, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.BROADCAST, mxbc, [mx], {"broadcast_shape": list(s), "_output_shape": list(s), "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.DIV, div, [inputs[0], mxbc], {"_output_shape": list(s), "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.MULS, f"{output}_dq_s", [div], {"scalar": 127.0, "_output_shape": list(s), "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.CAST, output, [f"{output}_dq_s"], {"_output_shape": list(s), "_output_dtype": od}, MemLoc.GM),
    ]


# ── npu_quant_matmul -> GEMM + dequant ──
# npu_quant_matmul(x1[M,K](fp16), x2[K,N](int8), scale, *, offset, pertoken_scale) -> [M,N]

@_reg("npu_quant_matmul")
def expand_npu_quant_matmul(node, inputs, output, dtype_expr, shape_expr):
    x1 = input_shape(node, 0)
    x2 = input_shape(node, 1)
    od = output_dtype(node, 0, fallback=dtype_expr)
    out = output_shape(node, 0, fallback=shape_expr)
    # GEMM 计算精度用输入 dtype（int8 量化输入），不能用输出 dtype（可能是 int32 索引），
    # 否则 cube costmodel 的 cube_repeat_cycles 对 INT32 缺表而 KeyError；输出再按 od 反量化。
    gdt = input_dtype(node, 0, fallback=dtype_expr)
    if gdt is None:
        gdt = od
    if x1 is None or x2 is None:
        return [_gemm(output, inputs[0], inputs[1], (x1 or (1, 1))[0], (x2 or (1, 1))[-1], gdt)]
    M, N = _gemm_dims(x1, x2)
    g = f"{output}_qm_g"
    ops = [_gemm(g, inputs[0], inputs[1], M, N, gdt)]
    scale = inputs[2] if len(inputs) > 2 and inputs[2] is not None else None
    if scale is not None:
        ops.append((TileOpCode.MUL, output, [g, scale], {"_output_shape": [M, N], "_output_dtype": od}, MemLoc.GM))
    else:
        ops.append((TileOpCode.CAST, output, [g], {"_output_shape": [M, N], "_output_dtype": od}, MemLoc.GM))
    return ops


# ── npu_weight_quant_batchmatmul -> dequant(CAST) + GEMM + (bias) ──
# npu_weight_quant_batchmatmul(x[M,K], weight[K,N](int8), antiquant_scale, antiquant_offset,
#   quant_scale, quant_offset, bias, antiquant_group_size, inner_precise) -> [M,N]

@_reg("npu_weight_quant_batchmatmul")
def expand_npu_weight_quant_batchmatmul(node, inputs, output, dtype_expr, shape_expr):
    x = input_shape(node, 0)
    w = input_shape(node, 1)
    od = output_dtype(node, 0, fallback=dtype_expr)
    if x is None or w is None:
        return [_gemm(output, inputs[0], inputs[1], (x or (1, 1))[0], (w or (1, 1))[-1], od)]
    M, N = _gemm_dims(x, w)
    wd = f"{output}_wq_deq"
    g = output if (len(inputs) <= 6 or inputs[6] is None) else f"{output}_wq_g"
    ops = [
        (TileOpCode.CAST, wd, [inputs[1]], {"_output_shape": list(w), "_output_dtype": DType.FP16}, MemLoc.GM),
        _gemm(g, inputs[0], wd, M, N, DType.FP16),
    ]
    bias = inputs[6] if len(inputs) > 6 else None
    if bias is not None:
        cur = f"{output}_wq_b"
        ops.append((TileOpCode.ADD, cur, [g, bias], {"_output_shape": [M, N], "_output_dtype": DType.FP16}, MemLoc.GM))
        g = cur
    if g != output:
        ops.append((TileOpCode.CAST, output, [g], {"_output_shape": [M, N], "_output_dtype": od}, MemLoc.GM))
    return ops


# ── npu_lightning_indexer -> grouped QK + weighted head reduction + TOPK ──


def _lightning_scalar_arg(node, name, default):
    kwargs = getattr(node, "kwargs", {}) or {}
    value = kwargs.get(name, default)
    return default if value is None else value


def _lightning_tensor_roles(node, inputs):
    """Return optional metadata tensor names without assuming all are present.

    Export only places real Tensor operands in ``inputs``.  The first three are
    always q/k/weights; optional sequence tensors are rank-1 and block_table is
    rank-2, in the public API order.
    """
    roles = {"actual_q": None, "actual_k": None, "block_table": None}
    optional_shapes = list((getattr(node, "input_shapes", []) or [])[3:])
    optional_names = list(inputs[3:])
    seq_slot = 0
    for name, shape in zip(optional_names, optional_shapes):
        if len(shape) == 2:
            roles["block_table"] = name
        elif len(shape) == 1:
            role = "actual_q" if seq_slot == 0 else "actual_k"
            roles[role] = name
            seq_slot += 1
    return roles


def _lightning_geometry(node, q, k, layout_query, layout_key, block_table_shape):
    """Normalize public layouts to (B, S1 envelope, N1, N2, D, S2 envelope).

    BSND shapes carry exact envelopes.  PA_BSND obtains the per-request key
    capacity from block_table columns * page size, never from the global cache
    block count.  TND values are ragged prefix sums and are unavailable to the
    shape-only expansion; its S2 is therefore the uniform-batch envelope
    ``ceil(T2/B)`` (documented approximation, not used by current L4 cases).
    """
    lq = str(layout_query).upper()
    lk = str(layout_key).upper()
    if lq not in {"BSND", "TND"}:
        raise ValueError(f"npu_lightning_indexer unsupported query layout {layout_query!r}")
    if lk not in {"BSND", "TND", "PA_BSND"}:
        raise ValueError(f"npu_lightning_indexer unsupported key layout {layout_key!r}")

    if lq == "BSND":
        if len(q) != 4:
            raise ValueError(f"BSND query must be rank 4, got {q}")
        batch, s1, n1, dim = q
    else:
        if len(q) != 3:
            raise ValueError(f"TND query must be rank 3, got {q}")
        total_q, n1, dim = q
        # B is the length of either actual-sequence tensor.  When unavailable,
        # retain one packed batch rather than inventing cross-batch products.
        actual_shapes = list((getattr(node, "input_shapes", []) or [])[3:])
        batch = next((shape[0] for shape in actual_shapes if len(shape) == 1), 1)
        s1 = math.ceil(total_q / max(batch, 1))

    if len(k) not in {3, 4}:
        raise ValueError(f"key must be rank 3 or 4, got {k}")
    n2, key_dim = k[-2], k[-1]
    if dim != key_dim:
        raise ValueError(f"query/key head dimensions differ: {dim} vs {key_dim}")
    if n2 <= 0 or n1 % n2:
        raise ValueError(f"query heads {n1} must be divisible by key heads {n2}")

    if lk == "BSND":
        if len(k) != 4 or k[0] != batch:
            raise ValueError(f"BSND key must be [B,S2,N2,D] with B={batch}, got {k}")
        s2 = k[1]
    elif lk == "PA_BSND":
        if len(k) != 4 or not block_table_shape or len(block_table_shape) != 2:
            raise ValueError("PA_BSND requires rank-4 key and rank-2 block_table")
        if block_table_shape[0] != batch:
            raise ValueError("PA_BSND block_table batch does not match query")
        page_size = k[1]
        s2 = block_table_shape[1] * page_size
    else:
        if len(k) != 3:
            raise ValueError(f"TND key must be rank 3, got {k}")
        s2 = math.ceil(k[0] / max(batch, 1))

    return batch, s1, n1, n2, dim, s2

@_reg("npu_lightning_indexer")
def expand_npu_lightning_indexer(node, inputs, output, dtype_expr, shape_expr):
    q = input_shape(node, 0)
    k = input_shape(node, 1)
    w = input_shape(node, 2)
    od = output_dtype(node, 0, fallback=DType.INT32)
    gdt = input_dtype(node, 0, fallback=dtype_expr)
    if q is None or k is None or w is None or len(inputs) < 3:
        raise ValueError("npu_lightning_indexer requires known q/k/weights shapes")
    if tuple(w) != tuple(q[:-1]):
        raise ValueError(
            f"npu_lightning_indexer weights shape {w} must equal query without D {q[:-1]}"
        )
    kdt = input_dtype(node, 1)
    wdt = input_dtype(node, 2)
    if kdt is not None and kdt != gdt:
        raise ValueError(f"npu_lightning_indexer query/key dtypes differ: {gdt} vs {kdt}")
    if wdt is not None and wdt != gdt:
        raise ValueError(f"npu_lightning_indexer query/weights dtypes differ: {gdt} vs {wdt}")

    layout_query = _lightning_scalar_arg(node, "layout_query", "BSND")
    layout_key = _lightning_scalar_arg(node, "layout_key", "BSND")
    sparse_count = int(_lightning_scalar_arg(node, "sparse_count", 2048))
    sparse_mode = int(_lightning_scalar_arg(node, "sparse_mode", 3))
    return_value = bool(_lightning_scalar_arg(node, "return_value", False))
    if sparse_count <= 0:
        raise ValueError(f"npu_lightning_indexer sparse_count must be positive, got {sparse_count}")
    if sparse_mode not in {0, 3}:
        raise ValueError(f"npu_lightning_indexer sparse_mode must be 0 or 3, got {sparse_mode}")

    roles = _lightning_tensor_roles(node, inputs)
    block_shape = None
    if roles["block_table"] is not None:
        block_idx = inputs.index(roles["block_table"])
        block_shape = input_shape(node, block_idx)
    batch, s1, n1, n2, dim, s2 = _lightning_geometry(
        node, q, k, layout_query, layout_key, block_shape
    )
    group = n1 // n2
    query_rows = math.prod(q[:-1])
    score_rows = query_rows // group
    raw_shape = [query_rows, s2]
    grouped_shape = [score_rows, group, s2]
    score_shape = [score_rows, s2]

    captured_output = output_shape(node, 0, fallback=shape_expr)
    expected_output = (
        [batch, q[1], n2, sparse_count]
        if str(layout_query).upper() == "BSND"
        else [q[0], n2, sparse_count]
    )
    if captured_output is not None and list(captured_output) != expected_output:
        raise ValueError(
            f"npu_lightning_indexer output shape {tuple(captured_output)} does not match "
            f"public contract {tuple(expected_output)}"
        )

    q2 = f"{output}_li_q"
    k2 = f"{output}_li_k"
    key_src = inputs[1]
    ops = []
    if str(layout_key).upper() == "PA_BSND":
        logical_key = f"{output}_li_paged_key"
        ops.append((
            TileOpCode.GATHER,
            logical_key,
            [inputs[1], roles["block_table"]],
            {"_output_shape": [batch, n2, s2, dim], "_output_dtype": gdt,
             "layout": "PA_BSND", "page_size": k[1]},
            MemLoc.GM,
        ))
        key_src = logical_key

    # Preserve the independent (batch, KV-head) GEMM groups in the operand
    # shapes.  The flattened output has M=B*S1*N1 and N=S2, so batch is never
    # multiplied into the candidate sequence dimension.
    q_group_shape = [batch * n2, max(1, query_rows // (batch * n2)), dim]
    k_group_shape = [batch * n2, dim, s2]
    raw = f"{output}_li_qk"
    relu = f"{output}_li_relu"
    weights_fp32 = f"{output}_li_weights_fp32"
    weights_2d = f"{output}_li_weights_2d"
    weights_bc = f"{output}_li_weights_bc"
    weighted = f"{output}_li_weighted"
    grouped = f"{output}_li_grouped"
    reduced = f"{output}_li_score"
    ops.extend([
        _reshape(q2, inputs[0], q_group_shape, gdt),
        _reshape(k2, key_src, k_group_shape, gdt),
        _gemm(raw, q2, k2, query_rows, s2, DType.FP32),
        (TileOpCode.RELU, relu, [raw],
         {"_output_shape": raw_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
        (TileOpCode.CAST, weights_fp32, [inputs[2]],
         {"_output_shape": [query_rows], "_output_dtype": DType.FP32}, MemLoc.GM),
        _reshape(weights_2d, weights_fp32, [query_rows, 1], DType.FP32),
        (TileOpCode.BROADCAST, weights_bc, [weights_2d],
         {"broadcast_shape": raw_shape, "_output_shape": raw_shape,
          "_output_dtype": DType.FP32}, MemLoc.GM),
        (TileOpCode.MUL, weighted, [relu, weights_bc],
         {"_output_shape": raw_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
        _reshape(grouped, weighted, grouped_shape, DType.FP32),
        (TileOpCode.REDUCE_SUM, reduced, [grouped],
         {"reduce_axis": 1, "independent_reductions": True,
          "_output_shape": score_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
    ])

    # sparse_mode=3 applies the public right-down causal mask before ranking.
    # SELECT is an abstract masked-fill(-inf) vector pass; the precise triangular
    # predicate is carried in attrs because TileSim evaluates cost, not values.
    rank_input = reduced
    if sparse_mode == 3:
        rank_input = f"{output}_li_causal"
        ops.append((
            TileOpCode.SELECT,
            rank_input,
            [reduced],
            {"mask_type": "right_down_causal", "masked_value": "-inf",
             "_output_shape": score_shape, "_output_dtype": DType.FP32},
            MemLoc.GM,
        ))
    ops.append(
        (TileOpCode.TOPK, output, [rank_input],
         {"dim": -1, "k": sparse_count, "largest": True, "sorted": True,
          "sparse_mode": sparse_mode, "causal_right_down": sparse_mode == 3,
          "_output_shape": expected_output, "_output_dtype": od}, MemLoc.GM)
    )

    # TOPK selects indices; when the kernel is requested to return scores as
    # well, model the corresponding gather/materialization into the second
    # custom-op output.  The golden forces this true for non-PA layouts.
    node_outputs = list(getattr(node, "outputs", []) or [])
    if return_value and len(node_outputs) > 1:
        value_dtype = output_dtype(node, 1, fallback=gdt)
        ops.append((
            TileOpCode.GATHER,
            node_outputs[1],
            [rank_input, output],
            {"axis": -1, "_output_shape": expected_output, "_output_dtype": value_dtype},
            MemLoc.GM,
        ))
    return ops


# ── attention 类（fusion / sparse）复用 fused_infer_attention 的几何推导 ──
try:
    from .fused_infer_attention import expand_fia as _expand_fia
    _reg("npu_fusion_attention")(_expand_fia)
    _reg("npu_sparse_flash_attention")(_expand_fia)
except Exception:
    pass


# ── npu_grouped_matmul_swiglu_quant_v2 -> GEMM + SwiGLU + quant ──
# npu_grouped_matmul_swiglu_quant_v2(x[M,K], weight[K,N], weight_scale, x_scale, group_list,
#   ..., quant_dtype=0(int8)) -> (output[int8 M,N], output_scale[float M])

@_reg("npu_grouped_matmul_swiglu_quant_v2")
def expand_npu_gmm_sqv2(node, inputs, output, dtype_expr, shape_expr):
    x = input_shape(node, 0)
    w = input_shape(node, 1)
    od = output_dtype(node, 0, fallback=dtype_expr)
    if x is None or w is None:
        return [_gemm(output, inputs[0], inputs[1], (x or (1, 1))[0], (w or (1, 1))[-1], od)]
    M, N = _gemm_dims(x, w)
    g = f"{output}_gv_g"
    e = f"{output}_gv_e"
    sig = f"{output}_gv_sig"
    sw = f"{output}_gv_sw"
    ops = [
        _gemm(g, inputs[0], inputs[1], M, N, DType.FP16),
        (TileOpCode.EXP, e, [g], {"_output_shape": [M, N], "_output_dtype": DType.FP16}, MemLoc.GM),
        (TileOpCode.ADDS, sig, [e], {"scalar": 1, "_output_shape": [M, N], "_output_dtype": DType.FP16}, MemLoc.GM),
        (TileOpCode.DIV, sw, [e, sig], {"_output_shape": [M, N], "_output_dtype": DType.FP16}, MemLoc.GM),
        (TileOpCode.MUL, f"{output}_gv_act", [g, sw], {"_output_shape": [M, N], "_output_dtype": DType.FP16}, MemLoc.GM),
        (TileOpCode.CAST, output, [f"{output}_gv_act"], {"_output_shape": [M, N], "_output_dtype": DType.INT8}, MemLoc.GM),
    ]
    return ops


# ── npu_format_cast -> layout 重排（~0 计算） ──
# npu_format_cast(t, acl_format) -> 同 shape 重排（如 NCHW<->FRACTAL_NZ）。

@_reg("npu_format_cast")
def expand_npu_format_cast(node, inputs, output, dtype_expr, shape_expr):
    s = input_shape(node, 0) or output_shape(node, 0, fallback=shape_expr)
    od = output_dtype(node, 0, fallback=dtype_expr)
    if s is None:
        return [(TileOpCode.VIEW, output, [inputs[0]], {"_output_dtype": od}, MemLoc.GM)]
    return [(TileOpCode.VIEW, output, [inputs[0]], {"_output_shape": list(s), "_output_dtype": od}, MemLoc.GM)]
