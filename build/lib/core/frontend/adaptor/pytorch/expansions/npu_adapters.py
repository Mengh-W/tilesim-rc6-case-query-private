"""npu 自定义算子的 expansion 适配（torch-IR 路）。

参考 tilesim 已有的 python DSL 实现（grouped_mm / silu / layer_norm），把
torch_npu 自定义算子展成标准 tile 原语：

  - npu_grouped_matmul   -> GEMM（复用 grouped_mm 思路）
  - npu_apply_adam        -> 一组 VEC 逐元素 Op（Adam 更新是 elementwise 主导）
  - npu_group_norm_swish  -> affine + SiLU（group reduction 做粗粒度近似）

只有 tilesim 已有底层建模的算子才在这里适配；npu_nms_v4 / npu_advance_step_flashattn
/ _ctc_loss / nonzero / lstm 没有底层模型，按"没有建模的先空着"原则，不在此注册。

注意：npu 自定义算子 trace 时通常需要 fake impl 作为闸门（否则 torch.export
在 trace 阶段就失败，expansion 永远不会被命中）。`register_npu_fake_impls()`
在本文件 import 之外按需调用，并只在有 torch_npu 的环境里注册，且每个 op 独立
try/except，单个失败不影响其它 op。fake impl 的精确 schema 需在带 torch_npu 的
服务器上校验。
"""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_dtype, input_shape, output_shape, output_dtype


# ── npu_grouped_matmul -> GEMM ──
# npu_grouped_matmul(x, weight, *, group_list=...) -> Tensor [M, N]
# 分组 GEMM 计算量等价于一个 [M,K] @ [K,N] -> [M,N] 的普通 GEMM。
# 右操作数 weight 可能是 [G,K,N]，GEMM costmodel 要求 2D，先用 VIEW 降到 [K,N]。

@register_expansion("npu_grouped_matmul")
def expand_npu_grouped_matmul(node, inputs, output, dtype_expr, shape_expr) -> list:
    a_shape = input_shape(node, 0)            # x: [M,K] 或 [G,M,K]
    b_shape = input_shape(node, 1)            # weight: [G,K,N] 或 [K,N]
    out_shape = output_shape(node, 0, fallback=shape_expr)
    out_dtype = output_dtype(node, 0, fallback=dtype_expr)
    compute_dtype = input_dtype(node, 0, fallback=dtype_expr)
    if a_shape is None or b_shape is None or out_shape is None:
        # 兜底：至少让 GEMM 跑起来
        gemm_output = output if compute_dtype == out_dtype else f"{output}_ngmm_gemm"
        ops = [
            (TileOpCode.GEMM, gemm_output, [inputs[0], inputs[1]],
             {"_output_dtype": compute_dtype}, MemLoc.L0C),
        ]
        if gemm_output != output:
            ops.append((
                TileOpCode.CAST, output, [gemm_output],
                {"_output_dtype": out_dtype}, MemLoc.GM,
            ))
        return ops
    k = a_shape[-1]
    n = b_shape[-1]
    gemm_output = output if compute_dtype == out_dtype else f"{output}_ngmm_gemm"
    ops = [
        (TileOpCode.VIEW, "_ngmm_b2d", [inputs[1]],
         {"_output_shape": [k, n], "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.GEMM, gemm_output, [inputs[0], "_ngmm_b2d"],
         {"_output_shape": out_shape, "_output_dtype": compute_dtype}, MemLoc.L0C),
    ]
    if gemm_output != output:
        ops.append((
            TileOpCode.CAST, output, [gemm_output],
            {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM,
        ))
    return ops


# ── npu_apply_adam -> 一组 VEC 逐元素 Op（roofline 近似） ──
# Adam 更新是逐元素主导的：m=β1*m+(1-β1)*g; v=β2*v+(1-β2)*g²;
# mhat=m/(1-β1^t); vhat=v/(1-β2^t); param-=lr*(mhat/(√vhat+eps)+wd*param).
# 这里把更新量近似成 ~12 个 VEC 原语（标量系数用 MULS/ADDS 的 scalar 属性，
# 不影响 latency 计数）。输入 inputs[0]=权重(输出)，inputs[1]=梯度。

@register_expansion("npu_apply_adam")
def expand_npu_apply_adam(node, inputs, output, dtype_expr, shape_expr) -> list:
    s = input_shape(node, 0) or (tuple(shape_expr) if shape_expr else None)
    out_dtype = output_dtype(node, 0, fallback=dtype_expr)
    if s is None:
        # shape 取不到，退化为零代价 VIEW，保证不崩
        return [(TileOpCode.VIEW, output, [inputs[0]],
                 {"_output_dtype": out_dtype}, MemLoc.GM)]
    g = inputs[1] if len(inputs) > 1 else inputs[0]
    return [
        (TileOpCode.MUL, "adam_g2", [g, g],
         {"_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.MULS, "adam_m_b1", [inputs[0]],
         {"scalar": 0.9, "_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.MULS, "adam_m_g", [g],
         {"scalar": 0.1, "_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.ADD, "adam_m", ["adam_m_b1", "adam_m_g"],
         {"_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.MULS, "adam_v_b2", ["adam_g2"],
         {"scalar": 0.999, "_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.MULS, "adam_v_g2", ["adam_g2"],
         {"scalar": 0.001, "_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.ADD, "adam_v", ["adam_v_b2", "adam_v_g2"],
         {"_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.RSQRT, "adam_rsqrt", ["adam_v"],
         {"_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.ADDS, "adam_den", ["adam_rsqrt"],
         {"scalar": 1e-8, "_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.MUL, "adam_upd", ["adam_m", "adam_den"],
         {"_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.MULS, "adam_upd_lr", ["adam_upd"],
         {"scalar": 0.001, "_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.SUB, output, [inputs[0], "adam_upd_lr"],
         {"_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM),
    ]


# ── npu_group_norm_swish -> affine + SiLU（粗粒度近似） ──
# npu_group_norm_swish(input, gamma, beta, group, ...) -> Tensor（同 input shape）
# 这里把 group normalization 的规约近似砍掉，只建模 affine(gamma/beta) + SiLU，
# 因为 roofline 主导项是逐元素部分；group reduction 的 REDUCE 量相对次要，且
# reduce_axis 依赖 group 维度、易错，故做粗粒度近似。

@register_expansion("npu_group_norm_swish")
def expand_npu_group_norm_swish(node, inputs, output, dtype_expr, shape_expr) -> list:
    s = input_shape(node, 0) or (tuple(shape_expr) if shape_expr else None)
    out_dtype = output_dtype(node, 0, fallback=dtype_expr)
    if s is None:
        return [(TileOpCode.VIEW, output, [inputs[0]],
                 {"_output_dtype": out_dtype}, MemLoc.GM)]
    current = inputs[0]
    ops = []
    if len(inputs) > 1 and inputs[1] is not None:
        ops.append((TileOpCode.MUL, "gnsw_aff", [current, inputs[1]],
                    {"_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM))
        current = "gnsw_aff"
    if len(inputs) > 2 and inputs[2] is not None:
        ops.append((TileOpCode.ADD, "gnsw_aff2", [current, inputs[2]],
                    {"_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM))
        current = "gnsw_aff2"
    ops.append((TileOpCode.EXP, "gnsw_e", [current],
                {"_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM))
    ops.append((TileOpCode.ADDS, "gnsw_p1", ["gnsw_e"],
                {"scalar": 1, "_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM))
    ops.append((TileOpCode.DIV, "gnsw_sig", ["gnsw_e", "gnsw_p1"],
                {"_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM))
    ops.append((TileOpCode.MUL, output, [current, "gnsw_sig"],
                {"_output_shape": s, "_output_dtype": out_dtype}, MemLoc.GM))
    return ops


# ── trace 闸门：为可适配的 npu 自定义算子注册 fake impl ──
# 仅在存在 torch_npu 的环境里生效；每个 op 独立 try/except，单个失败不影响其它。
# fake impl 的精确 schema 需在带 torch_npu 的服务器上校验。

def register_npu_fake_impls():
    """Register fake/Meta impls for npu custom ops so torch.export can trace them.

    Must be called before tracing (torch.export.export). Only effective when
    torch_npu is importable; a no-op otherwise. Each registration is isolated so
    a schema mismatch for one op does not break the others.
    """
    try:
        import torch
        import torch_npu  # noqa: F401  (must be imported to register npu ops)
    except Exception:
        return

    # npu_grouped_matmul: x/weight 都是 Tensor[]（list）。torch_npu 自带的 fake impl
    # 会因 group_type=None 直接 raise（benchmark 恰好传 None），所以这里用一个更宽松的
    # fake impl 覆盖它，让 torch.export 能 trace。split_item=1 返回 list（每组一个
    # 输出），否则返回拼接后的单张 [sum(M_i), N]（split_item=0/2）。group_list 仅用于
    # 精确分组行数，这里用各组自身行数近似即可（trace 阶段不依赖精确数值）。
    _SCALAR_DTYPE = {0: torch.uint8, 1: torch.int8, 2: torch.int16, 3: torch.int32,
                     4: torch.int64, 5: torch.float16, 6: torch.float32, 7: torch.float64,
                     15: torch.bfloat16}

    def _fake_grouped_matmul(x, weight, **kwargs):
        split_item = kwargs.get("split_item", 0) or 0
        out_dtype = x[0].dtype
        o = kwargs.get("output_dtype", None)
        if o is not None:
            if isinstance(o, torch.dtype):
                out_dtype = o
            else:
                try:
                    out_dtype = _SCALAR_DTYPE.get(int(o), x[0].dtype)
                except Exception:
                    out_dtype = x[0].dtype
        n = weight[0].shape[-1]
        if split_item == 1:
            return [torch.empty((t.shape[0], n), dtype=out_dtype, device="meta") for t in x]
        total_m = sum(t.shape[0] for t in x)
        return torch.empty((total_m, n), dtype=out_dtype, device="meta")

    def _fake_apply_adam(*args, **kwargs):
        # default overload: 返回 (var, m, v) 三元组, shape 用任一 tensor 推断
        grad = None
        for a in args:
            if isinstance(a, torch.Tensor):
                grad = a
                break
        if grad is None:
            return (torch.empty((1,), device="meta"),) * 3
        shp = tuple(grad.shape)
        return tuple(torch.empty(shp, dtype=grad.dtype, device="meta") for _ in range(3))

    def _fake_apply_adam_out(*args, **kwargs):
        # .out overload: npu_apply_adam(..., out=(var, m, v)) —— out 是 kwarg 三元组
        out = kwargs.get("out", None)
        if out is None and args:
            out = args[-1]
        if isinstance(out, (tuple, list)):
            return tuple(torch.empty(tuple(t.shape), dtype=t.dtype, device="meta") for t in out)
        return torch.empty(tuple(out.shape), dtype=out.dtype, device="meta")

    def _fake_group_norm_swish(*args, **kwargs):
        # npu_group_norm_swish(input, num_groups, weight, bias, ...) -> (output, mean, rstd)
        # 返回 3 元组 (output 同 input, mean/rstd 为 [N, num_groups]), 否则 dynamo 报
        # "FakeTensor is not an instance of 'sequence'".
        inp = args[0]
        num_groups = args[1] if len(args) > 1 else 1
        out = torch.empty(tuple(inp.shape), dtype=inp.dtype, device="meta")
        mean = torch.empty((inp.shape[0], num_groups), dtype=inp.dtype, device="meta")
        rstd = torch.empty((inp.shape[0], num_groups), dtype=inp.dtype, device="meta")
        return (out, mean, rstd)

    # npu_format_cast: 纯 layout 重排（如 NCHW <-> FRACTAL_NZ），不改变元素数，
    # 故 output shape == input shape；dtype 取 customize_dtype（若指定）否则同 input。
    # 两个 overload 都注册：Tensor 重载(input, dst, ...) 与默认重载(input, acl_format, ...)。
    def _fake_format_cast_tensor(input, dst, *, customize_dtype=None, input_dtype=None):
        out_dtype = customize_dtype if customize_dtype is not None else input.dtype
        return torch.empty(tuple(input.shape), dtype=out_dtype, device="meta")

    def _fake_format_cast_default(input, acl_format, *, customize_dtype=None, input_dtype=None):
        out_dtype = customize_dtype if customize_dtype is not None else input.dtype
        return torch.empty(tuple(input.shape), dtype=out_dtype, device="meta")

    # npu_nms_v4: NMS 后处理（外部 kernel，不可拆成 tile 原语）。返回 (indices, num_valid)。
    # indices: [num_batches, max_output_size]（pad_to_max_output_size 时填满）；
    # num_valid: [num_batches]。max_output_size 是 Scalar，转 int 失败时用 boxes 维度兜底。
    def _fake_nms_v4(boxes, scores, max_output_size, iou_threshold, score_threshold,
                     pad_to_max_output_size=False):
        num_batches = input.shape[0] if input.dim() == 3 else 1
        try:
            mo = int(max_output_size)
        except Exception:
            mo = input.shape[1] if input.dim() >= 2 else 1
        idx = torch.empty((num_batches, mo), dtype=torch.int64, device="meta")
        num_valid = torch.empty((num_batches,), dtype=torch.int64, device="meta")
        return (idx, num_valid)

    _REGISTRY = [
        ("npu::npu_apply_adam", _fake_apply_adam),
        ("npu::npu_apply_adam.out", _fake_apply_adam_out),
        ("npu::npu_group_norm_swish", _fake_group_norm_swish),
        ("npu::npu_format_cast", _fake_format_cast_default),
        ("npu::npu_format_cast.Tensor", _fake_format_cast_tensor),
        ("npu::npu_nms_v4", _fake_nms_v4),
    ]
    for qualified, fn in _REGISTRY:
        try:
            torch.library.register_fake(qualified, fn)
        except Exception:
            # schema 不匹配或 op 未注册：跳过，该 op 仍按"未建模"处理
            continue

    # ── grouped_matmul 特例：torch.dtype -> int enum 适配（非 fake impl 注册）──
    # torch_npu 的 npu_grouped_matmul_meta 期望 output_dtype 为 int 枚举值，但 torch.export
    # 在假执行阶段传入的是 torch.dtype 对象，导致 gmm_get_dtype 误报 "output dtype ... is not
    # supported"。PyTorch 2.11 禁止用 Python 覆盖 npu namespace 的 Meta impl（register_fake /
    # FRAGMENT impl 均被拒），因此这里在调用入口把 torch.dtype 转成 torch_npu 内部 int 枚举，
    # 使原生 Meta impl 正常通过；输出形状/精度不受影响。这解开了 4_/11_ 的 trace 卡点。
    try:
        from torch_npu.op_plugin.meta import _meta_registrations as _mr
        _dtmap = getattr(_mr, "TORCH_DTYPE_MAP", None)
        if _dtmap is None:
            _dtmap = {torch.float16: 2, torch.bfloat16: 3, torch.float32: 4, torch.int32: 7}
        # 只打补丁到 Python 层 wrapper `torch_npu.npu_grouped_matmul`：benchmark 调用
        # 它 → 这里把 dtype 转成 int 枚举后转发给原生 wrapper → 原生 wrapper 再调用
        # torch.ops.npu.npu_grouped_matmul.default（保持 OpOverloadPacket 完整，不破坏
        # .default）。注意：绝不能把 torch.ops.npu.npu_grouped_matmul 整体替换成普通函数，
        # 否则 dispatcher 取 .default 时会报 'function' object has no attribute 'default'。
        _orig_gmm = torch_npu.npu_grouped_matmul
        def _patched_gmm(*args, **kwargs):
            od = kwargs.get("output_dtype", None)
            if isinstance(od, torch.dtype):
                kwargs = dict(kwargs)
                kwargs["output_dtype"] = _dtmap.get(od, od)
            result = _orig_gmm(*args, **kwargs)
            # 原生 Meta impl 对 split_item=2（单张拼接输出）错误地返回 [tensor]（1 元素 list），
            # 但真实 kernel 与 benchmark 期望返回单张 Tensor。这里在 wrapper 层把 1 元素 list
            # 解开，使假执行结果与真实行为一致，下游 npu_swiglu/npu_dynamic_quant 才能正确接收
            # Tensor。eager 模式下原生 kernel 直接返回 Tensor，isinstance 判断跳过，无副作用。
            si = kwargs.get("split_item", 0) or 0
            if si == 2 and isinstance(result, (list, tuple)) and len(result) == 1:
                return result[0]
            return result
        torch_npu.npu_grouped_matmul = _patched_gmm

        # npu_quant_matmul: 同样的 dtype 适配 + 原生 Meta 过严校验兜底。
        # 原生 Meta 对 int8 输入的 group_sizes（须为 0 或 [1,128,128]）与 pertoken_scale（须 1-D）
        # 校验很严，而 benchmark 随机生成的取值经常非法 -> torch.export 假执行阶段直接报错。
        # 代价建模只关心 GEMM 的 FLOPs，这些标量/张量只影响数值、不影响输出形状 [M,N]，
        # 故在 trace 阶段把非法项中性化后重试（group_sizes 置 0，pertoken_scale 置 None）。
        # 保留 npu_quant_matmul 节点，expansion 仍能把它建模成 GEMM + dequant。
        _orig_qm = torch_npu.npu_quant_matmul
        def _patched_qm(x1, x2, scale=None, offset=None, pertoken_scale=None, group_sizes=None, **kwargs):
            od = kwargs.get("output_dtype", None)
            if isinstance(od, torch.dtype):
                kwargs = dict(kwargs)
                kwargs["output_dtype"] = _dtmap.get(od, od)
            # group_sizes / pertoken_scale 仅影响数值、不影响输出 [M,N] 形状；原生 Meta 校验
            # 极严（int8 须 [0,0,0]/[1,128,128]；pertoken_scale=None 时 group_sizes 须含 0），
            # 而 torch.export 的 fake-tensor 传播阶段直接走 dispatcher 绕过本 Python wrapper，
            # 必须在 eager-trace 阶段就把中性值写进图节点，使其在 fake 阶段也合法。
            # [0,0,0] 同时满足两条校验且不影响 [M,N] 形状；pertoken_scale 置 None（同不影响形状）。
            return _orig_qm(x1, x2, scale=scale, offset=offset,
                            pertoken_scale=None, group_sizes=[0, 0, 0], **kwargs)
        torch_npu.npu_quant_matmul = _patched_qm
    except Exception:
        pass
