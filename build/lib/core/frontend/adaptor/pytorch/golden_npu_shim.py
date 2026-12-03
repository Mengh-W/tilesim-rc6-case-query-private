"""Local torch_npu shim for running golden workloads without the NPU runtime.

Two patches are applied:

1. ``torch.Tensor.npu`` is aliased to identity when torch_npu is absent, so
   golden ``get_input_groups()`` can materialize inputs on a plain machine.
2. A minimal ``torch_npu`` module is injected into ``sys.modules`` providing the
   API surface used by the level3/level4 torch_npu goldens. Each API is backed
   by a ``torch.library`` custom op with both a Fake/Meta impl (for
   ``torch.export``) and a CompositeExplicitAutograd impl (for concrete
   tracing), returning shape/dtype-plausible tensors. No numerical values are
   produced or compared; only the op graph and shapes feed the cost model.

Call ``apply_npu_patch(torch)`` once, before loading any golden module that may
``import torch_npu``.
"""

from __future__ import annotations

import sys
import types


def _define(torch, qualname: str, schema: str, fn):
    try:
        torch.library.define(qualname, schema)
    except Exception:
        pass
    try:
        torch.library.register_fake(qualname, fn)
    except Exception:
        pass
    try:
        torch.library.impl(qualname, "CompositeExplicitAutograd", fn)
    except Exception:
        pass


_APPLIED = False


def apply_npu_patch(torch):
    """Patch Tensor.npu and inject the torch_npu shim. Safe to call once.

    场景适配：
    - 本机/无 torch_npu（Mac、Windows 无 NPU）：注入完整 shim；
    - 远端有真实 torch_npu（NPU 服务器）：不 shim，直接走真实 NPU。
    判断依据是 torch_npu 是否可导入（find_spec），而不是是否已 import。
    """
    global _APPLIED
    if _APPLIED:
        return
    try:
        import importlib.util
        if importlib.util.find_spec("torch_npu") is not None:
            _APPLIED = True
            return
    except Exception:
        pass

    if not hasattr(torch.Tensor, "npu"):
        torch.Tensor.npu = lambda self, *a, **k: self

    # ── custom ops + fake/composite impls ──
    def _ffn(x, w1, w2, activation):
        return torch.empty_like(x)

    _define(
        torch,
        "npu::npu_ffn",
        "(Tensor x, Tensor w1, Tensor w2, str activation) -> Tensor",
        _ffn,
    )

    def _grouped_matmul(x, weight, split_item, output_dtype=None):
        n = weight[0].shape[-1]
        dtype = output_dtype if output_dtype is not None else x[0].dtype
        return [torch.empty((t.shape[0], n), dtype=dtype, device=t.device) for t in x]

    _define(
        torch,
        "npu::npu_grouped_matmul",
        "(Tensor[] x, Tensor[] weight, int split_item, "
        "ScalarType? output_dtype=None) -> Tensor[]",
        _grouped_matmul,
    )

    def _swiglu(x, dim):
        return torch.empty(x.shape[:-1] + (x.shape[-1] // 2,), dtype=x.dtype, device=x.device)

    _define(
        torch,
        "npu::npu_swiglu",
        "(Tensor x, int dim) -> Tensor",
        _swiglu,
    )

    def _dynamic_quant(x, dst_type):
        # The currently supported dst_type=0 path is per-token INT8 dynamic
        # quantization.  Its reduction math runs in x.dtype, but the first
        # public output is INT8.
        q = torch.empty_like(x, dtype=torch.int8)
        scale = torch.empty((x.shape[0],), dtype=torch.float32, device=x.device)
        return (q, scale)

    _define(
        torch,
        "npu::npu_dynamic_quant",
        "(Tensor x, int dst_type) -> (Tensor, Tensor)",
        _dynamic_quant,
    )

    def _lightning_indexer(
        q,
        k,
        w,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table,
        sparse_count,
        sparse_mode,
        pre_tokens,
        next_tokens,
        layout_query,
        layout_key,
        return_value,
    ):
        # Public output contract:
        #   BSND -> [B, S1, N2, sparse_count]
        #   TND  -> [T1, N2, sparse_count]
        # N2 always comes from key (BSND / PA_BSND rank-4, TND rank-3).
        n2 = k.shape[-2]
        if str(layout_query).upper() == "BSND":
            out_shape = (q.shape[0], q.shape[1], n2, int(sparse_count))
        else:
            out_shape = (q.shape[0], n2, int(sparse_count))
        idx = torch.empty(out_shape, dtype=torch.int32, device=q.device)
        # The real value output has the query/key floating dtype.  Keeping that
        # dtype in the shim makes a subsequent golden-side cast visible to FX.
        val = torch.empty(out_shape, dtype=q.dtype, device=q.device)
        return (idx, val)

    _define(
        torch,
        "npu::npu_lightning_indexer",
        "(Tensor q, Tensor k, Tensor w, Tensor? actual_seq_lengths_query, "
        "Tensor? actual_seq_lengths_key, Tensor? block_table, int sparse_count, "
        "int sparse_mode, int pre_tokens, int next_tokens, str layout_query, "
        "str layout_key, bool return_value) -> (Tensor, Tensor)",
        _lightning_indexer,
    )

    def _quant_matmul(x1, x2, scale):
        return torch.empty((x1.shape[0], x2.shape[-1]), dtype=x1.dtype, device=x1.device)

    _define(
        torch,
        "npu::npu_quant_matmul",
        "(Tensor x1, Tensor x2, Tensor scale) -> Tensor",
        _quant_matmul,
    )

    def _weight_quant_batchmatmul(x, w, aq_scale):
        return torch.empty((x.shape[0], w.shape[-1]), dtype=x.dtype, device=x.device)

    _define(
        torch,
        "npu::npu_weight_quant_batchmatmul",
        "(Tensor x, Tensor w, Tensor aq_scale) -> Tensor",
        _weight_quant_batchmatmul,
    )

    def _gmsqv2(x, weight, weight_scale, x_scale, group_list):
        n = weight[0].shape[-1]
        out = torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)
        scale = torch.empty((x.shape[0],), dtype=torch.float32, device=x.device)
        return (out, scale)

    _define(
        torch,
        "npu::npu_grouped_matmul_swiglu_quant_v2",
        "(Tensor x, Tensor[] weight, Tensor[] weight_scale, Tensor x_scale, Tensor group_list) -> (Tensor, Tensor)",
        _gmsqv2,
    )

    def _fusion_attention(q, k, v, head_num, layout):
        y = torch.empty_like(q)
        if q.dim() == 3:
            aux = torch.empty(
                (q.shape[0], int(head_num), q.shape[1]), dtype=torch.float32, device=q.device
            )
        else:
            aux = torch.empty_like(q)
        return (y, torch.empty_like(aux), torch.empty_like(aux), torch.empty_like(aux))

    _define(
        torch,
        "npu::npu_fusion_attention",
        "(Tensor q, Tensor k, Tensor v, int head_num, str layout) -> (Tensor, Tensor, Tensor, Tensor)",
        _fusion_attention,
    )

    def _fia(q, k, v, num_heads, scale, layout):
        out = torch.empty_like(q)
        if q.dim() >= 2:
            lse = torch.empty(
                (q.shape[0], int(num_heads), q.shape[1]), dtype=torch.float32, device=q.device
            )
        else:
            lse = torch.empty((1,), dtype=torch.float32, device=q.device)
        return (out, lse)

    _define(
        torch,
        "npu::npu_fused_infer_attention_score",
        "(Tensor q, Tensor k, Tensor v, int num_heads, float scale, str layout) -> (Tensor, Tensor)",
        _fia,
    )

    def _format_cast(t, fmt):
        return torch.empty_like(t)

    _define(
        torch,
        "npu::npu_format_cast",
        "(Tensor t, int fmt) -> Tensor",
        _format_cast,
    )

    # ── torch_npu module surface ──
    tnpu = types.ModuleType("torch_npu")

    def npu_ffn(x, w1, w2, activation, **kwargs):
        return torch.ops.npu.npu_ffn(x, w1, w2, str(activation))

    def npu_grouped_matmul(x, weight, **kwargs):
        split_item = int(kwargs.get("split_item", 0) or 0)
        output_dtype = kwargs.get("output_dtype")
        return torch.ops.npu.npu_grouped_matmul(
            list(x), list(weight), split_item, output_dtype,
        )

    def npu_swiglu(x, **kwargs):
        return torch.ops.npu.npu_swiglu(x, int(kwargs.get("dim", -1)))

    def npu_dynamic_quant(x, **kwargs):
        dst = kwargs.get("dst_type", 0)
        if isinstance(dst, torch.dtype):
            dst = 0
        return torch.ops.npu.npu_dynamic_quant(x, int(dst))

    def npu_lightning_indexer(q, k, w, **kwargs):
        pre_tokens = kwargs.get("pre_tokens")
        next_tokens = kwargs.get("next_tokens")
        if pre_tokens is None:
            pre_tokens = (1 << 63) - 1
        if next_tokens is None:
            next_tokens = (1 << 63) - 1
        return torch.ops.npu.npu_lightning_indexer(
            q,
            k,
            w,
            kwargs.get("actual_seq_lengths_query"),
            kwargs.get("actual_seq_lengths_key"),
            kwargs.get("block_table"),
            int(kwargs.get("sparse_count", 2048)),
            int(kwargs.get("sparse_mode", 3)),
            int(pre_tokens),
            int(next_tokens),
            str(kwargs.get("layout_query", "BSND")),
            str(kwargs.get("layout_key", "BSND")),
            bool(kwargs.get("return_value", False)),
        )

    def npu_quant_matmul(x1, x2, scale, *args, **kwargs):
        return torch.ops.npu.npu_quant_matmul(x1, x2, scale)

    def npu_weight_quant_batchmatmul(x, w, aq_scale, *args, **kwargs):
        return torch.ops.npu.npu_weight_quant_batchmatmul(x, w, aq_scale)

    def npu_grouped_matmul_swiglu_quant_v2(x, weight, weight_scale, x_scale, group_list, **kwargs):
        return torch.ops.npu.npu_grouped_matmul_swiglu_quant_v2(
            x, list(weight), list(weight_scale), x_scale, group_list
        )

    def npu_fusion_attention(q, k, v, head_num, input_layout, **kwargs):
        return torch.ops.npu.npu_fusion_attention(q, k, v, int(head_num), str(input_layout))

    def npu_fused_infer_attention_score(q, k, v, **kwargs):
        return torch.ops.npu.npu_fused_infer_attention_score(
            q,
            k,
            v,
            int(kwargs.get("num_heads", 1)),
            float(kwargs.get("scale", 1.0)),
            str(kwargs.get("input_layout", "BSH")),
        )

    def npu_format_cast(t, fmt, **kwargs):
        return torch.ops.npu.npu_format_cast(t, int(fmt))

    def get_npu_format(t):
        return 29

    tnpu.npu_ffn = npu_ffn
    tnpu.npu_grouped_matmul = npu_grouped_matmul
    tnpu.npu_swiglu = npu_swiglu
    tnpu.npu_dynamic_quant = npu_dynamic_quant
    tnpu.npu_lightning_indexer = npu_lightning_indexer
    tnpu.npu_quant_matmul = npu_quant_matmul
    tnpu.npu_weight_quant_batchmatmul = npu_weight_quant_batchmatmul
    tnpu.npu_grouped_matmul_swiglu_quant_v2 = npu_grouped_matmul_swiglu_quant_v2
    tnpu.npu_fusion_attention = npu_fusion_attention
    tnpu.npu_fused_infer_attention_score = npu_fused_infer_attention_score
    tnpu.npu_format_cast = npu_format_cast
    tnpu.get_npu_format = get_npu_format
    # level3 卷积 golden 在模块顶层执行 torch_npu.npu.conv.allow_hf32 = False
    tnpu.npu = types.SimpleNamespace(conv=types.SimpleNamespace(allow_hf32=False))
    # level4 注意力 golden 在模块顶层执行 torch.npu.conv.allow_hf32 = False；
    # 11_GroupedMatmulSwigluQuantV2 执行 torch.npu.config.allow_internal_format = True。
    try:
        _torch_npu_cfg = torch.npu.config
    except AttributeError:
        torch.npu = types.SimpleNamespace(config=types.SimpleNamespace())
        _torch_npu_cfg = torch.npu.config
    if not hasattr(_torch_npu_cfg, "allow_internal_format"):
        _torch_npu_cfg.allow_internal_format = True
    if not hasattr(torch.npu, "conv"):
        torch.npu.conv = types.SimpleNamespace(allow_hf32=False)

    # level3 GroupedMatmul 调用 torch._grouped_mm（torch 2.5.1 不存在）。
    # 语义与 golden 的 forward_native 一致：A 为 (total_rows,K) 时按 offs 切组，
    # 逐组 A[start:end] @ B[i] 后 cat；A 为 (G,m,K) 时逐组直接 matmul。
    def _grouped_mm_impl(A, B, offs=None, **kwargs):
        if A.dim() == 3:
            outs = [A[i] @ B[i] for i in range(B.shape[0])]
            return torch.cat(outs, dim=0)
        start = 0
        outs = []
        if offs is None:
            offs = torch.arange(1, B.shape[0] + 1, device=A.device)
        for i in range(B.shape[0]):
            end = int(offs[i])
            outs.append(A[start:end] @ B[i])
            start = end
        return torch.cat(outs, dim=0)

    if not hasattr(torch, "_grouped_mm"):
        torch._grouped_mm = _grouped_mm_impl
    import torch.nn.functional as _f
    if not hasattr(_f, "grouped_mm"):
        _f.grouped_mm = _grouped_mm_impl

    sys.modules["torch_npu"] = tnpu
    _APPLIED = True
