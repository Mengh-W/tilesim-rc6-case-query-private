"""Narrow pre-export adapters for golden semantics erased by dense references."""

from __future__ import annotations

import inspect
import os

from core.frontend.adaptor.pytorch.sparse_attention_cost import (
    UNLIMITED_TOKENS,
    count_mixed_head_pairs,
    count_structured_pairs,
    make_attention_cost,
    normalize_attention_tensors,
)


def adapt_model_for_theoretical_trace(model_fn, sample_inputs):
    """Return ``(possibly_wrapped_model, report)`` for theoretical tracing."""
    model = _unwrap_inner(model_fn)
    if not hasattr(model, "forward"):
        return model_fn, None
    params = _forward_params(model)
    if len(sample_inputs) < 3 or len(sample_inputs) > len(params):
        return model_fn, None
    values = {
        param.name: sample_inputs[idx] if idx < len(sample_inputs) else param.default
        for idx, param in enumerate(params)
    }
    if _is_golden(model, "BlockSparseAttnFwd"):
        adapted = _adapt_block_sparse(params, values, len(sample_inputs), backward=False)
    elif _is_golden(model, "BlockSparseAttnBwd"):
        adapted = _adapt_block_sparse(params, values, len(sample_inputs), backward=True)
    elif _is_golden(model, "FusedInferAttentionScore"):
        adapted = _adapt_fia(params, values, len(sample_inputs))
    elif _is_golden(model, "FusionAttention"):
        adapted = _adapt_fusion(params, values, len(sample_inputs))
    else:
        adapted = None
    return adapted if adapted is not None else (model_fn, None)


def _adapt_block_sparse(params, values, n_inputs, *, backward):
    required = (
        "q", "k", "v", "cu_seqlens_q", "cu_seqlens_k",
        "head_mask_type", "streaming_info", "base_blockmask",
    )
    indices = _input_indices(params, n_inputs)
    if not all(name in indices and values.get(name) is not None for name in required):
        return None
    if backward and ("dout" not in indices or values.get("dout") is None):
        return None
    q, k, v = (values[name] for name in ("q", "k", "v"))
    try:
        total_q, heads, dim = map(int, q.shape)
        total_k, kv_heads, k_dim = map(int, k.shape)
        if tuple(k.shape) != tuple(v.shape) or dim != k_dim or heads % kv_heads:
            return None
        cu_q = [int(item) for item in values["cu_seqlens_q"].tolist()]
        cu_k = [int(item) for item in values["cu_seqlens_k"].tolist()]
        q_lengths = [end - begin for begin, end in zip(cu_q, cu_q[1:])]
        k_lengths = [end - begin for begin, end in zip(cu_k, cu_k[1:])]
        if sum(q_lengths) != total_q or sum(k_lengths) != total_k:
            return None
        head_types = values["head_mask_type"].tolist()
        stream = values["streaming_info"].tolist()
        blockmask = values["base_blockmask"].tolist()
        causal = bool(values.get("is_causal", False))
        exact = bool(values.get("exact_streaming", False))
        scale_value = values.get("softmax_scale")
        scale = float(scale_value) if scale_value is not None else dim ** -0.5
        total_pairs = count_mixed_head_pairs(
            q_lengths, k_lengths, head_types, stream, blockmask,
            causal=causal, exact_streaming=exact,
        )
    except (IndexError, TypeError, ValueError, ZeroDivisionError):
        return None

    geometry = (1, total_q, max(k_lengths, default=0), heads, dim, dim)
    config = make_attention_cost(
        geometry, total_head_pairs=total_pairs,
        active_head_rows=total_q * heads,
    )
    config.update(scale=scale)
    if backward:
        _ensure_sparse_attention_bwd_op()
        wrapper = _make_bwd_wrapper(indices, config)
        name = "block_sparse_attention_bwd"
    else:
        config.update(
            emit_aux=False, out_shape=tuple(int(item) for item in q.shape),
            aux_shape=(0,),
        )
        _ensure_sparse_attention_op()
        wrapper = _make_wrapper(indices, config, result_kind="block_fwd")
        name = "block_sparse_attention_fwd"
    dense_pairs = sum(
        heads * sq * sk for sq, sk in zip(q_lengths, k_lengths)
    )
    return wrapper, {
        "name": name,
        "reason": "replace dense reference work with aggregate sparse pairs",
        "valid_head_pairs": total_pairs,
        "dense_head_pairs": dense_pairs,
    }


def _adapt_fia(params, values, n_inputs):
    unsupported = (
        "actual_seq_lengths", "actual_seq_lengths_kv", "block_table",
        "query_padding_size", "kv_padding_size", "key_shared_prefix",
        "value_shared_prefix", "actual_shared_prefix_len", "query_rope",
        "key_rope", "dequant_scale1", "quant_scale1", "dequant_scale2",
        "quant_scale2", "quant_offset2", "antiquant_scale",
        "antiquant_offset", "key_antiquant_scale", "key_antiquant_offset",
        "value_antiquant_scale", "value_antiquant_offset",
    )
    if any(values.get(name) is not None for name in unsupported):
        return None
    try:
        heads = int(values.get("num_heads", 1))
        kv_heads = int(values.get("num_key_value_heads", 0))
        scale = float(values.get("scale", 1.0))
        pre = int(values.get("pre_tokens", UNLIMITED_TOKENS))
        nxt = int(values.get("next_tokens", UNLIMITED_TOKENS))
        mode = int(values.get("sparse_mode", 0))
        layout = str(values.get("input_layout", "BSH")).upper()
    except (TypeError, ValueError):
        return None
    finite_band = mode == 4 and (pre, nxt) != (
        UNLIMITED_TOKENS, UNLIMITED_TOKENS,
    ) and pre >= 0 and nxt >= 0
    if mode not in {2, 3} and not finite_band:
        return None
    if layout not in {"BSH", "BSND", "BNSD"}:
        return None
    indices = _input_indices(params, n_inputs)
    if not all(name in indices for name in ("query", "key", "value")):
        return None
    q, k, v = (values[name] for name in ("query", "key", "value"))
    geometry = normalize_attention_tensors(q, k, v, layout, heads, kv_heads)
    if geometry is None:
        return None
    batch, sq, _sk, _heads, _dq, value_dim = geometry
    pairs = count_structured_pairs(geometry[1], geometry[2], mode, pre, nxt)
    config = make_attention_cost(geometry, pairs_per_batch=pairs)
    if layout == "BSH":
        out_shape = (batch, sq, heads * value_dim)
    elif layout == "BSND":
        out_shape = (batch, sq, heads, value_dim)
    else:  # Historical CPU golden returns BSH for BNSD input.
        out_shape = (batch, sq, heads * value_dim)
    config.update(
        scale=scale, emit_aux=False, out_shape=out_shape,
        aux_shape=(batch, heads, sq),
    )
    _ensure_sparse_attention_op()
    wrapper = _make_wrapper(indices, config, result_kind="fia")
    return wrapper, {
        "name": "fused_infer_attention_score",
        "reason": "preserve structured sparse workload before export",
    }


def _adapt_fusion(params, values, n_inputs):
    # Optional masks/PSE/sink and varlen/prefix branches stay on the original
    # trace instead of being guessed by this narrow structured-sparse path.
    unsupported = (
        "pse", "padding_mask", "atten_mask", "prefix",
        "actual_seq_qlen", "actual_seq_kvlen", "sink",
    )
    if any(values.get(name) is not None for name in unsupported):
        return None
    try:
        heads = int(values.get("head_num", 1))
        scale = float(values.get("scale", 1.0))
        pre = int(values.get("pre_tockens", UNLIMITED_TOKENS))
        nxt = int(values.get("next_tockens", UNLIMITED_TOKENS))
        mode = int(values.get("sparse_mode", 0))
        layout = str(values.get("input_layout", "BSH")).upper()
    except (TypeError, ValueError):
        return None
    if heads <= 0 or mode not in {2, 3, 4}:
        return None
    if mode == 4 and (pre < 0 or nxt < 0):
        return None
    if layout not in {"BSH", "SBH", "BSND", "BNSD"}:
        return None
    indices = _input_indices(params, n_inputs)
    if not all(name in indices for name in ("query", "key", "value")):
        return None
    q, k, v = (values[name] for name in ("query", "key", "value"))
    geometry = normalize_attention_tensors(q, k, v, layout, heads)
    if geometry is None:
        return None
    batch, sq = geometry[0], geometry[1]
    pairs = count_structured_pairs(sq, geometry[2], mode, pre, nxt)
    config = make_attention_cost(geometry, pairs_per_batch=pairs)
    config.update(
        scale=scale, emit_aux=True, out_shape=tuple(int(dim) for dim in q.shape),
        aux_shape=(batch, heads, sq),
    )
    _ensure_sparse_attention_op()
    wrapper = _make_wrapper(indices, config, result_kind="fusion")
    return wrapper, {
        "name": "fusion_attention",
        "reason": "preserve structured sparse workload before export",
    }


def _ensure_sparse_attention_op():
    import torch

    def implementation(q, k, v, rows, width, qk_dim, value_dim,
                       qk_macs, pv_macs, scale, emit_aux, out_shape, aux_shape):
        del k, v, rows, width, qk_dim, value_dim, qk_macs, pv_macs, scale, emit_aux
        out = torch.empty(out_shape, dtype=q.dtype, device=q.device)
        mx = torch.empty(aux_shape, dtype=torch.float32, device=q.device)
        total = torch.empty(aux_shape, dtype=torch.float32, device=q.device)
        reserved = torch.empty((0,), dtype=q.dtype, device=q.device)
        return out, mx, total, reserved

    qualname = "tilesim::sparse_attention_semantic"
    schema = (
        "(Tensor q, Tensor k, Tensor v, int rows, int width, int qk_dim, "
        "int value_dim, int qk_macs, int pv_macs, float scale, bool emit_aux, "
        "int[] out_shape, int[] aux_shape) -> (Tensor, Tensor, Tensor, Tensor)"
    )
    try:
        torch.library.define(qualname, schema)
    except Exception:
        pass
    try:
        torch.library.register_fake(qualname, implementation)
    except Exception:
        pass
    try:
        torch.library.impl(qualname, "CompositeExplicitAutograd", implementation)
    except Exception:
        pass


def _ensure_sparse_attention_bwd_op():
    import torch

    def implementation(q, k, v, dout, rows, width, dim, gemm_macs, scale):
        del dout, rows, width, dim, gemm_macs, scale
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    qualname = "tilesim::sparse_attention_bwd_semantic"
    schema = (
        "(Tensor q, Tensor k, Tensor v, Tensor dout, int rows, int width, "
        "int dim, int gemm_macs, float scale) -> (Tensor, Tensor, Tensor)"
    )
    try:
        torch.library.define(qualname, schema)
    except Exception:
        pass
    try:
        torch.library.register_fake(qualname, implementation)
    except Exception:
        pass
    try:
        torch.library.impl(qualname, "CompositeExplicitAutograd", implementation)
    except Exception:
        pass


def _make_wrapper(indices, config, result_kind):
    import torch
    import torch.nn as nn

    class _SparseAttentionWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            q_name = "query" if "query" in indices else "q"
            k_name = "key" if "key" in indices else "k"
            v_name = "value" if "value" in indices else "v"
            self.q_idx = indices[q_name]
            self.k_idx = indices[k_name]
            self.v_idx = indices[v_name]
            self.rows = config["rows"]
            self.width = config["width"]
            self.qk_dim = config["qk_dim"]
            self.value_dim = config["value_dim"]
            self.qk_macs = config["qk_macs"]
            self.pv_macs = config["pv_macs"]
            self.scale = config["scale"]
            self.emit_aux = config["emit_aux"]
            self.out_shape = list(config["out_shape"])
            self.aux_shape = list(config["aux_shape"])
            self.result_kind = result_kind

        def forward(self, *args):
            out, mx, total, reserved = torch.ops.tilesim.sparse_attention_semantic(
                args[self.q_idx], args[self.k_idx], args[self.v_idx],
                self.rows, self.width, self.qk_dim, self.value_dim,
                self.qk_macs, self.pv_macs, self.scale,
                self.emit_aux,
                self.out_shape, self.aux_shape,
            )
            if self.result_kind == "fia":
                return out, None
            if self.result_kind == "block_fwd":
                return out
            return out, mx, total, reserved, 0, 0, 0

    return _SparseAttentionWrapper()


def _make_bwd_wrapper(indices, config):
    import torch
    import torch.nn as nn

    class _SparseAttentionBwdWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_idx = indices["q"]
            self.k_idx = indices["k"]
            self.v_idx = indices["v"]
            self.dout_idx = indices["dout"]
            self.rows = config["rows"]
            self.width = config["width"]
            self.dim = config["qk_dim"]
            self.gemm_macs = config["qk_macs"]
            self.scale = config["scale"]

        def forward(self, *args):
            return torch.ops.tilesim.sparse_attention_bwd_semantic(
                args[self.q_idx], args[self.k_idx], args[self.v_idx],
                args[self.dout_idx], self.rows, self.width, self.dim,
                self.gemm_macs, self.scale,
            )

    return _SparseAttentionBwdWrapper()


def _unwrap_inner(model):
    seen = set()
    while hasattr(model, "inner") and id(model) not in seen:
        seen.add(id(model))
        model = model.inner
    return model


def _is_golden(model, stem):
    cls = getattr(model, "__class__", None)
    if cls is None or cls.__name__ != "Model":
        return False
    try:
        source = inspect.getsourcefile(cls) or ""
    except (TypeError, OSError):
        source = ""
    module_name = str(getattr(cls, "__module__", ""))
    return stem in os.path.basename(source) or stem in module_name


def _forward_params(model):
    try:
        params = list(inspect.signature(model.forward).parameters.values())
    except (TypeError, ValueError):
        return []
    return [
        param for param in params
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    ]


def _input_indices(params, n_inputs):
    return {param.name: idx for idx, param in enumerate(params[:n_inputs])}
