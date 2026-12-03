"""
Legacy PyTorch computation graph tracer.

The default PyTorch adaptor frontend now uses torch.export ATen FX Graphs.
This module is kept for frontend="legacy_fx" compatibility. It uses
torch.fx.symbolic_trace + ShapeCaptureInterpreter and falls back to concrete
tracing (TorchDispatchMode) for data-dependent branches.

Requires: torch >= 2.0
"""

from dataclasses import dataclass, field
from contextlib import contextmanager
from typing import Optional, Callable

from core.common.entity import DType
from core.common.log_format import logging
from core.frontend.adaptor.pytorch.op_mapper import (
    METADATA_OPS, RESOLVE_THROUGH_OPS, ATEN_ALIASES,
    classify_op, normalize_aten_name,
)

logger = logging.getLogger(__name__)


@dataclass
class NodeInfo:
    name: str
    op: str
    input_shapes: list[tuple[int, ...]]
    output_shapes: list[tuple[int, ...]]
    input_dtypes: list[DType]
    output_dtypes: list[DType]
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    target: Optional[str] = None
    kwargs: dict = field(default_factory=dict)


def trace_model(model_fn: Callable, sample_inputs: list) -> tuple[list[NodeInfo], list[str]]:
    """
    Trace a PyTorch model/function to extract computation graph.

    Strategy:
    1. Try torch.fx symbolic_trace first (no real execution needed).
    2. If data-dependent control flow is detected (TraceError), fall back to
       concrete tracing: run with real inputs to resolve branches.

    Returns:
        (node_list, final_output_names): List of NodeInfo describing each operation,
        and the names of tensors that are the final module outputs (for STORE placement).
    Raises:
        RuntimeError: If tracing fails for reasons other than data-dependent branches.
    """
    model = _as_module(model_fn, sample_inputs)

    try:
        gm = _symbolic_trace(model)
        node_tensor_info = _collect_tensor_info(gm, sample_inputs)
        node_list, final_names = _build_node_list(gm, node_tensor_info, sample_inputs)
        return node_list, final_names
    except Exception as e:
        # Fall back to concrete tracing for any FX trace failure:
        # - Data-dependent control flow (TraceError)
        # - Proxy as function argument (TypeError from torch.zeros/expand/etc.)
        # - Unsupported ops (*args unpacking, etc.)
        # Only re-raise if it's clearly a code bug (e.g., wrong dtypes on inputs).
        import torch.fx.proxy
        is_trace_error = isinstance(e, torch.fx.proxy.TraceError)
        is_caused_by_trace_error = isinstance(getattr(e, "__cause__", None), torch.fx.proxy.TraceError)
        is_trace_compat = "Proxy" in str(type(e).__name__) or "proxy" in str(e).lower()
        is_unsupported_op = any(kw in str(e) for kw in [
            "received an invalid combination", "must be tuple of ints",
            "does not support item assignment", "unpack",
            "symbolically traced variables cannot be used",
        ])
        if is_trace_error or is_caused_by_trace_error or is_trace_compat or is_unsupported_op:
            return _concrete_trace(model, sample_inputs)
        logger.warning(
            "symbolic trace failed (%s: %s), falling back to concrete trace",
            type(e).__name__,
            e,
        )
        return _concrete_trace(model, sample_inputs)


# ── torch dtype -> DType conversion ──

def _torch_dtype_to_dtype(torch_dtype, strict=True) -> DType:
    """Convert torch dtype to tilesim DType enum. Lenient for concrete tracing."""
    import torch
    _MAP = {
        torch.float32: DType.FP32, torch.float16: DType.FP16,
        torch.bfloat16: DType.BF16, torch.int32: DType.INT32,
        torch.int16: DType.INT16, torch.int8: DType.INT8,
        torch.uint8: DType.INT8, torch.int64: DType.INT64,
        torch.bool: DType.BOOL,
        # complex 内部是两路浮点，按 FP32 近似，避免 UNDEFINED(size=0) 污染下游成本计算
        torch.complex64: DType.FP32, torch.complex128: DType.FP32,
    }
    # tilesim has no FP64 TileOp dtype today. Treat PyTorch fp64 golden cases as
    # FP32 for roofline coverage instead of rejecting the entire case.
    if torch_dtype == torch.float64:
        return DType.FP32
    result = _MAP.get(torch_dtype)
    if result is None:
        if strict:
            raise ValueError(
                f"Unsupported torch dtype: {torch_dtype}. "
                f"Supported: float16, float32, bfloat16, int32, int8, float64, int64."
            )
        return DType.UNDEFINED
    return result


# ── Step 1: Ensure model is an nn.Module ──

def _as_module(model_fn, sample_inputs):
    """Wrap a plain function as nn.Module if needed."""
    import torch.nn as nn
    if isinstance(model_fn, nn.Module):
        return model_fn

    n = len(sample_inputs)
    arg_list = ", ".join(f"x{i}" for i in range(n))
    code = f"def forward(self, {arg_list}):\n    return self.fn({arg_list})"
    ns = {}
    exec(code, ns)

    class _Wrapper(nn.Module):
        def __init__(self, fn):
            super().__init__()
            self.fn = fn

    _Wrapper.forward = ns["forward"]
    return _Wrapper(model_fn)


def _symbolic_trace(model):
    """Run torch.fx symbolic trace."""
    import torch.fx
    try:
        return torch.fx.symbolic_trace(model)
    except torch.fx.proxy.TraceError:
        raise  # Data-dependent control flow: let trace_model fallback to concrete trace
    except Exception as e:
        raise RuntimeError(
            f"Tracing failed: {e}.\n"
            "Ensure your model uses supported PyTorch operations "
            "(no data-dependent control flow, no *args/**kwargs unpacking)."
        ) from e


# ── Step 2: Collect shapes and dtypes via interpreter ──

def _collect_tensor_info(gm, sample_inputs):
    """Run ShapeCaptureInterpreter to gather per-node shapes and dtypes."""
    import torch
    import torch.fx

    node_info = {}

    class ShapeCaptureInterpreter(torch.fx.Interpreter):
        def run_node(self, n):
            result = super().run_node(n)
            if n.op in ("call_function", "call_method", "call_module", "get_attr"):
                node_info[n.name] = _extract_tensor_info(n.args, n.kwargs, result, self.env, torch, torch.fx.Node)
            return result

    try:
        gm.eval()
    except Exception:
        pass

    meta_inputs = [inp.to("meta") if torch.is_tensor(inp) else inp for inp in sample_inputs]
    interp = ShapeCaptureInterpreter(gm)
    with _meta_shape_safe_torch_ops(torch):
        interp.run(*meta_inputs)
    return node_info


@contextmanager
def _meta_shape_safe_torch_ops(torch):
    """Ignore device copies and fill unsupported value-only ops during meta shape propagation."""
    orig_to = torch.Tensor.to
    orig_cpu = torch.Tensor.cpu
    orig_item = torch.Tensor.item
    orig_equal = torch.equal
    orig_kthvalue = torch.kthvalue
    orig_nanmedian = torch.nanmedian

    def meta_to(tensor, *args, **kwargs):
        if tensor.device.type != "meta":
            return orig_to(tensor, *args, **kwargs)
        dtype = kwargs.get("dtype")
        for arg in args:
            if isinstance(arg, torch.dtype):
                dtype = arg
        return torch.empty(tuple(tensor.shape), dtype=dtype or tensor.dtype, device="meta")

    def meta_cpu(tensor, *args, **kwargs):
        if tensor.device.type == "meta":
            return tensor
        return orig_cpu(tensor, *args, **kwargs)

    def meta_item(tensor, *args, **kwargs):
        if tensor.device.type == "meta":
            return 0
        return orig_item(tensor, *args, **kwargs)

    def meta_equal(left, right, *args, **kwargs):
        if torch.is_tensor(left) and left.device.type == "meta":
            return False
        if torch.is_tensor(right) and right.device.type == "meta":
            return False
        return orig_equal(left, right, *args, **kwargs)

    def _reduced_shape(tensor, dim=None, keepdim=False):
        shape = list(tensor.shape)
        if dim is None:
            return [1] if keepdim else []
        dim = int(dim)
        if dim < 0:
            dim += len(shape)
        if keepdim:
            shape[dim] = 1
        else:
            shape.pop(dim)
        return shape

    def meta_kthvalue(input, k, dim=None, keepdim=False, *args, **kwargs):
        if torch.is_tensor(input) and input.device.type == "meta":
            shape = _reduced_shape(input, dim, keepdim)
            values = torch.empty(tuple(shape), dtype=input.dtype, device="meta")
            indices = torch.empty(tuple(shape), dtype=torch.int64, device="meta")
            return torch.return_types.kthvalue((values, indices))
        return orig_kthvalue(input, k, dim=dim, keepdim=keepdim, *args, **kwargs)

    def meta_nanmedian(input, dim=None, keepdim=False, *args, **kwargs):
        if torch.is_tensor(input) and input.device.type == "meta":
            if dim is None:
                return torch.empty((), dtype=input.dtype, device="meta")
            shape = _reduced_shape(input, dim, keepdim)
            values = torch.empty(tuple(shape), dtype=input.dtype, device="meta")
            indices = torch.empty(tuple(shape), dtype=torch.int64, device="meta")
            return torch.return_types.nanmedian((values, indices))
        return orig_nanmedian(input, dim=dim, keepdim=keepdim, *args, **kwargs)

    torch.Tensor.to = meta_to
    torch.Tensor.cpu = meta_cpu
    torch.Tensor.item = meta_item
    torch.equal = meta_equal
    torch.kthvalue = meta_kthvalue
    torch.nanmedian = meta_nanmedian
    try:
        yield
    finally:
        torch.Tensor.to = orig_to
        torch.Tensor.cpu = orig_cpu
        torch.Tensor.item = orig_item
        torch.equal = orig_equal
        torch.kthvalue = orig_kthvalue
        torch.nanmedian = orig_nanmedian


def _extract_tensor_info(args, kwargs, result, env, torch, fx_node_type):
    """Extract input/output shapes and dtypes from an interpreter node."""
    in_shapes, out_shapes = [], []
    in_dtypes, out_dtypes = [], []

    flat_args = list(args)
    flat_args.extend(kwargs.values())

    for a in flat_args:
        val = env.get(a, None) if isinstance(a, fx_node_type) else a
        if torch.is_tensor(val):
            in_shapes.append(tuple(val.shape))
            in_dtypes.append(_torch_dtype_to_dtype(val.dtype))

    if torch.is_tensor(result):
        out_shapes.append(tuple(result.shape))
        out_dtypes.append(_torch_dtype_to_dtype(result.dtype))
    elif isinstance(result, (list, tuple)):
        for it in result:
            if torch.is_tensor(it):
                out_shapes.append(tuple(it.shape))
                out_dtypes.append(_torch_dtype_to_dtype(it.dtype))

    return (in_shapes, out_shapes, in_dtypes, out_dtypes)


# ── Step 3: Build NodeInfo list from traced graph ──

def _build_node_list(gm, node_tensor_info, sample_inputs):
    """Iterate traced graph nodes and produce NodeInfo list.

    Returns (node_list, final_output_names) where final_output_names are the
    tensor names from the FX graph's output node.
    """
    fx_map = {n.name: n for n in gm.graph.nodes}
    node_list = []
    placeholder_idx = 0
    final_output_names = []

    for node in gm.graph.nodes:
        if node.op == "placeholder":
            if placeholder_idx < len(sample_inputs):
                node_list.append(_make_input_node(node, sample_inputs[placeholder_idx]))
                placeholder_idx += 1
        elif node.op == "get_attr":
            const_info = _make_const_node(gm, node, node_tensor_info)
            if const_info:
                node_list.append(const_info)
        elif node.op == "output":
            # Extract final output tensor names from the FX output node.
            # node.args is (output_tensor,) or (tuple_of_tensors,) for multi-output.
            final_output_names = _extract_output_names(node, fx_map)
        elif node.op in ("call_function", "call_method", "call_module"):
            node_op = _normalize_op(node)
            _append_node(node_list, node, node_op, node_tensor_info, fx_map)

    return node_list, final_output_names


def _make_const_node(gm, node, node_tensor_info) -> Optional[NodeInfo]:
    """Create a NodeInfo for a get_attr constant tensor (e.g. torch.zeros output)."""
    import torch
    try:
        val = getattr(gm, node.target, None)
    except Exception:
        return None
    if not isinstance(val, torch.Tensor):
        return None

    info = node_tensor_info.get(node.name)
    out_shapes = []
    out_dtypes = []
    if info:
        out_shapes = info[1]
        out_dtypes = info[3]
    else:
        out_shapes = [tuple(val.shape)]
        out_dtypes = [_torch_dtype_to_dtype(val.dtype)]

    if not out_shapes or not out_dtypes:
        return None

    return NodeInfo(
        name=node.name, op="input",
        input_shapes=[], output_shapes=out_shapes,
        input_dtypes=[], output_dtypes=out_dtypes,
        outputs=[node.name],
    )


def _extract_output_names(output_node, fx_map):
    """Extract tensor names from FX graph's output node."""
    final_output_names = []
    args = output_node.args
    if not args:
        return final_output_names

    # node.args can be (tensor_node,) or (tuple_of_tensor_nodes,)
    tensors = args[0]
    if isinstance(tensors, (list, tuple)):
        for t in tensors:
            if hasattr(t, 'name'):
                final_output_names.append(t.name)
            elif t is None:
                pass  # skip None (e.g., None padding)
            else:
                final_output_names.append(str(t))
    elif hasattr(tensors, 'name'):
        final_output_names.append(tensors.name)
    elif tensors is not None:
        final_output_names.append(str(tensors))

    return final_output_names


def _make_input_node(node, sample_input):
    """Create a NodeInfo for a placeholder (input) node."""
    return NodeInfo(
        name=node.name, op="input",
        input_shapes=[], output_shapes=[tuple(sample_input.shape)],
        input_dtypes=[], output_dtypes=[_torch_dtype_to_dtype(sample_input.dtype)],
        outputs=[node.name],
    )


def _resolve_input(node_name, fx_map, depth=0):
    """Resolve through getitem/getattr to the real tensor name."""
    if depth > 50 or node_name not in fx_map:
        return node_name
    n = fx_map[node_name]
    if n.op == "placeholder":
        return node_name
    n_op = _normalize_op(n) if n.op in ("call_function", "call_method", "call_module", "get_attr") else n.op
    if n_op in RESOLVE_THROUGH_OPS:
        for inp in n.all_input_nodes:
            return _resolve_input(inp.name, fx_map, depth + 1)
    return node_name


def _append_node(node_list, node, node_op, node_tensor_info, fx_map):
    """Append a node (metadata or compute) to the list."""
    info = node_tensor_info.get(node.name, ([], [], [], []))
    in_shapes, out_shapes, in_dtypes, out_dtypes = info

    if not out_shapes:
        return

    raw = [i.name for i in node.all_input_nodes if i.op != "output"]
    resolved = [_resolve_input(n, fx_map) for n in raw]
    input_shapes = list(in_shapes)
    input_dtypes = list(in_dtypes)

    # Supplement nn.Linear weight as a synthetic input
    if node.op == "call_module" and node_op == "linear":
        _supplement_linear_weight(node_list, node, input_shapes, input_dtypes, resolved)

    outputs = [node.name]
    if len(out_shapes) > 1:
        outputs = [f"{node.name}_{i}" for i in range(len(out_shapes))]

    kwargs = _extract_kwargs(node)
    scalar_args = [
        a for a in node.args
        if isinstance(a, (int, float, bool, str, tuple, list))
    ]
    if scalar_args:
        kwargs["_args"] = scalar_args
    if node_op == "getitem" and len(node.args) >= 2:
        idx = node.args[1]
        if isinstance(idx, int):
            kwargs["index"] = idx

    node_list.append(NodeInfo(
        name=node.name, op=node_op,
        input_shapes=input_shapes, output_shapes=out_shapes,
        input_dtypes=input_dtypes, output_dtypes=out_dtypes,
        inputs=resolved, outputs=outputs,
        target=_get_target(node), kwargs=kwargs,
    ))


def _supplement_linear_weight(node_list, node, input_shapes, input_dtypes, resolved):
    """Extract nn.Linear weight and add it as a synthetic input node."""
    sub = node.graph.owning_module.get_submodule(node.target)
    if not hasattr(sub, 'weight') or sub.weight is None:
        return
    w_shape = tuple(sub.weight.shape)
    w_dtype = _torch_dtype_to_dtype(sub.weight.dtype)
    w_name = f"_param_{node.target}_weight"
    input_shapes.append(w_shape)
    input_dtypes.append(w_dtype)
    resolved.append(w_name)
    node_list.append(NodeInfo(
        name=w_name, op="input",
        input_shapes=[], output_shapes=[w_shape],
        input_dtypes=[], output_dtypes=[w_dtype],
        outputs=[w_name],
    ))


# ── Concrete tracing (fallback for data-dependent control flow) ──

def _concrete_trace(model, sample_inputs):
    """
    Trace model by running with real inputs to resolve data-dependent branches.

    Uses TorchDispatchMode to intercept aten-level ops, then backward reachability
    to filter out condition evaluation ops (e.g., sum->gt->scalar used in if/else).
    Only ops that contribute to the final output tensor(s) are kept.
    """
    import torch
    try:
        from torch.utils._python_dispatch import TorchDispatchMode
    except ImportError:
        raise RuntimeError(
            "Concrete tracing requires PyTorch >= 2.0 with TorchDispatchMode. "
            "Please upgrade PyTorch or avoid data-dependent control flow in your model."
        )

    # Concrete tracing executes the model with real values to resolve
    # data-dependent branches (item()/len/if on tensor values). When the caller
    # only has meta tensors (shape/dtype), materialize real CPU tensors of the
    # same shape/dtype; only the recorded graph shapes/dtypes are used downstream.
    # torch.ones avoids zero divisors for patterns like 1 / x.item().
    def _realize(value):
        if torch.is_tensor(value):
            if value.device.type == "meta":
                return torch.ones(tuple(value.shape), dtype=value.dtype)
            return value
        if isinstance(value, list):
            return [_realize(item) for item in value]
        if isinstance(value, tuple):
            return tuple(_realize(item) for item in value)
        return value

    sample_inputs = [_realize(inp) for inp in sample_inputs]

    # Register model parameters by tensor ID
    param_names = {}
    param_nodes = []
    for name, param in model.named_parameters():
        pname = f"_param_{name.replace('.', '_')}"
        param_names[id(param)] = pname
        param_nodes.append(NodeInfo(
            name=pname, op="input",
            input_shapes=[], output_shapes=[tuple(param.shape)],
            input_dtypes=[], output_dtypes=[_torch_dtype_to_dtype(param.dtype, strict=False)],
            outputs=[pname],
        ))

    # Register sample inputs by tensor ID
    input_names = {}
    input_nodes = []
    for i, inp in enumerate(sample_inputs):
        if isinstance(inp, torch.Tensor):
            iname = f"input_{i}"
            input_names[id(inp)] = iname
            input_nodes.append(NodeInfo(
                name=iname, op="input",
                input_shapes=[], output_shapes=[tuple(inp.shape)],
                input_dtypes=[], output_dtypes=[_torch_dtype_to_dtype(inp.dtype, strict=False)],
                outputs=[iname],
            ))

    known_ids = {**param_names, **input_names}

    # ── Record ops via TorchDispatchMode ──
    recorded = []
    _kept = []  # Strong refs to prevent tensor ID reuse by GC
    tid_to_tensor = {}  # tensor ID -> tensor object (for _base lookup)

    class _Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            op_name = func.overloadpacket.__name__ if hasattr(func, 'overloadpacket') else str(func)

            def _extract_tensors(values):
                """Extract all tensors from args/kwargs values, including lists/tuples."""
                for v in values:
                    if isinstance(v, torch.Tensor):
                        yield v
                    elif isinstance(v, (list, tuple)):
                        yield from _extract_tensors(v)

            in_ids = []
            in_shapes = []
            in_dtypes = []
            for t in _extract_tensors(args):
                in_ids.append(id(t))
                in_shapes.append(tuple(t.shape))
                in_dtypes.append(_torch_dtype_to_dtype(t.dtype, strict=False))
            for t in _extract_tensors(kwargs.values()):
                in_ids.append(id(t))
                in_shapes.append(tuple(t.shape))
                in_dtypes.append(_torch_dtype_to_dtype(t.dtype, strict=False))

            # 记录非张量标量参数（如 topk 的 k/dim/largest/sorted），供 expansion
            # 显式建模接口；位置与原始调用保持一致（张量位置用 None 占位）。
            scalar_args = [None if isinstance(a, torch.Tensor) else a for a in args]
            scalar_kwargs = {k_: v for k_, v in kwargs.items() if not isinstance(v, torch.Tensor)}

            result = func(*args, **kwargs)

            out_ids = []
            out_shapes = []
            out_dtypes = []
            results = [result] if isinstance(result, torch.Tensor) else []
            if isinstance(result, (list, tuple)):
                results = [r for r in result if isinstance(r, torch.Tensor)]

            for r in results:
                _kept.append(r)
                tid = id(r)
                out_ids.append(tid)
                out_shapes.append(tuple(r.shape))
                out_dtypes.append(_torch_dtype_to_dtype(r.dtype, strict=False))
                tid_to_tensor[tid] = r

            scalar_kwargs = {
                k: v for k, v in kwargs.items()
                if isinstance(v, (int, float, bool, str, tuple, list))
            }
            recorded.append({
                'op': op_name,
                'in_ids': list(in_ids), 'out_ids': list(out_ids),
                'in_shapes': in_shapes, 'out_shapes': out_shapes,
                'in_dtypes': in_dtypes, 'out_dtypes': out_dtypes,
                'scalar_args': scalar_args, 'scalar_kwargs': scalar_kwargs,
            })
            return result

    with torch.no_grad(), _Recorder():
        output = model(*sample_inputs)

    if not recorded:
        raise RuntimeError("Concrete trace recorded no operations.")

    # Capture final output tensor IDs
    final_ids = set()
    if isinstance(output, torch.Tensor):
        _kept.append(output)
        final_ids.add(id(output))
    elif isinstance(output, (list, tuple)):
        for t in output:
            if isinstance(t, torch.Tensor):
                _kept.append(t)
                final_ids.add(id(t))

    if not final_ids:
        raise RuntimeError("Concrete trace: no output tensors captured.")

    # ── Backward reachability from final output(s) ──
    # Build tid_to_ops: all op indices that produce each tensor ID.
    # For in-place ops (e.g. copy_), a view's _base tensor is also registered
    # so the backward chain is not broken at view boundaries.
    tid_to_ops = {}
    for i, rec in enumerate(recorded):
        for tid in rec['out_ids']:
            tid_to_ops.setdefault(tid, []).append(i)

    # Bridge: if an op produces a view, also register it under the base tensor ID.
    for i, rec in enumerate(recorded):
        for tid in rec['out_ids']:
            t = tid_to_tensor.get(tid)
            if t is not None and hasattr(t, '_base') and t._base is not None:
                base_tid = id(t._base)
                if i not in tid_to_ops.get(base_tid, []):
                    tid_to_ops.setdefault(base_tid, []).append(i)

    reachable = set()
    queue = list(final_ids)
    visited = set()
    while queue:
        tid = queue.pop()
        if tid in visited:
            continue
        visited.add(tid)
        for idx in tid_to_ops.get(tid, []):
            reachable.add(idx)
            queue.extend(recorded[idx]['in_ids'])

    if not reachable and any(tid in known_ids for tid in final_ids):
        # 就地写入输入 buffer 模式（如 output_buffer[:] = out; return
        # output_buffer）：返回的是输入张量，反向可达无法从输入 id 起步；
        # buffer 内容由整段 forward 写入，按全部记录 op 建模。
        logger.warning(
            "concrete trace: final output is an input tensor with no reachable "
            "ops (in-place output-buffer pattern); including all %d recorded ops",
            len(recorded),
        )
        reachable = set(range(len(recorded)))

    if not reachable:
        raise RuntimeError("Concrete trace: no reachable ops from final output.")

    # ── Assign names to intermediate tensors ──
    tensor_name_map = dict(known_ids)
    counter = 0
    for idx in sorted(reachable):
        rec = recorded[idx]
        norm = normalize_aten_name(rec['op'])
        for tid in rec['out_ids']:
            if tid not in tensor_name_map:
                tensor_name_map[tid] = f"{norm}_{counter}"
                counter += 1

    # ── Build NodeInfo list ──
    node_list = list(param_nodes) + list(input_nodes)

    for idx in sorted(reachable):
        rec = recorded[idx]
        norm_op = normalize_aten_name(rec['op'])

        input_name_list = []
        for tid in rec['in_ids']:
            name = tensor_name_map.get(tid)
            if name is None:
                name = f"_const_{counter}"
                tensor_name_map[tid] = name
                counter += 1
                const_shape, const_dtype = _find_const_spec(tid, recorded, reachable)
                node_list.append(NodeInfo(
                    name=name, op="input",
                    input_shapes=[], output_shapes=[const_shape],
                    input_dtypes=[], output_dtypes=[const_dtype],
                    outputs=[name],
                ))
            input_name_list.append(name)

        output_name_list = [tensor_name_map[tid] for tid in rec['out_ids']]

        call_kwargs = dict(rec.get('scalar_kwargs', {}))
        scalar_args = rec.get('scalar_args') or []
        if any(a is not None for a in scalar_args):
            call_kwargs['_args'] = scalar_args

        node_list.append(NodeInfo(
            name=f"{norm_op}_{idx}",
            op=norm_op,
            input_shapes=rec['in_shapes'],
            output_shapes=rec['out_shapes'],
            input_dtypes=rec['in_dtypes'],
            output_dtypes=rec['out_dtypes'],
            inputs=input_name_list,
            outputs=output_name_list,
            kwargs=call_kwargs,
        ))

    final_output_names = [tensor_name_map[tid] for tid in final_ids if tid in tensor_name_map]

    return node_list, final_output_names


def _find_const_spec(tid, recorded, reachable):
    """Find (shape, dtype) of a constant tensor by scanning recorded ops."""
    for idx in reachable:
        for i, in_tid in enumerate(recorded[idx]['in_ids']):
            if in_tid == tid:
                shapes = recorded[idx]['in_shapes']
                dtypes = recorded[idx]['in_dtypes']
                return (
                    shapes[i] if i < len(shapes) else (),
                    dtypes[i] if i < len(dtypes) else DType.UNDEFINED,
                )
    return (), DType.UNDEFINED


# ── Helpers ──

def _normalize_op(node) -> str:
    if node.op == "call_method":
        return normalize_aten_name(node.target)
    elif node.op == "call_module":
        sub = node.graph.owning_module.get_submodule(node.target)
        return type(sub).__name__.lower()
    elif node.op == "call_function":
        return _normalize_func_name(node.target)
    return str(node.target)


def _normalize_func_name(target) -> str:
    if not hasattr(target, "__name__"):
        return str(target)
    name = target.__name__
    if name == "truediv":
        name = "div"
    return normalize_aten_name(name)


def _get_target(node) -> Optional[str]:
    try:
        return node.target.__name__ if hasattr(node.target, "__name__") else str(node.target)
    except Exception:
        return None


def _extract_kwargs(node) -> dict:
    """Capture keyword args, plus positional scalar args as ``_args`` (tensor
    positions replaced with None) so expansions can model explicit interfaces
    (e.g. topk 的 k 以位置参数传入时也能读到)."""
    import torch
    import torch.fx
    kwargs = dict(node.kwargs) if hasattr(node, "kwargs") and node.kwargs else {}
    args = list(node.args) if hasattr(node, "args") and node.args else []
    if args:
        scalar_args = []
        has_scalar = False
        for a in args:
            if isinstance(a, (torch.Tensor, torch.fx.Node)):
                scalar_args.append(None)
            else:
                scalar_args.append(a)
                has_scalar = True
        if has_scalar:
            kwargs["_args"] = scalar_args
    return kwargs
