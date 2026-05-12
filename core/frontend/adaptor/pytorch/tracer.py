"""
PyTorch computation graph tracer.

Uses torch.fx.symbolic_trace + ShapeCaptureInterpreter to extract computation
graphs with concrete shapes and dtypes from PyTorch models/functions.

Requires: torch >= 2.0
"""

from dataclasses import dataclass, field
from typing import Optional, Callable


@dataclass
class NodeInfo:
    name: str
    op: str
    input_shapes: list[tuple[int, ...]]
    output_shapes: list[tuple[int, ...]]
    input_dtypes: list[str]
    output_dtypes: list[str]
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    target: Optional[str] = None
    kwargs: dict = field(default_factory=dict)


# Ops that are metadata-only (no compute, just shape/location changes).
SKIP_OPS = {"view", "reshape", "transpose", "permute", "contiguous",
            "identity", "dropout", "expand", "repeat", "getattr", "getitem"}

# Ops whose outputs don't change shape; resolve through them to the real tensor.
RESOLVE_THROUGH_OPS = {"getitem", "getattr"}


def trace_model(model_fn: Callable, sample_inputs: list) -> list[NodeInfo]:
    """
    Trace a PyTorch model/function to extract computation graph.

    Returns:
        List of NodeInfo describing each operation in the graph.
    Raises:
        RuntimeError: If torch.fx symbolic tracing fails.
    """
    import torch
    import torch.nn as nn

    model = _as_module(model_fn, sample_inputs)
    gm = _symbolic_trace(model)
    node_shapes, node_dtypes = _collect_shapes(gm, sample_inputs)
    return _build_node_list(gm, node_shapes, node_dtypes, sample_inputs)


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
    except Exception as e:
        raise RuntimeError(
            f"Tracing failed: {e}.\n"
            "Ensure your model uses supported PyTorch operations "
            "(no data-dependent control flow, no *args/**kwargs unpacking)."
        ) from e


# ── Step 2: Collect shapes and dtypes via interpreter ──

def _collect_shapes(gm, sample_inputs):
    """Run ShapeCaptureInterpreter to gather per-node shapes and dtypes."""
    import torch
    import torch.fx

    node_shapes = {}
    node_dtypes = {}

    class ShapeCaptureInterpreter(torch.fx.Interpreter):
        def run_node(self, n):
            result = super().run_node(n)
            if n.op in ("call_function", "call_method", "call_module", "get_attr"):
                ins_shapes, out_shapes = _extract_shapes(n.args, result, self.env, torch, torch.fx.Node)
                ins_dt, out_dt = _extract_dtypes(n.args, result, self.env, torch, torch.fx.Node)
                node_shapes[n.name] = (ins_shapes, out_shapes)
                node_dtypes[n.name] = (ins_dt, out_dt)
            return result

    try:
        gm.eval()
    except Exception:
        pass

    interp = ShapeCaptureInterpreter(gm)
    interp.run(*[inp.clone() if torch.is_tensor(inp) else inp for inp in sample_inputs])
    return node_shapes, node_dtypes


def _extract_shapes(args, result, env, torch, fx_node_type):
    """Extract input/output shape tuples from an interpreter node."""
    inputs = []
    for a in args:
        val = env.get(a, None) if isinstance(a, fx_node_type) else a
        if torch.is_tensor(val):
            inputs.append(tuple(val.shape))
    outputs = []
    if torch.is_tensor(result):
        outputs.append(tuple(result.shape))
    elif isinstance(result, (list, tuple)):
        outputs.extend(tuple(it.shape) for it in result if torch.is_tensor(it))
    return inputs, outputs


def _extract_dtypes(args, result, env, torch, fx_node_type):
    """Extract input/output dtype strings from an interpreter node."""
    inputs = []
    for a in args:
        val = env.get(a, None) if isinstance(a, fx_node_type) else a
        if torch.is_tensor(val):
            inputs.append(_dtype_to_str(val.dtype))
    outputs = []
    if torch.is_tensor(result):
        outputs.append(_dtype_to_str(result.dtype))
    elif isinstance(result, (list, tuple)):
        outputs.extend(_dtype_to_str(it.dtype) for it in result if torch.is_tensor(it))
    return inputs, outputs


# ── Step 3: Build NodeInfo list from traced graph ──

def _build_node_list(gm, node_shapes, node_dtypes, sample_inputs):
    """Iterate traced graph nodes and produce NodeInfo list."""
    import torch.fx

    fx_map = {n.name: n for n in gm.graph.nodes}
    node_list = []
    placeholder_idx = 0

    for node in gm.graph.nodes:
        if node.op == "placeholder":
            if placeholder_idx < len(sample_inputs):
                node_list.append(_make_input_node(node, sample_inputs[placeholder_idx]))
                placeholder_idx += 1
        elif node.op in ("output", "get_attr"):
            pass
        elif node.op in ("call_function", "call_method", "call_module"):
            node_op = _normalize_op(node)
            if node_op in SKIP_OPS:
                _append_skip_node(node_list, node, node_op, node_shapes, node_dtypes, fx_map)
            else:
                _append_compute_node(node_list, node, node_op, node_shapes, node_dtypes, fx_map)

    return node_list


def _make_input_node(node, sample_input):
    """Create a NodeInfo for a placeholder (input) node."""
    return NodeInfo(
        name=node.name, op="input",
        input_shapes=[], output_shapes=[tuple(sample_input.shape)],
        input_dtypes=[], output_dtypes=[_dtype_to_str(sample_input.dtype)],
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


def _append_skip_node(node_list, node, node_op, node_shapes, node_dtypes, fx_map):
    """Append a metadata-only (skip) node to the list."""
    sh = node_shapes.get(node.name, ([], []))
    dt = node_dtypes.get(node.name, ([], []))
    if not sh[1]:
        return
    raw = [i.name for i in node.all_input_nodes if i.op != "output"]
    resolved = [_resolve_input(n, fx_map) for n in raw]
    node_list.append(NodeInfo(
        name=node.name, op=node_op,
        input_shapes=sh[0], output_shapes=sh[1],
        input_dtypes=dt[0], output_dtypes=dt[1],
        inputs=resolved, outputs=[node.name],
    ))


def _append_compute_node(node_list, node, node_op, node_shapes, node_dtypes, fx_map):
    """Append a compute node, supplementing nn.Linear weight if needed."""
    sh = node_shapes.get(node.name, ([], []))
    dt = node_dtypes.get(node.name, ([], []))

    raw = [i.name for i in node.all_input_nodes if i.op != "output"]
    resolved = [_resolve_input(n, fx_map) for n in raw]
    input_shapes = list(sh[0])
    input_dtypes = list(dt[0])

    # Supplement nn.Linear weight as a synthetic input
    if node.op == "call_module" and node_op == "linear":
        _supplement_linear_weight(node_list, node, input_shapes, input_dtypes, resolved)

    node_list.append(NodeInfo(
        name=node.name, op=node_op,
        input_shapes=input_shapes, output_shapes=sh[1],
        input_dtypes=input_dtypes, output_dtypes=dt[1],
        inputs=resolved, outputs=[node.name],
        target=_get_target(node), kwargs=_extract_kwargs(node),
    ))


def _supplement_linear_weight(node_list, node, input_shapes, input_dtypes, resolved):
    """Extract nn.Linear weight and add it as a synthetic input node."""
    sub = node.graph.owning_module.get_submodule(node.target)
    if not hasattr(sub, 'weight') or sub.weight is None:
        return
    w_shape = tuple(sub.weight.shape)
    w_dtype = _dtype_to_str(sub.weight.dtype)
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


# ── Helpers ──

def _normalize_op(node) -> str:
    if node.op == "call_method":
        return node.target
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
    return "div" if name == "truediv" else name


def _get_target(node) -> Optional[str]:
    try:
        return node.target.__name__ if hasattr(node.target, "__name__") else str(node.target)
    except Exception:
        return None


def _extract_kwargs(node) -> dict:
    return dict(node.kwargs) if hasattr(node, "kwargs") and node.kwargs else {}


def _dtype_to_str(dtype) -> str:
    import torch
    m = {
        torch.float32: "FP32", torch.float16: "FP16", torch.bfloat16: "BF16",
        torch.int32: "INT32", torch.int8: "INT8", torch.float64: "FP64",
        torch.int64: "INT64",
    }
    if dtype not in m:
        raise ValueError(
            f"Unsupported torch dtype: {dtype}. "
            f"Supported: float16, float32, bfloat16, int32, int8, float64, int64."
        )
    return m[dtype]


# ── Mock graphs (for testing without torch) ──

def _mock_matmul():
    return [
        NodeInfo("x", "input", [], [(1024, 512)], [], ["FP16"], inputs=[], outputs=["x"]),
        NodeInfo("w", "input", [], [(512, 256)], [], ["FP16"], inputs=[], outputs=["w"]),
        NodeInfo("gemm", "matmul", [(1024, 512), (512, 256)], [(1024, 256)],
                 ["FP16", "FP16"], ["FP16"], inputs=["x", "w"], outputs=["gemm"]),
    ]


def _mock_add():
    return [
        NodeInfo("a", "input", [], [(4096,)], [], ["FP16"], inputs=[], outputs=["a"]),
        NodeInfo("b", "input", [], [(4096,)], [], ["FP16"], inputs=[], outputs=["b"]),
        NodeInfo("add", "add", [(4096,), (4096,)], [(4096,)],
                 ["FP16", "FP16"], ["FP16"], inputs=["a", "b"], outputs=["add"]),
    ]


def _mock_flash_attn():
    return [
        NodeInfo("q", "input", [], [(2048, 128)], [], ["FP16"], inputs=[], outputs=["q"]),
        NodeInfo("k", "input", [], [(2048, 128)], [], ["FP16"], inputs=[], outputs=["k"]),
        NodeInfo("v", "input", [], [(2048, 128)], [], ["FP16"], inputs=[], outputs=["v"]),
        NodeInfo("scores", "matmul", [(2048, 128), (128, 2048)], [(2048, 2048)],
                 ["FP16", "FP16"], ["FP16"], inputs=["q", "k"], outputs=["scores"]),
        NodeInfo("smax", "softmax", [(2048, 2048)], [(2048, 2048)],
                 ["FP16"], ["FP16"], inputs=["scores"], outputs=["smax"]),
        NodeInfo("out", "matmul", [(2048, 2048), (2048, 128)], [(2048, 128)],
                 ["FP16", "FP16"], ["FP16"], inputs=["smax", "v"], outputs=["out"]),
    ]


def _mock_ffn_swiglu():
    return [
        NodeInfo("x", "input", [], [(1024, 4096)], [], ["FP16"], inputs=[], outputs=["x"]),
        NodeInfo("w1", "input", [], [(4096, 14336)], [], ["FP16"], inputs=[], outputs=["w1"]),
        NodeInfo("w2", "input", [], [(4096, 14336)], [], ["FP16"], inputs=[], outputs=["w2"]),
        NodeInfo("w3", "input", [], [(14336, 4096)], [], ["FP16"], inputs=[], outputs=["w3"]),
        NodeInfo("g1", "matmul", [(1024, 4096), (4096, 14336)], [(1024, 14336)],
                 ["FP16", "FP16"], ["FP16"], inputs=["x", "w1"], outputs=["g1"]),
        NodeInfo("g2", "matmul", [(1024, 4096), (4096, 14336)], [(1024, 14336)],
                 ["FP16", "FP16"], ["FP16"], inputs=["x", "w2"], outputs=["g2"]),
        NodeInfo("silu_out", "silu", [(1024, 14336)], [(1024, 14336)],
                 ["FP16"], ["FP16"], inputs=["g2"], outputs=["silu_out"]),
        NodeInfo("ma", "mul", [(1024, 14336), (1024, 14336)], [(1024, 14336)],
                 ["FP16", "FP16"], ["FP16"], inputs=["g1", "silu_out"], outputs=["ma"]),
        NodeInfo("out", "matmul", [(1024, 14336), (14336, 4096)], [(1024, 4096)],
                 ["FP16", "FP16"], ["FP16"], inputs=["ma", "w3"], outputs=["out"]),
    ]


def _mock_rms_norm():
    return [
        NodeInfo("x", "input", [], [(4096,)], [], ["FP16"], inputs=[], outputs=["x"]),
        NodeInfo("p2", "mul", [(4096,), (4096,)], [(4096,)], ["FP16", "FP16"], ["FP16"],
                 inputs=["x", "x"], outputs=["p2"]),
        NodeInfo("sm", "sum", [(4096,)], [(1,)], ["FP16"], ["FP16"],
                 inputs=["p2"], outputs=["sm"]),
        NodeInfo("out", "mul", [(4096,), (1,)], [(4096,)], ["FP16", "FP16"], ["FP16"],
                 inputs=["x", "sm"], outputs=["out"]),
    ]


_MOCK_GRAPHS = {
    "matmul": _mock_matmul,
    "add": _mock_add,
    "flash_attn": _mock_flash_attn,
    "ffn_swiglu": _mock_ffn_swiglu,
    "rms_norm": _mock_rms_norm,
}


def create_mock_graph_example(op_type: str = "matmul") -> list[NodeInfo]:
    """Create a mock computation graph for testing without torch."""
    if op_type not in _MOCK_GRAPHS:
        raise ValueError(f"Unknown mock op_type: {op_type}")
    return _MOCK_GRAPHS[op_type]()
