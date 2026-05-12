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


def trace_model(model_fn: Callable, sample_inputs: list) -> list[NodeInfo]:
    """
    Trace a PyTorch model/function to extract computation graph.

    Args:
        model_fn: A callable (function or nn.Module) that takes *sample_inputs
                  and returns output(s).
        sample_inputs: Sample input tensors for tracing.

    Returns:
        List of NodeInfo describing each operation in the graph.

    Raises:
        RuntimeError: If torch.fx symbolic tracing fails.
    """
    import torch
    import torch.nn as nn
    import torch.fx

    if isinstance(model_fn, nn.Module):
        model = model_fn
    else:
        n = len(sample_inputs)
        arg_list = ", ".join(f"x{i}" for i in range(n))
        code = f"def forward(self, {arg_list}):\n    return self.fn({arg_list})"
        ns = {}
        exec(code, ns)
        _forward = ns["forward"]

        class _Wrapper(nn.Module):
            def __init__(self, fn):
                super().__init__()
                self.fn = fn

        _Wrapper.forward = _forward
        model = _Wrapper(model_fn)

    try:
        gm = torch.fx.symbolic_trace(model)
    except Exception as e:
        raise RuntimeError(
            f"Tracing failed: {e}.\n"
            "Ensure your model uses supported PyTorch operations "
            "(no data-dependent control flow, no *args/**kwargs unpacking)."
        ) from e

    # Build a map: node_name -> result value (for resolving metadata-only chains)
    node_shapes = {}
    node_dtypes = {}

    class ShapeCaptureInterpreter(torch.fx.Interpreter):
        def run_node(self, n):
            result = super().run_node(n)
            if n.op in ("call_function", "call_method", "call_module", "get_attr"):
                inputs = []
                for a in n.args:
                    val = self.env.get(a, None) if isinstance(a, torch.fx.Node) else a
                    if torch.is_tensor(val):
                        inputs.append(tuple(val.shape))
                outputs = []
                if torch.is_tensor(result):
                    outputs.append(tuple(result.shape))
                elif isinstance(result, (list, tuple)):
                    for item in result:
                        if torch.is_tensor(item):
                            outputs.append(tuple(item.shape))

                input_dtypes = []
                for a in n.args:
                    val = self.env.get(a, None) if isinstance(a, torch.fx.Node) else a
                    if torch.is_tensor(val):
                        input_dtypes.append(_dtype_to_str(val.dtype))
                output_dtypes = []
                if torch.is_tensor(result):
                    output_dtypes.append(_dtype_to_str(result.dtype))
                elif isinstance(result, (list, tuple)):
                    for item in result:
                        if torch.is_tensor(item):
                            output_dtypes.append(_dtype_to_str(item.dtype))

                node_shapes[n.name] = (inputs, outputs)
                node_dtypes[n.name] = (input_dtypes, output_dtypes)
            return result

    try:
        gm.eval()
    except Exception:
        pass

    interpreter = ShapeCaptureInterpreter(gm)
    interpreter.run(*[inp.clone() if torch.is_tensor(inp) else inp for inp in sample_inputs])

    # Passthrough ops: metadata only, no compute
    SKIP_OPS = {"view", "reshape", "transpose", "permute", "contiguous",
                "identity", "dropout", "expand", "repeat", "getattr", "getitem"}
    # Resolve-through ops: don't change shape, follow chain
    RESOLVE_THROUGH_OPS = {"getitem", "getattr"}

    fx_nodes_by_name = {n.name: n for n in gm.graph.nodes}

    def resolve_input(node_name, depth=0):
        """Resolve through getitem/getattr, stop at shape-changing ops."""
        if depth > 50 or node_name not in fx_nodes_by_name:
            return node_name
        n = fx_nodes_by_name[node_name]
        if n.op == "placeholder":
            return node_name
        n_op = _normalize_op(n) if n.op in ("call_function", "call_method", "call_module", "get_attr") else n.op
        if n_op in RESOLVE_THROUGH_OPS:
            for inp in n.all_input_nodes:
                return resolve_input(inp.name, depth + 1)
        return node_name

    node_list = []
    placeholder_idx = 0

    for node in gm.graph.nodes:
        if node.op == "placeholder":
            if placeholder_idx < len(sample_inputs):
                shape = tuple(sample_inputs[placeholder_idx].shape)
                dtype = _dtype_to_str(sample_inputs[placeholder_idx].dtype)
                node_list.append(NodeInfo(
                    name=node.name, op="input",
                    input_shapes=[], output_shapes=[shape],
                    input_dtypes=[], output_dtypes=[dtype],
                    outputs=[node.name],
                ))
                placeholder_idx += 1
        elif node.op == "output":
            pass
        elif node.op == "get_attr":
            pass
        elif node.op in ("call_function", "call_method", "call_module"):
            node_op = _normalize_op(node)

            # Metadata ops: register new shape tensor without compute
            if node_op in SKIP_OPS:
                sh = node_shapes.get(node.name, ([], []))
                dt = node_dtypes.get(node.name, ([], []))
                raw_input_nodes = [i.name for i in node.all_input_nodes if i.op != "output"]
                resolved_inputs = [resolve_input(inp) for inp in raw_input_nodes]
                if sh[1]:
                    node_list.append(NodeInfo(
                        name=node.name, op=node_op,
                        input_shapes=sh[0], output_shapes=sh[1],
                        input_dtypes=dt[0], output_dtypes=dt[1],
                        inputs=resolved_inputs, outputs=[node.name],
                    ))
                continue

            sh = node_shapes.get(node.name, ([], []))
            dt = node_dtypes.get(node.name, ([], []))

            raw_input_nodes = [i.name for i in node.all_input_nodes if i.op != "output"]
            resolved_inputs = [resolve_input(inp) for inp in raw_input_nodes]

            # For nn.Linear, supplement weight as synthetic input
            input_shapes = list(sh[0])
            input_dtypes = list(dt[0])
            if node.op == "call_module" and node_op == "linear":
                sub = node.graph.owning_module.get_submodule(node.target)
                if hasattr(sub, 'weight') and sub.weight is not None:
                    w_shape = tuple(sub.weight.shape)
                    w_dtype = _dtype_to_str(sub.weight.dtype)
                    w_name = f"_param_{node.target}_weight"
                    input_shapes.append(w_shape)
                    input_dtypes.append(w_dtype)
                    resolved_inputs.append(w_name)
                    node_list.append(NodeInfo(
                        name=w_name, op="input",
                        input_shapes=[], output_shapes=[w_shape],
                        input_dtypes=[], output_dtypes=[w_dtype],
                        outputs=[w_name],
                    ))

            node_list.append(NodeInfo(
                name=node.name, op=node_op,
                input_shapes=input_shapes, output_shapes=sh[1],
                input_dtypes=input_dtypes, output_dtypes=dt[1],
                inputs=resolved_inputs, outputs=[node.name],
                target=_get_target(node),
                kwargs=_extract_kwargs(node),
            ))

    return node_list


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
    if name in ("add", "sub", "mul", "truediv", "matmul"):
        return "div" if name == "truediv" else name
    return name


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
    return m.get(dtype, "FP16")


def create_mock_graph_example(op_type: str = "matmul") -> list[NodeInfo]:
    """
    Create a mock computation graph for testing without torch.

    Used by unit tests and --mock CLI mode.
    """
    if op_type == "matmul":
        return [
            NodeInfo("x", "input", [], [(1024, 512)], [], ["FP16"],
                     inputs=[], outputs=["x"]),
            NodeInfo("w", "input", [], [(512, 256)], [], ["FP16"],
                     inputs=[], outputs=["w"]),
            NodeInfo("gemm", "matmul", [(1024, 512), (512, 256)], [(1024, 256)],
                     ["FP16", "FP16"], ["FP16"], inputs=["x", "w"], outputs=["gemm"]),
        ]
    elif op_type == "add":
        return [
            NodeInfo("a", "input", [], [(4096,)], [], ["FP16"], inputs=[], outputs=["a"]),
            NodeInfo("b", "input", [], [(4096,)], [], ["FP16"], inputs=[], outputs=["b"]),
            NodeInfo("add", "add", [(4096,), (4096,)], [(4096,)],
                     ["FP16", "FP16"], ["FP16"], inputs=["a", "b"], outputs=["add"]),
        ]
    elif op_type == "flash_attn":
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
    elif op_type == "ffn_swiglu":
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
    elif op_type == "rms_norm":
        return [
            NodeInfo("x", "input", [], [(4096,)], [], ["FP16"], inputs=[], outputs=["x"]),
            NodeInfo("p2", "mul", [(4096,), (4096,)], [(4096,)], ["FP16", "FP16"], ["FP16"],
                     inputs=["x", "x"], outputs=["p2"]),
            NodeInfo("sm", "sum", [(4096,)], [(1,)], ["FP16"], ["FP16"],
                     inputs=["p2"], outputs=["sm"]),
            NodeInfo("out", "mul", [(4096,), (1,)], [(4096,)], ["FP16", "FP16"], ["FP16"],
                     inputs=["x", "sm"], outputs=["out"]),
        ]
    else:
        raise ValueError(f"Unknown mock op_type: {op_type}")
