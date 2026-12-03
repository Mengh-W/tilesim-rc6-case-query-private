"""
PyTorch export FX graph frontend.

Uses torch.export.export to obtain an ATen FX graph, then converts the graph
to the existing NodeInfo shape consumed by the PyTorch IR builder.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable

from core.frontend.adaptor.pytorch.op_mapper import normalize_aten_name
from core.frontend.adaptor.pytorch.tracer import NodeInfo, _as_module, _torch_dtype_to_dtype
from core.frontend.adaptor.pytorch.custom_op_registry import (
    get_custom_op_reference,
    normalize_custom_op_references,
)


def export_fx_graph_model(
    model_fn: Callable,
    sample_inputs: list,
    decomposition: str = "none",
    decomposition_table: dict | None = None,
    custom_op_references: dict | None = None,
    dynamic_shapes=None,
    export_strict: bool = True,
    dump_exported_graph: str | None = None,
) -> tuple[list[NodeInfo], list[str], dict]:
    """
    Export a PyTorch callable to an ATen FX graph and convert it to NodeInfo.

    Args:
        model_fn: PyTorch function or nn.Module.
        sample_inputs: Example inputs. Meta tensors are supported.
        decomposition: "none", "aten", "core_aten", or "custom".
        decomposition_table: Custom decomposition table for "custom".
        custom_op_references: Optional mapping from custom op target to a
            PyTorch reference implementation.
        dynamic_shapes: Passed through to torch.export.export.
        export_strict: Passed through to torch.export.export.
        dump_exported_graph: Optional directory for debug graph artifacts.
    """
    import torch

    model = _as_module(model_fn, sample_inputs)
    export_model = _prepare_export_model(model, sample_inputs, torch)
    export_args = tuple(sample_inputs)

    ep = torch.export.export(
        export_model,
        export_args,
        dynamic_shapes=dynamic_shapes,
        strict=export_strict,
    )
    ep, custom_lowering_report = _apply_custom_op_lowering(
        ep,
        decomposition_table=decomposition_table,
        custom_op_references=custom_op_references,
    )
    ep = _apply_decomposition(ep, decomposition, decomposition_table)

    node_list, final_output_names, report = _build_node_list_from_exported_program(ep, torch)
    report.update({
        "frontend": "export",
        "decomposition": decomposition,
        "torch_version": torch.__version__,
        "custom_op_lowering": custom_lowering_report,
    })
    if dump_exported_graph:
        _dump_exported_graph(ep, report, dump_exported_graph)
    return node_list, final_output_names, report


def _prepare_export_model(model, sample_inputs, torch):
    """Make export device placement consistent without mutating the user's model."""
    has_meta_input = any(torch.is_tensor(inp) and inp.device.type == "meta" for inp in sample_inputs)
    if not has_meta_input:
        return model

    try:
        params_and_buffers = list(model.parameters()) + list(model.buffers())
    except Exception:
        params_and_buffers = []
    has_real_state = any(t.device.type != "meta" for t in params_and_buffers)
    if not has_real_state:
        return model

    try:
        model_copy = copy.deepcopy(model)
        return model_copy.to("meta")
    except Exception:
        return model


def _apply_custom_op_lowering(ep, decomposition_table: dict | None, custom_op_references: dict | None):
    """Apply custom-op-specific reference/decomposition lowering before global decomposition."""
    inline_references = normalize_custom_op_references(custom_op_references)
    user_decompositions = _normalize_decomposition_table(decomposition_table)
    decomp_table = {}
    records = []

    for node in ep.graph_module.graph.nodes:
        if node.op != "call_function" or not _is_custom_op_target(node.target):
            continue

        canonical = _canonical_aten_name(node.target)
        target_key = _target_key(node.target)
        record = {
            "node": node.name,
            "target": target_key,
            "canonical": canonical,
            "strategy": None,
        }

        reference = inline_references.get(target_key) or get_custom_op_reference(node.target)
        if reference is not None:
            record["strategy"] = "pytorch_reference"
            decomp_table[node.target] = reference
        elif target_key in user_decompositions:
            record["strategy"] = "export_decomposition"
            decomp_table[node.target] = user_decompositions[target_key]
        else:
            record["strategy"] = "unresolved"
        records.append(record)

    if decomp_table:
        ep = ep.run_decompositions(decomp_table)

    return ep, {
        "records": records,
        "decomposed_targets": sorted(_target_key(target) for target in decomp_table),
    }


def _normalize_decomposition_table(table: dict | None) -> dict[str, Callable]:
    if not table:
        return {}
    return {_target_key(target): fn for target, fn in table.items()}


def _is_custom_op_target(target) -> bool:
    if not hasattr(target, "name") or not callable(target.name):
        return False
    try:
        return not target.name().startswith("aten::")
    except Exception:
        return False


def _target_key(target) -> str:
    if hasattr(target, "name") and callable(target.name):
        try:
            name = target.name().replace("::", ".")
            overload = getattr(target, "_overloadname", "")
            if overload and not name.endswith(f".{overload}"):
                return f"{name}.{overload}"
            return name
        except Exception:
            pass
    return str(target).replace("torch.ops.", "")


def _apply_decomposition(ep, mode: str, table: dict | None):
    mode = (mode or "none").lower()
    if mode == "none":
        return ep
    if mode == "custom":
        return ep.run_decompositions(table or {})
    if mode == "aten":
        return ep.run_decompositions()
    if mode == "core_aten":
        return ep.run_decompositions(_load_core_aten_decomposition_table())
    raise ValueError(
        f"Unsupported decomposition mode: {mode}. "
        "Expected one of: none, aten, core_aten, custom."
    )


def _load_core_aten_decomposition_table():
    try:
        from torch._decomp import core_aten_decompositions
    except Exception as exc:
        raise RuntimeError("PyTorch core ATen decompositions are not available in this environment.") from exc
    table = core_aten_decompositions
    return table() if callable(table) else table


def _build_node_list_from_exported_program(ep, torch):
    graph = ep.graph_module.graph
    node_list = []
    final_output_names = []
    report_nodes = []

    for node in graph.nodes:
        if node.op == "placeholder":
            input_node = _make_input_node(node, torch)
            if input_node is not None:
                node_list.append(input_node)
                report_nodes.append(_report_node(node, "input", input_node.output_shapes, input_node.output_dtypes))
        elif node.op == "output":
            final_output_names = _extract_output_names(node)
        elif node.op == "call_function":
            node_info = _make_call_function_node(node, torch)
            if node_info is not None:
                node_list.append(node_info)
                report_nodes.append(_report_node(node, node_info.op, node_info.output_shapes, node_info.output_dtypes))

    report = {
        "total_nodes": len(list(graph.nodes)),
        "compute_nodes": sum(1 for n in graph.nodes if n.op == "call_function"),
        "node_infos": len(node_list),
        "final_output_names": final_output_names,
        "nodes": report_nodes,
    }
    return node_list, final_output_names, report


def _make_input_node(node, torch):
    specs = _extract_tensor_specs(node.meta.get("val"), torch)
    if not specs:
        specs = _extract_tensor_specs_from_tensor_meta(node.meta.get("tensor_meta"))
    if not specs:
        return None
    return NodeInfo(
        name=node.name,
        op="input",
        input_shapes=[],
        output_shapes=[spec["shape"] for spec in specs],
        input_dtypes=[],
        output_dtypes=[spec["dtype"] for spec in specs],
        outputs=[node.name] if len(specs) == 1 else [f"{node.name}_{i}" for i in range(len(specs))],
        target=str(node.target),
    )


def _make_call_function_node(node, torch):
    output_specs = _extract_tensor_specs(node.meta.get("val"), torch)
    if not output_specs:
        output_specs = _extract_tensor_specs_from_tensor_meta(node.meta.get("tensor_meta"))
    if not output_specs:
        return None

    # node.all_input_nodes de-duplicates the same FX node used more than once.
    # Preserve positional multiplicity so tensor expressions such as x * x
    # remain binary operations in NodeInfo instead of becoming one-input mul.
    input_nodes = []
    for arg in node.args:
        input_nodes.extend(_iter_fx_nodes(arg))
    for value in node.kwargs.values():
        input_nodes.extend(_iter_fx_nodes(value))
    input_specs = []
    tensor_input_nodes = []
    for input_node in input_nodes:
        specs = _extract_tensor_specs(input_node.meta.get("val"), torch)
        if not specs:
            specs = _extract_tensor_specs_from_tensor_meta(input_node.meta.get("tensor_meta"))
        if specs:
            # 只有带 tensor spec 的输入才是张量操作数；标量/非张量（如
            # normalized_shape / dim）已被 _extract_export_kwargs 捕获到 kwargs["_args"]，
            # 不应进入 inputs 操作数列表（否则 IR 构建时解析不到 -> "Unknown src tensor"，
            # 且与 input_shapes 错位导致 expansion 取错操作数）。
            input_specs.extend(specs)
            tensor_input_nodes.append(input_node)

    outputs = [node.name] if len(output_specs) == 1 else [f"{node.name}_{i}" for i in range(len(output_specs))]
    return NodeInfo(
        name=node.name,
        op=_canonical_aten_name(node.target),
        input_shapes=[spec["shape"] for spec in input_specs],
        output_shapes=[spec["shape"] for spec in output_specs],
        input_dtypes=[spec["dtype"] for spec in input_specs],
        output_dtypes=[spec["dtype"] for spec in output_specs],
        inputs=[input_node.name for input_node in tensor_input_nodes],
        outputs=outputs,
        target=_aten_target_name(node.target),
        kwargs=_extract_export_kwargs(node),
    )


def _iter_fx_nodes(value):
    if _is_fx_node(value):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_fx_nodes(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_fx_nodes(item)


def _extract_tensor_specs(value, torch) -> list[dict[str, Any]]:
    specs = []
    if torch.is_tensor(value):
        return [_tensor_spec(value)]
    if isinstance(value, (list, tuple)):
        for item in value:
            if torch.is_tensor(item):
                specs.append(_tensor_spec(item))
    return specs


def _extract_tensor_specs_from_tensor_meta(tensor_meta) -> list[dict[str, Any]]:
    if tensor_meta is None:
        return []
    if isinstance(tensor_meta, (list, tuple)):
        return [_tensor_meta_spec(item) for item in tensor_meta if _is_tensor_meta(item)]
    if _is_tensor_meta(tensor_meta):
        return [_tensor_meta_spec(tensor_meta)]
    return []


def _is_tensor_meta(value) -> bool:
    return hasattr(value, "shape") and hasattr(value, "dtype")


def _tensor_spec(tensor) -> dict[str, Any]:
    return {
        "shape": tuple(_normalize_dim(dim) for dim in tensor.shape),
        "dtype": _torch_dtype_to_dtype(tensor.dtype, strict=False),
        "stride": tuple(int(dim) for dim in tensor.stride()) if hasattr(tensor, "stride") else None,
        "device": str(tensor.device) if hasattr(tensor, "device") else None,
    }


def _tensor_meta_spec(tensor_meta) -> dict[str, Any]:
    return {
        "shape": tuple(_normalize_dim(dim) for dim in tensor_meta.shape),
        "dtype": _torch_dtype_to_dtype(tensor_meta.dtype, strict=False),
        "stride": tuple(int(dim) for dim in tensor_meta.stride) if getattr(tensor_meta, "stride", None) else None,
        "device": None,
    }


def _normalize_dim(dim):
    try:
        return int(dim)
    except Exception:
        return str(dim)


def _canonical_aten_name(target) -> str:
    if hasattr(target, "overloadpacket") and hasattr(target.overloadpacket, "__name__"):
        return normalize_aten_name(target.overloadpacket.__name__)
    if hasattr(target, "__name__"):
        return normalize_aten_name(str(target.__name__).split(".", 1)[0])
    return normalize_aten_name(str(target))


def _aten_target_name(target) -> str:
    if hasattr(target, "overloadpacket") and hasattr(target.overloadpacket, "__name__"):
        overload = getattr(target, "_overloadname", "")
        if hasattr(target, "name") and callable(target.name):
            try:
                qualified = target.name().replace("::", ".")
                if overload and not qualified.endswith(f".{overload}"):
                    return f"{qualified}.{overload}"
                return qualified
            except Exception:
                pass
        if overload:
            return f"aten.{target.overloadpacket.__name__}.{overload}"
        return f"aten.{target.overloadpacket.__name__}"
    return str(target)


def _extract_export_kwargs(node) -> dict:
    kwargs = dict(node.kwargs) if node.kwargs else {}
    schema_args = []
    target = node.target
    if hasattr(target, "_schema") and getattr(target._schema, "arguments", None):
        schema_args = list(target._schema.arguments)

    scalar_args = []
    for idx, arg in enumerate(node.args):
        if _is_fx_node(arg):
            continue
        if isinstance(arg, (int, float, bool, str, tuple, list)):
            scalar_args.append(arg)
            if idx < len(schema_args):
                kwargs.setdefault(schema_args[idx].name, arg)
    if scalar_args:
        kwargs.setdefault("_args", scalar_args)
    kwargs.setdefault("_aten_target", _aten_target_name(target))
    return kwargs


def _is_fx_node(value) -> bool:
    return hasattr(value, "op") and hasattr(value, "target") and hasattr(value, "name")


def _extract_output_names(output_node) -> list[str]:
    if not output_node.args:
        return []
    return _flatten_output_names(output_node.args[0])


def _flatten_output_names(value) -> list[str]:
    if _is_fx_node(value):
        return [value.name]
    if isinstance(value, (list, tuple)):
        names = []
        for item in value:
            names.extend(_flatten_output_names(item))
        return names
    return []


def _report_node(node, op_name, shapes, dtypes):
    return {
        "name": node.name,
        "fx_op": node.op,
        "op": op_name,
        "target": _aten_target_name(node.target) if node.op == "call_function" else str(node.target),
        "shapes": [list(shape) for shape in shapes],
        "dtypes": [dtype.name if hasattr(dtype, "name") else str(dtype) for dtype in dtypes],
    }


def _dump_exported_graph(ep, report: dict, dump_dir: str):
    path = Path(dump_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "exported_graph.txt").write_text(str(ep.graph_module.graph), encoding="utf-8")
    try:
        readable = ep.graph_module.print_readable(print_output=False)
        (path / "exported_graph_readable.py").write_text(str(readable), encoding="utf-8")
    except Exception:
        pass
    (path / "exported_graph_nodes.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
