# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""White-box CSV review export for the PyTorch theoretical path."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from core.common.backend_config import ResolvedBackend
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.mir_utils import OpNode, TensorRef
from core.frontend.adaptor.pytorch.ir_builder import (
    _bind_dtype_symbol,
    _generate_symbols,
    _process_node,
)
from core.frontend.adaptor.pytorch.op_mapper import METADATA_OPS
from core.frontend.adaptor.pytorch.tracer import NodeInfo


WHITEBOX_REVIEW_HEADER = [
    "case_id",
    "torch_op_id",
    "row_type",
    "level",
    "parent",
    "name",
    "source_expr",
    "input",
    "output",
    "model_expr",
    "tileop_code",
    "workload",
    "memory_path",
    "memory_bytes",
    "memory_time_us",
    "cycle_formula",
    "cycles",
    "acc_cycles",
    "time_formula",
    "time_us",
    "review_status",
    "review_comment",
]


_NON_COMPUTE_OPS = {
    TileOpCode.ALLOC,
    TileOpCode.STORE,
    TileOpCode.LOAD,
    TileOpCode.VIEW,
    TileOpCode.NULL_OP,
}


def export_whitebox_review_csv(
    node_list: list[NodeInfo],
    *,
    op_name: str,
    backend: ResolvedBackend,
    path: str | Path,
    cost_records: list[dict[str, Any]] | None = None,
    final_output_names: list[str] | None = None,
    strict: bool = True,
) -> Path:
    """Write a single-table white-box review CSV for a PyTorch evaluation."""

    rows = build_whitebox_review_rows(
        node_list,
        op_name=op_name,
        backend=backend,
        cost_records=cost_records,
        final_output_names=final_output_names,
        strict=strict,
    )
    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=WHITEBOX_REVIEW_HEADER, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in WHITEBOX_REVIEW_HEADER})
    return csv_path


def build_whitebox_review_rows(
    node_list: list[NodeInfo],
    *,
    op_name: str,
    backend: ResolvedBackend,
    cost_records: list[dict[str, Any]] | None = None,
    final_output_names: list[str] | None = None,
    strict: bool = True,
) -> list[dict[str, Any]]:
    del final_output_names
    case_id = _case_id(op_name)
    dim_to_symbol, _, symbol_values = _generate_symbols(node_list)
    _bind_dtype_symbol(node_list, symbol_values)

    arc_config = backend.hardware.config
    cost_iter = iter(cost_records or [])

    rows: list[dict[str, Any]] = []
    ops: list[OpNode] = []
    registry: dict[str, TensorRef] = {}

    input_idx = 0
    torch_idx = 0
    for node in node_list:
        before = len(ops)
        _process_node(node, ops, registry, dim_to_symbol, symbol_values, strict=strict)
        emitted_ops = ops[before:]

        if node.op == "input":
            rows.append(_torch_row(case_id, f"I{input_idx}", node, input_node=True))
            input_idx += 1
            continue

        torch_op_id = f"T{torch_idx}"
        rows.append(_torch_row(case_id, torch_op_id, node, input_node=False))

        compute_ops = [op for op in emitted_ops if op.op_code not in _NON_COMPUTE_OPS]
        rows.append(_mapping_row(case_id, torch_op_id, node, compute_ops))
        acc_cycles = 0.0
        acc_time = 0.0
        acc_memory_bytes = 0.0
        acc_memory_time = 0.0
        child_names = []

        for child_idx, op in enumerate(compute_ops, 1):
            name = f"{op.op_code.value}_{child_idx}"
            child_names.append(name)
            cost_record = next(cost_iter, None)
            cycles = _cost_float(cost_record, "cycles")
            time_us = _cost_float(cost_record, "latency_us")
            if cycles is not None:
                acc_cycles += float(cycles)
            if time_us is not None:
                acc_time += float(time_us)
            acc_memory_bytes += _memory_total(cost_record, "bytes")
            acc_memory_time += _memory_total(cost_record, "time_us")
            rows.append(
                _tileop_row(
                    case_id,
                    torch_op_id,
                    node,
                    op,
                    name=name,
                    cost_record=cost_record,
                    acc_cycles=acc_cycles,
                    arc_config=arc_config,
                    symbol_values=symbol_values,
                )
            )
            for memory_idx, memory_record in enumerate(_memory_access(cost_record), 1):
                rows.append(
                    _memory_row(
                        case_id,
                        torch_op_id,
                        node,
                        op,
                        parent=name,
                        name=f"{name}_mem_{memory_idx}",
                        memory_record=memory_record,
                    )
                )

        if compute_ops:
            rows.append(
                _sum_row(
                    case_id,
                    torch_op_id,
                    node,
                    child_names,
                    acc_cycles,
                    acc_time,
                    acc_memory_bytes,
                    acc_memory_time,
                )
            )
        torch_idx += 1
    return rows


def _torch_row(case_id: str, torch_op_id: str, node: NodeInfo, *, input_node: bool) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "torch_op_id": torch_op_id,
        "row_type": "torch",
        "level": 1,
        "name": node.op if input_node else node.name,
        "source_expr": _source_expr(node),
        "input": _shape_dtype_list(node.input_shapes, node.input_dtypes),
        "output": _shape_dtype_list(node.output_shapes, node.output_dtypes),
        "model_expr": "input tensor" if input_node else _semantic_hint(node),
        "workload": _elements_hint(node.output_shapes, node.output_dtypes),
        "review_status": "OK",
        "review_comment": "torch层：检查公式表达和shape是否准确",
    }


def _mapping_row(case_id: str, torch_op_id: str, node: NodeInfo, compute_ops: list[OpNode]) -> dict[str, Any]:
    if node.op in METADATA_OPS:
        model_expr = "metadata only; no compute TileOp"
        status = "OK"
    elif compute_ops:
        model_expr = " -> ".join(_tileop_expr(op) for op in compute_ops)
        status = "OK"
    else:
        model_expr = "no emitted compute TileOp"
        status = "CHECK"
    return {
        "case_id": case_id,
        "torch_op_id": torch_op_id,
        "row_type": "mapping",
        "level": 2,
        "parent": torch_op_id,
        "name": f"{node.op}_expand" if len(compute_ops) > 1 else f"{node.op}_mapping",
        "source_expr": _source_expr(node),
        "input": _shape_dtype_list(node.input_shapes, node.input_dtypes),
        "output": _shape_dtype_list(node.output_shapes, node.output_dtypes),
        "model_expr": model_expr,
        "workload": _elements_hint(node.output_shapes, node.output_dtypes),
        "review_status": status,
        "review_comment": "mapping层：检查torch算子映射、展开的TileOpCode是否合理",
    }


def _tileop_row(
    case_id: str,
    torch_op_id: str,
    node: NodeInfo,
    op: OpNode,
    *,
    name: str,
    cost_record: dict[str, Any] | None,
    acc_cycles: float,
    arc_config,
    symbol_values: dict[str, Any],
) -> dict[str, Any]:
    cycles_value = _cost_float(cost_record, "cycles")
    time_value = _cost_float(cost_record, "latency_us")
    cycles = "" if cycles_value is None else _fmt_float(cycles_value)
    time_us = "" if time_value is None else _fmt_float(time_value)
    return {
        "case_id": case_id,
        "torch_op_id": torch_op_id,
        "row_type": "tileop",
        "level": 3,
        "parent": torch_op_id,
        "name": name,
        "source_expr": _tile_source_expr(op),
        "input": _tensor_list(op.inputs, symbol_values),
        "output": _tensor_list(op.outputs, symbol_values),
        "model_expr": _tileop_expr(op),
        "tileop_code": _cost_text(cost_record, "op_code", op.op_code.value),
        "workload": _workload(op, arc_config, symbol_values),
        "memory_path": _memory_summary(cost_record, "path"),
        "memory_bytes": _memory_sum(cost_record, "bytes"),
        "memory_time_us": _memory_sum(cost_record, "time_us"),
        "cycle_formula": _cycle_formula(op, cost_record),
        "cycles": cycles,
        "acc_cycles": _fmt_float(acc_cycles) if cost_record is not None else "",
        "time_formula": _time_formula(op, cost_record, arc_config),
        "time_us": time_us,
        "review_status": "OK" if cost_record is not None else "CHECK",
        "review_comment": _tile_review_comment(node, op),
    }


def _sum_row(
    case_id: str,
    torch_op_id: str,
    node: NodeInfo,
    child_names: list[str],
    acc_cycles: float,
    acc_time: float,
    acc_memory_bytes: float,
    acc_memory_time: float,
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "torch_op_id": torch_op_id,
        "row_type": "sum",
        "level": 4,
        "parent": torch_op_id,
        "name": f"{node.op}_total_compute",
        "source_expr": f"{_source_expr(node)} total compute",
        "input": " + ".join(child_names),
        "output": _shape_dtype_list(node.output_shapes, node.output_dtypes),
        "model_expr": "sum child TileOp cycles",
        "tileop_code": " + ".join(child_names),
        "workload": f"{len(child_names)} child tileops",
        "memory_path": "",
        "memory_bytes": _fmt_float(acc_memory_bytes),
        "memory_time_us": _fmt_float(acc_memory_time),
        "cycle_formula": "sum(child cycles)",
        "cycles": _fmt_float(acc_cycles),
        "acc_cycles": _fmt_float(acc_cycles),
        "time_formula": "sum(child time_us)",
        "time_us": _fmt_float(acc_time),
        "review_status": "OK",
        "review_comment": "sum层：检查总结构是否存在漏加、重复加或加和口径问题",
    }


def _memory_row(
    case_id: str,
    torch_op_id: str,
    node: NodeInfo,
    op: OpNode,
    *,
    parent: str,
    name: str,
    memory_record: dict[str, Any],
) -> dict[str, Any]:
    tensor = memory_record.get("tensor") or {}
    tensor_desc = _memory_tensor_desc(tensor)
    path = _cost_text(memory_record, "path")
    bytes_value = _cost_float(memory_record, "bytes")
    time_value = _cost_float(memory_record, "time_us")
    return {
        "case_id": case_id,
        "torch_op_id": torch_op_id,
        "row_type": "memory",
        "level": 3,
        "parent": parent,
        "name": name,
        "source_expr": _source_expr(node),
        "input": tensor_desc,
        "output": path,
        "model_expr": _cost_text(memory_record, "reason", "memory"),
        "tileop_code": op.op_code.value,
        "workload": f"bytes={_fmt_float(bytes_value)}" if bytes_value is not None else "",
        "memory_path": path,
        "memory_bytes": _fmt_float(bytes_value),
        "memory_time_us": _fmt_float(time_value),
        "review_status": "OK",
        "review_comment": "memory层：检查访存路径、搬运量和访存时间是否合理",
    }


def _case_id(op_name: str) -> str:
    return Path(str(op_name)).stem or "pytorch_case"


def _source_expr(node: NodeInfo) -> str:
    if node.op == "input":
        return node.name
    target = node.target or node.op
    if target and target != node.op:
        return f"{target} -> {node.op}"
    return node.op


def _semantic_hint(node: NodeInfo) -> str:
    if node.op == "silu":
        return "y = x / (1 + exp(-x))"
    if node.op == "sigmoid":
        return "y = 1 / (1 + exp(-x))"
    return node.op


def _tile_source_expr(op: OpNode) -> str:
    attrs = op.attrs or {}
    scalar = attrs.get("scalar")
    if scalar is not None:
        return f"{op.op_code.value} scalar={scalar}"
    return op.op_code.value


def _tileop_expr(op: OpNode) -> str:
    attrs = op.attrs or {}
    scalar = attrs.get("scalar")
    if scalar is not None:
        return f"{op.op_code.value.upper()}({scalar})"
    return op.op_code.value.upper()


def _workload(op: OpNode, arc_config, symbol_values: dict[str, Any]) -> str:
    tensors = [t for t in (op.outputs or op.inputs) if isinstance(t, TensorRef)]
    if not tensors:
        return ""
    tensor = tensors[0]
    shape = [_resolve_int(dim, symbol_values) for dim in tensor.shape]
    dtype = _dtype(tensor.dtype)
    elems = math.prod(shape) if shape else 1
    if op.op_code in {TileOpCode.GEMM, TileOpCode.MMAD} and len(op.inputs) >= 2:
        a = [_resolve_int(dim, symbol_values) for dim in op.inputs[0].shape]
        b = [_resolve_int(dim, symbol_values) for dim in op.inputs[1].shape]
        m = math.prod(a[:-1])
        k = a[-1]
        n = b[-1]
        return f"M={m}; K={k}; N={n}; dtype={dtype.desc}"
    repeat_bytes = arc_config.vec_config.vec_size_single_repeat.get(dtype)
    if repeat_bytes:
        repeat = math.ceil(elems * dtype.size / repeat_bytes)
        return f"elements={elems}; dtype_size={dtype.size}; repeat=ceil({elems}*{dtype.size}/{repeat_bytes:g})={repeat}"
    return f"elements={elems}; dtype_size={dtype.size}"


def _cycle_formula(op: OpNode, cost_record: dict[str, Any] | None) -> str:
    op_code = _cost_text(cost_record, "op_code", op.op_code.value)
    if op.op_code in {TileOpCode.GEMM, TileOpCode.MMAD}:
        return f"actual tile_op_dispatch cycles; TileOpCode={op_code}; version={_cost_text(cost_record, 'version', '-1')}"
    return f"actual tile_op_dispatch cycles; TileOpCode={op_code}"


def _time_formula(op: OpNode, cost_record: dict[str, Any] | None, arc_config) -> str:
    cycles = _cost_float(cost_record, "cycles")
    if cycles is None:
        return ""
    clock = arc_config.clock_freq if op.op_code in {TileOpCode.GEMM, TileOpCode.MMAD} else arc_config.aiv_clock_freq
    return f"{_fmt_float(cycles)} / {clock:g}"


def _tile_review_comment(node: NodeInfo, op: OpNode) -> str:
    if node.op == "silu" and op.op_code == TileOpCode.EXP:
        return "确认EXP输入来自负号临时量"
    if (op.attrs or {}).get("scalar") is not None:
        return "确认scalar常量被显式保留"
    return "tileop层：检查shape/workload对应的cycle数是否合理"


def _tensor_list(values: list[Any], symbol_values: dict[str, Any]) -> str:
    tensors = [value for value in values if isinstance(value, TensorRef)]
    return "; ".join(_tensor_desc(tensor, symbol_values) for tensor in tensors)


def _tensor_desc(tensor: TensorRef, symbol_values: dict[str, Any]) -> str:
    shape = [_resolve_int(dim, symbol_values) for dim in tensor.shape]
    return f"{tensor.name}: {_dtype(tensor.dtype).desc} {shape}"


def _shape_dtype_list(shapes: list[tuple[int, ...]], dtypes: list[DType]) -> str:
    return "; ".join(f"{_dtype(dtype).desc} {list(shape)}" for shape, dtype in zip(shapes, dtypes))


def _elements_hint(shapes: list[tuple[int, ...]], dtypes: list[DType]) -> str:
    if not shapes:
        return ""
    parts = []
    for shape, dtype in zip(shapes, dtypes):
        elems = math.prod(shape) if shape else 1
        parts.append(f"elements={elems}; dtype_size={_dtype(dtype).size}")
    return "; ".join(parts)


def _resolve_int(value: Any, symbol_values: dict[str, Any]) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        if value in symbol_values:
            return int(symbol_values[value])
        if value.startswith("S") and value[1:].isdigit():
            return int(value[1:])
        if value.isdigit():
            return int(value)
    return int(value)


def _dtype(value: Any) -> DType:
    if isinstance(value, DType):
        return value
    return DType.from_str(str(value))


def _fmt_float(value: Any) -> str:
    if value in (None, ""):
        return ""
    return f"{float(value):.9f}".rstrip("0").rstrip(".")


def _memory_access(cost_record: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not cost_record:
        return []
    return [record for record in cost_record.get("memory_access", []) if isinstance(record, dict)]


def _memory_summary(cost_record: dict[str, Any] | None, key: str) -> str:
    values = [_cost_text(record, key) for record in _memory_access(cost_record)]
    return " + ".join(value for value in values if value)


def _memory_sum(cost_record: dict[str, Any] | None, key: str) -> str:
    values = [_cost_float(record, key) for record in _memory_access(cost_record)]
    present = [value for value in values if value is not None]
    if not present:
        return ""
    return _fmt_float(sum(present))


def _memory_total(cost_record: dict[str, Any] | None, key: str) -> float:
    values = [_cost_float(record, key) for record in _memory_access(cost_record)]
    return sum(value for value in values if value is not None)


def _memory_tensor_desc(tensor: dict[str, Any]) -> str:
    if not tensor:
        return ""
    return f"{tensor.get('name', '')}: {tensor.get('dtype', '')} {tensor.get('shape', '')}".strip()


def _cost_float(cost_record: dict[str, Any] | None, key: str) -> float | None:
    if not cost_record:
        return None
    value = cost_record.get(key)
    if value in (None, ""):
        return None
    return float(value)


def _cost_text(cost_record: dict[str, Any] | None, key: str, default: Any = "") -> str:
    if not cost_record:
        return str(default)
    value = cost_record.get(key, default)
    if value is None:
        return ""
    return str(value)
