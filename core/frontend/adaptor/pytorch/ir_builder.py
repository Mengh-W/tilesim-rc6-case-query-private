"""
Direct IR construction from PyTorch trace data.

Builds KernelIR directly from NodeInfo lists, skipping the DSL source
generation + AST parsing step.
"""

from dataclasses import dataclass, field

from core.common.entity import MemLoc, OpLevel, CoreType
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.core.ir import KernelIR
from core.frontend.ir.core.ir_entity import TensorIR
from core.frontend.ir.core.ir_logistic import OpIR
from core.frontend.ir.core.ir_math import VarExprIR

from core.frontend.adaptor.pytorch.tracer import NodeInfo
from core.frontend.adaptor.pytorch.op_mapper import METADATA_OPS, map_op


# ── Helpers ─────────────────────────────────────────────────────────────────

def _op_default_memloc(tile_op: TileOpCode) -> MemLoc:
    """Return the default output mem_loc for a TileOpCode.

    - AIC-core ops (GEMM, MMAD, CONV2D, ...) -> L0C (Cube)
    - AIV-core ops (ADD, MUL, RELU, ...)     -> UB
    - Host/control ops (ALLOC, VIEW, STORE)  -> GM
    """
    core_units = tile_op.get_core_units()
    if not core_units:  # Host ops (ALLOC, VIEW, STORE, etc.)
        return MemLoc.GM
    first_unit = core_units[0]
    if first_unit.core_type == CoreType.AIC:
        return MemLoc.L0C
    return MemLoc.UB


@dataclass
class IrBuildResult:
    kernel_ir: KernelIR
    variable_ctx: dict = field(default_factory=dict)
    skipped_ops: list[str] = field(default_factory=list)


# ── Public API ──

def build_ir(node_list: list[NodeInfo], op_name: str = "pt_golden",
             final_output_names: list[str] | None = None, strict: bool = True) -> IrBuildResult:
    """Build KernelIR directly from traced PyTorch computation graph.

    Args:
        node_list: Traced computation graph nodes.
        op_name: Name for the traced kernel.
        final_output_names: Names of tensors that are final module outputs (for STORE).
            If None, falls back to backward-traversal heuristic for backward compatibility.
        strict: If True (default), raises ValueError for unmapped ops.
                If False, skips unknown ops with a warning.
    """
    dim_to_symbol, _, symbol_values = _generate_symbols(node_list)
    _bind_dtype_symbol(node_list, symbol_values)

    kernel_ir = KernelIR(name=op_name)
    ops = []
    registry = {}
    skipped_ops = []

    for node in node_list:
        _process_node(node, ops, registry, dim_to_symbol, strict, skipped_ops)

    _emit_store_ops(node_list, ops, registry, final_output_names)
    kernel_ir.add_op(ops)

    return IrBuildResult(kernel_ir=kernel_ir, variable_ctx=symbol_values, skipped_ops=skipped_ops)


# ── Node dispatch ──

def _process_node(node, ops, registry, dim_map, strict=True, skipped_ops=None):
    """Dispatch a single node to the appropriate handler."""
    if node.op == "input":
        _handle_input(node, ops, registry, dim_map)
    elif node.op == "to":
        _handle_to(node, ops, registry, dim_map)
    elif node.op in METADATA_OPS:
        _handle_metadata(node, registry, dim_map)
    else:
        _handle_compute(node, ops, registry, dim_map, strict, skipped_ops)


def _handle_input(node, ops, registry, dim_map):
    """Register an input tensor and emit ALLOC op."""
    for out_name, shape, dt in zip(node.outputs, node.output_shapes, node.output_dtypes):
        tir = TensorIR(
            name=out_name,
            shape=_shape_to_expr(shape, dim_map),
            dtype=dt,
            mem_loc=MemLoc.GM,
        )
        registry[out_name] = tir
        ops.append(OpIR(level=OpLevel.HOST_OP, op_code=TileOpCode.ALLOC,
                        inputs=[], outputs=[tir]))


def _handle_metadata(node, registry, dim_map):
    """Register output tensor with new shape, no compute."""
    if not node.outputs or not node.output_shapes:
        return
    if not node.output_dtypes:
        raise ValueError(f"Node '{node.name}' (op={node.op}) has no output dtype.")
    if node.op == "getitem" and node.inputs:
        out_name = node.outputs[0]
        base = node.inputs[0]
        idx = node.kwargs.get("index")
        tuple_name = f"{base}_{idx}" if idx is not None else None
        if tuple_name in registry:
            registry[out_name] = registry[tuple_name]
            return

    src_mem = registry[node.inputs[0]].mem_loc if node.inputs and node.inputs[0] in registry else MemLoc.GM
    for idx, out_name in enumerate(node.outputs):
        shape = node.output_shapes[idx] if idx < len(node.output_shapes) else node.output_shapes[0]
        dt = node.output_dtypes[idx] if idx < len(node.output_dtypes) else node.output_dtypes[0]
        registry[out_name] = TensorIR(
            name=out_name,
            shape=_shape_to_expr(shape, dim_map),
            dtype=dt, mem_loc=src_mem,
        )


def _handle_to(node, ops, registry, dim_map):
    """Model dtype-changing tensor.to(...) as CAST; pure device/layout to(...) is metadata."""
    if not node.outputs or not node.output_shapes:
        return
    src_name = node.inputs[0] if node.inputs else None
    src_tir = registry.get(src_name)
    if src_tir is None:
        _handle_metadata(node, registry, dim_map)
        return
    dst_dtype = node.output_dtypes[0] if node.output_dtypes else src_tir.dtype
    dst = TensorIR(
        name=node.outputs[0],
        shape=_shape_to_expr(node.output_shapes[0], dim_map),
        dtype=dst_dtype,
        mem_loc=src_tir.mem_loc,
    )
    registry[node.outputs[0]] = dst
    if dst_dtype != src_tir.dtype:
        ops.append(OpIR(level=OpLevel.TENSOR_OP, op_code=TileOpCode.CAST,
                        inputs=[src_tir], outputs=[dst], config={}))


def _handle_compute(node, ops, registry, dim_map, strict=True, skipped_ops=None):
    """Handle a compute node: either direct op or composite expansion."""
    pt_op = node.op
    input_names = node.inputs
    output_name = node.outputs[0] if node.outputs else f"out_{node.name}"
    if not node.output_dtypes:
        raise ValueError(f"Node '{node.name}' (op={node.op}) has no output dtype.")
    dtype = node.output_dtypes[0]
    output_shape = node.output_shapes[0] if node.output_shapes else ()

    mapping = map_op(pt_op, node, dtype, output_shape, input_names, output_name,
                     strict=strict)

    # Lenient mode: unknown op skipped, register output as pass-through
    if mapping.tile_op is None and not mapping.is_expanded:
        from core.common.log_format import logging
        logging.getLogger(__name__).warning(
            f"Skipping unknown op '{pt_op}' in lenient mode for node '{node.name}'"
        )
        if skipped_ops is not None:
            skipped_ops.append(pt_op)
        # Register output tensor with input's mem_loc so downstream nodes resolve
        src_mem = registry[node.inputs[0]].mem_loc if node.inputs and node.inputs[0] in registry else MemLoc.GM
        registry[output_name] = TensorIR(
            name=output_name,
            shape=_shape_to_expr(output_shape, dim_map),
            dtype=dtype, mem_loc=src_mem,
        )
        return

    if mapping.is_expanded:
        _expand_sub_ops(mapping.sub_ops, ops, registry, dtype, output_shape, output_name, dim_map)
    else:
        _emit_direct_op(mapping, node, ops, registry, dim_map)


# ── Direct op ──

def _emit_direct_op(mapping, node, ops, registry, dim_map):
    """Emit a single TileOpCode op from a direct mapping."""
    input_tirs = [registry[n] for n in node.inputs if n in registry]

    # Skip if no resolvable tensor inputs (e.g., scalar mul)
    if not input_tirs:
        if node.output_shapes:
            registry[node.outputs[0]] = TensorIR(
                name=node.outputs[0],
                shape=_shape_to_expr(node.output_shapes[0], dim_map),
                dtype=node.output_dtypes[0],
                mem_loc=_op_default_memloc(mapping.tile_op),
            )
        return

    out_shape = _shape_to_expr(node.output_shapes[0], dim_map) if node.output_shapes else input_tirs[0].shape
    if not node.output_dtypes:
        raise ValueError(f"Node '{node.name}' (op={node.op}) has no output dtype.")
    dtype = node.output_dtypes[0]
    output_tirs = []
    for idx, out_name in enumerate(node.outputs or [node.name]):
        shape = node.output_shapes[idx] if idx < len(node.output_shapes) else node.output_shapes[0]
        dt = node.output_dtypes[idx] if idx < len(node.output_dtypes) else dtype
        tir = TensorIR(
            name=out_name,
            shape=_shape_to_expr(shape, dim_map),
            dtype=dt,
            mem_loc=_op_default_memloc(mapping.tile_op),
        )
        registry[out_name] = tir
        output_tirs.append(tir)
    ops.append(OpIR(level=OpLevel.TENSOR_OP, op_code=mapping.tile_op,
                    inputs=input_tirs, outputs=output_tirs, config=mapping.config))


# ── Composite expansion ──

def _expand_sub_ops(sub_ops, ops, registry, dtype, output_shape, output_name, dim_map):
    """Process sub-ops from a composite op expansion."""
    for sub_op in sub_ops:
        op_code = sub_op[0]

        if op_code == TileOpCode.STORE:
            _emit_sub_store(sub_op, ops, registry)
        elif op_code == TileOpCode.COPY:
            _emit_sub_copy(sub_op, ops, registry)
        else:
            _emit_sub_compute(sub_op, ops, registry, dtype, output_shape, output_name, dim_map)


def _emit_sub_store(sub_op, ops, registry):
    src_tir = registry.get(sub_op[1])
    if src_tir is None:
        raise ValueError(f"store: unknown tensor {sub_op[1]}")
    ops.append(OpIR(level=OpLevel.TENSOR_OP, op_code=TileOpCode.STORE,
                    inputs=[src_tir], outputs=[src_tir]))


def _emit_sub_copy(sub_op, ops, registry):
    dst_name, src_name = sub_op[1], sub_op[2][0]
    src_tir = registry.get(src_name)
    if src_tir is None:
        raise ValueError(f"copy: unknown src tensor {src_name}")
    dst_mem = sub_op[4] if len(sub_op) > 4 else MemLoc.GM
    tir = TensorIR(name=dst_name, shape=src_tir.shape, dtype=src_tir.dtype, mem_loc=dst_mem)
    registry[dst_name] = tir
    ops.append(OpIR(level=OpLevel.TENSOR_OP, op_code=TileOpCode.COPY,
                    inputs=[src_tir], outputs=[tir]))


def _emit_sub_compute(sub_op, ops, registry, dtype, output_shape, output_name, dim_map):
    """Emit a compute sub-op from expansion."""
    op_code, dst_name = sub_op[0], sub_op[1]
    src_names = sub_op[2]
    config = sub_op[3] if len(sub_op) > 3 else {}
    mem_loc = sub_op[4] if len(sub_op) > 4 else _op_default_memloc(op_code)

    src_tirs = _resolve_sub_srcs(src_names, registry)
    if not src_tirs:
        return

    dst_shape = src_tirs[0].shape
    if output_name and dst_name == output_name:
        dst_shape = _shape_to_expr(output_shape, dim_map)

    tir = TensorIR(name=dst_name, shape=dst_shape, dtype=dtype, mem_loc=mem_loc)
    registry[dst_name] = tir

    ops.append(OpIR(level=OpLevel.TENSOR_OP, op_code=op_code,
                    inputs=src_tirs, outputs=[tir], config=config))


def _resolve_sub_srcs(src_names, registry):
    """Resolve sub-op source names to TensorIR objects."""
    result = []
    for sn in src_names:
        if sn in registry:
            result.append(registry[sn])
        elif isinstance(sn, str) and sn.startswith("_"):
            result.append(None)
        else:
            raise ValueError(f"Unknown src tensor in expansion: {sn}")
    return [t for t in result if t is not None]


# ── Store final output ──

def _emit_store_ops(node_list, ops, registry, final_output_names=None):
    """Add STORE ops for final output tensors.

    Uses final_output_names (from tracer) if provided; otherwise falls back
    to backward-traversal heuristic.
    """
    if final_output_names:
        # Store every traced final output; tuple-return graphs can have multiple tensors.
        for out_name in final_output_names:
            if out_name in registry:
                st = registry[out_name]
                ops.append(OpIR(level=OpLevel.TENSOR_OP, op_code=TileOpCode.STORE,
                                inputs=[st], outputs=[st]))
        return

    # Fallback: backward-traversal heuristic
    for node in reversed(node_list):
        if node.op != "input":
            for out_name in node.outputs:
                if out_name in registry:
                    st = registry[out_name]
                    ops.append(OpIR(level=OpLevel.TENSOR_OP, op_code=TileOpCode.STORE,
                                    inputs=[st], outputs=[st]))
            return


# ── Symbol helpers ──

def _generate_symbols(node_list: list[NodeInfo]):
    """Generate dimension symbols from traced shapes. Returns (dim_to_symbol, unique, values)."""
    known_names = set()
    for node in node_list:
        known_names.update(node.outputs)
        known_names.update(node.inputs)

    dim_to_symbol = {}
    symbol_name_to_value = {}
    counter = 0
    for node in node_list:
        for shape in node.input_shapes + node.output_shapes:
            for dim_val in shape:
                if dim_val not in dim_to_symbol:
                    name = f"s{counter}"
                    while name in known_names:
                        name = f"s{counter}_{dim_val}"
                        counter += 1
                    dim_to_symbol[dim_val] = name
                    symbol_name_to_value[name] = dim_val
                    counter += 1

    value_to_symbol = {}
    for n, v in symbol_name_to_value.items():
        if v not in value_to_symbol:
            value_to_symbol[v] = n
    unique = list(value_to_symbol.values())
    return dim_to_symbol, unique, {s: symbol_name_to_value[s] for s in unique}


def _bind_dtype_symbol(node_list, symbol_values):
    """Find the first output dtype and bind it as a symbol."""
    for node in node_list:
        if node.output_dtypes:
            symbol_values["d_type"] = node.output_dtypes[0]
            return


def _shape_to_expr(shape: tuple, dim_to_symbol: dict) -> list[VarExprIR]:
    return [VarExprIR(dim_to_symbol.get(d, f"S{d}")) for d in shape]
