"""
Direct IR construction from PyTorch trace data.

Builds KernelIR directly from NodeInfo lists, skipping the DSL source
generation + AST parsing step.
"""

from dataclasses import dataclass, field
from typing import Any

from core.common.entity import MemLoc, DType, OpLevel
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.core.ir import KernelIR
from core.frontend.ir.core.ir_entity import TensorIR
from core.frontend.ir.core.ir_logistic import OpIR
from core.frontend.ir.core.ir_math import VarExprIR

from core.frontend.adaptor.pytorch.tracer import NodeInfo
from core.frontend.adaptor.pytorch.op_mapper import map_op

# Ops that are metadata-only (handled in tracer, double-check here).
METADATA_OPS = frozenset({
    "view", "reshape", "transpose", "permute", "contiguous",
    "expand", "repeat", "identity", "dropout",
})

# Sub-op type -> TileOpCode for composite expansions.
_SUB_OP_CODE_MAP = {
    "gemm": TileOpCode.GEMM,
    "vadd": TileOpCode.ADD,
    "vsub": TileOpCode.SUB,
    "vmul": TileOpCode.MUL,
    "vdiv": TileOpCode.DIV,
    "vexp": TileOpCode.EXP,
    "vsqrt": TileOpCode.SQRT,
    "reduce_max": TileOpCode.REDUCE_MAX,
    "reduce_sum": TileOpCode.REDUCE_SUM,
    "broadcast": TileOpCode.BROADCAST,
}


@dataclass
class IrBuildResult:
    kernel_ir: KernelIR
    variable_ctx: dict = field(default_factory=dict)


# ── Public API ──

def build_ir(node_list: list[NodeInfo], op_name: str = "pt_golden") -> IrBuildResult:
    """Build KernelIR directly from traced PyTorch computation graph."""
    dim_to_symbol, _, symbol_values = _generate_symbols(node_list)
    _bind_dtype_symbol(node_list, symbol_values)

    kernel_ir = KernelIR(name=op_name)
    ops = []
    registry = {}

    for node in node_list:
        _process_node(node, ops, registry, dim_to_symbol, symbol_values)

    _emit_store_ops(node_list, ops, registry)
    kernel_ir.add_op(ops)

    return IrBuildResult(kernel_ir=kernel_ir, variable_ctx=symbol_values)


# ── Node dispatch ──

def _process_node(node, ops, registry, dim_map, sym_vals):
    """Dispatch a single node to the appropriate handler."""
    if node.op == "input":
        _handle_input(node, ops, registry, dim_map)
    elif node.op in METADATA_OPS:
        _handle_metadata(node, registry, dim_map)
    else:
        _handle_compute(node, ops, registry, dim_map)


def _handle_input(node, ops, registry, dim_map):
    """Register an input tensor and emit ALLOC op."""
    for out_name, shape, dt_str in zip(node.outputs, node.output_shapes, node.output_dtypes):
        tir = TensorIR(
            name=out_name,
            shape=_shape_to_expr(shape, dim_map),
            dtype=_dtype_str_to_enum(dt_str),
            mem_loc=MemLoc.GM,
        )
        registry[out_name] = tir
        ops.append(OpIR(level=OpLevel.HOST_OP, op_code=TileOpCode.ALLOC,
                        inputs=[], outputs=[tir]))


def _handle_metadata(node, registry, dim_map):
    """Register output tensor with new shape, no compute."""
    if not node.outputs or not node.output_shapes:
        return
    out_name = node.outputs[0]
    if not node.output_dtypes:
        raise ValueError(f"Node '{node.name}' (op={node.op}) has no output dtype. "
                         f"Ensure all traced nodes have a determinable dtype.")
    dt = _dtype_str_to_enum(node.output_dtypes[0])
    src_mem = registry[node.inputs[0]].mem_loc if node.inputs and node.inputs[0] in registry else MemLoc.GM
    registry[out_name] = TensorIR(
        name=out_name,
        shape=_shape_to_expr(node.output_shapes[0], dim_map),
        dtype=dt, mem_loc=src_mem,
    )


def _handle_compute(node, ops, registry, dim_map):
    """Handle a compute node: either direct op or composite expansion."""
    pt_op = node.op
    input_names = node.inputs
    output_name = node.outputs[0] if node.outputs else f"out_{node.name}"
    if not node.output_dtypes:
        raise ValueError(f"Node '{node.name}' (op={node.op}) has no output dtype. "
                         f"Ensure all traced nodes have a determinable dtype.")
    dtype = _dtype_str_to_enum(node.output_dtypes[0])
    output_shape = node.output_shapes[0] if node.output_shapes else ()

    mapping = map_op(pt_op, node, dtype, output_shape, input_names, output_name)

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
                dtype=_dtype_str_to_enum(node.output_dtypes[0]),
                mem_loc=mapping.output_memloc,
            )
        return

    out_shape = _shape_to_expr(node.output_shapes[0], dim_map) if node.output_shapes else input_tirs[0].shape
    if not node.output_dtypes:
        raise ValueError(f"Node '{node.name}' (op={node.op}) has no output dtype. "
                         f"Ensure all traced nodes have a determinable dtype.")
    dtype = _dtype_str_to_enum(node.output_dtypes[0])
    tir = TensorIR(name=node.outputs[0], shape=out_shape, dtype=dtype, mem_loc=mapping.output_memloc)
    registry[node.outputs[0]] = tir
    ops.append(OpIR(level=OpLevel.TENSOR_OP, op_code=mapping.tile_op,
                    inputs=input_tirs, outputs=[tir], config=mapping.config))


# ── Composite expansion ──

def _expand_sub_ops(sub_ops, ops, registry, dtype, output_shape, output_name, dim_map):
    """Process sub-ops from a composite op expansion."""
    for sub_op in sub_ops:
        op_type = sub_op[0]

        if op_type == "store":
            _emit_sub_store(sub_op, ops, registry)
        elif op_type == "copy":
            _emit_sub_copy(sub_op, ops, registry)
        else:
            _emit_sub_compute(sub_op, ops, registry, dtype, output_shape, output_name, dim_map)


def _emit_sub_store(sub_op, ops, registry):
    src_tir = registry.get(sub_op[1])
    if src_tir is None:
        raise ValueError(f"store: unknown tensor {sub_op[1]}")
    ops.append(OpIR(level=OpLevel.TENSOR_OP, op_code=TileOpCode.STORE,
                    inputs=[src_tir], outputs=[]))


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
    op_type, dst_name = sub_op[0], sub_op[1]
    src_names = sub_op[2]
    config = sub_op[3] if len(sub_op) > 3 else {}
    mem_loc = sub_op[4] if len(sub_op) > 4 else MemLoc.GM

    src_tirs = _resolve_sub_srcs(src_names, registry)
    if not src_tirs:
        return

    dst_shape = src_tirs[0].shape
    if output_name and dst_name == output_name:
        dst_shape = _shape_to_expr(output_shape, dim_map)

    tir = TensorIR(name=dst_name, shape=dst_shape, dtype=dtype, mem_loc=mem_loc)
    registry[dst_name] = tir

    tile_op = _SUB_OP_CODE_MAP.get(op_type)
    if tile_op is not None:
        ops.append(OpIR(level=OpLevel.TENSOR_OP, op_code=tile_op,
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

def _emit_store_ops(node_list, ops, registry):
    """Add STORE ops for the last non-input tensor."""
    for node in reversed(node_list):
        if node.op != "input":
            for out_name in node.outputs:
                if out_name in registry:
                    st = registry[out_name]
                    ops.append(OpIR(level=OpLevel.TENSOR_OP, op_code=TileOpCode.STORE,
                                    inputs=[st], outputs=[st]))
                    return


# ── Symbol / dtype helpers ──

def _dtype_str_to_enum(dt: str) -> DType:
    m = {
        "FP32": DType.FP32, "FP16": DType.FP16, "BF16": DType.BF16,
        "INT32": DType.INT32, "INT8": DType.INT8,
        "INT64": DType.INT64, "float32": DType.FP32, "float16": DType.FP16,
        "bfloat16": DType.BF16, "int32": DType.INT32, "int8": DType.INT8,
    }
    if dt not in m:
        raise ValueError(
            f"Unknown dtype '{dt}'. Supported: {sorted(m.keys())}. "
            f"Ensure your model uses a supported dtype (FP16, FP32, BF16, INT32, INT8)."
        )
    return m[dt]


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

    value_to_symbol = {v: n for n, v in symbol_name_to_value.items() if v not in dict.__new__(dict)}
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
            symbol_values["d_type"] = _dtype_str_to_enum(node.output_dtypes[0])
            return


def _shape_to_expr(shape: tuple, dim_to_symbol: dict) -> list[VarExprIR]:
    return [VarExprIR(dim_to_symbol.get(d, f"S{d}")) for d in shape]
