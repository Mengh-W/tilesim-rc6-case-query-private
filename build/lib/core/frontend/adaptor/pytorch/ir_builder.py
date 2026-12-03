"""
Direct TS-MIR construction from PyTorch trace data.
"""

from dataclasses import dataclass, field

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.mir_utils import OpNode, TensorRef, adaptor_nodes_to_mir
from core.frontend.ir.mir.core import Module

from core.frontend.adaptor.pytorch.tracer import NodeInfo
from core.frontend.adaptor.pytorch.op_mapper import METADATA_OPS, map_op


# ── Helpers ─────────────────────────────────────────────────────────────────

# 别名类 metadata op：输出沿用输入 tensor 名（MIR 跟踪器里保持同一 tensor 身份）
ALIAS_METADATA_OPS = frozenset({
    "view", "reshape", "contiguous", "identity", "detach",
})

# 无张量输入的生成类 op：仍要发 compute 节点让后端计费
INPUTLESS_TILE_OPS = frozenset({
    TileOpCode.RANGE,
    TileOpCode.RANDOM_UNIFORM,
    TileOpCode.VEC_DUP,
})


@dataclass
class MirBuildResult:
    module: Module
    variable_ctx: dict = field(default_factory=dict)
    skipped_ops: list[str] = field(default_factory=list)
    mapping_records: list[dict] = field(default_factory=list)


def build_mir(node_list: list[NodeInfo], op_name: str = "pt_golden",
             final_output_names: list[str] | None = None,
             strict: bool = True) -> MirBuildResult:
    """Build TS-MIR directly from traced PyTorch computation graph."""
    ops, symbol_values = build_nodes(node_list, final_output_names=final_output_names, strict=strict)
    module = adaptor_nodes_to_mir(op_name, ops, dynamic_shape=symbol_values)
    return MirBuildResult(module=module, variable_ctx=symbol_values)


def build_nodes(node_list: list[NodeInfo],
                final_output_names: list[str] | None = None,
                strict: bool = True) -> tuple[list[OpNode], dict]:
    """Build adaptor parser nodes from traced PyTorch computation graph."""
    dim_to_symbol, _, symbol_values = _generate_symbols(node_list)
    _bind_dtype_symbol(node_list, symbol_values)

    ops = []
    registry = {}

    for node in node_list:
        _process_node(node, ops, registry, dim_to_symbol, symbol_values, strict=strict)

    _emit_store_ops(node_list, ops, registry, final_output_names)
    ops = _normalize_int8_gemm_cpu_emulation(ops)
    return ops, symbol_values


def _normalize_int8_gemm_cpu_emulation(ops: list[OpNode]) -> list[OpNode]:
    """Recover hardware INT8 GEMM from a CPU-safe INT64 emulation pattern.

    Pure-Torch CPU goldens widen both INT8 operands to INT64 before ``matmul``
    so integer accumulation cannot wrap in INT8. Ascend Cube executes that
    pattern as INT8 x INT8 with a wider accumulator; treating the widened FX
    tensors as hardware INT64 operands therefore selects a nonexistent Cube
    configuration.

    Rewrite only when *both* GEMM operands are outputs of immediate
    INT8-to-INT64 CASTs. Genuine INT64 GEMMs remain untouched. A simulation
    CAST is removed only when the GEMM is its sole consumer, so other users of
    the widened value preserve their original dataflow.
    """
    producer_by_tensor = {
        id(output): op
        for op in ops
        for output in op.outputs
        if isinstance(output, TensorRef)
    }
    consumer_count: dict[int, int] = {}
    for op in ops:
        for input_tensor in op.inputs:
            if isinstance(input_tensor, TensorRef):
                key = id(input_tensor)
                consumer_count[key] = consumer_count.get(key, 0) + 1

    removable_casts: set[int] = set()
    normalized_accumulators: set[int] = set()
    for op in ops:
        if op.op_code != TileOpCode.GEMM or len(op.inputs) != 2:
            continue
        cast_ops = [producer_by_tensor.get(id(tensor)) for tensor in op.inputs]
        if not all(
            cast_op is not None
            and cast_op.op_code == TileOpCode.CAST
            and len(cast_op.inputs) == 1
            and len(cast_op.outputs) == 1
            and cast_op.inputs[0].dtype == DType.INT8
            and cast_op.outputs[0].dtype == DType.INT64
            for cast_op in cast_ops
        ):
            continue

        op.inputs = [cast_op.inputs[0] for cast_op in cast_ops]
        for output in op.outputs:
            if isinstance(output, TensorRef):
                output.dtype = DType.INT32
                normalized_accumulators.add(id(output))
        for cast_op in cast_ops:
            if consumer_count.get(id(cast_op.outputs[0]), 0) == 1:
                removable_casts.add(id(cast_op))

    # CPU golden also widens INT32 bias to INT64 before adding it to the
    # emulated accumulator. Hardware keeps both sides in INT32 until dequant.
    for op in ops:
        if op.op_code != TileOpCode.ADD or len(op.inputs) != 2:
            continue
        for bias_idx, bias_tensor in enumerate(op.inputs):
            accum_tensor = op.inputs[1 - bias_idx]
            bias_cast = producer_by_tensor.get(id(bias_tensor))
            if (
                id(accum_tensor) not in normalized_accumulators
                or bias_cast is None
                or bias_cast.op_code != TileOpCode.CAST
                or len(bias_cast.inputs) != 1
                or len(bias_cast.outputs) != 1
                or bias_cast.inputs[0].dtype != DType.INT32
                or bias_cast.outputs[0].dtype != DType.INT64
            ):
                continue
            op.inputs[bias_idx] = bias_cast.inputs[0]
            for output in op.outputs:
                if isinstance(output, TensorRef):
                    output.dtype = DType.INT32
                    normalized_accumulators.add(id(output))
            if consumer_count.get(id(bias_cast.outputs[0]), 0) == 1:
                removable_casts.add(id(bias_cast))
            break

    return [op for op in ops if id(op) not in removable_casts]


# ── Node dispatch ──

def _process_node(node, ops, registry, dim_map, symbol_values, strict=True):
    """Dispatch a single node to the appropriate handler.

    conv1d/conv2d/convolution 走 composite expansion（im2col+GEMM proxy），
    conv3d/conv_transpose2d 走 DIRECT_MAP 直接映射 —— 与 op_mapper 的
    classify_op 保持一致（master 的 _handle_conv 全量直发与注册表冲突，弃用）。
    """
    if node.op == "input":
        _handle_input(node, ops, registry, dim_map)
    elif node.op == "to":
        _handle_to(node, ops, registry, dim_map)
    elif node.op in METADATA_OPS:
        _handle_metadata(node, registry, dim_map)
    else:
        _handle_compute(node, ops, registry, dim_map, symbol_values, strict=strict)


def _handle_input(node, ops, registry, dim_map):
    """Register an input tensor and emit ALLOC op."""
    for out_name, shape, dt in zip(node.outputs, node.output_shapes, node.output_dtypes):
        tir = TensorRef(
            name=out_name,
            shape=_shape_to_expr(shape, dim_map),
            dtype=dt,
            mem_loc=MemLoc.GM,
        )
        registry[out_name] = tir
        ops.append(OpNode(op_code=TileOpCode.ALLOC, inputs=[], outputs=[tir]))


def _handle_metadata(node, registry, dim_map):
    """Register output tensor with new shape, no compute."""
    if not node.outputs or not node.output_shapes:
        return
    if not node.output_dtypes:
        raise ValueError(f"Node '{node.name}' (op={node.op}) has no output dtype.")
    # getitem：export/FX 图里 getitem 输出可能是已注册的 tuple/list 元素，直接别名
    if node.op == "getitem" and node.inputs:
        out_name = node.outputs[0]
        base = node.inputs[0]
        idx = _metadata_getitem_index(node)
        tuple_name = f"{base}_{idx}" if idx is not None else None
        if tuple_name in registry:
            registry[out_name] = registry[tuple_name]
            return

    src_tir = registry.get(node.inputs[0]) if node.inputs else None
    src_mem = src_tir.mem_loc if src_tir is not None else MemLoc.GM
    for idx, out_name in enumerate(node.outputs):
        shape = node.output_shapes[idx] if idx < len(node.output_shapes) else node.output_shapes[0]
        dt = node.output_dtypes[idx] if idx < len(node.output_dtypes) else node.output_dtypes[0]
        tensor_name = src_tir.name if src_tir is not None and node.op in ALIAS_METADATA_OPS else out_name
        registry[out_name] = TensorRef(
            name=tensor_name,
            shape=_shape_to_expr(shape, dim_map),
            dtype=dt, mem_loc=src_mem,
        )


def _metadata_getitem_index(node):
    """Return tuple/list getitem index captured by export or legacy trace."""
    if node.kwargs.get("index") is not None:
        return node.kwargs["index"]
    args = node.kwargs.get("_args") or []
    if args and isinstance(args[0], int):
        return args[0]
    return None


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
    dst = TensorRef(
        name=node.outputs[0],
        shape=_shape_to_expr(node.output_shapes[0], dim_map),
        dtype=dst_dtype,
        mem_loc=src_tir.mem_loc,
    )
    registry[node.outputs[0]] = dst
    if dst_dtype != src_tir.dtype:
        ops.append(OpNode(op_code=TileOpCode.CAST, inputs=[src_tir], outputs=[dst]))


def _handle_compute(node, ops, registry, dim_map, symbol_values, strict=True):
    """Handle a compute node: either direct op or composite expansion."""
    pt_op = node.op
    input_names = node.inputs
    output_name = node.outputs[0] if node.outputs else f"out_{node.name}"
    if not node.output_dtypes:
        raise ValueError(f"Node '{node.name}' (op={node.op}) has no output dtype.")
    dtype = node.output_dtypes[0]
    output_shape = node.output_shapes[0] if node.output_shapes else ()

    mapping = map_op(pt_op, node, dtype, output_shape, input_names, output_name, strict=strict)

    # Lenient / frontend-only skip: unknown op was recognized but not mapped
    # (e.g. strict=False, or a FRONTEND_ONLY op). Register a pass-through output
    # tensor so downstream nodes still resolve their inputs.
    if mapping.tile_op is None and not mapping.is_expanded:
        src_mem = registry[node.inputs[0]].mem_loc if node.inputs and node.inputs[0] in registry else MemLoc.GM
        registry[output_name] = TensorRef(
            name=output_name,
            shape=_shape_to_expr(output_shape, dim_map),
            dtype=dtype, mem_loc=src_mem,
        )
        return

    if mapping.is_expanded:
        sub_ops = _namespace_sub_ops(
            mapping.sub_ops,
            node.name,
            input_names,
            output_name,
            output_names=node.outputs,
        )
        _expand_sub_ops(sub_ops, ops, registry, dtype, output_shape, output_name, dim_map, symbol_values)
    else:
        _emit_direct_op(mapping, node, ops, registry, dim_map)


# ── Direct op ──

def _emit_direct_op(mapping, node, ops, registry, dim_map):
    """Emit a single TileOpCode op from a direct mapping."""
    input_tirs = [] if mapping.tile_op == TileOpCode.VEC_DUP else [registry[n] for n in node.inputs if n in registry]

    # GEMM 只建模两个矩阵操作数。linear(x, w, bias) / addmm(bias, m1, m2) 的
    # 第三个 tensor（bias/self）不参与 cube GEMM cost，近似不单独建模 bias 加法。
    if mapping.tile_op == TileOpCode.GEMM and len(input_tirs) > 2:
        if node.op == "addmm":
            input_tirs = input_tirs[1:3]
        else:
            input_tirs = input_tirs[:2]

    # Skip if no resolvable tensor inputs (e.g., scalar mul).
    # Tensor factories such as arange have scalar-only arguments and therefore
    # no tensor inputs, but still emit a real compute node.
    if not input_tirs:
        # 显式工厂类 op：arange/eye 直接发 compute 节点（带显式 memloc/attrs）。
        if mapping.tile_op in {TileOpCode.RANGE, TileOpCode.EYE} and node.output_shapes and node.output_dtypes:
            tir = TensorRef(
                name=node.outputs[0],
                shape=_shape_to_expr(node.output_shapes[0], dim_map),
                dtype=node.output_dtypes[0],
                mem_loc=mapping.output_memloc,
            )
            registry[node.outputs[0]] = tir
            ops.append(OpNode(op_code=mapping.tile_op, inputs=[], outputs=[tir], attrs=mapping.config))
            return
        if node.output_shapes:
            # 其他无输入 op（zeros/ones/full 等）：注册输出；INPUTLESS 类发 compute 节点计费。
            tir = TensorRef(
                name=node.outputs[0],
                shape=_shape_to_expr(node.output_shapes[0], dim_map),
                dtype=node.output_dtypes[0],
                mem_loc=mapping.output_memloc,
            )
            registry[node.outputs[0]] = tir
            if mapping.tile_op in INPUTLESS_TILE_OPS:
                ops.append(OpNode(op_code=mapping.tile_op, inputs=[], outputs=[tir], attrs=mapping.config))
        return

    out_shape = _shape_to_expr(node.output_shapes[0], dim_map) if node.output_shapes else input_tirs[0].shape
    if not node.output_dtypes:
        raise ValueError(f"Node '{node.name}' (op={node.op}) has no output dtype.")
    dtype = node.output_dtypes[0]
    # 多输出 direct op（tuple 返回图）：逐个注册输出并一起挂在 OpNode 上
    output_tirs = []
    for idx, out_name in enumerate(node.outputs or [node.name]):
        # ATen masked_fill_ returns the mutated self tensor. Reuse the input
        # TensorRef so downstream users observe the in-place alias in MIR.
        if (
            node.op in {"masked_fill_", "bitwise_and_"}
            and idx == 0
            and input_tirs
            and node.inputs
            and out_name == node.inputs[0]
        ):
            tir = input_tirs[0]
            registry[out_name] = tir
            output_tirs.append(tir)
            continue
        shape = node.output_shapes[idx] if idx < len(node.output_shapes) else node.output_shapes[0]
        dt = node.output_dtypes[idx] if idx < len(node.output_dtypes) else dtype
        tir = TensorRef(
            name=out_name,
            shape=_shape_to_expr(shape, dim_map),
            dtype=dt,
            mem_loc=mapping.output_memloc,
        )
        registry[out_name] = tir
        output_tirs.append(tir)
    ops.append(OpNode(op_code=mapping.tile_op, inputs=input_tirs, outputs=output_tirs, attrs=mapping.config))


# ── Composite expansion ──

def _expand_sub_ops(sub_ops, ops, registry, dtype, output_shape, output_name, dim_map, symbol_values):
    """Process sub-ops from a composite op expansion."""
    for sub_op in sub_ops:
        op_code = sub_op[0]

        if op_code == TileOpCode.STORE:
            _emit_sub_store(sub_op, ops, registry)
        elif op_code == TileOpCode.COPY:
            _emit_sub_copy(sub_op, ops, registry, dim_map, symbol_values)
        else:
            _emit_sub_compute(sub_op, ops, registry, dtype, output_shape, output_name, dim_map, symbol_values)


def _namespace_sub_ops(sub_ops, node_name, input_names, output_name, output_names=None):
    """Make expansion-local temporary tensor names unique per PyTorch node.

    Gamma expansions use simple names like ``convolution_im2col`` or ``fia_qk``.
    That is fine for one node, but repeated composite ops in one FX graph would
    otherwise alias those temporaries in the MIR/cache trackers.
    """
    formal_outputs = set(output_names or [output_name])
    produced = {
        sub_op[1]
        for sub_op in sub_ops
        if len(sub_op) > 1 and isinstance(sub_op[1], str) and sub_op[1] not in formal_outputs
    }
    external = set(input_names or [])

    def rename(name):
        if not isinstance(name, str):
            return name
        if name in external or name in formal_outputs or name.startswith("_"):
            return name
        if name in produced:
            return f"__{node_name}_{name}"
        return name

    rewritten = []
    for sub_op in sub_ops:
        if len(sub_op) < 3:
            rewritten.append(sub_op)
            continue
        op_code, dst_name, src_names = sub_op[0], rename(sub_op[1]), [rename(src) for src in sub_op[2]]
        rewritten.append((op_code, dst_name, src_names, *sub_op[3:]))
    return rewritten


def _emit_sub_store(sub_op, ops, registry):
    src_tir = registry.get(sub_op[1])
    if src_tir is None:
        raise ValueError(f"store: unknown tensor {sub_op[1]}")
    ops.append(OpNode(op_code=TileOpCode.STORE, inputs=[src_tir], outputs=[]))


def _emit_sub_copy(sub_op, ops, registry, dim_map, symbol_values):
    dst_name, src_name = sub_op[1], sub_op[2][0]
    src_tir = registry.get(src_name)
    if src_tir is None:
        raise ValueError(f"copy: unknown src tensor {src_name}")
    dst_mem = sub_op[4] if len(sub_op) > 4 else MemLoc.GM
    config = sub_op[3] if len(sub_op) > 3 else {}
    dst_shape = _view_shape(config, src_tir.shape, dim_map, symbol_values)
    dst_dtype = config.get("_output_dtype") if config else None
    if dst_dtype is None:
        dst_dtype = src_tir.dtype
    tir = TensorRef(name=dst_name, shape=dst_shape, dtype=dst_dtype, mem_loc=dst_mem)
    registry[dst_name] = tir
    ops.append(OpNode(op_code=TileOpCode.COPY, inputs=[src_tir], outputs=[tir]))


def _emit_sub_compute(sub_op, ops, registry, dtype, output_shape, output_name, dim_map, symbol_values):
    """Emit a compute sub-op from expansion.

    Honors ``_output_shape`` / ``_output_dtype`` carried in the expansion config
    so view-like reshapes (im2col, gather-index construction, attention reshapes)
    produce correctly-shaped intermediate tensors — required by migrated gamma
    expansions. Returns a TS-MIR ``OpNode`` compatible with ``adaptor_nodes_to_mir``.
    """
    op_code, dst_name = sub_op[0], sub_op[1]
    src_names = sub_op[2]
    config = sub_op[3] if len(sub_op) > 3 else {}
    mem_loc = sub_op[4] if len(sub_op) > 4 else MemLoc.GM

    src_tirs = _resolve_sub_srcs(src_names, registry)

    # Inputless factory ops produce an output tensor
    # without any input tensor; register it so downstream sub-ops resolve.
    if not src_tirs and op_code in (
        TileOpCode.RANGE, TileOpCode.RANDOM_UNIFORM, TileOpCode.RANDOM_NORMAL,
        TileOpCode.VEC_DUP,
    ):
        dst_shape = _view_shape(config, [], dim_map, symbol_values)
        dt = config.get("_output_dtype")
        if dt is None:
            dt = dtype
        tir = TensorRef(name=dst_name, shape=dst_shape, dtype=dt, mem_loc=mem_loc)
        registry[dst_name] = tir
        ops.append(OpNode(op_code=op_code, inputs=[], outputs=[tir], attrs=config))
        return
    if not src_tirs:
        return
    if op_code == TileOpCode.CAST:
        mem_loc = src_tirs[0].mem_loc

    dst_shape = src_tirs[0].shape
    if output_name and dst_name == output_name:
        dst_shape = _shape_to_expr(output_shape, dim_map)
    if config and config.get("_output_shape") is not None:
        dst_shape = _view_shape(config, src_tirs[0].shape, dim_map, symbol_values)

    dt = config.get("_output_dtype") if config else None
    if dt is None:
        dt = dtype

    tir = TensorRef(name=dst_name, shape=dst_shape, dtype=dt, mem_loc=mem_loc)
    registry[dst_name] = tir

    ops.append(OpNode(op_code=op_code, inputs=src_tirs, outputs=[tir], attrs=config))


def _view_shape(config, fallback_shape, dim_map, symbol_values):
    """Resolve a sub-op ``_output_shape`` spec to a list of sym-expr strings.

    Mirrors the tracer's string-based shape convention (see ``_shape_to_expr``).
    Spec entries may be an int (mapped via ``dim_map`` to a symbol name when the
    dim appeared in the traced shapes; otherwise the concrete int is kept), a
    string (used verbatim), or a list/tuple thereof. Returns ``fallback_shape``
    when no ``_output_shape`` is present.
    """
    spec = config.get("_output_shape") if config else None
    if spec is None:
        return fallback_shape
    if isinstance(spec, (list, tuple)):
        return [_sym_for_dim(d, dim_map) for d in spec]
    return [_sym_for_dim(spec, dim_map)]


def _sym_for_dim(dim, dim_map):
    """Map a dimension value/symbol to a sym-expr string used in TensorRef shapes."""
    if isinstance(dim, str):
        return dim
    return dim_map.get(dim, dim)


def _resolve_sub_srcs(src_names, registry):
    """Resolve sub-op source names to TensorRef objects."""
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

    Uses ``final_output_names`` (from the export frontend) when provided; otherwise
    falls back to the backward-traversal heuristic for backward compatibility.
    """
    if final_output_names:
        # Store every traced final output; tuple-return graphs can have multiple tensors.
        for out_name in final_output_names:
            for store_name in _resolve_final_store_names(out_name, registry):
                st = registry[store_name]
                ops.append(OpNode(op_code=TileOpCode.STORE, inputs=[st], outputs=[st]))
        return
    for node in reversed(node_list):
        if node.op != "input":
            for out_name in node.outputs:
                if out_name in registry:
                    st = registry[out_name]
                    ops.append(OpNode(op_code=TileOpCode.STORE, inputs=[st], outputs=[st]))
            return


def _resolve_final_store_names(out_name, registry):
    if out_name in registry:
        return [out_name]
    prefix = f"{out_name}_"
    return sorted(name for name in registry if name.startswith(prefix))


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


def _shape_to_expr(shape: tuple, dim_to_symbol: dict) -> list[str]:
    return [dim_to_symbol.get(d, f"S{d}") for d in shape]
