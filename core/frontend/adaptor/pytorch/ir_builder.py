"""
Direct IR construction from PyTorch trace data.

Builds KernelIR directly from NodeInfo lists, skipping the DSL source
generation + AST parsing step. Used by pipeline.py for end-to-end evaluation.
"""

from dataclasses import dataclass, field
from typing import Any, Optional

from core.common.entity import MemLoc, DType, OpLevel
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.core.ir import KernelIR
from core.frontend.ir.core.ir_entity import TensorIR
from core.frontend.ir.core.ir_logistic import OpIR
from core.frontend.ir.core.ir_math import VarExprIR

from core.frontend.adaptor.pytorch.tracer import NodeInfo
from core.frontend.adaptor.pytorch.op_mapper import map_op


@dataclass
class IrBuildResult:
    kernel_ir: KernelIR
    variable_ctx: dict = field(default_factory=dict)


def _dtype_str_to_enum(dt: str) -> DType:
    m = {
        "FP32": DType.FP32, "FP16": DType.FP16, "BF16": DType.BF16,
        "INT32": DType.INT32, "INT8": DType.INT8,
        "INT64": DType.INT64, "float32": DType.FP32, "float16": DType.FP16,
        "bfloat16": DType.BF16, "int32": DType.INT32, "int8": DType.INT8,
    }
    return m.get(dt, DType.FP16)


def _generate_symbols(node_list: list[NodeInfo]) -> tuple[dict, list[str], dict[str, Any]]:
    """
    Generate dimension symbols from traced shapes.

    Returns:
        dim_to_symbol: map from dim_value -> symbol_name
        unique_symbols: ordered list of unique symbol names
        symbol_values: dict of symbol_name -> concrete value (for variable_ctx)
    """
    symbol_name_to_value = {}
    dim_to_symbol = {}
    known_names = set()

    for node in node_list:
        for out_name in node.outputs:
            known_names.add(out_name)
        for inp_name in node.inputs:
            known_names.add(inp_name)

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
    for name, val in symbol_name_to_value.items():
        if val not in value_to_symbol:
            value_to_symbol[val] = name

    unique_symbols = list(value_to_symbol.values())
    symbol_values = {s: symbol_name_to_value[s] for s in unique_symbols}

    return dim_to_symbol, unique_symbols, symbol_values


def _shape_to_expr(shape: tuple, dim_to_symbol: dict) -> list[VarExprIR]:
    """Convert a concrete shape tuple to a list of VarExprIR symbols."""
    result = []
    for dim_val in shape:
        sym_name = dim_to_symbol.get(dim_val, f"S{dim_val}")
        result.append(VarExprIR(sym_name))
    return result


def _dtype_to_expr(dt_str: str) -> DType:
    return _dtype_str_to_enum(dt_str)


def build_ir(node_list: list[NodeInfo], op_name: str = "pt_golden") -> IrBuildResult:
    """
    Build KernelIR directly from traced PyTorch computation graph.

    Args:
        node_list: List of NodeInfo from trace_model() or create_mock_graph_example()
        op_name: Name for the kernel

    Returns:
        IrBuildResult with kernel_ir and variable_ctx for symbol binding
    """
    dim_to_symbol, _, symbol_values = _generate_symbols(node_list)

    dtype_symbol_name = "d_type"
    for node in node_list:
        if node.output_dtypes:
            dt = _dtype_str_to_enum(node.output_dtypes[0])
            symbol_values[dtype_symbol_name] = dt
            break

    kernel_ir = KernelIR(name=op_name)
    op_ir_list = []
    tensor_registry = {}

    for node in node_list:
        if node.op == "input":
            for out_name, shape, dt_str in zip(
                node.outputs, node.output_shapes, node.output_dtypes
            ):
                tir = TensorIR(
                    name=out_name,
                    shape=_shape_to_expr(shape, dim_to_symbol),
                    dtype=_dtype_to_expr(dt_str),
                    mem_loc=MemLoc.GM,
                )
                tensor_registry[out_name] = tir
                op_ir_list.append(OpIR(
                    level=OpLevel.HOST_OP,
                    op_code=TileOpCode.ALLOC,
                    inputs=[],
                    outputs=[tir],
                ))
            continue

        pt_op = node.op
        input_names = node.inputs
        output_name = node.outputs[0] if node.outputs else f"out_{node.name}"

        output_shape = node.output_shapes[0] if node.output_shapes else ()
        dtype_str = node.output_dtypes[0] if node.output_dtypes else "FP16"
        dtype = _dtype_to_expr(dtype_str)

        # Metadata ops: register output tensor with new shape, no compute
        if pt_op in ("view", "reshape", "transpose", "permute", "contiguous",
                      "expand", "repeat", "identity", "dropout"):
            if node.output_shapes:
                out_tir = TensorIR(
                    name=output_name,
                    shape=_shape_to_expr(node.output_shapes[0], dim_to_symbol),
                    dtype=dtype,
                    mem_loc=tensor_registry[input_names[0]].mem_loc if input_names and input_names[0] in tensor_registry else MemLoc.UB,
                )
                tensor_registry[output_name] = out_tir
            continue

        mapping = map_op(pt_op, node, dtype, output_shape, input_names, output_name)

        if mapping.is_expanded:
            for sub_op in mapping.sub_ops:
                op_type = sub_op[0]

                if op_type == "store":
                    src_name = sub_op[1]
                    src_tir = tensor_registry.get(src_name)
                    if src_tir is None:
                        raise ValueError(f"store: unknown tensor {src_name}")
                    op_ir_list.append(OpIR(
                        level=OpLevel.TENSOR_OP,
                        op_code=TileOpCode.STORE,
                        inputs=[src_tir],
                        outputs=[],
                    ))
                    continue

                if op_type == "copy":
                    dst_name, src_name = sub_op[1], sub_op[2][0]
                    src_tir = tensor_registry.get(src_name)
                    dst_mem = sub_op[4] if len(sub_op) > 4 else MemLoc.UB
                    src_mem = sub_op[5] if len(sub_op) > 5 else MemLoc.UB
                    if src_tir is None:
                        raise ValueError(f"copy: unknown src tensor {src_name}")
                    tir = TensorIR(
                        name=dst_name,
                        shape=src_tir.shape,
                        dtype=src_tir.dtype,
                        mem_loc=dst_mem,
                    )
                    tensor_registry[dst_name] = tir
                    op_ir_list.append(OpIR(
                        level=OpLevel.TENSOR_OP,
                        op_code=TileOpCode.COPY,
                        inputs=[src_tir],
                        outputs=[tir],
                    ))
                    continue

                dst_name = sub_op[1]
                src_names = sub_op[2]
                config = sub_op[3] if len(sub_op) > 3 else {}
                mem_loc = sub_op[4] if len(sub_op) > 4 else MemLoc.UB

                src_tirs = []
                for sn in src_names:
                    if sn in tensor_registry:
                        src_tirs.append(tensor_registry[sn])
                    elif isinstance(sn, str) and sn.startswith("_"):
                        src_tirs.append(None)
                    else:
                        raise ValueError(f"Unknown src tensor in expansion: {sn}")

                dst_shape = src_tirs[0].shape if src_tirs else []
                if output_name and dst_name == output_name:
                    dst_shape = _shape_to_expr(output_shape, dim_to_symbol)

                tir = TensorIR(
                    name=dst_name,
                    shape=dst_shape,
                    dtype=dtype,
                    mem_loc=mem_loc,
                )
                tensor_registry[dst_name] = tir

                real_srcs = [t for t in src_tirs if t is not None]
                if not real_srcs:
                    continue

                op_code_map = {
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

                tile_op = op_code_map.get(op_type)
                if tile_op is None:
                    continue

                op_ir_list.append(OpIR(
                    level=OpLevel.TENSOR_OP,
                    op_code=tile_op,
                    inputs=real_srcs,
                    outputs=[tir],
                    config=config,
                ))
        else:
            input_tirs = []
            for inp_name in input_names:
                if inp_name in tensor_registry:
                    input_tirs.append(tensor_registry[inp_name])

            # Skip ops with no resolvable tensor inputs (e.g., scalar mul)
            if not input_tirs:
                if node.output_shapes:
                    out_shape = _shape_to_expr(node.output_shapes[0], dim_to_symbol)
                    tir = TensorIR(
                        name=output_name, shape=out_shape, dtype=dtype,
                        mem_loc=mapping.output_memloc,
                    )
                    tensor_registry[output_name] = tir
                continue

            if not node.output_shapes:
                output_shape = input_tirs[0].shape
            else:
                output_shape = _shape_to_expr(node.output_shapes[0], dim_to_symbol)

            tir = TensorIR(
                name=output_name,
                shape=output_shape,
                dtype=dtype,
                mem_loc=mapping.output_memloc,
            )
            tensor_registry[output_name] = tir

            op_ir_list.append(OpIR(
                level=OpLevel.TENSOR_OP,
                op_code=mapping.tile_op,
                inputs=input_tirs,
                outputs=[tir],
                config=mapping.config,
            ))

    # STORE the last non-input tensor back to GM
    store_tensors = []
    for node in reversed(node_list):
        if node.op != "input":
            for out_name in node.outputs:
                if out_name in tensor_registry:
                    store_tensors.append(tensor_registry[out_name])
                    break
            break

    for st in store_tensors:
        op_ir_list.append(OpIR(
            level=OpLevel.TENSOR_OP,
            op_code=TileOpCode.STORE,
            inputs=[st],
            outputs=[st],
        ))

    kernel_ir.add_op(op_ir_list)

    return IrBuildResult(
        kernel_ir=kernel_ir,
        variable_ctx=symbol_values,
    )
