# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from __future__ import annotations

from typing import Any

from core.backend.theoretical_costmodel.logical_graph.graph import LogicalOp, LogicalOpGraph, LogicalTensor
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.core import ForOp, FuncOp, IfOp, MirNode, MirOp, Module, TaskOp, Value
from core.frontend.ir.mir.op_defs import get_op_def


_IGNORED_OPS = {
    "ts.alloc",
    "ts.barrier_all",
    "ts.channel_push",
    "ts.channel_pop",
}


def mir_to_logical_graph(module: Module) -> LogicalOpGraph:
    if not module.funcs:
        raise ValueError("TS-MIR module does not contain any function")

    func = module.funcs[0]
    converter = _MirToLogicalGraph(func)
    return converter.convert()


class _MirToLogicalGraph:
    def __init__(self, func: FuncOp):
        self.func = func
        self.graph = LogicalOpGraph(name=func.name)
        self._func_arg_names = {arg.name for arg in func.args}

    def convert(self) -> LogicalOpGraph:
        for arg in self.func.args:
            tensor = self._tensor(arg, is_func_arg=True)
            self.graph.inputs[tensor.name] = tensor
            self.graph.outputs[tensor.name] = tensor
            self.graph.tensors[tensor.name] = tensor

        self._lower_nodes(self.func.body, task_name=None, core_type=None)
        return self.graph

    def _lower_nodes(self, nodes: list[MirNode], task_name: str | None, core_type: str | None):
        for node in nodes:
            if isinstance(node, TaskOp):
                self._lower_nodes(
                    node.body,
                    task_name=node.name,
                    core_type=_normalize_core_type(node.attrs.get("core_type", core_type or "")),
                )
            elif isinstance(node, ForOp):
                repeat = _static_int(node.end)
                if repeat is None:
                    raise ValueError(f"Theoretical LogicalOpGraph requires static for end, got {node.end}")
                for _ in range(repeat):
                    self._lower_nodes(node.body, task_name=task_name, core_type=core_type)
            elif isinstance(node, IfOp):
                self._lower_nodes(node.then_body, task_name=task_name, core_type=core_type)
                self._lower_nodes(node.else_body, task_name=task_name, core_type=core_type)
            elif isinstance(node, MirOp):
                self._lower_op(node, task_name=task_name, core_type=core_type)
            else:
                raise TypeError(f"Unsupported TS-MIR node: {type(node).__name__}")

    def _lower_op(self, op: MirOp, task_name: str | None, core_type: str | None):
        if op.op in _IGNORED_OPS:
            self._remember_tensors(op.outputs)
            return

        op_def = get_op_def(op.op)
        inputs = [self._tensor(value) for value in op.inputs]
        outputs = [self._tensor(value) for value in op.outputs]
        for tensor in inputs + outputs:
            self.graph.tensors[tensor.name] = tensor
        self._mark_func_output_copy(op, inputs, outputs)
        self.graph.ops.append(
            LogicalOp(
                name=op.op,
                op_code=op_def.op_code,
                inputs=inputs,
                outputs=outputs,
                attrs=dict(op.attrs),
                task_name=task_name,
                core_type=core_type,
            )
        )

    def _remember_tensors(self, values: list[Value]):
        for value in values:
            tensor = self._tensor(value)
            self.graph.tensors[tensor.name] = tensor

    def _mark_func_output_copy(self, op: MirOp, inputs: list[LogicalTensor], outputs: list[LogicalTensor]):
        if op.op != "ts.copy" or not inputs or not outputs:
            return
        dst = outputs[0]
        if dst.raw_name in self._func_arg_names or dst.name in self._func_arg_names:
            self.graph.outputs[dst.raw_name or dst.name] = dst

    def _tensor(self, value: Value, is_func_arg: bool = False) -> LogicalTensor:
        attrs = value.attrs or {}
        region = attrs.get("region") or {}
        shape = list(region.get("sizes") or attrs.get("shape") or [1])
        offset = list(region.get("offsets") or ([0] * len(shape)))
        raw_name = value.origin_name or value.name
        raw_shape = list(attrs.get("shape") or shape)
        mem_loc = _as_mem_loc(attrs.get("mem_loc", MemLoc.GM))
        dtype = _as_dtype(attrs.get("dtype", DType.FP16))
        return LogicalTensor(
            name=value.name,
            shape=[int(dim) for dim in shape],
            dtype=dtype,
            mem_loc=mem_loc,
            raw_name=raw_name,
            raw_shape=[int(dim) for dim in raw_shape],
            offset=offset,
            is_func_arg=is_func_arg or value.name in self._func_arg_names,
        )


def _as_mem_loc(value: Any) -> MemLoc:
    if isinstance(value, MemLoc):
        return value
    if isinstance(value, str):
        return MemLoc.from_str(value)
    return MemLoc.GM


def _as_dtype(value: Any) -> DType:
    if isinstance(value, DType):
        return value
    if isinstance(value, str):
        text = value.upper()
        if text.startswith("DTYPE."):
            text = text.split(".", 1)[1]
        if text.startswith("D_TYPE."):
            text = text.split(".", 1)[1]
        return DType.from_str(text)
    return DType.FP16


def _normalize_core_type(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).upper()
    if "." in text:
        text = text.rsplit(".", 1)[1]
    if text in {"AIC", "AIV", "MIX"}:
        return text
    return text or None


def _static_int(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None
