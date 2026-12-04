# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供当前模块的相关实现。"""
from __future__ import annotations

import ast
import inspect
import textwrap
from dataclasses import dataclass, field, replace
from typing import Any

from core.common.affine_expr import fold_affine_expr
from core.common.entity import DType, MemLoc, VfMembarType, VfMemoryAccess
from core.common.vinst import VInst
from core.frontend.dsl.builders import MirOpBuilder
from core.frontend.dsl.expr import ExprEvaluator, expr_to_source
from core.frontend.dsl.language import T, _Pipe
from core.frontend.dsl.region import RegionLowering
from core.frontend.ir.mir.channel import ChannelDef, ChannelMode
from core.frontend.ir.mir.core import ForOp, FuncOp, IfOp, IndexVar, MirNode, MirOp, Module, SourceLoc, TaskOp, Value
from core.frontend.ir.mir.effects import Effect, TensorRegion
from core.frontend.ir.mir.op_defs import get_op_def
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp, VfMembarOp, VfNode, VfSegment


# Bind the AST against the public Python signatures before evaluating expressions.
_PIPE_SIGNATURES = {
    "QueuePipe": inspect.signature(T.QueuePipe),
    "BroadcastPipe": inspect.signature(T.BroadcastPipe),
    "view": inspect.signature(_Pipe().view),
    "push": inspect.signature(_Pipe().push),
    "pop": inspect.signature(_Pipe().pop),
}


def _pipe_arguments(call: ast.Call, method: str) -> dict:
    if any(isinstance(arg, ast.Starred) for arg in call.args):
        raise ValueError(f"{method} requires explicit positional arguments")
    kwargs = {kw.arg: kw.value for kw in call.keywords}
    if None in kwargs or len(kwargs) != len(call.keywords):
        raise ValueError(f"{method} requires explicit, unique keyword arguments")
    try:
        return _PIPE_SIGNATURES[method].bind(*call.args, **kwargs).arguments
    except TypeError as exc:
        raise ValueError(f"Invalid {method} call: {exc}") from exc


_ALLOC_NAMESPACE_MEM = {
    "gm": MemLoc.GM,
    "ub": MemLoc.UB,
    "l1": MemLoc.L1,
    "l0a": MemLoc.L0A,
    "l0b": MemLoc.L0B,
    "l0c": MemLoc.L0C,
    "reg": MemLoc.REG,
}

_COMPUTE_BINARY_OPS = {
    "add": "ts.add",
    "sub": "ts.sub",
    "mul": "ts.mul",
    "div": "ts.div",
    "max": "ts.max",
    "min": "ts.min",
    "equal": "ts.equal",
    "greater_equal": "ts.greater_equal",
    "select": "ts.select",
    "adds": "ts.adds",
    "muls": "ts.muls",
    "mins": "ts.mins",
    "topk": "ts.topk",
}
_COMPUTE_UNARY_OPS = {
    "abs": "ts.abs",
    "exp": "ts.exp",
    "ln": "ts.ln",
    "log": "ts.log",
    "sqrt": "ts.sqrt",
    "relu": "ts.relu",
    "cast": "ts.cast",
    "cumsum": "ts.cumsum",
}
_REDUCE_OPS = {"reduce_sum": "ts.reduce_sum", "reduce_max": "ts.reduce_max", "reduce_min": "ts.reduce_min"}
_FIXED_REDUCE_OPS = {
    "block_reduce_max": "ts.block_reduce_max",
    "block_reduce_min": "ts.block_reduce_min",
    "block_reduce_sum": "ts.block_reduce_sum",
    "whole_reduce_max": "ts.whole_reduce_max",
    "whole_reduce_min": "ts.whole_reduce_min",
    "whole_reduce_sum": "ts.whole_reduce_sum",
}

# Ascend C default attrs are read from op_defs AttrDef defaults. These local
# name sets only decide which lowering branch handles operand/shape semantics.
_ASCEND_C_UNARY_API_NAMES = {
    "rsqrt",
    "exp",
    "data_copy",
    "data_copy_pad",
    "fixpipe",
    "sigmoid",
    "compare_scalar",
    "swish",
    "softmax",
    "tanh",
    "load_data",
    "load_data_with_transpose",
}

_ASCEND_C_BINARY_API_NAMES = {"compare", "select_with_bytes_mask"}

_ASCEND_C_CONTROL_API_NAMES = {
    "sync_all",
    "set_cmp_mask",
    "set_load_data_repeat",
    "set_hf32",
    "set_hf32_mode",
    "set_atomic_add",
    "set_atomic_max",
    "set_atomic_min",
    "set_atomic_none",
    "matmul_wait_iterate_all",
    "matmul_end",
}

_ASCEND_C_TENSOR_STATE_API_NAMES = {
    "data_cache_clean_and_invalid",
    "set_l2_cache_hint",
    "matmul_set_tensor_a",
    "matmul_set_tensor_b",
    "matmul_set_bias",
}

_ASCEND_C_SHAPE_STATE_API_NAMES = {
    "set_fmatrix",
    "matmul_set_org_shape",
    "matmul_set_single_shape",
}

_ASCEND_C_MATMUL_API_NAMES = {
    "matmul_iterate",
    "matmul_get_tensor_c",
    "matmul_iterate_all",
}

_ASCEND_C_REDUCE_API_ATTR_NAMES = {
    "overload",
    "pattern",
    "is_reuse_source",
    "src_shape",
    "src_inner_pad",
    "mask",
    "repeat_time",
    "src_repeat_stride",
    "count",
}

_ASCEND_C_MRGSORT_ATTRS = {
    "element_lengths": None,
    "valid_bit": 0b1111,
    "if_exhausted_suspension": False,
    "repeat_time": None,
    "repeat_times": None,
}

_ASCEND_C_GATHER_MASK_ATTRS = {
    "src1_pattern": None,
    "reduce_mode": False,
    "mask": 0,
    "repeat_time": None,
    "repeat_times": None,
    "src0_block_stride": 1,
    "src0_repeat_stride": 8,
    "src1_repeat_stride": 0,
}

_ASCEND_C_MULTI_OUTPUT_APIS = {
    "softmax", "softmax_flash_v2", "topk", "sort", "trans_data_to_5hd", "normalize", "layer_norm",
    "extract",
}


@dataclass
class DslLowerer:
    """处理 `DslLowerer` 的职责。"""
    dynamic_shape: dict[str, int] | None = None
    env: dict[str, Value] = field(default_factory=dict)
    channels: dict[str, ChannelDef] = field(default_factory=dict)
    _value_seq: int = 0
    _expr_eval: ExprEvaluator = field(init=False)
    _region_lowering: RegionLowering = field(init=False)
    _op_builder: MirOpBuilder = field(init=False)

    def __post_init__(self):
        """初始化派生状态。"""
        self._expr_eval = ExprEvaluator(self.dynamic_shape, self.env)
        self._region_lowering = RegionLowering(self.env, self._expr_eval, self._fresh)
        self._op_builder = MirOpBuilder(self._region_lowering.region)

    def lower(self, func) -> Module:
        """下沉当前对象相关内容。"""
        source = textwrap.dedent(inspect.getsource(func))
        tree = ast.parse(source)
        fn_node = next((node for node in tree.body if isinstance(node, ast.FunctionDef)), None)
        if fn_node is None:
            raise ValueError("DSL lowering expects a Python function")

        mir_func = FuncOp(name=fn_node.name)
        mir_func.args = self._lower_args(fn_node)
        mir_func.body = self._lower_block(fn_node.body)
        mir_func.channels = list(self.channels.values())
        return Module(funcs=[mir_func], attrs={"frontend": "dsl"})

    def _lower_args(self, fn_node: ast.FunctionDef) -> list[Value]:
        """下沉args相关内容。"""
        args = []
        for arg in fn_node.args.args:
            value = Value(
                name=arg.arg,
                attrs={
                    "shape": self._tensor_shape(arg.annotation),
                    "dtype": self._tensor_dtype(arg.annotation),
                    "mem_loc": MemLoc.GM,
                },
            )
            if isinstance(arg.annotation, ast.Call):
                strides = self._kw(arg.annotation, "strides", None)
                if strides is not None:
                    value.attrs["physical_strides"] = self._as_list(strides)
            self.env[arg.arg] = value
            args.append(value)
        return args

    def _lower_block(self, stmts: list[ast.stmt]) -> list[MirNode]:
        """下沉block相关内容。"""
        body: list[MirNode] = []
        for stmt in stmts:
            lowered = self._lower_stmt(stmt)
            if lowered is None:
                continue
            if isinstance(lowered, list):
                body.extend(lowered)
            else:
                body.append(lowered)
        return body

    def _lower_stmt(self, stmt: ast.stmt) -> MirNode | list[MirNode] | None:
        """下沉stmt相关内容。"""
        if isinstance(stmt, ast.Assign):
            return self._lower_assign(stmt)
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            return self._lower_call_stmt(stmt.value, target=None, loc=self._loc(stmt))
        if isinstance(stmt, ast.With):
            return self._lower_with(stmt)
        if isinstance(stmt, ast.For):
            index = IndexVar(self._name(stmt.target), self._range_from_iter(stmt.iter))
            return ForOp(index=index, start=0, end=index.range, body=self._lower_block(stmt.body), loc=self._loc(stmt))
        if isinstance(stmt, ast.If):
            condition = self._const_or_expr(stmt.test)
            if condition is True:
                return self._lower_block(stmt.body)
            if condition is False:
                return self._lower_block(stmt.orelse)
            return IfOp(
                condition=condition,
                then_body=self._lower_block(stmt.body),
                else_body=self._lower_block(stmt.orelse),
                loc=self._loc(stmt),
            )
        if isinstance(stmt, (ast.Pass, ast.Return)):
            return None
        raise NotImplementedError(f"Unsupported DSL statement: {ast.dump(stmt, include_attributes=False)}")

    def _lower_assign(self, stmt: ast.Assign) -> MirNode | list[MirNode] | None:
        """下沉assign相关内容。"""
        if isinstance(stmt.targets[0], ast.Tuple):
            call = stmt.value
            if not isinstance(call, ast.Call) or self._compute_call_name(call) not in _ASCEND_C_MULTI_OUTPUT_APIS:
                raise NotImplementedError("Tuple assignment is only supported for multi-output Ascend C APIs")
            targets = tuple(self._name(elt) for elt in stmt.targets[0].elts)
            return self._lower_multi_output_api(call, targets, self._loc(stmt))

        target = self._name(stmt.targets[0])
        if isinstance(stmt.value, ast.Call) and self._is_t_call(stmt.value, {"Pipe"}):
            raise ValueError("T.Pipe was removed; use T.QueuePipe")
        if isinstance(stmt.value, ast.Call) and self._is_t_call(stmt.value, {"QueuePipe", "BroadcastPipe"}):
            channel = self._lower_channel(target, stmt.value)
            self.channels[target] = channel
            shape = self._kw(stmt.value, "shape", None)
            if isinstance(shape, ast.Constant) and shape.value is None:
                shape = None
            dtype = self._kw(stmt.value, "dtype", None)
            mem_loc = self._kw(stmt.value, "mem_loc", "GM")
            self.env[target] = Value(target, attrs={
                "shape": self._as_list(shape) if shape is not None else [],
                "dtype": self._expr_eval.const_or_expr(dtype, fold_constants=True) if dtype is not None else "float16",
                "mem_loc": self._const_or_expr(mem_loc),
                "channel": channel.name,
                "workspace": channel.attrs.get("workspace", channel.name),
                "workspace_handle": True,
            })
            return None
        if isinstance(stmt.value, ast.Call) and self._is_lowerable_call(stmt.value):
            return self._lower_call_stmt(stmt.value, target=target, loc=self._loc(stmt))
        if self._is_tensor_alias(stmt.value):
            raise ValueError("Tensor alias assignment is unsupported in TileSim DSL; use T.copy for data movement")
        if isinstance(stmt.value, ast.Subscript):
            value = self._value(stmt.value)
            self.env[target] = Value(
                target,
                origin_name=value.origin_name or value.name,
                attrs=value.attrs,
            )
            return None
        self.env[target] = Value(target, attrs={"expr": expr_to_source(stmt.value)})
        return None

    def _lower_with(self, stmt: ast.With) -> MirNode:
        """下沉with相关内容。"""
        item = stmt.items[0]
        call = item.context_expr
        if not isinstance(call, ast.Call) or not self._is_t_call(call, {"task", "vf"}):
            raise NotImplementedError("DSL only supports with T.task(...) / with T.vf(...) blocks")
        if self._is_t_call(call, {"vf"}):
            return self._lower_vf_with(stmt, call)
        name = self._const_or_expr(call.args[0]) if call.args else self._kw(call, "name", "task")
        grid = self._as_list(self._kw(call, "grid", call.args[1] if len(call.args) > 1 else 1))
        index_names = self._task_index_names(item.optional_vars, len(grid))
        core_type = self._kw(call, "core_type", "AIV")
        saved_env = dict(self.env)
        body = self._lower_block(stmt.body)
        self.env.clear()
        self.env.update(saved_env)
        return TaskOp(
            name=str(name),
            indices=[IndexVar(index_names[i], grid[i]) for i in range(len(grid))],
            ranges=grid,
            body=body,
            attrs={"core_type": self._const_or_expr(core_type)},
            loc=self._loc(stmt),
        )

    # ------------------------------------------------------------------ #
    # VF (vector-function) segment lowering
    # ------------------------------------------------------------------ #
    def _lower_vf_with(self, stmt: ast.With, call: ast.Call) -> MirOp:
        """下沉vf with相关内容。"""
        config = self._vf_config(call)
        body = self._lower_vf_block(stmt.body)
        segment = VfSegment(body=body, config=config)
        return self._build_vf_op(segment, self._loc(stmt))

    def _vf_config(self, call: ast.Call) -> dict[str, Any]:
        """处理 `_vf_config` 的职责。"""
        config: dict[str, Any] = {}
        for kw in call.keywords:
            if kw.arg is None:
                continue
            config[kw.arg] = self._const_or_expr(kw.value)
        return config

    def _lower_vf_block(self, stmts: list[ast.stmt]) -> list[VfNode]:
        """下沉vf block相关内容。"""
        nodes: list[VfNode] = []
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                # C++ if constexpr (dtype/tiling) selects an instruction form;
                # it does not introduce a branch or an extra VF at runtime.
                condition = self._const_or_expr(stmt.test)
                if condition is True or condition is False:
                    nodes.extend(self._lower_vf_block(stmt.body if condition else stmt.orelse))
                    continue
                raise NotImplementedError("VF if condition must resolve at lowering time")
            if (isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call)
                    and self._is_t_call(stmt.value, {"scalar"})):
                # Typed scalar initialization is also legal in a VF loop (e.g.
                # reset a PLT row count). Like scalar/address setup outside a
                # VF, its execution latency is outside this vector-only IR.
                self._lower_assign(stmt)
                continue
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                call = stmt.value
                if self._is_t_call(call, {"membar"}):
                    if (len(call.args) > 1 or any(k.arg != "barrier" for k in call.keywords)
                            or len(call.keywords) > 1 or (call.args and call.keywords)):
                        raise ValueError("T.membar accepts one barrier type")
                    arg = call.args[0] if call.args else (call.keywords[0].value if call.keywords else None)
                    barrier = self._const_or_expr(arg) if arg is not None else "VST_VLD"
                    nodes.append(VfMembarOp(VfMembarType(barrier)))
                    continue
                inst_op = self._lower_vf_inst(stmt.value)
                if inst_op is not None:
                    nodes.append(inst_op)
                    continue
            if isinstance(stmt, ast.For):
                nodes.append(self._lower_vf_for(stmt))
                continue
            if isinstance(stmt, ast.Pass):
                continue
            raise NotImplementedError(
                f"Only T.vinst.*, T.membar and for-loops are allowed inside a VF segment; got: {ast.unparse(stmt)}"
            )
        return nodes

    def _lower_vf_inst(self, call: ast.Call) -> VfInstOp | None:
        """下沉vf inst相关内容。"""
        name = self._namespace_call_name(call, "vinst")
        if name is None:
            return None
        inst = VInst.from_str(name)
        args = list(call.args)
        if not args:
            raise ValueError(f"VF instruction {name!r} needs at least a dst operand")
        def operand(expr):
            value = self._value(expr)
            if isinstance(expr, ast.Subscript):
                base = operand(expr.value)
                region = dict(value.attrs.get("region") or {})
                # A slice [start:start + width] has a known width even when
                # start contains an induction variable local to the VF loop.
                slices = expr.slice.elts if isinstance(expr.slice, ast.Tuple) else [expr.slice]
                shape = list(value.attrs.get("shape") or [])
                for index, part in enumerate(slices):
                    if (isinstance(part, ast.Slice) and part.lower is not None
                            and isinstance(part.upper, ast.BinOp) and isinstance(part.upper.op, ast.Add)
                            and ast.dump(part.upper.left) == ast.dump(part.lower)):
                        shape[index] = self._const_or_expr(part.upper.right)
                region["sizes"] = shape
                base_region = base.attrs.get("region") or {}
                region["storage_shape"] = base_region.get("storage_shape", base.attrs.get("shape", []))
                if base.attrs.get("workspace_view"):
                    region["storage_shape"] = value.attrs.get("raw_shape", region["storage_shape"])
                elif base_region.get("offsets"):
                    region["offsets"] = [f"({a}) + ({b})" for a, b in zip(base_region["offsets"], region["offsets"])]
                value = Value(ast.unparse(expr), type=value.type, origin_name=value.origin_name,
                              attrs={**value.attrs, "shape": shape, "region": region})
            return value
        # Tuple destinations preserve Catalog multi-result instructions (e.g.
        # PLT produces both a predicate and the remaining scalar count).
        dst_exprs = args[0].elts if isinstance(args[0], (ast.Tuple, ast.List)) else [args[0]]
        dsts = [operand(arg) for arg in dst_exprs]
        if not dsts:
            raise ValueError(f"VF instruction {name!r} needs at least a dst operand")
        srcs = [operand(arg) for arg in args[1:]]
        config: dict[str, Any] = {}
        predicate = None
        for kw in call.keywords:
            if kw.arg is None:
                continue
            if kw.arg == "predicate":
                predicate = operand(kw.value)
                if predicate.attrs.get("storage") != "PredicateRegister":
                    raise ValueError("predicate= requires an explicit PredicateRegister")
            elif kw.arg == "scalar" or (kw.arg == "shift" and inst in {VInst.VSHLS, VInst.VSHRS}):
                if len(srcs) != (0 if inst is VInst.VDUP else 1):
                    raise ValueError(f"VF instruction {name!r}: unexpected register sources with scalar=")
                scalar = self._const_or_expr(kw.value)
                config[kw.arg] = scalar
                scalar_dtype = "bool" if isinstance(scalar, bool) else "int32" if isinstance(scalar, int) else "float32"
                # The DSL scalar keyword explicitly declares a scalar operand.
                # Keep the input expression as its name and retain its value.
                srcs.append(Value(ast.unparse(kw.value), attrs={
                    "storage": "Scalar", "dtype": scalar_dtype,
                    "const" if isinstance(scalar, (bool, int, float)) else "expr": scalar,
                }))
            else:
                config[kw.arg] = self._const_or_expr(kw.value)
        if inst in {VInst.VADDS, VInst.VMULS, VInst.VMAXS, VInst.VMINS, VInst.VSHLS, VInst.VSHRS} and len(srcs) < 2:
            raise ValueError(f"VF instruction {name!r} requires an explicit scalar operand (scalar=...)")
        if predicate is not None:
            srcs.append(predicate)
        accesses = []
        for kind, operands in (("read", srcs), ("write", dsts)):
            for value in operands:
                strides = value.attrs.get("physical_strides")
                offsets = (value.attrs.get("region") or {}).get("offsets")
                if strides and offsets and value.attrs.get("mem_loc") in (MemLoc.UB, "UB"):
                    # VFSim takes a linear element address for a non-contiguous UB layout.
                    terms = [f"({i}) * ({s})" for i, s in zip(offsets, strides, strict=True)]
                    accesses.append(VfMemoryAccess(value.name, kind, offset=fold_affine_expr(" + ".join(terms))))
        return VfInstOp(inst=inst, src=srcs, dst=dsts, config=config or None, memory_accesses=tuple(accesses))

    def _lower_vf_for(self, stmt: ast.For) -> VfLoopOp:
        """下沉vf for相关内容。"""
        end, unroll = self._vf_serial_range(stmt.iter)
        body = self._lower_vf_block(stmt.body)
        index_name = self._name(stmt.target) if isinstance(stmt.target, ast.Name) else "vf_i"
        return VfLoopOp(count=end, unroll=unroll, body=body, name=index_name)

    def _vf_serial_range(self, expr: ast.AST) -> tuple[Any, int]:
        """处理 `_vf_serial_range` 的职责。"""
        if not (isinstance(expr, ast.Call) and self._is_t_call(expr, {"serial"})):
            raise NotImplementedError("VF inner loop must use T.serial(end, unroll=K)")
        end = self._const_or_expr(expr.args[0]) if expr.args else 1
        unroll = 1
        for kw in expr.keywords:
            if kw.arg == "unroll":
                resolved = self._const_or_expr(kw.value)
                unroll = max(1, int(resolved))
        return end, unroll

    def _build_vf_op(self, segment: VfSegment, loc: SourceLoc | None) -> MirOp:
        """构建vf op相关内容。"""
        ext_inputs, ext_outputs, effects = self._vf_memory_effects(segment)
        return MirOp(
            op="ts.vf",
            inputs=ext_inputs,
            outputs=ext_outputs,
            attrs={"_vf_root": segment, "_vf_config": dict(segment.config or {})},
            effects=effects,
            loc=loc,
        )

    def _vf_memory_effects(self, segment: VfSegment):
        """Collect mutable memory effects and loop contexts in one VF walk."""
        inputs, outputs = {}, {}
        bounded = (segment.config or {}).get("bound_memory_regions", False)

        def record(values, records, loops):
            for value in values:
                if value.attrs.get("mem_loc") == MemLoc.REG or value.attrs.get("storage") in (
                    "Scalar", "Register", "PredicateRegister"
                ):
                    continue
                _, contexts = records.setdefault(id(value), (value, []))
                if loops not in contexts:
                    contexts.append(loops)

        def walk(nodes, loops):
            for node in nodes:
                if isinstance(node, VfLoopOp):
                    walk(node.body, loops + [(node.name, node.count)])
                elif isinstance(node, VfInstOp):
                    source = (node.config or {}).get("source_op")
                    if node.inst.is_placeholder and source in {
                        "STORE_LAYOUT", "LOAD_LAYOUT", "VLDS_DIST_E2B_B16_LAYOUT",
                        "VSTS_DIST_PACK_B16_LAYOUT", "VSTS_DIST_PACK4_B32_LAYOUT",
                    }:
                        # Layout annotations do not issue an additional UB access.
                        continue
                    if node.inst.is_placeholder and source in {"PSTU", "VSTAS"}:
                        # The existing predicate lowering writes its first memory
                        # operand; it is a source in the pre-lowered representation.
                        record(node.src[:1], outputs, loops)
                        continue
                    record(node.src, inputs, loops)
                    record(node.dst, outputs, loops)

        walk(segment.body, [])
        effects = []
        for records, effect in ((inputs, Effect.read), (outputs, Effect.write)):
            for value, contexts in records.values():
                region = self._region(value)
                if bounded:
                    region = replace(region, attrs={**region.attrs, "vf_loop_contexts": contexts})
                effects.append(effect(region))
        return ([value for value, _ in inputs.values()],
                [value for value, _ in outputs.values()], effects)

    def _lower_call_stmt(self, call: ast.Call, target: str | None, loc: SourceLoc | None) -> MirOp | list[MirOp]:
        """下沉call stmt相关内容。"""
        if self._is_t_call(call, {"scalar"}):
            if target is None or len(call.args) != 1:
                raise ValueError("T.scalar(value, dtype=...) must be assigned to a name")
            # Declaration only: expr documents the source, not an executed
            # assignment. In a VF loop this does not reset state each iteration.
            self.env[target] = Value(target, attrs={
                "storage": "Scalar", "dtype": self._const_or_expr(self._kw(call, "dtype", ast.Constant("uint32"))),
                "expr": self._const_or_expr(call.args[0]),
            })
            return []
        alloc_mem = self._alloc_mem(call)
        if alloc_mem is not None:
            if target is None:
                raise ValueError("Allocation must be assigned to a name")
            shape = self._as_list(call.args[0])
            dtype = self._const_or_expr(call.args[1] if len(call.args) > 1 else self._kw(call, "dtype", "float16"))
            value = Value(target, attrs={"shape": shape, "dtype": dtype, "mem_loc": alloc_mem})
            storage = self._kw(call, "storage", None)
            if storage is not None:
                storage = self._const_or_expr(storage)
                if alloc_mem is not MemLoc.REG or storage not in ("Register", "PredicateRegister"):
                    raise ValueError("storage= is only supported for vector/predicate registers")
                if storage == "PredicateRegister" and dtype != "bool":
                    raise ValueError("PredicateRegister requires bool dtype")
                value.attrs["storage"] = storage
            self.env[target] = value
            return self._op("ts.alloc", inputs=[], outputs=[value], attrs={
                "mem_loc": value.attrs["mem_loc"].value,
                "shape": shape,
                "dtype": str(dtype),
            }, loc=loc)

        pipe_name, method = self._pipe_method(call)
        if pipe_name is not None:
            if method == "view":
                if target is None:
                    raise ValueError("pipe.view must be assigned to a name")
                if target in self.channels:
                    raise ValueError("pipe.view must use a distinct name from a pipe")
                self.env[target] = self._region_lowering.pipe_view(
                    target, self.env[pipe_name], _pipe_arguments(call, method),
                )
                return []
            return self._lower_pipe_call(pipe_name, method, call, target, loc)

        if self._is_t_call(call, {"copy"}):
            src = self._value(call.args[0], hint=self._shape_hint(call.args[1]))
            dst = self._value(call.args[1], hint=self._shape_hint(call.args[0]))
            if src.attrs.get("workspace_handle") or dst.attrs.get("workspace_handle"):
                for kw in call.keywords:
                    if kw.arg in {"slot", "gm_slot", "workspace_slot", "gm_allocation"}:
                        raise ValueError(f"T.copy of a pipe workspace cannot override {kw.arg}. "
                                         "Declare the workspace on the pipe and select a fixed slot with push(slot=...)")
            return self._op("ts.copy", [src], [dst], self._perf_attrs(call), loc)

        if self._is_t_call(call, {"scatter"}):
            src = self._value(call.args[0], hint=self._shape_hint(call.args[1]))
            dst = self._value(call.args[1], hint=self._shape_hint(call.args[0]))
            return self._op("ts.scatter", [src], [dst], self._perf_attrs(call), loc)

        if self._namespace_call_name(call, "compute") == "gemm":
            a = self._value(call.args[0])
            b = self._value(call.args[1])
            if len(call.args) >= 3:
                acc = self._value(call.args[2])
            else:
                if target is None:
                    target = self._fresh("gemm")
                acc = self._logical_gemm_target(target, a, b, call)
            init = self._const_or_expr(self._kw(call, "init", None))
            accumulate = self._const_or_expr(self._kw(call, "accumulate", True))
            if isinstance(init, bool):
                accumulate = not init
            transpose_attrs = {
                "transpose_a": self._const_or_expr(self._kw(call, "transpose_a", False)),
                "transpose_b": self._const_or_expr(self._kw(call, "transpose_b", False)),
            }
            if a.attrs.get("mem_loc") in (MemLoc.L0A, "L0A") and b.attrs.get("mem_loc") in (MemLoc.L0B, "L0B"):
                return self._op(
                    "ts.mmad",
                    [acc, a, b],
                    [acc],
                    {"accumulate": accumulate, **transpose_attrs, **self._perf_attrs(call)},
                    loc,
                )
            return self._op("ts.gemm", [a, b], [acc], {**transpose_attrs, **self._perf_attrs(call)}, loc)

        compute_name = self._compute_call_name(call)
        if compute_name == "source_event":
            attrs = self._schema_attrs(call, "ts.source_event")
            return self._op("ts.source_event", [], [], attrs, loc)

        if compute_name == "reinterpret_cast":
            if not call.args:
                raise ValueError("T.compute.reinterpret_cast requires a source tensor")
            src = self._value(call.args[0])
            dst = self._target_value(target, src, call)
            dtype_value = self._const_or_expr(self._kw(call, "dtype", None))
            shape_value = self._const_or_expr(self._kw(call, "shape", None))
            if dtype_value is None:
                raise ValueError("T.compute.reinterpret_cast requires dtype=...")
            dst.attrs["dtype"] = DType.from_str(dtype_value.upper()) if isinstance(dtype_value, str) else dtype_value
            if shape_value is not None:
                dst.attrs["shape"] = list(shape_value)
            dst.attrs["mem_loc"] = MemLoc.UB
            sizes = list(dst.attrs.get("shape", src.attrs.get("shape", [])))
            attrs = {"offsets": [0] * len(sizes), "sizes": sizes}
            return self._op("ts.view", [src], [dst], attrs, loc)

        if compute_name == "mins":
            if len(call.args) < 2:
                raise ValueError("T.compute.mins requires source and scalar operands")
            src = self._value(call.args[0])
            scalar = self._value(call.args[1])
            dst = self._target_value(target, src, call)
            attrs = self._schema_attrs(call, "ts.mins")
            return self._op("ts.mins", [src, scalar], [dst], attrs, loc)

        if compute_name == "sum":
            if not call.args:
                raise ValueError("T.compute.sum requires a source tensor")
            src = self._value(call.args[0])
            explicit_dst = self._kw(call, "dst", None)
            dst = self._value(explicit_dst) if explicit_dst is not None else self._target_value(target, src, call)
            attrs = self._schema_attrs(call, "ts.sum_ascend_c")
            return self._op("ts.sum_ascend_c", [src], [dst], attrs, loc)

        if compute_name == "cumsum_ascend_c":
            if len(call.args) < 2:
                raise ValueError("T.compute.cumsum_ascend_c requires source and workspace")
            src = self._value(call.args[0])
            workspace = self._value(call.args[1])
            explicit_dst = self._kw(call, "dst", None)
            dst = self._value(explicit_dst) if explicit_dst is not None else self._target_value(target, src, call)
            attrs = self._schema_attrs(call, "ts.cumsum_ascend_c")
            return self._op("ts.cumsum_ascend_c", [src, workspace], [dst], attrs, loc)

        if compute_name == "pipe_barrier":
            attrs = self._schema_attrs(call, "ts.pipe_barrier")
            return self._op("ts.pipe_barrier", [], [], attrs, loc)

        if compute_name == "fill":
            dst = self._value(call.args[0])
            fill_value = self._value(call.args[1] if len(call.args) > 1 else ast.Constant(value=0.0))
            scalar = fill_value.attrs.get("const", fill_value.attrs.get("expr", fill_value.name))
            return self._op("ts.muls", [dst], [dst], {"scalar": scalar, **self._perf_attrs(call)}, loc)

        if compute_name == "scalar_aiv":
            return self._op("ts.scalar_aiv", [], [], self._perf_attrs(call), loc)

        if compute_name == "duplicate":
            if target is None:
                target = self._fresh("tmp")
            scalar_node = call.args[0] if call.args else self._kw(call, "scalar", ast.Constant(value=0))
            scalar = self._const_or_expr(scalar_node)
            explicit_dst = self._kw(call, "dst", None)
            dst = self._value(explicit_dst) if explicit_dst is not None else self._target_value(
                target, self._value(scalar_node), call=call
            )
            attrs = self._schema_attrs(call, "ts.duplicate")
            attrs["scalar"] = scalar
            return self._op("ts.duplicate", [], [dst], attrs, loc)

        if compute_name == "leaky_relu":
            if target is None:
                target = self._fresh("tmp")
            src = self._value(call.args[0])
            scalar_node = call.args[1] if len(call.args) > 1 else self._kw(call, "scalar", None)
            if scalar_node is None:
                raise ValueError("T.compute.leaky_relu requires scalar")
            dst = self._target_value(target, src, call=call)
            attrs = {
                "scalar": self._const_or_expr(scalar_node),
                "count": self._const_or_expr(self._kw(call, "count", None)),
                "is_set_mask": self._const_or_expr(self._kw(call, "is_set_mask", True)),
                **self._perf_attrs(call),
            }
            return self._op("ts.leaky_relu", [src], [dst], attrs, loc)

        if compute_name == "adds" and self._kw(call, "scalar", None) is not None:
            # Count overload (tensor + broadcast scalar), mirroring the source
            # AddsImpl(dst, src, scalarValue, count); distinct from the
            # binary-tensor ts.adds elementwise path.
            if target is None:
                target = self._fresh("tmp")
            src = self._value(call.args[0])
            scalar_node = self._kw(call, "scalar")
            dst = self._target_value(target, src, call=call)
            attrs = {
                "scalar": self._const_or_expr(scalar_node),
                "count": self._const_or_expr(self._kw(call, "count", None)),
                "is_set_mask": self._const_or_expr(self._kw(call, "is_set_mask", True)),
                **self._perf_attrs(call),
            }
            return self._op("ts.adds_scalar", [src], [dst], attrs, loc)

        if compute_name in {"brcb", "data_copy_ub2ub"}:
            if target is None:
                target = self._fresh("tmp")
            src = self._value(call.args[0])
            dst = self._target_value(target, src, call=call)
            names = (
                ("repeat_time", "dst_block_stride", "dst_repeat_stride")
                if compute_name == "brcb"
                else ("block_count", "block_len", "src_stride", "dst_stride")
            )
            attrs = {
                name: self._const_or_expr(self._kw(call, name, None))
                for name in names
            }
            attrs.update(self._perf_attrs(call))
            return self._op(f"ts.{compute_name}", [src], [dst], attrs, loc)

        if compute_name in _FIXED_REDUCE_OPS:
            if target is None:
                target = self._fresh("tmp")
            src = self._value(call.args[0])
            dst = self._target_value(target, src, call=call)
            op_name = _FIXED_REDUCE_OPS[compute_name]
            return self._op(op_name, [src], [dst], self._schema_attrs(call, op_name), loc)

        if compute_name in {"sort_pairs", "merge_pairs"}:
            if len(call.args) != 2:
                raise ValueError(f"{compute_name} requires two UB inputs")
            inputs = [self._value(arg) for arg in call.args]
            dst_node = self._kw(call, "dst", None)
            if dst_node is None:
                raise ValueError(f"{compute_name} requires an explicit packed UB dst")
            dst = self._value(dst_node)
            return self._op(f"ts.{compute_name}", inputs, [dst],
                            self._schema_attrs(call, f"ts.{compute_name}"), loc)

        if compute_name == "sort32":
            if target is None:
                target = self._fresh("tmp")
            src0 = self._value(call.args[0])
            src1_node = self._kw(call, "src1", call.args[1] if len(call.args) > 1 else None)
            if src1_node is None:
                raise ValueError("sort32 requires src1 (the uint32 index tensor)")
            src1 = self._value(src1_node)
            dst = self._target_value(target, src0, call=call)
            attrs = self._schema_attrs(call, "ts.sort32")
            return self._op("ts.sort32", [src0, src1], [dst], attrs, loc)

        if compute_name == "mrg_sort":
            if target is None:
                target = self._fresh("tmp")
            src_list = [self._value(arg) for arg in call.args]
            dst = self._target_value(target, src_list[0], call=call)
            attrs = self._api_attrs(call, _ASCEND_C_MRGSORT_ATTRS)
            if attrs.get("repeat_time") is None and attrs.get("repeat_times") is not None:
                attrs["repeat_time"] = attrs["repeat_times"]
            attrs.pop("repeat_times", None)
            element_lengths = self._kw(call, "element_lengths", None)
            if element_lengths is not None:
                attrs["element_lengths"] = (
                    list(element_lengths) if isinstance(element_lengths, list) else self._as_list(element_lengths)
                )
            return self._op("ts.mrg_sort", src_list, [dst], attrs, loc)

        if compute_name == "gather_mask":
            if target is None:
                target = self._fresh("tmp")
            src0 = self._value(call.args[0])
            dst = self._target_value(target, src0, call=call)
            attrs = self._api_attrs(call, _ASCEND_C_GATHER_MASK_ATTRS)
            if attrs.get("repeat_time") is None and attrs.get("repeat_times") is not None:
                attrs["repeat_time"] = attrs["repeat_times"]
            attrs.pop("repeat_times", None)
            return self._op("ts.gather_mask", [src0], [dst], attrs, loc)

        if compute_name == "arith_progression":
            if target is None:
                target = self._fresh("tmp")
            first_node = call.args[0] if len(call.args) > 0 else self._kw(call, "first_term", ast.Constant(value=0))
            diff_node = call.args[1] if len(call.args) > 1 else self._kw(call, "common_diff", ast.Constant(value=1))
            shape_node = self._kw(call, "shape", None)
            if shape_node is None:
                raise ValueError("arith_progression requires shape=")
            shape = list(shape_node) if isinstance(shape_node, list) else self._as_list(shape_node)
            dtype = self._const_or_expr(self._kw(call, "dtype", "int32"))
            dst = Value(target, attrs={"shape": shape, "dtype": dtype, "mem_loc": MemLoc.UB})
            self.env[target] = dst
            attrs = self._schema_attrs(call, "ts.arith_progression")
            attrs["first_term"] = self._const_or_expr(first_node)
            attrs["common_diff"] = self._const_or_expr(diff_node)
            return self._op("ts.arith_progression", [], [dst], attrs, loc)

        if compute_name == "init_global_memory":
            if target is None:
                target = self._fresh("tmp")
            value_node = call.args[0] if call.args else self._kw(call, "value", None)
            if value_node is None:
                raise ValueError("init_global_memory requires value")
            src_node = self._kw(call, "src", None)
            if src_node is None:
                raise ValueError("init_global_memory requires src=")
            src = self._value(src_node)
            dst = self._target_value(target, src, call=call)
            attrs = self._schema_attrs(call, "ts.init_global_memory")
            attrs["value"] = self._const_or_expr(value_node)
            return self._op("ts.init_global_memory", [], [dst], attrs, loc)

        if compute_name in _ASCEND_C_TENSOR_STATE_API_NAMES:
            if len(call.args) != 1:
                raise ValueError(f"{compute_name} requires exactly one tensor operand")
            attrs = self._schema_attrs(call, f"ts.{compute_name}")
            return self._op(f"ts.{compute_name}", [self._value(call.args[0])], [], attrs, loc)

        if compute_name in _ASCEND_C_SHAPE_STATE_API_NAMES:
            attrs = self._schema_attrs(call, f"ts.{compute_name}")
            if compute_name == "set_fmatrix":
                if len(call.args) not in {0, 3, 4}:
                    raise ValueError("SetFmatrix accepts config= or (l1_h, l1_w, pad_list[, mode])")
                for name, node in zip(("l1_h", "l1_w", "pad_list", "mode"), call.args):
                    attrs[name] = self._const_or_expr(node)
            elif compute_name == "matmul_set_org_shape":
                if len(call.args) not in {3, 4, 5}:
                    raise ValueError("Matmul.SetOrgShape requires 3, 4, or 5 shape arguments")
                for name, node in zip(("org_m", "org_n", "org_ka", "org_kb", "org_kc"), call.args):
                    attrs[name] = self._const_or_expr(node)
                if len(call.args) == 3:
                    attrs["org_kb"] = attrs["org_ka"]
            else:
                if len(call.args) != 3:
                    raise ValueError("Matmul.SetSingleShape requires (single_m, single_n, single_k)")
                for name, node in zip(("single_m", "single_n", "single_k"), call.args):
                    attrs[name] = self._const_or_expr(node)
            return self._op(f"ts.{compute_name}", [], [], attrs, loc)

        if compute_name in _ASCEND_C_MATMUL_API_NAMES:
            attrs = self._schema_attrs(call, f"ts.{compute_name}")
            if compute_name == "matmul_get_tensor_c":
                if len(call.args) != 1 or target is None:
                    raise ValueError("Matmul.GetTensorC requires one accumulator and an assignment target")
                acc = self._value(call.args[0])
                dst = self._target_value(target, acc, call=call)
                return self._op("ts.matmul_get_tensor_c", [acc], [dst], attrs, loc)
            if len(call.args) != 3:
                raise ValueError(f"{compute_name} requires explicit (a, b, acc) operands")
            a, b, acc = (self._value(arg) for arg in call.args)
            if compute_name == "matmul_iterate":
                out = acc if target is None else self._target_value(target, acc, call=call)
                return self._op("ts.matmul_iterate", [a, b, acc], [out], attrs, loc)
            if target is None:
                raise ValueError("Matmul.IterateAll requires an assignment target for C")
            dst = self._target_value(target, acc, call=call)
            return self._op("ts.matmul_iterate_all", [a, b, acc], [dst], attrs, loc)

        if compute_name in _ASCEND_C_CONTROL_API_NAMES:
            attrs = self._schema_attrs(call, f"ts.{compute_name}")
            if compute_name == "set_cmp_mask":
                if len(call.args) != 1:
                    raise ValueError("SetCmpMask requires one positional tensor operand")
                return self._op("ts.set_cmp_mask", [self._value(call.args[0])], [], attrs, loc)
            if compute_name == "set_load_data_repeat" and attrs["repeat_mode"] not in {0, 1}:
                raise ValueError("SetLoadDataRepeat repeat_mode must be 0 or 1")
            if compute_name == "set_hf32":
                if len(call.args) > 2:
                    raise ValueError("SetHF32 accepts at most (enable_hf32, trans_mode)")
                for name, node in zip(("enable_hf32", "trans_mode"), call.args):
                    attrs[name] = self._const_or_expr(node)
            elif compute_name == "set_hf32_mode":
                if len(call.args) > 1:
                    raise ValueError("SetHF32Mode accepts one mode")
                if call.args:
                    attrs["mode"] = self._const_or_expr(call.args[0])
                if attrs["mode"] is None:
                    raise ValueError("SetHF32Mode requires mode")
            elif call.args:
                raise ValueError(f"{compute_name} does not accept positional operands")
            return self._op(f"ts.{compute_name}", [], [], attrs, loc)

        if compute_name == "power":
            if len(call.args) not in {2, 3}:
                raise ValueError("Power requires two data operands and an optional workspace")
            lhs_node, rhs_node = call.args[:2]
            lhs_scalar = self._is_scalar_api_operand(lhs_node)
            rhs_scalar = self._is_scalar_api_operand(rhs_node)
            scalar_side = self._const_or_expr(self._kw(call, "scalar_side", None))
            if scalar_side == "base":
                lhs_scalar = True
            elif scalar_side == "exponent":
                rhs_scalar = True
            if lhs_scalar and rhs_scalar:
                raise ValueError("Power requires at least one tensor operand")

            with_tmp = len(call.args) == 3
            workspace = self._value(call.args[2]) if with_tmp else None
            attrs = self._schema_attrs(call, "ts.power")
            attrs["has_shared_tmp"] = with_tmp
            if lhs_scalar:
                tensor = self._value(rhs_node)
                inputs = [tensor]
                op_name = "ts.power_scalar_tensor"
                attrs.update({"scalar": self._const_or_expr(lhs_node), "scalar_side": "base"})
            elif rhs_scalar:
                tensor = self._value(lhs_node)
                inputs = [tensor]
                op_name = "ts.power_tensor_scalar"
                attrs.update({"scalar": self._const_or_expr(rhs_node), "scalar_side": "exponent"})
            else:
                tensor = self._value(lhs_node)
                inputs = [tensor, self._value(rhs_node)]
                op_name = "ts.power"
            if workspace is not None:
                inputs.append(workspace)
                op_name += "_with_tmp"
            if target is None:
                target = self._fresh("tmp")
            dst = self._target_value(target, tensor, call=call)
            return self._op(op_name, inputs, [dst], attrs, loc)

        if compute_name in {"get_acc_val", "scalar_expr", "set_value",
                            "adds_register", "muls_register"}:
            inputs = [self._value(arg) for arg in call.args]
            explicit_dst = self._kw(call, "dst", None)
            if explicit_dst is not None:
                dst = self._value(explicit_dst)
            elif inputs:
                dst = self._target_value(target or self._fresh(compute_name), inputs[0], call=call)
            else:
                dst_name = target or self._fresh(compute_name)
                dst = Value(
                    name=dst_name,
                    attrs={"shape": [1], "dtype": DType.FP32, "mem_loc": MemLoc.REG},
                )
                self.env[dst_name] = dst
            if compute_name in {"get_acc_val", "scalar_expr"}:
                dst.attrs.update(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.REG)
                dst.attrs.pop("region", None)
            return self._op(f"ts.{compute_name}", inputs, [dst],
                            self._schema_attrs(call, f"ts.{compute_name}"), loc)

        if compute_name == "gelu":
            if len(call.args) != 2:
                raise ValueError("Gelu requires src and explicit workspace")
            inputs = [self._value(arg) for arg in call.args]
            explicit_dst = self._kw(call, "dst", None)
            dst = (self._value(explicit_dst) if explicit_dst is not None else
                   self._target_value(target or self._fresh("gelu"), inputs[0], call=call))
            return self._op("ts.gelu", inputs, [dst], self._schema_attrs(call, "ts.gelu"), loc)

        if compute_name in _ASCEND_C_BINARY_API_NAMES:
            if target is None:
                target = self._fresh("tmp")
            input_count = 3 if compute_name == "select_with_bytes_mask" else 2
            if len(call.args) != input_count:
                raise ValueError(f"{compute_name} requires {input_count} positional operands")
            inputs = [self._value(arg) for arg in call.args]
            dst = self._target_value(target, inputs[0], call=call)
            attrs = self._schema_attrs(call, f"ts.{compute_name}")
            self._validate_ascend_api_attrs(compute_name, attrs, call)
            return self._op(f"ts.{compute_name}", inputs, [dst], attrs, loc)

        if compute_name in _ASCEND_C_UNARY_API_NAMES:
            src = self._value(call.args[0])
            explicit_dst = self._kw(call, "dst", None)
            if explicit_dst is not None:
                if compute_name not in {"data_copy", "data_copy_pad", "fixpipe", "load_data", "rsqrt"}:
                    raise ValueError(f"{compute_name} does not support an explicit dst")
                if target is not None:
                    raise ValueError("an explicit dst transfer must be a standalone call")
                if any(self._kw(call, key, None) is not None for key in ("shape", "dtype", "mem_loc")):
                    raise ValueError("an explicit dst supplies its own shape, dtype and mem_loc")
                dst = self._value(explicit_dst)
            else:
                if target is None:
                    target = self._fresh("tmp")
                dst = self._target_value(target, src, call=call)
            attrs = self._schema_attrs(call, f"ts.{compute_name}")
            self._validate_ascend_api_attrs(compute_name, attrs, call)
            inputs = [src]
            op_name = f"ts.{compute_name}"
            if compute_name == "data_copy_pad" and self._kw(call, "after", None) is not None:
                inputs.append(self._value(self._kw(call, "after")))
                return self._op("ts.data_copy_pad_after", inputs, [dst], attrs, loc)
            if compute_name == "load_data" and len(call.args) > 1:
                if len(call.args) != 2:
                    raise ValueError("MX LoadData requires packed data and scale operands")
                inputs.append(self._value(call.args[1]))
                op_name = "ts.load_data_mx"
            if compute_name == "fixpipe" and len(call.args) > 1:
                inputs.append(self._value(call.args[1]))
                op_name = "ts.fixpipe_with_tmp"
            if compute_name in {"exp", "sigmoid"} and len(call.args) > 1:
                inputs.append(self._value(call.args[1]))
                op_name = f"ts.{compute_name}_with_tmp"
            if compute_name in {"exp", "sigmoid"}:
                attrs["tmp_buffer_mode"] = "explicit" if len(call.args) > 1 else "framework"
            if compute_name == "softmax" and len(call.args) > 1:
                inputs.append(self._value(call.args[1]))
                op_name = "ts.softmax_with_tmp"
            if len(call.args) != len(inputs):
                raise ValueError(f"{compute_name} received unsupported positional operands")
            return self._op(op_name, inputs, [dst], attrs, loc)

        if compute_name in _COMPUTE_BINARY_OPS:
            if target is None:
                target = self._fresh("tmp")
            lhs = self._value(call.args[0])
            rhs = self._value(call.args[1])
            dst_node = self._kw(call, "dst", None)
            dst = self._value(dst_node) if dst_node is not None else self._target_value(target, lhs, call=call)
            # muls 的第二操作数是标量语义（指令立即数或标量张量）：按 opdef 放进
            # scalar attr、输入只保留 src，保持 VMULS 计费（区别于 2 输入 VMUL 的 mul）。
            # rhs 为张量时（cast 产出的标量张量），其生产 op 仍在图中独立计费。
            if compute_name == "muls":
                scalar = rhs.attrs.get("const", rhs.attrs.get("expr", rhs.name))
                return self._op("ts.muls", [lhs], [dst], {"scalar": scalar, **self._perf_attrs(call)}, loc)
            # topk 的第二参数是输出形状参照（eng DSL 的 topk(src, src) 形式），
            # 按 opdef 单输入语义仅保留 src。
            if compute_name == "topk":
                return self._op("ts.topk", [lhs], [dst], self._perf_attrs(call), loc)
            return self._op(_COMPUTE_BINARY_OPS[compute_name], [lhs, rhs], [dst], self._perf_attrs(call), loc)

        if compute_name in _COMPUTE_UNARY_OPS:
            if target is None:
                target = self._fresh("tmp")
            src = self._value(call.args[0])
            dst_node = self._kw(call, "dst", None)
            dst = self._value(dst_node) if dst_node is not None else self._target_value(target, src, call=call)
            attrs = self._perf_attrs(call)
            if compute_name == "cast":
                attrs["round_mode"] = self._const_or_expr(self._kw(call, "round_mode", "CAST_NONE"))
            return self._op(_COMPUTE_UNARY_OPS[compute_name], [src], [dst], attrs, loc)

        if compute_name in _REDUCE_OPS and self._is_ascend_reduce_call(call):
            if target is None:
                target = self._fresh("tmp")
            src = self._value(call.args[0])
            dst = self._target_value(target, src, call=call)
            inputs = [src]
            suffix = ""
            if len(call.args) > 1:
                inputs.append(self._value(call.args[1]))
                suffix = "_with_tmp"
            op_name = f"ts.{compute_name}_ascend_c{suffix}"
            attrs = self._schema_attrs(call, op_name)
            extra_name = "is_set_mask" if compute_name == "reduce_sum" else "cal_index"
            attrs[extra_name] = self._const_or_expr(self._kw(call, extra_name, False))
            return self._op(op_name, inputs, [dst], attrs, loc)

        compute_reduce = compute_name in set(_REDUCE_OPS) | {"broadcast"}
        if compute_reduce:
            op_name = compute_name
            if target is None:
                target = self._fresh("tmp")
            src = self._value(call.args[0])
            dst = self._target_value(target, src, call=call)
            attrs = {
                "axis": self._const_or_expr(self._kw(call, "axis", call.args[1] if len(call.args) > 1 else 0)),
                **self._perf_attrs(call),
            }
            keepdim = self._kw(call, "keepdim", None)
            if keepdim is not None:
                attrs["keepdim"] = self._const_or_expr(keepdim)
            independent = self._kw(call, "independent_reductions", None)
            if independent is not None:
                attrs["independent_reductions"] = bool(independent)
            broadcast_shape = self._kw(call, "broadcast_shape", self._kw(call, "shape", None))
            if compute_name == "broadcast" and broadcast_shape is not None:
                attrs["broadcast_shape"] = self._as_list(broadcast_shape)
            return self._op(f"ts.{op_name}", [src], [dst], attrs, loc)

        if compute_name == "sparse_cube_load":
            # cube 侧稀疏搬入（GM -> L1，AIC MTE2 记账）：dst 默认驻留 L1。
            if target is None:
                target = self._fresh("sparse_load")
            src = self._value(call.args[0])
            dst = self._target_value(target, src, call=call)
            dst.attrs["mem_loc"] = MemLoc.L1
            attrs = {
                "access_groups": self._const_or_expr(self._kw(call, "access_groups", 1)),
                "distinct_ratio": self._const_or_expr(self._kw(call, "distinct_ratio", 1.0)),
                **self._perf_attrs(call),
            }
            return self._op("ts.sparse_cube_load", [src], [dst], attrs, loc)

        if compute_name == "view":
            if target is None:
                target = self._fresh("view")
            src = self._value(call.args[0])
            dst = self._target_value(target, src, call=call)
            dst.attrs["mem_loc"] = MemLoc.UB
            offsets_arg = self._kw(call, "offsets", [0] * len(dst.attrs.get("shape", [])))
            offsets = list(offsets_arg) if isinstance(offsets_arg, list) else self._as_list(offsets_arg)
            attrs = {
                "offsets": offsets,
                "sizes": list(dst.attrs.get("shape") or src.attrs.get("shape") or [1]),
            }
            return self._op("ts.view", [src], [dst], attrs, loc)

        if self._namespace_call_name(call, "sync") == "barrier_all":
            return self._op("ts.barrier_all", [], [], {}, loc)

        raise NotImplementedError(f"Unsupported DSL call: {ast.unparse(call)}")

    def _lower_multi_output_api(
        self,
        call: ast.Call,
        targets: tuple[str, ...],
        loc: SourceLoc | None,
    ) -> MirOp:
        """下沉multi output api相关内容。"""
        compute_name = self._compute_call_name(call)
        if compute_name == "normalize":
            if len(targets) != 2 or len(call.args) != 6:
                raise ValueError(
                    "Normalize requires (input_mean, input_variance, input_x, gamma, beta, workspace) and 2 outputs"
                )
            inputs = [self._value(arg) for arg in call.args]
            attrs = self._schema_attrs(call, "ts.normalize")
            outputs = [
                self._target_value(targets[0], inputs[2], call=call),
                self._target_value(targets[1], inputs[0], call=call),
            ]
            outputs[1].attrs["dtype"] = "float32"
            outputs[1].attrs["shape"] = [attrs["a_length"]]
            outputs[1].attrs.pop("region", None)
            return self._op("ts.normalize", inputs, outputs, attrs, loc)

        if compute_name == "layer_norm":
            if len(targets) != 3 or len(call.args) != 4:
                raise ValueError("LayerNorm requires (input_x, gamma, beta, workspace) and 3 outputs")
            inputs = [self._value(arg) for arg in call.args]
            attrs = self._schema_attrs(call, "ts.layer_norm")
            outputs = [self._target_value(targets[0], inputs[0], call=call)]
            for name in targets[1:]:
                output = self._target_value(name, inputs[0], call=call)
                output.attrs["dtype"] = "float32"
                output.attrs["shape"] = [attrs["a_length"]]
                output.attrs.pop("region", None)
                outputs.append(output)
            return self._op("ts.layer_norm", inputs, outputs, attrs, loc)

        if compute_name == "trans_data_to_5hd":
            if len(targets) != 16 or len(call.args) != 16:
                raise ValueError("TransDataTo5HD requires 16 source tensors and 16 outputs")
            inputs = [self._value(arg) for arg in call.args]
            outputs = [
                self._target_value(name, template, call=call)
                for name, template in zip(targets, inputs)
            ]
            attrs = self._schema_attrs(call, "ts.trans_data_to_5hd")
            self._validate_ascend_api_attrs(compute_name, attrs, call)
            return self._op("ts.trans_data_to_5hd", inputs, outputs, attrs, loc)

        if compute_name == "softmax":
            if len(targets) != 3 or len(call.args) not in {1, 2}:
                raise ValueError("SoftMax stats overload requires 3 outputs and an optional workspace")
            src = self._value(call.args[0])
            inputs = [src]
            op_name = "ts.softmax_with_stats"
            if len(call.args) == 2:
                inputs.append(self._value(call.args[1]))
                op_name = "ts.softmax_with_stats_tmp"
            attrs = self._schema_attrs(call, "ts.softmax")
            stats_shape = self._kw(call, "stats_shape", None)
            stats_dtype = self._const_or_expr(self._kw(call, "stats_dtype", None))
            attrs.update({
                "stats_shape": self._as_list(stats_shape) if stats_shape is not None else None,
                "stats_dtype": stats_dtype,
            })
            outputs = [self._target_value(targets[0], src, call=call)]
            outputs.extend(self._stats_outputs(targets[1:], src, attrs["stats_shape"], stats_dtype))
            return self._op(op_name, inputs, outputs, attrs, loc)

        if compute_name == "softmax_flash_v2":
            update = len(targets) == 4
            expected_inputs = {1, 2} if not update else {3, 4}
            if len(targets) not in {3, 4} or len(call.args) not in expected_inputs:
                raise ValueError("SoftmaxFlashV2 requires 3 no-update outputs or 4 update outputs")
            inputs = [self._value(arg) for arg in call.args]
            with_tmp = len(call.args) == (4 if update else 2)
            op_name = "ts.softmax_flash_v2_update" if update else "ts.softmax_flash_v2"
            if with_tmp:
                op_name += "_with_tmp"
            attrs = self._schema_attrs(call, op_name)
            attrs["is_update"] = update
            stats_shape = self._kw(call, "stats_shape", None)
            stats_dtype = self._const_or_expr(self._kw(call, "stats_dtype", None))
            attrs.update({
                "stats_shape": self._as_list(stats_shape) if stats_shape is not None else None,
                "stats_dtype": stats_dtype,
            })
            outputs = [self._target_value(targets[0], inputs[0], call=call)]
            outputs.extend(self._stats_outputs(targets[1:3], inputs[0], attrs["stats_shape"], stats_dtype))
            if update:
                outputs.extend(self._stats_outputs(targets[3:], inputs[0], attrs["stats_shape"], inputs[0].attrs.get("dtype")))
            return self._op(op_name, inputs, outputs, attrs, loc)

        if compute_name == "topk":
            if len(targets) != 2 or len(call.args) < 4:
                raise ValueError("TopK Ascend C overload requires 2 outputs and 4 inputs")
            inputs = [self._value(arg) for arg in call.args[:4]]
            attrs = self._schema_attrs(call, "ts.topk_ascend_c")
            if isinstance(attrs["n"], int) and isinstance(attrs["inner"], int) and attrs["n"] > attrs["inner"]:
                raise ValueError("TopK requires n <= inner")
            output_shape = self._kw(call, "output_shape", None)
            output_shape = self._as_list(output_shape) if output_shape is not None else [attrs["outter"], attrs["k"]]
            outputs = [self._target_value(name, inputs[0], call=call) for name in targets]
            for output in outputs:
                output.attrs["shape"] = output_shape
                output.attrs.pop("region", None)
            outputs[1].attrs["dtype"] = "int32"
            return self._op("ts.topk_ascend_c", inputs, outputs, attrs, loc)

        if compute_name == "sort":
            if len(targets) != 2 or len(call.args) < 3:
                raise ValueError("Sort overload requires 2 outputs and (src, src_index, workspace) inputs")
            inputs = [self._value(arg) for arg in call.args[:3]]
            outputs = [
                self._target_value(targets[0], inputs[0], call=call),
                self._target_value(targets[1], inputs[1], call=call),
            ]
            attrs = self._schema_attrs(call, "ts.sort")
            return self._op("ts.sort", inputs, outputs, attrs, loc)

        if compute_name == "extract":
            if len(targets) != 2 or len(call.args) != 1:
                raise ValueError("Extract overload requires 2 outputs and (sorted,) input")
            inputs = [self._value(call.args[0])]
            # Source Extract writes the outValue/outIdx UB buffers; pin both
            # outputs to UB so region binding does not fall back to GM.
            outputs = [
                self._target_value(targets[0], inputs[0], call=call),
                self._target_value(targets[1], inputs[0], call=call),
            ]
            for output in outputs:
                output.attrs.setdefault("mem_loc", MemLoc.UB)
            attrs = self._schema_attrs(call, "ts.extract")
            return self._op("ts.extract", inputs, outputs, attrs, loc)

        raise NotImplementedError(f"Unsupported multi-output DSL call: {ast.unparse(call)}")

    def _lower_channel(self, name: str, call: ast.Call) -> ChannelDef:
        """下沉channel相关内容。"""
        method = self._attr_name(call.func)
        args = _pipe_arguments(call, method)
        mode = ChannelMode.BROADCAST if method == "BroadcastPipe" else ChannelMode.FIFO
        fanout = self._const_or_expr(args.get("fanout", 2 if mode == ChannelMode.BROADCAST else 1))
        producers = self._const_or_expr(args.get("producers", 1))
        capacity = self._const_or_expr(args.get("capacity", fanout))
        if any(type(n) is not int or n <= 0 for n in (capacity, producers, fanout)):
            raise ValueError(f"{method} capacity, producers and fanout must be positive integers")
        if mode == ChannelMode.BROADCAST and fanout < 2:
            raise ValueError("BroadcastPipe requires at least two readers")
        bind = self._const_or_expr(args.get("bind", "same_cv_group"))
        if bind not in ("same_cv_group", "global"):
            raise ValueError(f"Invalid pipe bind: {bind}")
        fixed_slots = self._const_or_expr(args.get("fixed_slots", False))
        if type(fixed_slots) is not bool:
            raise ValueError("pipe fixed_slots must be a boolean")
        attrs = {"workspace": self._const_or_expr(args.get("workspace", name))}
        if fixed_slots:
            attrs["fixed_slots"] = True
        ordered_tokens = self._const_or_expr(args.get("ordered_tokens", False))
        if ordered_tokens is not False:
            attrs["ordered_tokens"] = ordered_tokens
        return ChannelDef(
            name=name, mode=mode, capacity=capacity, fanout=fanout, producers=producers, bind=bind,
            attrs=attrs,
        )

    def _lower_pipe_call(self, pipe_name: str, method: str, call: ast.Call, target: str | None, loc: SourceLoc | None) -> MirOp:
        channel = self.channels[pipe_name]
        if method == "workspace":
            raise NotImplementedError("pipe.workspace(...) was removed; use pipe[...] as the workspace tensor")
        if method not in ("push", "pop"):
            raise ValueError(f"Unsupported pipe method: {method}")
        args = _pipe_arguments(call, method)
        if target is not None:
            raise ValueError(f"pipe.{method} is a synchronization statement; read data from {pipe_name}[...]")
        token = self._const_or_expr(args.get("token", 0))
        stage = self._expr_eval.const_or_expr(args.get("stage", 0), fold_constants=True)
        channel.validate_stage(stage)
        attrs = {"channel": channel.name, "token": token, "stage": stage}
        if method == "push":
            if "fanout" in args:
                fanout = self._const_or_expr(args["fanout"])
                channel.validate_push_fanout(fanout, allow_expr=not isinstance(args["fanout"], ast.Constant))
                attrs["fanout"] = fanout
            if bool(channel.attrs.get("fixed_slots")) != ("slot" in args):
                raise ValueError("slot must be supplied exactly when fixed_slots=True")
            if "slot" in args:
                slot = self._const_or_expr(args["slot"])
                if isinstance(args["slot"], ast.Constant) or not isinstance(slot, str):
                    if type(slot) is not int or slot < 0:
                        raise ValueError("pipe slot must be a nonnegative integer")
                attrs["workspace_slot"] = slot
        else:
            if (channel.mode == ChannelMode.BROADCAST) != ("consumer" in args):
                raise ValueError("consumer must be supplied exactly for BroadcastPipe")
            if "consumer" in args:
                consumer = self._const_or_expr(args["consumer"])
                if isinstance(args["consumer"], ast.Constant) or not isinstance(consumer, str):
                    if type(consumer) is not int:
                        raise ValueError("consumer must be an integer reader ID")
                attrs["consumer"] = consumer
            # Slices captured after this pop keep its token across subsequent pops.
            handle = self.env[pipe_name]
            self.env[pipe_name] = replace(handle, attrs={**handle.attrs, "token": token, "stage": stage})
        return self._op(f"ts.channel_{method}", [], [], attrs, loc)

    def _op(self, name: str, inputs: list[Value], outputs: list[Value], attrs: dict[str, Any], loc: SourceLoc | None) -> MirOp:
        """处理 `_op` 的职责。"""
        return self._op_builder.build(name, inputs, outputs, attrs, loc)

    def _value(self, expr: ast.AST | None, hint: list[Any] | None = None) -> Value:
        """处理 `_value` 的职责。"""
        if isinstance(expr, ast.Call):
            pipe, method = self._pipe_method(expr)
            if pipe is not None and method != "view":
                raise ValueError("pipe methods are synchronization statements; read data from pipe[...]")
        return self._region_lowering.value(expr, hint)

    def _region(self, value: Value) -> TensorRegion:
        """处理 `_region` 的职责。"""
        return self._region_lowering.region(value)

    def _target_value(self, name: str, template: Value, call: ast.Call | None = None) -> Value:
        """处理 `_target_value` 的职责。"""
        return self._region_lowering.target_value(name, template, call)

    def _logical_gemm_target(self, name: str, a: Value, b: Value, call: ast.Call) -> Value:
        """处理 `_logical_gemm_target` 的职责。"""
        return self._region_lowering.logical_gemm_target(name, a, b, call)

    def _shape_hint(self, expr: ast.AST) -> list[Any] | None:
        """处理 `_shape_hint` 的职责。"""
        return self._region_lowering.shape_hint(expr)

    def _task_index_names(self, optional_vars: ast.AST | None, rank: int) -> list[str]:
        """处理 `_task_index_names` 的职责。"""
        if optional_vars is None:
            return [f"i{i}" for i in range(rank)]
        if isinstance(optional_vars, ast.Name):
            return [optional_vars.id]
        if isinstance(optional_vars, ast.Tuple):
            return [self._name(elt) for elt in optional_vars.elts]
        raise NotImplementedError("Unsupported Task as-target")

    def _range_from_iter(self, expr: ast.AST) -> Any:
        """处理 `_range_from_iter` 的职责。"""
        if isinstance(expr, ast.Call) and self._is_t_call(expr, {"serial"}):
            return self._const_or_expr(expr.args[0])
        return self._expr(expr)

    def _tensor_shape(self, annotation: ast.AST | None) -> list[Any]:
        """处理 `_tensor_shape` 的职责。"""
        if not isinstance(annotation, ast.Call):
            return []
        return self._as_list(annotation.args[0]) if annotation.args else []

    def _tensor_dtype(self, annotation: ast.AST | None) -> str:
        """处理 `_tensor_dtype` 的职责。"""
        if not isinstance(annotation, ast.Call) or len(annotation.args) < 2:
            return "float16"
        return self._const_or_expr(annotation.args[1])

    def _as_list(self, value: ast.AST | Any) -> list[Any]:
        """处理 `_as_list` 的职责。"""
        return self._region_lowering.as_list(value)

    def _const_or_expr(self, value: ast.AST | Any) -> Any:
        """处理 `_const_or_expr` 的职责。"""
        return self._expr_eval.const_or_expr(value)

    def _expr(self, expr: ast.AST) -> str:
        """处理 `_expr` 的职责。"""
        return expr_to_source(expr)

    def _kw(self, call: ast.Call, name: str, default: Any = None) -> Any:
        """处理 `_kw` 的职责。"""
        for kw in call.keywords:
            if kw.arg == name:
                return kw.value
        return default

    def _perf_attrs(self, call: ast.Call) -> dict[str, Any]:
        """处理 `_perf_attrs` 的职责。"""
        attrs: dict[str, Any] = {}
        for name in (
            "pipe_barrier_after",
            "pipeline_stage",
            "workspace",
            "workspace_slot",
            "pipeline_role",
            "aiv_lane",
            "gm_strides",
            "gm_allocation",
            "gm_slot",
        ):
            value = self._kw(call, name, None)
            if value is not None:
                attrs[name] = self._const_or_expr(value)
        valid_shape = self._kw(call, "valid_shape", None)
        if valid_shape is not None:
            attrs["valid_shape"] = self._as_list(valid_shape)
        return attrs

    def _api_attrs(self, call: ast.Call, defaults: dict[str, Any]) -> dict[str, Any]:
        """处理 `_api_attrs` 的职责。"""
        attrs = {
            name: self._const_or_expr(self._kw(call, name, default))
            for name, default in defaults.items()
        }
        attrs.update(self._perf_attrs(call))
        return attrs

    def _schema_attrs(self, call: ast.Call, op_name: str) -> dict[str, Any]:
        """处理 `_schema_attrs` 的职责。"""
        op_def = get_op_def(op_name)
        if op_def is None:
            raise NotImplementedError(f"Unsupported DSL op: {op_name}")
        return {
            name: self._const_or_expr(self._kw(call, name, attr_def.default))
            for name, attr_def in op_def.attrs.items()
        }

    def _is_ascend_reduce_call(self, call: ast.Call) -> bool:
        """判断ascend reduce call相关内容。"""
        ascend_attrs = _ASCEND_C_REDUCE_API_ATTR_NAMES | {"is_set_mask", "cal_index"}
        if any(kw.arg in ascend_attrs for kw in call.keywords):
            return self._const_or_expr(self._kw(call, "overload", "high_level")) != "axis"
        if len(call.args) < 2:
            return False
        axis_or_workspace = self._const_or_expr(call.args[1])
        return not isinstance(axis_or_workspace, int)

    def _is_scalar_api_operand(self, operand: ast.AST) -> bool:
        """判断scalar api operand相关内容。"""
        value = self._const_or_expr(operand)
        return isinstance(value, (int, float, complex)) and not isinstance(value, bool)

    def _validate_ascend_api_attrs(self, name: str, attrs: dict[str, Any], call: ast.Call) -> None:
        """校验ascend api attrs相关内容。"""
        if name == "data_copy_pad" and attrs["padding_mode"] not in {"Normal", "Compact"}:
            raise ValueError("DataCopyPad padding_mode must be Normal or Compact")
        if name == "fixpipe":
            if attrs["format"] not in {"ROW_MAJOR", "NZ"}:
                raise ValueError("Fixpipe format must be ROW_MAJOR or NZ")
            if self._kw(call, "mem_loc", None) is None and self._kw(call, "dst", None) is None:
                raise ValueError("Fixpipe requires an explicit destination mem_loc")
        if name == "trans_data_to_5hd" and attrs["address_list_size"] != 16:
            raise ValueError("TransDataTo5HD requires a 16-entry address list")
        if name == "select_with_bytes_mask":
            if attrs["scalar_side"] not in {"src0", "src1"}:
                raise ValueError("SelectWithBytesMask scalar_side must be src0 or src1")
            if (
                isinstance(attrs["mask_last_axis"], int)
                and isinstance(attrs["src_last_axis"], int)
                and attrs["mask_last_axis"] < attrs["src_last_axis"]
            ):
                raise ValueError("SelectWithBytesMask requires mask_last_axis >= src_last_axis")

    def _is_tensor_alias(self, value: ast.AST) -> bool:
        """判断tensor alias相关内容。"""
        if isinstance(value, ast.Name):
            source = self.env.get(value.id)
            return source is not None and self._is_tensor_value(source)
        if isinstance(value, ast.Subscript):
            base = value.value
            return isinstance(base, ast.Name) and base.id in self.env and self._is_tensor_value(self.env[base.id])
        return False

    @staticmethod
    def _is_tensor_value(value: Value) -> bool:
        """判断tensor value相关内容。"""
        if value.attrs.get("workspace_handle"):
            return False
        return any(key in value.attrs for key in ("shape", "mem_loc", "region", "dtype", "workspace_handle"))

    def _stats_outputs(
        self,
        targets: tuple[str, ...],
        template: Value,
        shape: list[Any] | None,
        dtype: Any,
    ) -> list[Value]:
        """处理 `_stats_outputs` 的职责。"""
        outputs = [self._target_value(name, template) for name in targets]
        for output in outputs:
            output.attrs["shape"] = list(shape or [])
            output.attrs["dtype"] = dtype
            output.attrs.pop("region", None)
        return outputs

    def _is_t_call(self, call: ast.Call, names: set[str]) -> bool:
        """判断t call相关内容。"""
        return isinstance(call.func, ast.Attribute) and self._attr_name(call.func) in names

    def _is_lowerable_call(self, call: ast.Call) -> bool:
        """判断lowerable call相关内容。"""
        if self._pipe_method(call)[0] is not None:
            return True
        compute_name = self._compute_call_name(call)
        if compute_name in (
            set(_COMPUTE_BINARY_OPS)
            | set(_COMPUTE_UNARY_OPS)
            | _ASCEND_C_UNARY_API_NAMES
            | _ASCEND_C_BINARY_API_NAMES
            | _ASCEND_C_CONTROL_API_NAMES
            | _ASCEND_C_TENSOR_STATE_API_NAMES
            | _ASCEND_C_SHAPE_STATE_API_NAMES
            | _ASCEND_C_MATMUL_API_NAMES
            | set(_ASCEND_C_MULTI_OUTPUT_APIS)
            | {
            "fill",
            "gemm",
            "broadcast",
            "view",
            "reinterpret_cast",
            "sum",
            "cumsum_ascend_c",
            "scalar_aiv",
            "get_acc_val", "scalar_expr", "set_value",
            "adds_register", "muls_register", "gelu",
            "duplicate",
            "leaky_relu",
            "brcb",
            "data_copy_ub2ub",
            "power",
            "sort_pairs", "merge_pairs",
            "sort32",
            "mrg_sort",
            "gather_mask",
            "arith_progression",
            "init_global_memory",
            "adds",
            "sparse_cube_load",
        }
            | set(_REDUCE_OPS)
            | set(_FIXED_REDUCE_OPS)
        ):
            return True
        return self._is_t_call(
            call,
            {"copy", "scalar"},
        ) or self._alloc_mem(call) is not None or self._namespace_call_name(call, "sync") == "barrier_all"

    def _compute_call_name(self, call: ast.Call) -> str | None:
        """计算call name相关内容。"""
        return self._namespace_call_name(call, "compute")

    def _alloc_mem(self, call: ast.Call) -> MemLoc | None:
        """处理 `_alloc_mem` 的职责。"""
        alloc_name = self._namespace_call_name(call, "alloc")
        if alloc_name is not None:
            return _ALLOC_NAMESPACE_MEM.get(alloc_name)
        return None

    def _namespace_call_name(self, call: ast.Call, namespace: str) -> str | None:
        """处理 `_namespace_call_name` 的职责。"""
        if not isinstance(call.func, ast.Attribute):
            return None
        if isinstance(call.func.value, ast.Attribute) and self._attr_name(call.func.value) == namespace:
            return call.func.attr
        return None

    def _pipe_method(self, call: ast.Call) -> tuple[str | None, str]:
        """处理 `_pipe_method` 的职责。"""
        if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
            pipe_name = call.func.value.id
            if pipe_name in self.channels:
                return pipe_name, call.func.attr
        return None, ""

    def _attr_name(self, expr: ast.AST) -> str:
        """处理 `_attr_name` 的职责。"""
        return expr.attr if isinstance(expr, ast.Attribute) else self._name(expr)

    def _name(self, expr: ast.AST) -> str:
        """处理 `_name` 的职责。"""
        if isinstance(expr, ast.Name):
            return expr.id
        raise NotImplementedError(f"Expected name, got {ast.dump(expr, include_attributes=False)}")

    def _fresh(self, prefix: str) -> str:
        """处理 `_fresh` 的职责。"""
        self._value_seq += 1
        return f"{prefix}{self._value_seq}"

    def _loc(self, node: ast.AST) -> SourceLoc:
        """处理 `_loc` 的职责。"""
        return SourceLoc(line=getattr(node, "lineno", None), column=getattr(node, "col_offset", None))


def dsl_to_mir(func, dynamic_shape: dict[str, int] | None = None) -> Module:
    """处理 `dsl_to_mir` 的职责。"""
    return DslLowerer(dynamic_shape=dynamic_shape).lower(func)
