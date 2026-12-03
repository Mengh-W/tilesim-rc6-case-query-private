# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供当前模块的相关实现。"""

from __future__ import annotations

from core.frontend.ir.mir.core import WhileOp
from core.frontend.ir.mir.scalar import ScalarAssign, ScalarSnapshot

from typing import Any

from core.backend.planning.subtask_graph import ChannelAccess, SubTask
from core.backend.evaluation.memory_geometry import gm_spans
from core.backend.evaluation.vf_region_bounds import bound_vf_region
from core.common.entity import CoreUnit, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.core import ForOp, IfOp, MirNode, MirOp
from core.frontend.ir.mir.effects import TensorRegion
from core.frontend.ir.mir.event_view import Event, ResourceId
from core.frontend.ir.mir.op_defs import BUILTIN_OP_DEFS, SYMBOLIC_ATTRS_BY_OP

STATE_SYNC_OPCODES = frozenset({
    TileOpCode.SET_LOAD_DATA_REPEAT, TileOpCode.SET_FMATRIX,
    TileOpCode.SET_HF32, TileOpCode.SET_HF32_MODE,
    TileOpCode.DATA_CACHE_CLEAN_AND_INVALID, TileOpCode.SET_L2_CACHE_HINT,
    TileOpCode.SET_ATOMIC_ADD, TileOpCode.SET_ATOMIC_MAX,
    TileOpCode.SET_ATOMIC_MIN, TileOpCode.SET_ATOMIC_NONE,
    TileOpCode.MATMUL_SET_TENSOR_A, TileOpCode.MATMUL_SET_TENSOR_B,
    TileOpCode.MATMUL_SET_BIAS, TileOpCode.MATMUL_SET_ORG_SHAPE,
    TileOpCode.MATMUL_SET_SINGLE_SHAPE, TileOpCode.MATMUL_WAIT_ITERATE_ALL,
    TileOpCode.MATMUL_END,
})

SYNC_OPS = frozenset({
    "ts.barrier", "ts.barrier_all", "ts.set_flag", "ts.wait_flag", "ts.sync_all",
    "ts.set_load_data_repeat", "ts.set_fmatrix", "ts.set_hf32", "ts.set_hf32_mode",
    "ts.data_cache_clean_and_invalid", "ts.set_l2_cache_hint",
    "ts.set_atomic_add", "ts.set_atomic_max", "ts.set_atomic_min", "ts.set_atomic_none",
    "ts.matmul_set_tensor_a", "ts.matmul_set_tensor_b", "ts.matmul_set_bias",
    "ts.matmul_set_org_shape", "ts.matmul_set_single_shape",
    "ts.matmul_wait_iterate_all", "ts.matmul_end",
})

def _iter_ops(self, nodes: list[MirNode], subtask: SubTask, loop_env: dict[str, Any] | None = None):
    """遍历ops相关内容。"""
    if not hasattr(self, "_dim_code"):
        self._dim_code = {}
    loop_env = {} if loop_env is None else loop_env
    for node in nodes:
        checkpoint = getattr(self, "_execution_checkpoint", None)
        if checkpoint is not None:
            checkpoint()
        if isinstance(node, MirOp):
            yield node, loop_env
            if isinstance(node.scalar_effect, ScalarAssign):
                assignment = node.scalar_effect
                namespace = self._eval_namespace({**subtask.index_env, **loop_env})
                key = str(assignment.expression)
                if key not in self._dim_code:
                    self._dim_code[key] = compile(key, '<MIR scalar assignment>', 'eval')
                loop_env[assignment.result] = eval(self._dim_code[key], {'__builtins__': {}}, namespace)
            metadata = node.scalar_effect if isinstance(node.scalar_effect, ScalarSnapshot) else None
            if metadata:
                namespace = self._eval_namespace({**subtask.index_env, **loop_env})
                source = namespace.get(metadata.source)
                start = self._eval_region_dim(metadata.start, subtask, loop_env)
                count = self._eval_region_dim(metadata.count, subtask, loop_env)
                if metadata.source_element_bytes is not None:
                    source, start, count = _snapshot_elements(source, start, count, metadata)
                if not isinstance(source, (list, tuple)) or type(start) is not int or type(count) is not int or min(start, count) < 0 or start + count > len(source):
                    raise ValueError(f"Invalid/missing scalar snapshot input: {metadata.source}[{start}:{count}]")
                loop_env[metadata.result] = tuple(source[start:start + count])
        elif isinstance(node, ForOp):
            while_spec = node.control if isinstance(node, WhileOp) else None
            if while_spec is not None:
                def resolve(expr, state):
                    namespace = self._eval_namespace({**subtask.index_env, **loop_env, **state})
                    key = str(expr)
                    code = self._dim_code.get(key)
                    if code is None:
                        code = self._dim_code[key] = compile(key, '<MIR scalar>', 'eval')
                    return eval(code, {'__builtins__': {}}, namespace)
                values = [resolve(x, {}) for x in while_spec.initial]
                split = while_spec.before_count
                # This is a diagnostic execution guard, never a trip-count estimate.
                for iteration in range(while_spec.max_iterations):
                    if checkpoint is not None:
                        checkpoint()
                    state = {**loop_env, **dict(zip(while_spec.before_names, values))}
                    yield from self._iter_ops(node.body[:split], subtask, state)
                    forwarded = [resolve(x, state) for x in while_spec.forwarded]
                    if not resolve(while_spec.condition, state):
                        loop_env.update(zip(while_spec.results, forwarded))
                        break
                    state.update(zip(while_spec.after_names, forwarded))
                    yield from self._iter_ops(node.body[split:], subtask, state)
                    values = [resolve(x, state) for x in while_spec.yields]
                else:
                    raise ValueError(f'Scalar while did not terminate: {node.attrs.get("scope_id")}')
                continue
            start = self._static_int(node.start, default=0, subtask=subtask, loop_env=loop_env)
            end = self._static_int(node.end, default=1, subtask=subtask, loop_env=loop_env)
            step = self._static_int(node.step, default=1, subtask=subtask, loop_env=loop_env)
            carries = node.scalar_carries
            state = dict(loop_env)
            def evaluate_scalar(expr, env):
                namespace = self._eval_namespace({**subtask.index_env, **env})
                key = str(expr)
                code = self._dim_code.get(key)
                if code is None:
                    code = self._dim_code[key] = compile(key, '<MIR scalar>', 'eval')
                return eval(code, {'__builtins__': {}}, namespace)
            state.update({item.name: evaluate_scalar(item.initial, loop_env) for item in carries})
            for index in range(start, end, step):
                if checkpoint is not None:
                    checkpoint()
                iteration_env = {**state, node.index.name: index}
                yield from self._iter_ops(node.body, subtask, iteration_env)
                updates = {item.name: evaluate_scalar(item.yielded, iteration_env) for item in carries}
                state.update(updates)
            loop_env.update({item.result: state[item.name] for item in carries})
            if hasattr(self, '_loop_final'):
                self._loop_final[(subtask.id, node.attrs.get('scope_id'))] = {
                    item.name: state[item.name] for item in carries}

        elif isinstance(node, IfOp):
            branch = node.then_body if self._eval_condition(node.condition, subtask=subtask, loop_env=loop_env) else node.else_body
            yield from self._iter_ops(branch, subtask, loop_env)

def _eval_condition(self, condition: Any, subtask: SubTask | None, loop_env: dict[str, Any] | None = None) -> bool:
    """处理 `_eval_condition` 的职责。"""
    if isinstance(condition, bool):
        return condition
    if isinstance(condition, (int, float)):
        return bool(condition)
    if not isinstance(condition, str):
        return bool(condition)
    env = self._eval_namespace({**(subtask.index_env if subtask is not None else {}), **(loop_env or {})})
    try:
        # HiVM address predicates can be large expanded SSA expressions.
        # Cache parsing, never the result: loop/scalar environments change.
        code = self._dim_code.get(condition)
        if code is None:
            code = self._dim_code[condition] = compile(condition, '<MIR condition>', 'eval')
        return bool(eval(code, {"__builtins__": {}}, env))
    except Exception as exc:
        if subtask is not None and subtask.task_attrs.get('hivm_strict_semantics'):
            raise ValueError(f'Unresolved HiVM condition in {subtask.id}: {str(condition)[:256]}; {type(exc).__name__}: {str(exc)[:256]}') from exc
        return False

def _op_needs_symbol_env(self, op: MirOp) -> bool:
    """处理 `_op_needs_symbol_env` 的职责。"""
    if isinstance(op.attrs.get("pipe_barrier_after"), str):
        return True
    keys = SYMBOLIC_ATTRS_BY_OP.get(op.op)
    if keys is None:
        return False
    return any(
        isinstance(op.attrs.get(key), str) and not op.attrs[key].startswith("_")
        for key in keys
    )

def _event_from_op(
    self, op: MirOp, subtask: SubTask, loop_env: dict[str, Any] | None = None, *,
    fixed_reads: dict[str, ChannelAccess] | None = None,
    fixed_writes: dict[str, ChannelAccess] | None = None,
) -> Event | None:
    """处理 `_event_from_op` 的职责。"""
    if op.op == "ts.channel_push":
        return self._event_from_channel_push(op, subtask, loop_env)
    if op.op in SYNC_OPS:
        return self._event_from_sync_op(op, subtask, loop_env)
    if op.op in {"ts.alloc", "ts.channel_pop"}:
        return None
    op_def = BUILTIN_OP_DEFS.get(op.op)
    op_code = op_def.op_code if op_def is not None else TileOpCode.from_str(op.op.removeprefix("ts."))
    resource = self._resource_from_op(op, subtask, op_def.core_units if op_def is not None else (), loop_env)
    aiv_lane = resource.lane if resource is not None and resource.unit.core_type.desc == "AIV" else None
    reads = [self._bind_region(effect.region, subtask, loop_env, aiv_lane, fixed_reads, read=True)
             for effect in op.effects if effect.reads]
    writes = [self._bind_region(effect.region, subtask, loop_env, aiv_lane, fixed_writes)
              for effect in op.effects if effect.writes]
    input_regions = reads if len(reads) == len(op.inputs) else [
        self._bind_region(self._region_from_value(value), subtask, loop_env, aiv_lane, fixed_reads, read=True)
        for value in op.inputs
    ]
    output_regions = writes if len(writes) == len(op.outputs) else [
        self._bind_region(self._region_from_value(value), subtask, loop_env, aiv_lane, fixed_writes)
        for value in op.outputs
    ]
    if subtask.task_attrs.get('hivm_strict_semantics') and op_code in {
        TileOpCode.COPY, TileOpCode.GEMM, TileOpCode.FIXPIPE,
    }:
        for region in input_regions + output_regions:
            if any(not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in region.sizes):
                raise ValueError(f'Unresolved/negative HiVM extent for {op.op} {region.base}: {str(region.sizes)[:512]}')
    regions = reads + writes
    if fixed_writes and subtask.pops:
        # A new token can read back its own writes. Inside one token, a task
        # may still read further chunks of its input stage after a write.
        for region in writes:
            channel = region.attrs.get("channel")
            access = fixed_writes.get(channel)
            if access and any(pop.channel == channel and pop.workspace_slot == access.workspace_slot
                              and pop.token != access.token for pop in subtask.pops):
                fixed_reads[channel] = access
    if fixed_reads or fixed_writes:
        # A DMA between two pipes uses its GM operand for cache lookup.
        regions.sort(key=lambda r: r.mem_loc != MemLoc.GM)
    workspace_attrs = self._workspace_attrs_from_regions(regions)
    eval_env = (
        self._event_eval_env(subtask, loop_env)
        if op_def is not None and (op_def.costmodel_key == "VF" or self._op_needs_symbol_env(op))
        else None
    )
    attrs = {
        **op.attrs,
        "source": vars(op.loc) if op.loc is not None else None,
        **workspace_attrs,
        "workspace_slot": self._eval_region_dim(op.attrs.get("workspace_slot"), subtask, loop_env)
        if op.attrs.get("workspace_slot") is not None else workspace_attrs.get("workspace_slot"),
        "hivm_gm_address_required": bool(subtask.task_attrs.get('hivm_strict_semantics')),
        "cv_group": subtask.cv_group,
        "aiv_lane": aiv_lane,
        "physical_core": subtask.physical_core,
        "active_aic_core_count": self._active_aic_core_count,
        "active_aiv_core_count": self._active_aiv_core_count,
        # The second DataCopyPad-after operand is a source HardEvent dependency,
        # not a buffer passed to the transfer API. It remains in event.reads.
        "_input_regions": input_regions[:1] if op.op == "ts.data_copy_pad_after" else input_regions,
        "_output_regions": output_regions,
    }
    if eval_env is not None:
        attrs["_eval_env"] = eval_env
    if op.attrs.get("gm_slot") is not None:
        attrs["gm_slot"] = self._eval_region_dim(op.attrs["gm_slot"], subtask, loop_env)
    if fixed_reads or fixed_writes:
        for field in ("gm_slot", "workspace_slot"):
            if op.attrs.get(field) is None:
                continue
            for region in regions:
                if not region.attrs.get("fixed_slots"):
                    continue
                if region.mem_loc != MemLoc.GM and (
                    field == "gm_slot" or region.attrs["channel"] != attrs.get("channel")
                ):
                    continue
                if attrs[field] != region.attrs["workspace_slot"]:
                    raise ValueError(
                        f"{field}={attrs[field]} conflicts with fixed slot {region.attrs['workspace_slot']} "
                        f"of pipe {region.attrs['channel']}"
                    )
    if op_code == TileOpCode.COPY and op.attrs.get("valid_shape") is not None:
        attrs["valid_shape"] = tuple(self._eval_region_dim(x, subtask, loop_env) for x in op.attrs["valid_shape"])
    if op.attrs.get("gm_strides") is not None:
        strides = self._eval_region_dim(op.attrs["gm_strides"], subtask, loop_env)
        if not isinstance(strides, (tuple, list)):
            raise ValueError(f"GM strides must resolve to a sequence: {strides!r}")
        attrs["gm_strides"] = tuple(self._eval_region_dim(x, subtask, loop_env) for x in strides)
    event = Event(
        id=self._next_event_id,
        op_code=op_code,
        resource=resource,
        task_id=subtask.task_name,
        subtask_id=subtask.id,
        reads=reads,
        writes=writes,
        duration_model_key=op_def.costmodel_key if op_def is not None else op_code.name,
        attrs=attrs,
    )
    self._next_event_id += 1
    return event

def _workspace_attrs_from_regions(self, regions: list[TensorRegion]) -> dict[str, Any]:
    """处理 `_workspace_attrs_from_regions` 的职责。"""
    for region in regions:
        workspace = region.attrs.get("workspace")
        if workspace:
            return {
                "workspace": workspace,
                "workspace_slot": region.attrs.get("workspace_slot"),
                "channel": region.attrs.get("channel"),
            }
    return {}

def _event_from_sync_op(self, op: MirOp, subtask: SubTask, loop_env: dict[str, Any] | None = None) -> Event | None:
    """处理 `_event_from_sync_op` 的职责。"""
    op_code = {
        "ts.barrier": TileOpCode.BARRIER,
        "ts.barrier_all": TileOpCode.BARRIER,
        "ts.set_flag": TileOpCode.SET_FLAG,
        "ts.wait_flag": TileOpCode.WAIT_FLAG,
        "ts.sync_all": TileOpCode.SYNC_ALL,
        "ts.set_load_data_repeat": TileOpCode.SET_LOAD_DATA_REPEAT,
        "ts.set_fmatrix": TileOpCode.SET_FMATRIX,
        "ts.set_hf32": TileOpCode.SET_HF32,
        "ts.set_hf32_mode": TileOpCode.SET_HF32_MODE,
        "ts.data_cache_clean_and_invalid": TileOpCode.DATA_CACHE_CLEAN_AND_INVALID,
        "ts.set_l2_cache_hint": TileOpCode.SET_L2_CACHE_HINT,
        "ts.set_atomic_add": TileOpCode.SET_ATOMIC_ADD,
        "ts.set_atomic_max": TileOpCode.SET_ATOMIC_MAX,
        "ts.set_atomic_min": TileOpCode.SET_ATOMIC_MIN,
        "ts.set_atomic_none": TileOpCode.SET_ATOMIC_NONE,
        "ts.matmul_set_tensor_a": TileOpCode.MATMUL_SET_TENSOR_A,
        "ts.matmul_set_tensor_b": TileOpCode.MATMUL_SET_TENSOR_B,
        "ts.matmul_set_bias": TileOpCode.MATMUL_SET_BIAS,
        "ts.matmul_set_org_shape": TileOpCode.MATMUL_SET_ORG_SHAPE,
        "ts.matmul_set_single_shape": TileOpCode.MATMUL_SET_SINGLE_SHAPE,
        "ts.matmul_wait_iterate_all": TileOpCode.MATMUL_WAIT_ITERATE_ALL,
        "ts.matmul_end": TileOpCode.MATMUL_END,
    }.get(op.op, TileOpCode.BARRIER)
    attrs = {
        **op.attrs,
        "cv_group": subtask.cv_group,
        "aiv_lane": subtask.lane,
        "physical_core": subtask.physical_core,
    }
    if "flag_id" in attrs:
        attrs["flag_id"] = str(self._eval_region_dim(attrs["flag_id"], subtask, loop_env))
    event = Event(
        id=self._next_event_id,
        op_code=op_code,
        resource=None,
        task_id=subtask.task_name,
        subtask_id=subtask.id,
        duration_model_key=op_code.name,
        attrs=attrs,
    )
    self._next_event_id += 1
    return event

def _event_from_channel_push(self, op: MirOp, subtask: SubTask, loop_env: dict[str, Any] | None = None) -> Event | None:
    """处理 `_event_from_channel_push` 的职责。"""
    return None

def _bind_region(
    self,
    region: TensorRegion,
    subtask: SubTask,
    loop_env: dict[str, Any] | None = None,
    aiv_lane: int | None = None,
    fixed_accesses: dict[str, ChannelAccess] | None = None,
    *, read: bool = False,
) -> TensorRegion:
    """绑定region相关内容。"""
    bounds = bound_vf_region(
        region, lambda dim: self._eval_region_dim(dim, subtask, loop_env)
    )
    if bounds is None:
        offsets = tuple(
            self._eval_region_dim(dim, subtask, loop_env) for dim in region.offsets
        )
        sizes = tuple(
            self._eval_region_dim(dim, subtask, loop_env) for dim in region.sizes
        )
    else:
        offsets, sizes = bounds
    channel = self._graph.channels.get(region.attrs.get("channel")) if self._graph else None
    if region.mem_loc == MemLoc.GM or region.attrs.get("workspace_handle") or (channel and channel.attrs.get("fixed_slots")):
        attrs = dict(region.attrs)
        while "gm_selection" in attrs:
            condition, yes, no = attrs.pop("gm_selection")
            attrs.update(yes if self._eval_condition(condition, subtask, loop_env) else no)
        for name in ("gm_byte_offset", "gm_base_offset"):
            if name in attrs:
                attrs[name] = self._eval_region_dim(attrs[name], subtask, loop_env)
        for name in ("raw_shape", "byte_strides", "physical_strides", "cache_slice_steps"):
            if name in attrs:
                attrs[name] = tuple(self._eval_region_dim(x, subtask, loop_env, preserve_type=attrs.get("workspace_view", False))
                                    for x in attrs[name])
        if attrs.get("workspace_view"):
            for name, field in (("shape", "raw_shape"), ("strides", "physical_strides")):
                if any(type(value) is not int or value <= 0 for value in attrs.get(field, ())):
                    raise ValueError(f"pipe view {name} must resolve to positive integers: {attrs[field]!r}")
        alias_set = region.alias_set
        if "workspace" in attrs:
            token = attrs.get("token")
            workspace_slot = attrs.get("workspace_slot")
            if token is not None:
                token = self._eval_region_dim(token, subtask, loop_env)
                attrs["token"] = token
            if workspace_slot is not None:
                workspace_slot = self._eval_region_dim(workspace_slot, subtask, loop_env)
                attrs["workspace_slot"] = workspace_slot
            channel_name = attrs.get("channel")
            channel = self._graph.channels.get(channel_name) if self._graph else None
            if channel and channel.attrs.get("fixed_slots") and fixed_accesses is not None:
                if channel_name not in fixed_accesses:
                    raise ValueError(f"Fixed-slot pipe {channel_name} has no matching push or pop in {subtask.id}")
                access = fixed_accesses[channel_name]
                if read and token is not None and access.token != token:
                    # Views captured after different pops may be inputs of one
                    # instruction. A subsequent write to the same slot takes
                    # precedence because the old bytes were overwritten.
                    for pop in subtask.pops:
                        if pop.channel == channel_name and pop.token == token:
                            if pop.workspace_slot != access.workspace_slot or access in subtask.pops:
                                access = pop
                            break
                if workspace_slot is not None and workspace_slot != access.workspace_slot:
                    raise ValueError(f"workspace_slot={workspace_slot} conflicts with fixed slot "
                                     f"{access.workspace_slot} of pipe {channel_name}")
                workspace_slot = access.workspace_slot
                attrs.update(workspace_slot=workspace_slot, token=access.token, stage=access.stage, fixed_slots=True)
                # Different tokens can reuse the same physical storage.
                token = None
            alias_set = self._workspace_alias(str(attrs.get("workspace") or region.base), workspace_slot, subtask,
                                              channel_name, token=token)
            attrs["cache_cv_group"] = subtask.cv_group if channel and channel.bind == "same_cv_group" else None
        if "gm_allocation" in attrs and "workspace" not in attrs:
            # SSA view names are not allocation identities. The same view can
            # also point at a different byte offset on every loop iteration.
            alias_set = "hivm_gm:" + str(attrs["gm_allocation"])
            bound = TensorRegion(region.base, offsets, sizes, region.mem_loc, region.dtype, attrs=attrs)
            attrs["gm_dependency_spans"] = gm_spans(bound)
        return TensorRegion(
            base=region.base,
            offsets=offsets,
            sizes=sizes,
            mem_loc=region.mem_loc,
            dtype=region.dtype,
            layout=region.layout,
            alias_set=alias_set,
            attrs=attrs,
        )
    attrs = dict(region.attrs)
    if "hivm_dependency_view" in attrs:
        view = attrs["hivm_dependency_view"]
        attrs["hivm_dependency_view"] = {
            key: tuple(self._eval_region_dim(dim, subtask, loop_env) for dim in view[key])
            for key in ("offsets", "sizes")
        }
    local = attrs.get("hivm_local_view")
    if local is not None:
        while "selection" in local:
            condition, yes, no = local["selection"]
            local = yes if self._eval_condition(condition, subtask, loop_env) else no
        offset = self._eval_region_dim(local["byte_offset"], subtask, loop_env)
        shape = [self._eval_region_dim(x, subtask, loop_env) for x in local["shape"]]
        strides = [self._eval_region_dim(x, subtask, loop_env) for x in local["strides"]]
        if type(offset) is not int or any(type(x) is not int or x < 0 for x in shape + strides):
            raise ValueError("Unresolved/negative HiVM local view geometry")
        # A strided view uses a conservative enclosing byte interval for
        # dependencies. Its actual VF pointer still has the exact byte origin.
        size = 0 if any(x == 0 for x in shape) else region.dtype.size + sum(
            (n - 1) * stride for n, stride in zip(shape, strides))
        attrs["hivm_dependency_view"] = {"offsets": (offset,), "sizes": (size,)}
        root = local["root"]
        if local.get("root_is_expr"):
            root = eval(root, {"__builtins__": {}}, self._eval_namespace({**subtask.index_env, **(loop_env or {})}))
            if not isinstance(root, str):
                raise ValueError("Local carried allocation root must be a string")
        region = TensorRegion(root, offsets, sizes, region.mem_loc,
                              region.dtype, attrs=attrs)
    storage_key = f"{subtask.id}:{region.storage_key}"
    if aiv_lane is not None and region.mem_loc == MemLoc.UB:
        storage_key = f"{storage_key}:aiv_lane{aiv_lane}"
        base = f"{subtask.id}:aiv_lane{aiv_lane}:{region.base}"
    else:
        base = f"{subtask.id}:{region.base}"
    return TensorRegion(
        base=base,
        offsets=offsets,
        sizes=sizes,
        mem_loc=region.mem_loc,
        dtype=region.dtype,
        layout=region.layout,
        alias_set=storage_key,
        attrs=attrs,
    )

def _eval_region_dim(self, value: Any, subtask: SubTask, loop_env: dict[str, Any] | None = None, *,
                     preserve_type: bool = False) -> Any:
    """Evaluate a dimension, retaining its expression type when checking a view declaration."""
    if isinstance(value, (int, float)):
        return value
    if not isinstance(value, str):
        return value
    # F1: static symbols resolved once into self._static_ns (globals); only the dynamic
    # index/loop env is merged per call (a few vars). Dim expressions are precompiled.
    loop_env = loop_env or {}
    if loop_env:
        dynamic = {**subtask.index_env, **loop_env}
    elif subtask.index_env:
        dynamic = subtask.index_env
    else:
        dynamic = None
    try:
        code = self._dim_code.get(value)
        if code is None:
            code = self._dim_code.setdefault(value, compile(value, "<region_dim>", "eval"))
        evaluated = eval(code, self._static_ns, dynamic)
    except (SyntaxError, TypeError, ValueError, NameError):
        # Synchronization ids are allowed to be canonical symbolic strings
        # such as ``PIPE_V_arith.select(...)``.  They are identities, not
        # arithmetic dimensions, and therefore need not be valid Python.
        return self.symbols.resolve(value)
    return int(evaluated) if isinstance(evaluated, int) and not preserve_type else evaluated

def _event_eval_env(self, subtask: SubTask, loop_env: dict[str, Any] | None = None) -> dict[str, Any]:
    """处理 `_event_eval_env` 的职责。"""
    if loop_env:
        env = dict(self._static_ns)
        env.update(subtask.index_env)
        env.update(loop_env)
        return env
    if subtask.index_env:
        env = dict(self._static_ns)
        env.update(subtask.index_env)
        return env
    return self._static_ns

def _workspace_alias(
    self,
    workspace: str,
    slot: Any,
    subtask: SubTask,
    channel_name: str | None = None,
    *,
    token: Any | None = None,
) -> str:
    """处理 `_workspace_alias` 的职责。"""
    suffix = f"token={token}" if token is not None else f"slot={slot}"
    bind = None
    if channel_name is not None and self._graph is not None:
        channel = self._graph.channels.get(channel_name)
        if channel is not None:
            bind = channel.bind
    if bind == "same_cv_group":
        cv = subtask.cv_group if subtask.cv_group is not None else 0
        return f"cv{cv}:{workspace}:{suffix}"
    return f"{workspace}:{suffix}"

def _eval_namespace(self, env: dict[str, Any]) -> dict[str, Any]:
    """处理 `_eval_namespace` 的职责。"""
    return self.symbols.merged(env)._namespace()

def _resource_from_op(
    self,
    op: MirOp,
    subtask: SubTask,
    core_units: tuple[CoreUnit, ...],
    loop_env: dict[str, Any] | None = None,
) -> ResourceId | None:
    """处理 `_resource_from_op` 的职责。"""
    units = list(core_units)
    if op.op in {"ts.copy", "ts.data_copy", "ts.data_copy_pad", "ts.data_copy_pad_after"}:
        try:
            units = TileOpCode.COPY.get_core_units(op.effects[0].region.mem_loc, op.effects[-1].region.mem_loc)
        except Exception:
            units = [CoreUnit.AIC_MTE2 if subtask.core_type in {"AIC", "MIX"} else CoreUnit.AIV_MTE2]
    if not units:
        return None
    unit = units[0]
    lane = self._aiv_lane_from_attrs(op, subtask, loop_env) if unit.core_type.desc == "AIV" else None
    return ResourceId(unit=unit, cv_group=subtask.cv_group, lane=lane, physical_core=subtask.physical_core)

def _aiv_lane_from_attrs(
    self,
    op: MirOp,
    subtask: SubTask,
    loop_env: dict[str, Any] | None = None,
) -> int | None:
    """处理 `_aiv_lane_from_attrs` 的职责。"""
    lane = op.attrs.get("aiv_lane")
    if lane is None:
        lane = subtask.lane
    lane = self._eval_region_dim(lane, subtask, loop_env)
    if lane is None:
        return None
    try:
        return int(lane) % max(1, self.aiv_lanes_per_group)
    except Exception:
        return subtask.lane

def _region_from_value(self, value) -> TensorRegion:
    """处理 `_region_from_value` 的职责。"""
    for effect in value.attrs.get("effects", []):
        if isinstance(effect, TensorRegion):
            return effect
    shape = value.attrs.get("shape") or [1]
    mem_loc = value.attrs.get("mem_loc")
    if mem_loc is None:
        mem_loc = "GM"
    if isinstance(mem_loc, str):
        mem_loc = MemLoc.from_str(mem_loc)
    region = value.attrs.get("region") or {}
    offsets = tuple(region.get("offsets") or [0] * len(shape))
    sizes = tuple(region.get("sizes") or shape)
    attrs = dict(region.get("attrs", {}))
    channel = self._graph.channels.get(value.attrs.get("channel")) if self._graph else None
    if value.attrs.get("workspace_handle") or (channel and channel.attrs.get("fixed_slots")):
        # Preserve pipe metadata when scratch effects outnumber the actual operands.
        for key in ("workspace", "workspace_handle", "workspace_view", "channel", "token", "stage", "raw_shape",
                    "physical_strides", "byte_strides", "cache_slice_steps", "cache_nested_slice"):
            if key in value.attrs:
                attrs[key] = value.attrs[key]
    return TensorRegion(value.origin_name or value.name, offsets, sizes, mem_loc, value.attrs.get("dtype", "float16"), attrs=attrs)


def _snapshot_elements(source, start, count, metadata):
    """Decode a contiguous integer control snapshot from an ABI input buffer."""
    src_bytes, dst_bytes = metadata.source_element_bytes, metadata.element_bytes
    if (not isinstance(source, (list, tuple, bytes, bytearray)) or
            type(start) is not int or type(count) is not int or min(start, count) < 0 or
            src_bytes not in (1, 4, 8) or dst_bytes not in (4, 8) or
            start + count * dst_bytes > len(source) * src_bytes):
        raise ValueError('Invalid/missing scalar snapshot byte range')
    if src_bytes == dst_bytes:
        if start % src_bytes:
            raise ValueError('Unaligned scalar snapshot offset')
        return source, start // src_bytes, count
    if src_bytes != 1:
        raise ValueError('Unsupported scalar snapshot dtype reinterpretation')
    values = source[start:start + count * dst_bytes]
    if any(not isinstance(v, int) or not -128 <= v <= 255 for v in values):
        raise ValueError('Scalar snapshot byte buffer requires i8/u8 values')
    raw = bytes(v & 255 for v in values)
    decoded = tuple(int.from_bytes(raw[i:i + dst_bytes], 'little', signed=True)
                    for i in range(0, len(raw), dst_bytes))
    return decoded, 0, count
