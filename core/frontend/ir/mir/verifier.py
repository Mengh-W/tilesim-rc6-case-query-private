# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 verifier 相关实现。"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from typing import Any

from core.common.entity import CoreUnit, DType, MemLoc
from core.common.static_expr import eval_static_expr
from core.frontend.ir.mir.channel import ChannelDef, ChannelMode
from core.frontend.ir.mir.core import ForOp, FuncOp, IfOp, MirNode, MirOp, Module, SourceLoc, TaskOp, WhileOp
from core.frontend.ir.mir.effects import Effect
from core.frontend.ir.mir.op_defs import get_op_def


class VerificationError(ValueError):
    """处理 `VerificationError` 的职责。"""
    pass


VALID_TASK_CORE_TYPES = {"AIC", "AIV", "MIX"}
VALID_CHANNEL_BINDS = {"same_cv_group", "global"}
VEC_FALLBACK_MEM_LOCS = {MemLoc.GM, MemLoc.UB}
GEMM_SUPPORTED_MEM_LOCS = {MemLoc.GM, MemLoc.L2, MemLoc.L1, MemLoc.L0A, MemLoc.L0B, MemLoc.UB}


@dataclass(frozen=True)
class VerifyOptions:
    """处理 `VerifyOptions` 的职责。"""
    aiv_lanes_per_group: int = 2


@dataclass(frozen=True)
class VerifyContext:
    """处理 `VerifyContext` 的职责。"""
    func: str | None = None
    task: str | None = None
    op: str | None = None
    channel: str | None = None
    loc: SourceLoc | None = None

    def child(
        self,
        *,
        func: str | None = None,
        task: str | None = None,
        op: str | None = None,
        channel: str | None = None,
        loc: SourceLoc | None = None,
    ) -> "VerifyContext":
        """处理 `child` 的职责。"""
        return VerifyContext(
            func=func if func is not None else self.func,
            task=task if task is not None else self.task,
            op=op if op is not None else self.op,
            channel=channel if channel is not None else self.channel,
            loc=loc if loc is not None else self.loc,
        )

    def prefix(self) -> str:
        """处理 `prefix` 的职责。"""
        parts = []
        if self.func:
            parts.append(f"func '{self.func}'")
        if self.task:
            parts.append(f"task '{self.task}'")
        if self.op:
            parts.append(f"op '{self.op}'")
        if self.channel:
            parts.append(f"channel '{self.channel}'")
        if self.loc and self.loc.line is not None:
            where = f"line {self.loc.line}"
            if self.loc.column is not None:
                where += f":{self.loc.column}"
            parts.append(where)
        return " ".join(parts)


def _fail(ctx: VerifyContext, message: str):
    """处理 `_fail` 的职责。"""
    prefix = ctx.prefix()
    raise VerificationError(f"{prefix}: {message}" if prefix else message)


def verify_module(module: Module, *, options: VerifyOptions | None = None):
    """验证module相关内容。"""
    options = options or VerifyOptions()
    names = set()
    for func in module.funcs:
        ctx = VerifyContext(func=func.name)
        if func.name in names:
            _fail(ctx, f"duplicate function name: {func.name}")
        names.add(func.name)
        verify_func(func, options=options)


def verify_func(func: FuncOp, *, options: VerifyOptions | None = None):
    """验证func相关内容。"""
    options = options or VerifyOptions()
    ctx = VerifyContext(func=func.name)
    symbol_names = set()
    for symbol in func.symbols:
        if symbol.name in symbol_names:
            _fail(ctx, f"duplicate symbol name: {symbol.name}")
        symbol_names.add(symbol.name)
    channels = _verify_channels(func, ctx)
    verify_task_structure(func.body, ctx)
    _verify_channel_flow(func.body, channels, ctx)
    _verify_body(func.body, channels, ctx, options)


def _verify_channels(func: FuncOp, ctx: VerifyContext) -> dict[str, ChannelDef]:
    """验证channels相关内容。"""
    channels: dict[str, ChannelDef] = {}
    for channel in func.channels:
        channel_ctx = ctx.child(channel=getattr(channel, "name", None))
        if not isinstance(channel, ChannelDef):
            _fail(channel_ctx, f"invalid channel object: {type(channel).__name__}")
        if channel.name in channels:
            _fail(channel_ctx, "duplicate channel name")
        if channel.capacity <= 0:
            _fail(channel_ctx, "capacity must be positive")
        if channel.fanout <= 0:
            _fail(channel_ctx, "fanout must be positive")
        if channel.producers <= 0:
            _fail(channel_ctx, "producers must be positive")
        if channel.mode is ChannelMode.FIFO and channel.fanout != 1:
            _fail(channel_ctx, "FIFO fanout must be 1")
        if channel.mode is ChannelMode.BROADCAST and channel.fanout < 2:
            _fail(channel_ctx, "Broadcast fanout must be at least 2")
        if channel.bind not in VALID_CHANNEL_BINDS:
            _fail(channel_ctx, f"invalid bind: {channel.bind}")
        channels[channel.name] = channel
    return channels


def _verify_body(
    body: list[MirNode],
    channels: dict[str, ChannelDef],
    ctx: VerifyContext,
    options: VerifyOptions,
):
    """验证body相关内容。"""
    for node in body:
        if isinstance(node, TaskOp):
            task_ctx = ctx.child(task=node.name, loc=node.loc)
            if len(node.indices) != len(node.ranges):
                _fail(task_ctx, f"indices/ranges mismatch: {len(node.indices)} != {len(node.ranges)}")
            core_type = str(node.attrs.get("core_type", "AIV")).upper()
            if core_type not in VALID_TASK_CORE_TYPES:
                _fail(task_ctx, f"invalid core_type: {core_type}")
            _verify_body(node.body, channels, task_ctx, options)
        elif isinstance(node, ForOp):
            _verify_scalar_contract(node, ctx.child(loc=node.loc))
            _verify_body(node.body, channels, ctx.child(loc=node.loc), options)
        elif isinstance(node, IfOp):
            _verify_body(node.then_body, channels, ctx.child(loc=node.loc), options)
            _verify_body(node.else_body, channels, ctx.child(loc=node.loc), options)
        elif isinstance(node, MirOp):
            verify_op(node, channels, ctx=ctx, options=options)
        else:
            _fail(ctx, f"unsupported MIR node: {type(node).__name__}")


def verify_task(
    task: TaskOp,
    channels: dict[str, ChannelDef] | None = None,
    *,
    ctx: VerifyContext | None = None,
    options: VerifyOptions | None = None,
):
    """验证task相关内容。"""
    ctx = ctx or VerifyContext()
    options = options or VerifyOptions()
    verify_task_structure(task.body, ctx.child(task=task.name, loc=task.loc))
    _verify_body([task], channels or {}, ctx, options)


def verify_task_structure(body: list[MirNode], ctx: VerifyContext, *, in_loop: bool = False):
    """Check task boundaries before expanding instances or selecting branches."""
    for node in body:
        if isinstance(node, TaskOp):
            task_ctx = ctx.child(task=node.name, loc=node.loc)
            if ctx.task is not None:
                _fail(task_ctx, "TaskOp must be at function top level")
            verify_task_structure(node.body, task_ctx, in_loop=in_loop)
        elif isinstance(node, ForOp):
            verify_task_structure(node.body, ctx.child(loc=node.loc), in_loop=True)
        elif isinstance(node, IfOp):
            verify_task_structure(node.then_body, ctx.child(loc=node.loc), in_loop=in_loop)
            verify_task_structure(node.else_body, ctx.child(loc=node.loc), in_loop=in_loop)
        elif in_loop and isinstance(node, MirOp) and node.op in {"ts.channel_push", "ts.channel_pop"}:
            _fail(ctx.child(op=node.op, channel=node.attrs.get("channel"), loc=node.loc),
                  "Place pipe push/pop at task scope, outside loops")


def _verify_scalar_contract(node: MirOp | ForOp, ctx: VerifyContext):
    """Recheck typed contracts after mutable MIR passes have edited a node.

    Shallow dataclass reconstruction reuses the constructor invariants without
    changing the input node or copying its body. Expressions may remain symbolic.
    """
    try:
        if isinstance(node, WhileOp):
            # Check the control before reading its split: passes may replace it.
            from core.frontend.ir.mir.scalar import WhileControl
            if not isinstance(node.control, WhileControl):
                raise TypeError("WhileOp requires typed WhileControl")
            replace(node, control=replace(node.control))
        else:
            replace(node)
    except (TypeError, ValueError) as exc:
        _fail(ctx, f"invalid scalar/control contract: {exc}")


def verify_op(
    op: MirOp,
    channels: dict[str, ChannelDef] | None = None,
    *,
    ctx: VerifyContext | None = None,
    options: VerifyOptions | None = None,
):
    """验证op相关内容。"""
    ctx = (ctx or VerifyContext()).child(op=op.op, loc=op.loc)
    options = options or VerifyOptions()
    channels = channels or {}
    _verify_scalar_contract(op, ctx)
    try:
        op_def = get_op_def(op.op)
        op_def.normalize_attrs(op.attrs)
    except (KeyError, TypeError, ValueError) as exc:
        _fail(ctx, str(exc))

    _verify_operand_count(op, op_def.inputs, op_def.outputs, ctx)
    _verify_special_op(op, channels, ctx, options)
    for effect in op.effects:
        _verify_effect(effect, ctx)
    _verify_mem_loc_policy(op, ctx)


def _verify_operand_count(
    op: MirOp,
    expected_inputs: tuple[str, ...],
    expected_outputs: tuple[str, ...],
    ctx: VerifyContext,
):
    # ts.vf has variable inputs/outputs (external live-in/live-out operands of
    # the VF segment), so the static OpDef declares none — skip the count check.
    """验证operand count相关内容。"""
    if op.op == "ts.vf":
        return
    op_def = get_op_def(op.op)
    if op_def.input_count_options and len(op.inputs) not in op_def.input_count_options:
        _fail(ctx, f"input count mismatch: {len(op.inputs)} not in {op_def.input_count_options}")
    if not op_def.input_count_options and not op_def.variadic_inputs and len(op.inputs) != len(expected_inputs):
        _fail(ctx, f"input count mismatch: {len(op.inputs)} != {len(expected_inputs)}")
    if not op_def.variadic_outputs and len(op.outputs) != len(expected_outputs):
        _fail(ctx, f"output count mismatch: {len(op.outputs)} != {len(expected_outputs)}")


def _verify_special_op(
    op: MirOp,
    channels: dict[str, ChannelDef],
    ctx: VerifyContext,
    options: VerifyOptions,
):
    """验证special op相关内容。"""
    if op.op == "ts.alloc":
        _verify_alloc(op, ctx)
    elif op.op in {"ts.channel_push", "ts.channel_pop"}:
        _verify_channel_op(op, channels, ctx)
    elif op.op == "ts.mmad":
        _verify_mmad(op, ctx)
    elif op.op == "ts.reduce_max_with_index":
        _verify_indexed_reduce(op, ctx)
    _verify_aiv_lane(op, ctx, options)


def _verify_indexed_reduce(op: MirOp, ctx: VerifyContext):
    """Optional indices are element-aligned input labels, not the index output."""
    src, value, index = op.inputs[0], op.outputs[0], op.outputs[1]
    index_dtype = index.attrs.get("dtype")
    if index_dtype not in {DType.INT32, DType.INT64}:
        _fail(ctx, "indexed reduction index output must be INT32 or INT64")
    if value.attrs.get("dtype") != src.attrs.get("dtype"):
        _fail(ctx, "indexed reduction value dtype must match source")
    if len(op.inputs) == 2:
        indices = op.inputs[1]
        if indices.attrs.get("dtype") != index_dtype:
            _fail(ctx, "indexed reduction indices dtype must match integer index output")
        shape, index_shape = src.attrs.get("shape", []), indices.attrs.get("shape", [])
        if len(shape) != len(index_shape):
            _fail(ctx, "indexed reduction indices shape must match source")
        for source_dim, index_dim in zip(shape, index_shape):
            left, right = _static_int(source_dim), _static_int(index_dim)
            if left is not None and right is not None and left != right:
                _fail(ctx, "indexed reduction indices shape must match source")


def _verify_alloc(op: MirOp, ctx: VerifyContext):
    """验证alloc相关内容。"""
    mem_loc = op.attrs.get("mem_loc")
    try:
        MemLoc.from_str(mem_loc) if isinstance(mem_loc, str) else mem_loc
    except ValueError as exc:
        _fail(ctx, f"invalid mem_loc: {mem_loc}")
        raise exc
    shape = op.attrs.get("shape")
    if not isinstance(shape, list) or not shape:
        _fail(ctx, "requires non-empty shape list")


def _verify_channel_op(op: MirOp, channels: dict[str, ChannelDef], ctx: VerifyContext):
    """验证channel op相关内容。"""
    channel_name = op.attrs.get("channel")
    channel_ctx = ctx.child(channel=channel_name)
    if channel_name not in channels:
        _fail(channel_ctx, "unknown channel")
    try:
        channels[channel_name].validate_stage(op.attrs.get("stage", 0))
        if op.attrs.get("fanout") is not None:
            channels[channel_name].validate_push_fanout(op.attrs["fanout"], allow_expr=True)
    except ValueError as exc:
        _fail(channel_ctx, str(exc))


def _verify_aiv_lane(op: MirOp, ctx: VerifyContext, options: VerifyOptions):
    """验证aiv lane相关内容。"""
    lane = op.attrs.get("aiv_lane")
    if lane is None:
        return
    lane_value = _static_int(lane)
    if lane_value is None:
        return
    if lane_value < 0:
        _fail(ctx, f"aiv_lane must be non-negative, got {lane_value}")
    if lane_value >= options.aiv_lanes_per_group:
        _fail(ctx, f"aiv_lane {lane_value} exceeds lanes per group {options.aiv_lanes_per_group}")


def _verify_mmad(op: MirOp, ctx: VerifyContext):
    """验证mmad相关内容。"""
    regions = [effect.region for effect in op.effects]
    by_base = {region.base: region for region in regions}

    def _region_for(value):
        """处理 `_region_for` 的职责。"""
        key = value.origin_name or value.name
        return by_base.get(key)

    if len(op.inputs) < 3 or len(op.outputs) < 1:
        return
    acc_region = _region_for(op.outputs[0]) or _region_for(op.inputs[0])
    a_region = _region_for(op.inputs[1])
    b_region = _region_for(op.inputs[2])
    expected = [
        ("acc", acc_region, MemLoc.L0C),
        ("a", a_region, MemLoc.L0A),
        ("b", b_region, MemLoc.L0B),
    ]
    for name, region, mem_loc in expected:
        if region is not None and region.mem_loc is not mem_loc:
            _fail(ctx, f"expects {name} in {mem_loc.value}, got {region.mem_loc.value}")


def _verify_mem_loc_policy(op: MirOp, ctx: VerifyContext):
    """验证mem loc policy相关内容。"""
    if op.op == "ts.gemm":
        for effect in op.effects:
            if effect.reads and effect.region.mem_loc not in GEMM_SUPPORTED_MEM_LOCS:
                _fail(ctx, f"unsupported gemm input mem_loc: {effect.region.mem_loc.value}")
        return

    try:
        op_def = get_op_def(op.op)
    except KeyError:
        return
    if CoreUnit.VEC not in op_def.core_units:
        return
    for index, effect in enumerate(op.effects):
        if op.op in {"ts.adds_register", "ts.muls_register"} and index == 1:
            if effect.region.mem_loc is not MemLoc.REG or list(effect.region.sizes) != [1]:
                _fail(ctx, "runtime scalar operand must be one register value")
            continue
        if effect.region.mem_loc not in VEC_FALLBACK_MEM_LOCS:
            _fail(ctx, f"vec op expects UB/GM fallback region, got {effect.region.mem_loc.value}")


def _verify_effect(effect: Effect, ctx: VerifyContext):
    """验证effect相关内容。"""
    region = effect.region
    if len(region.offsets) != len(region.sizes):
        _fail(ctx, f"malformed tensor region for '{region.base}': offsets/sizes rank mismatch")
    raw_shape = region.attrs.get("raw_shape")
    if raw_shape is not None and len(raw_shape) != region.rank:
        _fail(ctx, f"tensor region '{region.base}' rank {region.rank} does not match raw_shape rank {len(raw_shape)}")
    for dim in region.sizes:
        dim_value = _static_int(dim)
        if dim_value is not None and dim_value <= 0:
            _fail(ctx, f"tensor region '{region.base}' has non-positive size: {dim_value}")


def _verify_channel_flow(body: list[MirNode], channels: dict[str, ChannelDef], ctx: VerifyContext):
    """验证channel flow相关内容。"""
    accesses = list(_iter_channel_accesses(body))
    for channel_name, channel in channels.items():
        channel_ctx = ctx.child(channel=channel_name)
        pushes = [access for access in accesses if access.op.op == "ts.channel_push" and access.op.attrs.get("channel") == channel_name]
        pops = [access for access in accesses if access.op.op == "ts.channel_pop" and access.op.attrs.get("channel") == channel_name]
        # All possible readers give an upper bound for a definite publication.
        if channel.mode is ChannelMode.BROADCAST and any(
            a.op.attrs.get("fanout") is None and a.is_reachable(definite_only=True) for a in pushes
        ):
            consumers = _static_consumers(channel, [a for a in pops if a.is_reachable()])
            if consumers is not None and len(consumers) < channel.fanout:
                _fail(channel_ctx, f"broadcast fanout {channel.fanout} does not match consumers {sorted(consumers)}")
        if channel.attrs.get("external"):
            continue
        pops = [access for access in pops if access.is_reachable(definite_only=True)]
        if not pops:
            continue
        pushes = [access for access in pushes if access.is_reachable()]
        if not pushes:
            _fail(channel_ctx, "pop has no producer; mark channel attrs external=True to allow external input")
        _verify_token_coverage(channel, pushes, pops, channel_ctx)


def _verify_token_coverage(
    channel: ChannelDef,
    pushes: list[_ChannelAccessCtx],
    pops: list[_ChannelAccessCtx],
    ctx: VerifyContext,
):
    """验证token coverage相关内容。"""
    if channel.attrs.get("external") or not pushes or not pops:
        return
    push_tokens = _static_token_set(pushes)
    pop_tokens = _static_token_set(pops, definite_only=True)
    if push_tokens is None or pop_tokens is None:
        return
    unmatched = sorted(tok for tok in pop_tokens if tok not in push_tokens)
    if unmatched:
        _fail(ctx, f"pop token(s) {unmatched} have no matching producer")


@dataclass(frozen=True)
class _ChannelAccessCtx:
    op: MirOp
    task: TaskOp | None
    conditions: tuple[tuple[Any, bool], ...]

    def is_reachable(self, *, definite_only: bool = False) -> bool:
        if not self.conditions:
            return not definite_only or self.task is None or all((_static_int(n) or 0) > 0 for n in self.task.ranges)
        return next(_active_bindings(self, definite_only=definite_only), None) is not None


def _iter_channel_accesses(
    nodes: list[MirNode], task: TaskOp | None = None, conditions: tuple[tuple[Any, bool], ...] = (),
):
    for node in nodes:
        if isinstance(node, TaskOp):
            if all(_static_int(extent) != 0 for extent in node.ranges):
                yield from _iter_channel_accesses(node.body, node, conditions)
        elif isinstance(node, IfOp):
            yield from _iter_channel_accesses(node.then_body, task, (*conditions, (node.condition, True)))
            yield from _iter_channel_accesses(node.else_body, task, (*conditions, (node.condition, False)))
        elif isinstance(node, MirOp) and node.op in {"ts.channel_push", "ts.channel_pop"}:
            yield _ChannelAccessCtx(node, task, conditions)


def _static_consumers(channel: ChannelDef, pops: list[_ChannelAccessCtx]) -> set[int] | None:
    """处理 `_static_consumers` 的职责。"""
    consumers: set[int] = set()
    for access in pops:
        consumer = access.op.attrs.get("consumer")
        if consumer is None:
            if channel.fanout == 1:
                consumers.add(0)
                continue
            return None
        expanded = _expand_static_consumer(consumer, access)
        if expanded is None:
            return None
        consumers.update(expanded)
    return consumers


def _active_bindings(access: _ChannelAccessCtx, *, definite_only: bool = False):
    task = access.task
    indices, extents = (task.indices, task.ranges) if task else ([], [])
    ranges = [_static_int(extent) for extent in extents]
    if not definite_only and None in ranges:
        ranges = [size if size is not None else _static_int(index.range) for index, size in zip(indices, ranges)]
    if len(indices) != len(extents) or None in ranges:
        if definite_only:
            return  # A symbolic grid may have no instances.
        # Without a static grid, check the predicates once with the indices unbound.
        indices, ranges = [], []
    names = [index.name for index in indices]
    for combo in itertools.product(*(range(int(value)) for value in ranges)):
        env = dict(zip(names, combo, strict=True))
        for condition, then_branch in access.conditions:
            selected = _static_int(condition, env)
            if selected is None and not definite_only:
                continue
            if selected is None or bool(selected) != then_branch:
                break
        else:
            yield env


def _expand_static_consumer(consumer: Any, access: _ChannelAccessCtx, *, definite_only: bool = False) -> set[int] | None:
    value = _static_int(consumer)
    if value is not None:
        return {value}
    if not isinstance(consumer, str):
        return set() if definite_only else None
    values: set[int] = set()
    for env in _active_bindings(access, definite_only=definite_only):
        evaluated = _static_int(consumer, env)
        if evaluated is not None:
            values.add(evaluated)
        elif not definite_only:
            return None
    return values


def _static_token_set(accesses: list[_ChannelAccessCtx], *, definite_only: bool = False) -> set[int] | None:
    """处理 `_static_token_set` 的职责。"""
    tokens: set[int] = set()
    for access in accesses:
        values = _expand_static_consumer(access.op.attrs.get("token"), access, definite_only=definite_only)
        if values is None:
            return None
        tokens.update(values)
    return tokens


def _static_int(value: Any, env: dict[str, int] | None = None) -> int | None:
    """处理 `_static_int` 的职责。"""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if env is None and stripped.startswith("(") and stripped.endswith(")"):
            stripped = stripped[1:-1].strip()
        try:
            evaluated = _eval_static_expr(stripped, env or {})
        except Exception:
            return None
        return evaluated if isinstance(evaluated, int) else None
    return None


def _eval_static_expr(expr: str, env: dict[str, Any]) -> Any:
    """处理 `_eval_static_expr` 的职责。"""
    return eval_static_expr(expr, env)
