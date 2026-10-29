# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Bounded shared-L2 replay for MIX launches and large single-entry streams.

Pass one executes semantics once and spools compact geometry IDs to temporary
files. Pass two partitions unique ranges and replays IDs core0-first. Spooling
avoids repeating expensive scalar interpretation and retains no shadow Events.
"""
from core.frontend.ir.mir.core import WhileOp
from core.frontend.ir.mir.scalar import ScalarAssign
from collections import defaultdict, deque
from collections.abc import Mapping
from contextlib import ExitStack
from copy import copy
from dataclasses import replace
from functools import reduce
from itertools import zip_longest
from types import SimpleNamespace
import math
import re
import struct
import tempfile
import time

from core.common.entity import MemLoc
from core.common.l2_cache import L2Statistics
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.evaluation.hivm_shared_state import iter_memory_ops
from core.backend.evaluation.l2_access import UnsupportedL2Access
from core.backend.evaluation.l2_evaluation import SDCMDurationProvider
from core.backend.evaluation.l2_sdcm import StreamingSDCM
from core.backend.evaluation.l2_geometry import compact_spans, interval_storage, interval_widths, rectangular_groups

_RECORD = struct.Struct('<Q')


def _signature(t):
    return t.kind, t.storage, compact_spans(t.spans), t.geometry, t.dst_mem


class _Budget:
    def __init__(self, policy):
        self.policy = policy
        self.start = time.monotonic()
        self.steps = self.bytes = 0

    def step(self):
        self.steps += 1
        if self.steps > self.policy.shared_max_steps:
            raise UnsupportedL2Access('execution budget: semantic steps')
        if self.steps % 1024 == 0:
            self.check_time()

    def check_time(self):
        if time.monotonic() - self.start > self.policy.shared_max_seconds:
            raise UnsupportedL2Access('execution budget: shared L2 wall time')

    def record(self):
        self.bytes += _RECORD.size
        if self.bytes > self.policy.shared_max_spool_bytes:
            raise UnsupportedL2Access('execution budget: temporary spool bytes')
        if self.bytes % 8192 == 0:
            self.check_time()


def _records(file):
    file.seek(0)
    while data := file.read(64 * 1024):
        if len(data) % _RECORD.size:
            raise UnsupportedL2Access('trace mismatch: truncated L2 spool')
        for (value,) in struct.iter_unpack('<Q', data):
            yield value


def _topology(evaluator):
    graph = evaluator._graph
    tasks = graph.subtasks
    if graph.channels or any(graph.dependencies.values()) or any(t.pushes or t.pops for t in tasks):
        raise UnsupportedL2Access('channel: shared replay requires channel-free launch')
    mix = len(tasks) != 1 or any(t.task_attrs.get('hivm_shared_state') for t in tasks)
    if not tasks or any(not t.task_attrs.get('hivm_dynamic_block_idx') for t in tasks):
        raise UnsupportedL2Access('topology: missing dynamic block identity')
    if mix:
        launches = {t.task_attrs.get('hivm_mix_launch') for t in tasks}
        groups = {t.cv_group for t in tasks}
        if len(launches) != 1 or None in launches or len(groups) != 1 or any(not t.task_attrs.get('hivm_shared_state') for t in tasks):
            raise UnsupportedL2Access('topology: requires one representative paired MIX group')
        cubes = [t for t in tasks if t.core_type.lower() == 'aic']
        vectors = [t for t in tasks if t.core_type.lower() == 'aiv']
        if len(cubes) != 1 or sorted(t.lane for t in vectors) != list(range(evaluator.aiv_lanes_per_group)):
            raise UnsupportedL2Access('topology: incomplete AIC/AIV peers')
        counts = {t.task_attrs.get('launch_aic_core_count') for t in tasks}
        vector_counts = {t.task_attrs.get('launch_aiv_core_count') for t in tasks}
        if len(counts) != 1 or type(next(iter(counts))) is not int or vector_counts != {next(iter(counts)) * evaluator.aiv_lanes_per_group}:
            raise UnsupportedL2Access('topology: inconsistent MIX launch counts')
        count = next(iter(counts))
    else:
        task = tasks[0]
        count = task.task_attrs.get('launch_aic_core_count' if task.core_type.lower() == 'aic' else 'launch_aiv_core_count') or task.task_attrs.get('logical_block_num')
        if task.task_attrs.get('uses_sub_block_idx'):
            raise UnsupportedL2Access('topology: unpaired sub-block entry')
    if type(count) is not int or not 1 <= count <= 128:
        raise UnsupportedL2Access('topology: missing or invalid block count')
    return tasks, count, mix


def _slice_live_scalars(nodes):
    """Discard scalar arithmetic used only by skipped tensor computation.

    Control/carries, all shared values and GM geometry are roots. Conservatively
    union dependencies for repeated SSA names in different scopes. Sync and all
    SSBuffer accesses remain; this is a scalar def-use closure, not a new IR.
    """
    from core.frontend.ir.mir.core import MirOp, ForOp, IfOp
    definitions = defaultdict(set)
    roots = set()

    def names(value):
        return set(re.findall(r'[A-Za-z_][A-Za-z_0-9]*', str(value)))

    def scan(body):
        for node in body:
            if isinstance(node, MirOp):
                assignment = node.scalar_effect if isinstance(node.scalar_effect, ScalarAssign) else None
                if assignment:
                    definitions[assignment.result].update(names(assignment.expression))
                else:
                    roots.update(names((node.attrs, node.effects, node.inputs, node.outputs, node.scalar_effect)))
            elif isinstance(node, ForOp):
                roots.update(names((node.start, node.end, node.step, node.attrs, node.scalar_carries, node.control if isinstance(node, WhileOp) else None)))
                scan(node.body)
            elif isinstance(node, IfOp):
                roots.update(names((node.condition, node.attrs)))
                scan(node.then_body)
                scan(node.else_body)
    scan(nodes)
    pending = list(roots)
    while pending:
        name = pending.pop()
        for dependency in definitions.get(name, ()):
            if dependency not in roots:
                roots.add(dependency)
                pending.append(dependency)

    def prune(body):
        result = []
        for node in body:
            if isinstance(node, MirOp):
                assignment = node.scalar_effect if isinstance(node.scalar_effect, ScalarAssign) else None
                if assignment and assignment.result not in roots:
                    continue
            elif isinstance(node, ForOp):
                spec = node.control if isinstance(node, WhileOp) else None
                if spec:
                    split = spec.before_count
                    before, after = prune(node.body[:split]), prune(node.body[split:])
                    node = replace(node, body=before+after, control=replace(spec, before_count=len(before)))
                else:
                    node = replace(node, body=prune(node.body))
            elif isinstance(node, IfOp):
                node = replace(node, then_body=prune(node.then_body), else_body=prune(node.else_body))
            result.append(node)
        return result
    return prune(nodes)


class _NumericNamespace(Mapping):
    """Lazy numeric overlay with exact legacy resolution for string bindings."""
    def __init__(self, env, static, string_keys, original):
        self.env, self.static = env, static
        self.string_keys, self.original = string_keys, original

    def __getitem__(self, key):
        if key in ('T', 'ceildiv', 'min', 'max'):
            return self.static[key]
        try:
            value = self.env[key]
        except KeyError:
            if key in self.string_keys:
                return self.original(self.env)[key]
            return self.static[key]
        if isinstance(value, str):
            return self.original(self.env)[key]
        return value

    def __iter__(self):
        return iter(dict.fromkeys((*self.static, *self.env)))

    def __len__(self):
        return len(set(self.static) | set(self.env))


def _install_numeric_namespace(evaluator):
    original = evaluator._eval_namespace
    strings = {key for key, value in evaluator.symbols.values.items() if isinstance(value, str)}
    static = evaluator._static_ns
    evaluator._eval_namespace = lambda env: _NumericNamespace(env, static, strings, original)


def prepare_streaming(provider, evaluator, *, budget=None):
    """Publish only a fully validated representative result; fallback is atomic."""
    from core.backend.evaluation.l2_shared import memory_slice, compact_groups
    start = time.monotonic()
    policy = provider.backend.eval_config.l2_cache
    budget = budget or _Budget(policy)
    metadata = provider.shared_metadata
    try:
        tasks, count, mix = _topology(evaluator)
        representative = defaultdict(deque)
        for event_id, transfers in provider.transfers.items():
            event = evaluator._pending_events[event_id]
            representative[event.subtask_id].extend(transfers)
        projected = sum(map(len, representative.values())) * count
        metadata.update(projected_transfers=projected, shadow_blocks=count,
                        order_model='cv_group_ordinal_round_robin' if mix else 'ordinal_round_robin',
                        storage_model='temporary_geometry_id_spool')
        # Isolate ID counters, scalar environments, expression caches and metadata.
        shadow = copy(evaluator)
        EventEvaluator._reset_runtime_state(shadow)
        _install_numeric_namespace(shadow)
        shadow._execution_checkpoint = budget.step
        collector = SDCMDurationProvider(provider.backend)
        templates = []
        intern = {}
        intervals = 0
        bindings = {}
        representative_groups = {}
        bodies = {t.id: _slice_live_scalars(memory_slice(t.body)) for t in tasks}
        order = [k for k in evaluator.execution_plan.ordering.subtask_order if k in bodies]
        if set(order) != set(bodies):
            raise UnsupportedL2Access('topology: invalid representative execution order')
        lengths = []
        with ExitStack() as stack:
            files = []
            for block in range(count):
                file = stack.enter_context(tempfile.TemporaryFile())
                files.append(file)
                members = [replace(t, index_env={**t.index_env, 'hivm_block_idx': block}, body=bodies[t.id]) for t in tasks]
                if mix:
                    graph = SimpleNamespace(subtasks=members, channels=[], dependencies={})
                    plan = SimpleNamespace(ordering=SimpleNamespace(subtask_order=order))
                    operations = iter_memory_ops(shadow, graph, plan)
                else:
                    task = members[0]
                    operations = ((task, op, env) for op, env in shadow._iter_ops(task.body, task))
                ordinal = 0
                for task, op, env in operations:
                    if not mix:
                        if op.attrs.get('hivm_ssbuffer'):
                            raise UnsupportedL2Access('topology: shared value in unpaired entry')
                    if not any(e.region.mem_loc == MemLoc.GM for e in op.effects):
                        continue
                    event = shadow._event_from_op(op, task, env)
                    if event is None:
                        continue
                    for transfer in collector.describe(event):
                        signature = _signature(transfer)
                        index = intern.get(signature)
                        if index is None:
                            intervals += interval_storage(signature[2])
                            if intervals > policy.shared_max_intervals:
                                raise UnsupportedL2Access('partition budget: unique intervals')
                            index = len(templates)
                            intern[signature] = index
                            templates.append(replace(transfer, key=(index, 0), spans=signature[2]))
                        if block == 0:
                            queue = representative[task.id]
                            if not queue:
                                raise UnsupportedL2Access('trace mismatch: extra representative transfer')
                            expected = queue.popleft()
                            if _signature(expected) != signature:
                                raise UnsupportedL2Access(f'trace mismatch: representative geometry {task.id} at {ordinal}')
                            bindings[ordinal] = expected.key
                        budget.record()
                        file.write(_RECORD.pack(index))
                        ordinal += 1
                lengths.append(ordinal)
                budget.check_time()
                if block == 0 and any(representative.values()):
                    raise UnsupportedL2Access('trace mismatch: missing representative transfers')
            collect_seconds = time.monotonic() - start
            metadata.update(collection_s=collect_seconds, unique_geometries=len(templates), unique_intervals=intervals, shadow_transfers=sum(lengths))
            config = provider.arc_config.l2_model_sdcm
            rectangular = rectangular_groups(templates, config.effective_capacity_bytes())
            if rectangular is None:
                if sum(len(t.spans) for t in templates) > policy.shared_max_intervals:
                    raise UnsupportedL2Access('partition budget: irregular expanded intervals')
                groups = compact_groups(templates, config.effective_capacity_bytes())
                partition_unit = 0
            else:
                groups, partition_unit = rectangular
            unit = reduce(math.gcd, (width for t in templates for width in interval_widths(t.spans)), partition_unit)
            unit = reduce(math.gcd, (a.size for g in groups for a in g.accesses), unit) or 1
            model = StreamingSDCM(config.effective_capacity_bytes(), config.associativity, unit)
            budget.check_time()
            results = {}
            visits = 0
            canonical_visits = 0
            # Replay at the physical-transfer granularity, exactly core0 first.
            for ordinal, wave in enumerate(zip_longest(*(_records(f) for f in files))):
                for block, index in enumerate(wave):
                    if index is None:
                        continue
                    group = groups[index]
                    value = model.visit(group)
                    visits += 1
                    canonical_visits += len(group.accesses)
                    if block == 0:
                        key = bindings[ordinal]
                        results[key] = value
                        representative_groups[key] = replace(group, key=key)
                if ordinal % 1024 == 0:
                    budget.check_time()
            if visits != sum(lengths) or len(results) != len(bindings):
                raise UnsupportedL2Access('trace mismatch: spool replay count')
            history = SimpleNamespace(groups=representative_groups, result=SimpleNamespace(statistics=L2Statistics(), unit_bytes=unit))
            # Commit together; until here the ordinary representative state is untouched.
            provider.shared_results = results
            provider.history = history
            provider.canonical_access_count = canonical_visits
            metadata.update(shared_status='estimated', method='streaming_memory_ordinal_replay',
                shared_passes=2, semantic_passes=1, unique_partition_references=sum(len(g.accesses) for g in groups),
                shadow_transfers=visits, unique_geometries=len(templates), unique_intervals=intervals,
                unique_atoms=len(model.latest), semantic_steps=budget.steps, spool_bytes=budget.bytes,
                representative_trace_verified=True, collection_s=collect_seconds,
                replay_s=time.monotonic()-start-collect_seconds, shared_statistics=model.result.statistics.to_dict(),
                limitations='cold; core0-first ordinal order; atomic-at-start; no shadow compute timing')
    except (UnsupportedL2Access, ValueError, KeyError, NameError, OSError) as exc:
        metadata.update(shared_status='unsupported', reason=f'{type(exc).__name__}: {exc}', order_model='online_start_v1')
    finally:
        metadata.update(shared_estimation_s=time.monotonic()-start, semantic_steps=budget.steps, spool_bytes=budget.bytes)
