"""Cooperative execution of HiVM MIX entries with SSBuffer scalar state.

Memory values are interpreter state, not fitted inputs. Each volatile load
captures a value at that instruction. Cross-core flags are directed FIFO tokens
per CV group and per AIV lane; a cube wait joins both vector producers.
"""
from core.frontend.ir.mir.core import WhileOp
from core.frontend.ir.mir.scalar import ScalarAssign, ScalarSnapshot
from collections import ChainMap, defaultdict, deque
from dataclasses import dataclass
from core.backend.evaluation.access_index import AccessIndex
from core.backend.evaluation.completion_clock import CompletionClock

from core.common.entity import CoreUnit, MemLoc
from core.frontend.ir.mir.event_view import PredecessorKind


def validate_topology(graph, lanes):
    """Validate the cooperative executor contract before deferring memory checks."""
    if graph.channels or any(graph.dependencies.values()):
        raise ValueError('HiVM SSBuffer execution cannot mix with task-level channels')
    groups = defaultdict(list)
    identities = {}
    for task in graph.subtasks:
        launch = task.task_attrs.get('hivm_mix_launch')
        if not task.task_attrs.get('hivm_shared_state') or not isinstance(launch, str) or not launch or task.cv_group is None:
            raise ValueError('HiVM SSBuffer execution requires a complete paired MIX launch')
        group = (launch, task.cv_group)
        groups[group].append(task)
        identities[task.id] = group
    for group, members in groups.items():
        cubes = [t for t in members if t.core_type.lower() == 'aic']
        vectors = [t for t in members if t.core_type.lower() == 'aiv']
        if (len(cubes) != 1 or len(members) != 1 + lanes or
                sorted(t.lane for t in vectors if isinstance(t.lane, int)) != list(range(lanes))):
            raise ValueError(f'Incomplete HiVM MIX group {group}: {[t.id for t in members]}')
    return identities


@dataclass
class _AuditAccess:
    event_id: int
    task: str
    write: bool
    region: object


class _CrossTaskMemoryAudit:
    """Indexed hazards and exact completion membership over live event slots.

    Only completion predecessors contribute bits; ISSUE edges never establish
    completion. Retired slots are cleared globally before reuse, so recycling
    cannot make an unrelated event appear to be an ancestor.
    """
    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.clocks = {}
        self.free_slots = []
        self.next_slot = 0
        self.next_prune = 256
        self.prune_count = 0
        self.stamps = {}
        self.accesses = defaultdict(AccessIndex)
        self.shared_storages = getattr(evaluator, "_hivm_cross_gm_storages", None)

    def prune(self, live_events):
        """Retain future dependency roots and the unsuperseded hazard frontier.

        A completed graph event is not itself a root: only state from which a
        future event can acquire a predecessor keeps its vector clock alive.
        Hazard stamps remain until their indexed accesses are superseded.
        """
        roots = set(live_events) - {None}
        self.clocks = {key: value for key, value in self.clocks.items() if key in roots}
        roots.update(access.event_id for history in self.accesses.values() for access in history.values())
        retired = [stamp[0] for key, stamp in self.stamps.items() if key not in roots]
        self.stamps = {key: value for key, value in self.stamps.items() if key in roots}
        if retired:
            # Stamps for unsuperseded GM hazards remain even without a live
            # clock. They must still be queryable by future accesses.
            mask = sum(1 << stamp[0] for stamp in self.stamps.values())
            for clock in self.clocks.values():
                clock.retain(mask)
            self.free_slots.extend(retired)
        self.prune_count += 1
        # Amortize scans when the genuinely live frontier itself grows.
        self.next_prune = max(256, len(roots))

    def check(self, event):
        if self.shared_storages == set():
            return
        predecessors = [p.event_id for p in event.predecessors if p.kind != PredecessorKind.ISSUE]
        clock = CompletionClock()
        for previous in predecessors:
            clock.merge(self.clocks[previous])
        if self.free_slots:
            slot = self.free_slots.pop()
        else:
            slot = self.next_slot
            self.next_slot += 1
        clock.add(slot)
        self.clocks[event.id] = clock
        self.stamps[event.id] = (slot, 1)
        def ordered(previous):
            c, n = self.stamps[previous]
            return clock.get(c, 0) >= n
        for write, regions in ((False, event.reads), (True, event.writes)):
            for region_index, region in enumerate(regions):
                if region.mem_loc != MemLoc.GM or (self.shared_storages is not None and region.storage_key not in self.shared_storages):
                    continue
                history = self.accesses[region.storage_key]
                retire = []
                for key, previous in history.candidates(region):
                    if not self.evaluator._may_overlap_same_storage(previous.region, region):
                        continue
                    follows = ordered(previous.event_id)
                    if previous.task != event.subtask_id and (write or previous.write) and not follows:
                        raise RuntimeError('CrossTaskMemoryDependencyError: HiVM MIX GM sharing lacks a matching completion synchronization; '
                                           f'tasks={previous.task!r},{event.subtask_id!r}; events={previous.event_id},{event.id}')
                    # Preserve distinct read/write frontiers: a read does not
                    # replace a writer needed by another independent reader.
                    if previous.write == write and follows and self.evaluator._covers_region(region, previous.region):
                        retire.append(key)
                for key in retire:
                    del history[key]
                history[(event.id, write, region_index)] = _AuditAccess(event.id, event.subtask_id, write, region)


def _execute(evaluator, graph, execution_plan, *, memory_only=False, checkpoint=None):
    identities = validate_topology(graph, evaluator.aiv_lanes_per_group)
    tasks = {task.id: task for task in graph.subtasks}
    groups = defaultdict(list)
    for task in tasks.values():
        groups[identities[task.id]].append(task)
    peers = {}
    for members in groups.values():
        cubes = [t for t in members if t.core_type.lower() == 'aic']
        vectors = [t for t in members if t.core_type.lower() == 'aiv']
        for task in members:
            peers[task.id] = vectors if task in cubes else cubes
    order = list(execution_plan.ordering.subtask_order)
    if set(order) != set(tasks) or len(order) != len(tasks):
        raise ValueError('Invalid HiVM shared-state execution plan')
    streams = {key: iter(evaluator._iter_ops(tasks[key].body, tasks[key])) for key in order}
    evaluator._loop_final = {}
    pending = {}
    done = set()
    tokens = defaultdict(deque)
    memory = {}
    dependency_state = {key: ({}, {}) for key in order}
    scalar_tail = {}
    first = set(order)
    stats = dict(loads=0, stores=0, block_sets=0, block_waits=0)
    expressions = {}
    memory_audit = _CrossTaskMemoryAudit(evaluator) if not memory_only else None

    def audit_roots():
        roots = set(scalar_tail.values())
        for name in ('_last_by_resource', '_last_event_by_subtask', '_subtask_max_end_event',
                     '_last_sync_by_subtask', '_flag_events', '_hivm_pipe_fences',
                     '_hivm_local_flags', '_channel_ready_markers', '_vector_chain_tail'):
            roots.update(getattr(evaluator, name, {}).values())
        for name in ('_frontiers', '_push_frontiers'):
            for frontier in getattr(evaluator, name, {}).values():
                roots.update(frontier)
        for writers, readers in dependency_state.values():
            for mapping in (writers, readers):
                for history in mapping.values():
                    roots.update(access.event_id for access in history.values())
        for queue in tokens.values():
            roots.update(event_id for event_id, _ in queue)
        for cell in memory.values():
            roots.add(cell['writer'])
            roots.update(cell['readers'].values())
        return roots

    def evaluate(value, task, env):
        key = str(value)
        if key not in expressions:
            expressions[key] = compile(key, '<HiVM shared scalar>', 'eval')
        return eval(expressions[key], {'__builtins__': {}},
                    evaluator._eval_namespace(ChainMap(env, task.index_env) if memory_only else {**task.index_env, **env}))

    def resolve(value, task, env):
        result = evaluate(value, task, env)
        if not isinstance(result, int) or isinstance(result, bool):
            raise ValueError(f'Non-integer SSBuffer operand {value!r}: {result!r}')
        return result

    while len(done) != len(tasks):
        progress = False
        for key in order:
            if key in done:
                continue
            task = tasks[key]
            if key not in pending:
                try:
                    pending[key] = next(streams[key])
                except StopIteration:
                    done.add(key)
                    progress = True
                    continue
            op, env = pending[key]
            sync = op.attrs.get('sync_type')
            cross = sync in {'hivm.hir.sync_block_set', 'hivm.hir.sync_block_wait'}
            signals = []
            flag = None
            if cross:
                flag = str(evaluator._eval_region_dim(op.attrs['flag_num'], task, env))
                if sync.endswith('_wait'):
                    queues = [tokens[(peer.id, key, flag)] for peer in peers[key]]
                    if any(not queue for queue in queues):
                        continue
                    signals = [queue.popleft() for queue in queues]

            if checkpoint is not None:
                checkpoint()
            event = None
            if not memory_only:
                evaluator._dep_writers, evaluator._dep_readers = dependency_state[key]
                event = evaluator._event_from_op(op, task, env)
                if event is None:
                    del pending[key]
                    progress = True
                    continue
                if cross:
                    event.attrs['hivm_cross_sync_managed'] = True
                evaluator._add_predecessors(event)
                if key in first:
                    evaluator._add_subtask_dependency_predecessors(event, task)
                    first.remove(key)
                if key in scalar_tail:
                    event.add_predecessor(scalar_tail[key], PredecessorKind.SYNC, 'HiVM scalar issue order')

                if cross:
                    if sync.endswith('_set'):
                        unit = op.attrs['src_unit']
                        for resource, previous in evaluator._last_by_resource.items():
                            if resource.cv_group == task.cv_group and resource.lane == task.lane and resource.unit == unit:
                                event.add_predecessor(previous, PredecessorKind.SYNC, 'MIX signal source pipeline')
                        fence = evaluator._hivm_pipe_fences.get((key, unit))
                        if fence is not None:
                            event.add_predecessor(fence, PredecessorKind.SYNC, 'MIX source pipeline fence')
                    else:
                        for signal, source_unit in signals:
                            if source_unit != op.attrs['src_unit']:
                                raise ValueError(f'HiVM block flag {flag} source pipe mismatch for {key}')
                            event.add_predecessor(signal, PredecessorKind.SYNC, 'matching directed MIX flag')

            spec = op.attrs.get('hivm_ssbuffer')
            cell = None
            if spec:
                address = resolve(spec['address'], task, env)
                width = spec['width']
                if width != 32 or address < 0 or address % 4:
                    raise ValueError(f'Unsupported SSBuffer access: address={address}, width={width}')
                memory_key = (task.task_attrs['hivm_mix_launch'], task.cv_group, address)
                cell = memory.get(memory_key)
                if spec['kind'] == 'load':
                    if cell is None:
                        raise ValueError(f'Uninitialized SSBuffer load: {memory_key} in {key}')
                    env[spec['result']] = cell['value']
                    if event is not None:
                        event.add_predecessor(cell['writer'], PredecessorKind.RAW, 'SSBuffer load snapshot')
                    stats['loads'] += 1
                else:
                    value = resolve(spec['value'], task, env)
                    value = ((value + 2**31) % 2**32) - 2**31
                    if cell is not None and event is not None:
                        event.add_predecessor(cell['writer'], PredecessorKind.WAW, 'SSBuffer ordered store')
                        for previous in cell['readers'].values():
                            event.add_predecessor(previous, PredecessorKind.WAR, 'SSBuffer read before overwrite')
                    memory[memory_key] = dict(value=value, writer=event.id if event is not None else None, readers={})
                    stats['stores'] += 1

            if not memory_only:
                memory_audit.check(event)
                evaluator._schedule_event(event)
                evaluator._record_event(event)
                if spec and spec['kind'] == 'load':
                    cell['readers'][key] = event.id
                if event.resource is not None and event.resource.unit in {CoreUnit.AIC_SCALAR, CoreUnit.AIV_SCALAR}:
                    scalar_tail[key] = event.id
            if cross:
                if sync.endswith('_set'):
                    for peer in peers[key]:
                        tokens[(key, peer.id, flag)].append((event.id if event is not None else None, op.attrs['src_unit']))
                    stats['block_sets'] += 1
                else:
                    if any(source_unit != op.attrs['src_unit'] for _, source_unit in signals):
                        raise ValueError(f'HiVM block flag {flag} source pipe mismatch for {key}')
                    if not memory_only:
                        unit = op.attrs['dst_unit']
                        evaluator._hivm_pipe_fences[(key, unit)] = event.id
                        if unit in {CoreUnit.AIC_SCALAR, CoreUnit.AIV_SCALAR}:
                            scalar_tail[key] = event.id
                    stats['block_waits'] += 1
            if not memory_only:
                memory_audit.next_prune -= 1
                if memory_audit.next_prune <= 0:
                    memory_audit.prune(audit_roots())
            if memory_only:
                yield task, op, env
            del pending[key]
            progress = True
        if not progress:
            waiting = {key: {'flag': pending[key][0].attrs.get('flag_num'), 'src': str(pending[key][0].attrs.get('src_unit')), 'iteration': {k:v for k,v in pending[key][1].items() if k.startswith('arg') or k.startswith('round')}} for key in pending}
            cells = {str(key): cell['value'] for key,cell in memory.items()}
            raise ValueError(f'HiVM MIX synchronization deadlock: waits={waiting}; cells={cells}; loops={evaluator._loop_final}')
    if memory_audit is not None:
        evaluator._fast_mode_metadata['memory_audit'] = {
            'retained_clocks': len(memory_audit.clocks),
            'retained_stamps': len(memory_audit.stamps),
            'prune_count': memory_audit.prune_count}
    stats['final_cells'] = {str(key): cell['value'] for key, cell in memory.items()}
    stats['loop_final_values'] = {str(key): value for key, value in evaluator._loop_final.items()}
    evaluator._fast_mode_metadata['hivm_shared_state'] = stats
    return order


def run(evaluator, graph, execution_plan):
    """Keep the full evaluator API; semantic execution is shared with L2 shadows."""
    for _ in _execute(evaluator, graph, execution_plan):
        pass
    return list(execution_plan.ordering.subtask_order)


def iter_memory_ops(evaluator, graph, execution_plan, checkpoint=None):
    """Advance MIX scalar/token state without constructing or scheduling Events."""
    yield from _execute(evaluator, graph, execution_plan, memory_only=True, checkpoint=checkpoint)
