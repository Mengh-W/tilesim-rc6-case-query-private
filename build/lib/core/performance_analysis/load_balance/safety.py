"""Conservative independence proof for whole-subtask relocation.

No reductions are split and no operation inside a subtask is reordered.
Storage identities follow TS-MIR's alias contract.
"""
from collections import defaultdict
from dataclasses import replace
from math import prod

from core.common.entity import MemLoc
from core.frontend.ir.mir.core import ForOp, IfOp, MirOp, WhileOp


class UnsupportedSafety(ValueError):
    pass


class SafetyBudgetExceeded(UnsupportedSafety):
    """Proof was interrupted; this is not evidence of a dependency."""


class CrossTaskConflict(UnsupportedSafety):
    """A potentially conflicting cross-task memory access was found."""


def independent_accesses(graph, symbols, max_operations=100000, *, stats=None):
    if type(max_operations) is not int or max_operations < 1:
        raise ValueError('max_operations must be a positive integer')
    stats = stats if stats is not None else {}
    stats.update(expanded_nodes=0, overlap_checks=0, unique_accesses=0,
                 duplicate_accesses=0, budget=max_operations)

    def consume(counter):
        if stats['expanded_nodes'] + stats['overlap_checks'] >= max_operations:
            raise SafetyBudgetExceeded('Memory independence proof budget exceeded')
        stats[counter] += 1

    if graph.channels or any(graph.dependencies.values()):
        raise UnsupportedSafety('Cross-task channels/dependencies require joint scheduling')
    if len({t.task_name for t in graph.subtasks}) != 1:
        raise UnsupportedSafety('Only a single independent task template is supported')
    if any(t.core_type not in ('AIC', 'AIV') or t.task_attrs.get('hivm_shared_state')
           for t in graph.subtasks):
        raise UnsupportedSafety('Mixed/cooperative or shared-state tasks cannot be relocated independently')

    allocations = set()

    def visit(nodes, env):
        for node in nodes:
            consume('expanded_nodes')
            if isinstance(node, WhileOp):
                raise UnsupportedSafety('Data-dependent while loops are not supported')
            if isinstance(node, ForOp):
                if node.scalar_carries:
                    raise UnsupportedSafety('Scalar loop carries need a richer safety proof')
                bounds = [env.require_int(v) for v in (node.start, node.end, node.step)]
                for i in range(*bounds):
                    yield from visit(node.body, env.merged({node.index.name: i}))
            elif isinstance(node, IfOp):
                condition = env.resolve(node.condition)
                if not isinstance(condition, (bool, int)):
                    raise UnsupportedSafety('Unresolved conditional')
                yield from visit(node.then_body if condition else node.else_body, env)
            elif isinstance(node, MirOp):
                # Only ordinary value operations and copies: no atomic mode,
                # volatile accesses, synchronization, VF or custom opaque calls.
                if (node.scalar_effect is not None or
                    node.op not in {'ts.alloc', 'ts.copy', 'ts.gemm', 'ts.mmad', 'ts.add', 'ts.sub', 'ts.mul', 'ts.div', 'ts.muls', 'ts.exp', 'ts.cast', 'ts.maximum', 'ts.max', 'ts.reduce_sum', 'ts.reduce_max', 'ts.broadcast', 'ts.duplicate'}):
                    raise UnsupportedSafety('Unsupported operation for relocation: ' + node.op)
                if any(value is not None and value is not False and any(word in key.lower() for word in ('atomic', 'volatile', 'workspace', 'physical', 'aiv_lane', 'gm_')) for key, value in node.attrs.items()):
                    raise UnsupportedSafety('Physical/shared/atomic state requires a dedicated proof')
                if node.op == 'ts.alloc':
                    if node.attrs.get('mem_loc') in ('GM', MemLoc.GM):
                        raise UnsupportedSafety('Shared allocation cannot be relocated as local scratch')
                    allocations.update(value.name for value in node.outputs)
                for effect in node.effects:
                    if effect.region.mem_loc != MemLoc.GM and effect.region.storage_key not in allocations:
                        raise UnsupportedSafety('Local memory must be allocated inside each independent task')
                if node.op == 'ts.copy':
                    volumes = [prod(env.require_int(v) for v in e.region.sizes) for e in node.effects]
                    if len(set(volumes)) > 1:
                        raise UnsupportedSafety('Pointer-style copy extent is not explicit in MIR regions')
                for effect in node.effects:
                    if effect.region.mem_loc != MemLoc.GM:
                        continue
                    region = effect.region
                    if (set(region.attrs) - {'raw_shape', 'cache_slice_steps', 'cache_nested_slice'} or
                        region.attrs.get('cache_nested_slice', False) or
                        any(env.resolve(v) != 1 for v in region.attrs.get('cache_slice_steps', []))):
                        raise UnsupportedSafety('Nontrivial GM addressing requires a dedicated proof')
                    offsets = tuple(env.require_int(v) for v in region.offsets)
                    sizes = tuple(env.require_int(v) for v in region.sizes)
                    raw = region.attrs.get('raw_shape')
                    if raw is not None:
                        shape = tuple(env.require_int(v) for v in raw)
                        if len(shape) != len(sizes) or any(o < 0 or o + n > dim for o,n,dim in zip(offsets,sizes,shape)):
                            raise UnsupportedSafety('Memory view is outside its declared allocation')
                    if any(size < 0 for size in sizes):
                        raise UnsupportedSafety('Invalid memory region size')
                    yield effect.writes, replace(region, offsets=offsets, sizes=sizes)
            else:
                raise UnsupportedSafety('Unsupported MIR control flow')

    # Index by storage identity (including aliases), then access mode.
    # Same-task accesses need no cross-task check. Repeated loop reads are
    # deduplicated only when their concrete region and access mode are equal.
    reads = defaultdict(list)
    writes = defaultdict(list)
    for task in graph.subtasks:
        if task.task_attrs.get('logical_block_num', 1) != 1:
            raise UnsupportedSafety('Representative-core models do not enumerate all launched work')
        allocations.clear()
        unique = {}
        try:
            for write, region in visit(task.body, symbols.merged(task.index_env)):
                if any(size == 0 for size in region.sizes):
                    continue
                key = (write, region.storage_key, region.offsets, region.sizes)
                if key in unique:
                    stats['duplicate_accesses'] += 1
                else:
                    unique[key] = (write, region)
                    stats['unique_accesses'] += 1
        except UnsupportedSafety:
            raise
        except (TypeError, ValueError) as exc:
            raise UnsupportedSafety(str(exc)) from exc
        for write, region in unique.values():
            candidates = (writes.get(region.storage_key, ()),)
            if write:
                candidates += (reads.get(region.storage_key, ()),)
            for bucket in candidates:
                for other in bucket:
                    consume('overlap_checks')
                    if region.may_overlap(other):
                        raise CrossTaskConflict('Cross-task read/write or write/write overlap')
        # Publish only after all comparisons, excluding same-task RAW/WAR/WAW.
        for write, region in unique.values():
            (writes if write else reads)[region.storage_key].append(region)
    return 'disjoint_cross_task_writes_and_unchanged_task_operation_order'
