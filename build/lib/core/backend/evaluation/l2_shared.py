# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Opt-in shared L2 approximation; only the representative core is scheduled.

Other blocks execute a memory-only slice of MIR. Its ordinal round-robin order
is an approximation, not a hardware schedule. No compute costs are replicated.
"""
from core.frontend.ir.mir.core import WhileOp
from copy import copy
from collections import defaultdict
from dataclasses import replace
from itertools import zip_longest
from types import SimpleNamespace
import time
import math
from functools import reduce

from core.common.entity import MemLoc
from core.common.l2_cache import L2Statistics
from core.frontend.ir.mir.core import MirOp, ForOp, IfOp
from core.backend.evaluation.l2_access import canonical_groups, UnsupportedL2Access, MAX_CANONICAL_BLOCKS
from core.backend.evaluation.l2_evaluation import OnlineSDCMDurationProvider, SDCMDurationProvider
from core.backend.evaluation.l2_sdcm import AccessGroup, CacheAccess, AccessResult, OnlineSDCM

MAX_SHADOW_TRANSFERS = 250_000


def memory_slice(nodes):
    """Keep control flow/scalar carries, GM effects and metadata-copy side effects."""
    result = []
    for node in nodes:
        if isinstance(node, MirOp):
            if node.op in {'ts.set_l2_cache_hint','ts.data_cache_clean_and_invalid','ts.set_atomic_add','ts.set_atomic_max','ts.set_atomic_min'}:
                raise UnsupportedL2Access('shared L2 does not approximate cache/atomic controls')
            gm = any(e.region.mem_loc == MemLoc.GM for e in node.effects)
            if (
                gm
                or node.scalar_effect is not None
                or node.attrs.get("hivm_ssbuffer")
                or node.attrs.get("sync_type")
                in {"hivm.hir.sync_block_set", "hivm.hir.sync_block_wait"}
            ):
                if gm and node.op not in {'ts.copy', 'ts.data_copy', 'ts.data_copy_pad', 'ts.fixpipe'}:
                    raise UnsupportedL2Access(f'shared L2 unsupported GM operation: {node.op}')
                result.append(node)
        elif isinstance(node, ForOp):
            # Keep the tree: scalar carries may feed a later memory operation.
            spec = node.control if isinstance(node, WhileOp) else None
            if spec:
                split = spec.before_count
                before = memory_slice(node.body[:split])
                after = memory_slice(node.body[split:])
                result.append(replace(node,body=before+after,control=replace(spec,before_count=len(before))))
            else:
                result.append(replace(node, body=memory_slice(node.body)))
        elif isinstance(node, IfOp):
            result.append(
                replace(
                    node,
                    then_body=memory_slice(node.then_body),
                    else_body=memory_slice(node.else_body),
                )
            )
    return result


def compact_groups(transfers, capacity_bytes):
    """Coalesce disjoint, always-coaccessed geometries; preserve byte stack distance.

    Overlapping unequal geometries use the existing exact interval partitioner.
    A compact block is NOT a new hardware cache line or associativity unit.
    """
    geometries = {}
    rows = defaultdict(list)
    for t in transfers:
        if t.bytes > capacity_bytes:
            raise UnsupportedL2Access('atomic transfer exceeds effective capacity')
        key = (t.storage, t.spans)
        if key not in geometries:
            index = len(geometries)
            geometries[key] = (index, t.bytes)
            rows[t.storage].extend((a, b, index) for a,b in t.spans)
    for spans in rows.values():
        previous_end = -1
        for start,end,_ in sorted(spans):
            if start < previous_end:
                return canonical_groups(transfers, capacity_bytes)
            previous_end = end
    return [AccessGroup(t.key, t.kind, (CacheAccess(geometries[(t.storage,t.spans)][0], t.bytes),)) for t in transfers]


def estimate_groups(streams, capacity, associativity, mode='auto', unit_bytes=None):
    groups = [g for wave in zip_longest(*streams) for g in wave if g is not None]
    sizes = {a.key:a.size for g in groups for a in g.accesses}
    counts = defaultdict(int)
    for g in groups:
        for a in g.accesses: counts[a.key] += 1
    # Cold compulsory-miss analytical case: no key is ever revisited. Capacity
    # or associativity cannot change these hits (writes are included in counts).
    no_reuse = all(n == 1 for n in counts.values())
    unit_bytes = unit_bytes or reduce(math.gcd, sizes.values(), 0) or 1
    # Exactly the SDCM guaranteed-hit branch, without inventing a capacity margin.
    fits = sum(sizes.values()) / unit_bytes < min(associativity, capacity / unit_bytes)
    analytic = mode == 'auto' and (no_reuse or fits)
    results = {}
    stats = L2Statistics()
    if analytic:
        seen = set()
        for g in groups:
            size = sum(a.size for a in g.accesses)
            hit = sum(a.size for a in g.accesses if a.key in seen)
            results[g.key] = AccessResult(size,hit,hit/size if size else 0)
            seen.update(a.key for a in g.accesses)
            setattr(stats,g.kind+'_access_bytes',getattr(stats,g.kind+'_access_bytes')+size)
            setattr(stats,g.kind+'_hit_bytes',getattr(stats,g.kind+'_hit_bytes')+hit)
        method = 'analytic_cold_unique' if no_reuse else 'analytic_guaranteed_residency'
        unit = unit_bytes
    else:
        model = OnlineSDCM(groups,capacity,associativity)
        model.result.unit_bytes = unit_bytes
        model.capacity_units = capacity / unit_bytes
        for g in groups: model.visit(g)
        results,stats,unit = model.result.accesses,model.result.statistics,model.result.unit_bytes
        method = 'memory_ordinal_replay'
    return results, stats, method, unit


class SharedL2DurationProvider(OnlineSDCMDurationProvider):
    def prepare_shared(self, evaluator):
        start = time.perf_counter()
        from core.backend.evaluation.l2_stream import _Budget
        policy = self.backend.eval_config.l2_cache
        budget = _Budget(policy)
        self.shared_metadata = {'full_core_evaluation':False, 'approximate':True,
            'order_model':'ordinal_round_robin', 'shared_mode':self.backend.eval_config.l2_cache.shared_mode}
        self.shared_results = None
        tasks = evaluator._graph.subtasks
        # MIX scalar state and producer/consumer channels need a cooperative
        # interpreter. Never guess their values in independent shadow streams.
        if len(tasks) != 1 or tasks[0].task_attrs.get('hivm_shared_state') or tasks[0].task_attrs.get('uses_sub_block_idx') or tasks[0].pushes or tasks[0].pops:
            from core.backend.evaluation.l2_stream import prepare_streaming
            prepare_streaming(self, evaluator, budget=budget)
            return
        task = tasks[0]
        if not task.task_attrs.get('hivm_dynamic_block_idx'):
            self.shared_metadata.update(shared_status='unsupported',reason='no dynamic block identity',order_model='online_start_v1')
            return
        count = task.task_attrs.get('launch_aic_core_count' if task.core_type == 'AIC' else 'launch_aiv_core_count') or task.task_attrs.get('logical_block_num')
        if type(count) is not int or not 1 <= count <= 128:
            self.shared_metadata.update(shared_status='unsupported',reason='missing/budgeted logical block count',order_model='online_start_v1')
            return
        representative = [t for ts in self.transfers.values() for t in ts]
        projected = len(representative) * count
        # Large projected streams use bounded spooling instead of eager lists.
        # Actual counts can differ because other blocks may take different branches.
        if projected > MAX_SHADOW_TRANSFERS:
            from core.backend.evaluation.l2_stream import prepare_streaming
            prepare_streaming(self, evaluator, budget=budget)
            return
        event_id_before_shadow = getattr(evaluator, "_next_event_id", None)
        try:
            from core.backend.evaluation.l2_stream import _slice_live_scalars
            body = _slice_live_scalars(memory_slice(task.body))
            runner = copy(evaluator)
            runner._execution_checkpoint = budget.step
            streams = [representative]
            pool = {(t.kind,t.storage,t.spans,t.geometry,t.dst_mem):t for t in representative}
            collector = SDCMDurationProvider(self.backend)
            span_count = sum(len(t.spans) for t in pool.values())
            transfer_count = len(representative)
            if span_count > policy.shared_max_intervals:
                raise UnsupportedL2Access("execution budget: unique intervals")
            # Count core0 semantics too: both collection implementations cover
            # the full launch, although core0 transfer descriptors are reusable.
            for _ in runner._iter_ops(body, task):
                pass  # The MIR walker applies scalar effects exactly once.
            budget.check_time()
            for block in range(1,count):
                shadow = replace(task, index_env={**task.index_env,'hivm_block_idx':block}, body=body)
                stream = []
                for op, env in runner._iter_ops(body,shadow):
                    if not any(e.region.mem_loc == MemLoc.GM for e in op.effects):
                        continue
                    event = runner._event_from_op(op,shadow,env)
                    if event is None: continue
                    collector.estimate(event)
                    for t in collector.transfers.pop(event.id,()):
                        transfer_count += 1
                        if transfer_count > MAX_SHADOW_TRANSFERS:
                            raise UnsupportedL2Access("shared L2 transfer budget exceeded")
                        signature = (t.kind,t.storage,t.spans,t.geometry,t.dst_mem)
                        if signature not in pool:
                            span_count += len(t.spans)
                            if span_count > policy.shared_max_intervals:
                                raise UnsupportedL2Access("execution budget: unique intervals")
                            if span_count > MAX_CANONICAL_BLOCKS:
                                raise UnsupportedL2Access("shared L2 unique interval budget exceeded")
                            pool[signature] = t
                        template = pool[signature]
                        stream.append(replace(template,key=t.key))
                    collector.seen.clear()
                budget.check_time()
                streams.append(stream)
                if sum(map(len,streams)) > MAX_SHADOW_TRANSFERS:
                    raise UnsupportedL2Access('shared L2 transfer budget exceeded')
            flat = [t for stream in streams for t in stream]
            groups = compact_groups(flat, self.arc_config.l2_model_sdcm.effective_capacity_bytes())
            budget.check_time()
            by_key = {g.key:g for g in groups}
            group_streams = [[by_key[t.key] for t in stream] for stream in streams]
            config = self.arc_config.l2_model_sdcm
            unit_bytes = reduce(math.gcd, (b-a for t in pool.values() for a,b in t.spans), 0)
            # Partial-overlap canonicalization may split the original intervals.
            unit_bytes = reduce(math.gcd, (a.size for g in groups for a in g.accesses), unit_bytes)
            results,stats,method,unit = estimate_groups(group_streams,config.effective_capacity_bytes(),config.associativity,self.backend.eval_config.l2_cache.shared_mode,unit_bytes)
            budget.check_time()
            self.shared_results = {t.key:results[t.key] for t in representative}
            self.history = SimpleNamespace(groups={t.key:by_key[t.key] for t in representative},result=SimpleNamespace(statistics=L2Statistics(),unit_bytes=unit))
            self.canonical_access_count = sum(len(g.accesses) for g in groups)
            self.shared_metadata.update(shared_status='estimated',method=method,shadow_blocks=count,
                shadow_transfers=len(flat),shared_statistics=stats.to_dict(),
                shared_estimation_s=time.perf_counter()-start,
                limitations='cold; ordinal interleave; atomic-at-start; no full cross-core timing')
        except UnsupportedL2Access as exc:
            if 'budget' in str(exc) and not str(exc).startswith('execution budget:'):
                # A representative projection can underestimate dynamic work.
                # Release eager storage before retrying the bounded path.
                streams, stream, flat, groups, group_streams = [], [], [], [], []
                pool, by_key = {}, {}
                collector = None
                if event_id_before_shadow is not None:
                    evaluator._next_event_id = event_id_before_shadow
                from core.backend.evaluation.l2_stream import prepare_streaming
                prepare_streaming(self, evaluator, budget=budget)
                return
            self.shared_metadata.update(shared_status='unsupported',reason=str(exc),order_model='online_start_v1',shared_estimation_s=time.perf_counter()-start)
        finally:
            self.shared_metadata.update(semantic_steps=budget.steps, shared_estimation_s=time.perf_counter()-start)

    def initialize_history(self):
        if self.shared_results is None:
            super().initialize_history()

    def on_start(self,event,start):
        if self.shared_results is None:
            return super().on_start(event,start)
        probabilities,accesses = [],[]
        for t in self.transfers.get(event.id,()):
            value = self.shared_results[t.key]
            probabilities.append(value.probability if t.kind == 'read' else None)
            accesses.append(dict(transfer_index=t.key[1],kind=t.kind,bytes=value.bytes,hit_probability=value.probability,hit_bytes=value.hit_bytes,miss_bytes=value.bytes-value.hit_bytes))
            stats = self.history.result.statistics
            for suffix,amount in [('access_bytes',value.bytes),('hit_bytes',value.hit_bytes)]:
                field = t.kind+'_'+suffix
                setattr(stats,field,getattr(stats,field)+amount)
        if accesses:
            event.attrs['_l2_probabilities'] = tuple(probabilities)
            event.attrs['_l2_accesses'] = accesses
