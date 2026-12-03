from dataclasses import replace
from types import SimpleNamespace
from itertools import product
import json

import pytest

import tilesim as ts
from core.backend.planning.core_mapping import CoreBinding
from core.backend.planning.execution_plan import PlacementPlan
from core.backend.evaluation.engine import evaluate
from core.backend.planning.subtask_graph import SubTaskGraph, SubTask
from core.backend.planning.symbols import SymbolEnv
from core.common.entity import MemLoc
from core.frontend.ir.mir.core import MirOp
from core.frontend.ir.mir.effects import Effect, TensorRegion
from core.performance_analysis.load_balance.safety import (
    independent_accesses, UnsupportedSafety, SafetyBudgetExceeded, CrossTaskConflict,
)
from core.performance_analysis.load_balance.solver import partition
from core.performance_analysis.load_balance.search import search_placements
from examples.api.bottleneck_analysis.causal_attention import causal_scores, run_example


@pytest.mark.parametrize('weights,cores', [([8,7,6,5,4],2), ([1,2,3,4,5,6],3),
                                          ([0,0,0],2), ([],3), ([9,1,1],8)])
def test_exact_partition_matches_exhaustive(weights, cores):
    actual = partition(weights, cores)
    expected = min(max(sum(w for w,c in zip(weights,assignment) if c==core)
                       for core in range(cores))
                   for assignment in product(range(cores), repeat=len(weights)))
    assert actual['optimal']
    assert actual['makespan_us'] == pytest.approx(expected)
    assignment = actual['assignment']
    assert max(sum(w for w,c in zip(weights,assignment) if c == core)
               for core in range(cores)) == pytest.approx(expected)


def test_budget_does_not_claim_unproven_optimum():
    result = partition([3,3,2,2,2], 2, max_nodes=0)
    assert not result['optimal']
    assert result['lower_bound_us'] < result['makespan_us']
    assert partition([3,3,2,2,2],2)['makespan_us'] == 6


def test_causal_example_improves_and_plan_is_replayable():
    prediction = run_example()
    report = prediction.bottleneck_analysis
    stage = report['analyses']['load_balance']['stages'][0]
    assert stage['status'] == 'improvement_found'
    assert stage['candidate_latency_us'] < stage['current_latency_us'] * .8
    assert len(stage['current_cores']) == 4
    assert len(stage['candidate_bindings']) == 8
    assert all(set(b) == {'aic_core_id'} for b in stage['candidate_bindings'].values())
    assert {c['aic_core_id'] for c in stage['current_cores']} == set(range(4))
    assert report['findings'][0]['bottleneck_type'] == 'load_balance'
    assert stage['solver']['optimal']
    assert not stage['simulator_global_optimality_proven']
    item = prediction.mir_inputs[0]
    original = dict(item.evaluation_request.execution.placement.bindings)
    bindings = {name:CoreBinding(cv_group=value['aic_core_id']) for name,value in stage['candidate_bindings'].items()}
    plan = replace(item.evaluation_request.execution, placement=PlacementPlan(bindings))
    replay = evaluate(item.module, replace(item.evaluation_request, execution=plan))
    assert replay.latency == pytest.approx(stage['candidate_latency_us'])
    assert item.evaluation_request.execution.placement.bindings == original
    json.dumps(report, allow_nan=False)


@ts.T.prim_func
def uniform_copy(A: ts.T.Tensor((512,), 'float16'), B: ts.T.Tensor((512,), 'float16')):
    with ts.T.task('copy', grid=(4,), core_type='AIV') as i:
        tmp = ts.T.alloc.ub((128,), 'float16')
        ts.T.copy(A[i*128:(i+1)*128], tmp)
        ts.T.copy(tmp, B[i*128:(i+1)*128])


def test_balanced_and_query_and_unknown_type():
    target = ts.BuiltinHardwareTarget(ts.ArchName.N910B1,aic_core_num=2,aiv_core_num=4)
    query = ts.predict_operator(uniform_copy,target=target)
    assert query.bottleneck_analysis is None
    assert not query.mir_inputs
    analysis = ts.predict_operator(uniform_copy,target=target,bottleneck_analysis={},
                                   output_options=ts.OutputOptions(retain_trace=False))
    assert analysis.trace == []
    assert analysis.latency == query.latency
    report = analysis.bottleneck_analysis
    assert [f for f in report['findings'] if f['bottleneck_type'] == 'load_balance'] == []
    assert report['analyses']['load_balance']['stages'][0]['status'] == 'no_improving_candidate'
    assert len(report['analyses']['load_balance']['stages'][0]['current_cores']) == 4
    stage = report['analyses']['load_balance']['stages'][0]
    assert {b['aiv_core_id'] for b in stage['candidate_bindings'].values()} == set(range(4))
    assert all(set(b) == {'aiv_core_id'} for b in stage['candidate_bindings'].values())
    assert {t['binding']['aiv_core_id'] for t in stage['tasks']} == set(range(4))
    for cores in (stage['current_cores'], stage['candidate_cores']):
        assert {c['aiv_core_id'] for c in cores} == set(range(4))
        assert all(not {'cv_group', 'lane', 'physical_core', 'aic_core_id'} & c.keys() for c in cores)
    item = analysis.mir_inputs[0]
    lanes = item.evaluation_request.backend.aiv_lanes_per_group
    placement = {name: CoreBinding(cv_group=b['aiv_core_id'] // lanes,
                                   lane=b['aiv_core_id'] % lanes)
                 for name, b in stage['candidate_bindings'].items()}
    plan = replace(item.evaluation_request.execution, placement=PlacementPlan(placement))
    replay = evaluate(item.module, replace(item.evaluation_request, execution=plan))
    assert replay.latency == pytest.approx(stage['candidate_latency_us'])
    unknown = ts.predict_operator(uniform_copy,target=target,
        bottleneck_analysis={'bottleneck_types':['missing']})
    assert unknown.bottleneck_analysis['status'] == 'unsupported'


def _graph(op, count=2):
    return SubTaskGraph([SubTask(str(i),'task',(i,),{'i':i},'AIV',0,i,[op])
                         for i in range(count)], {})


def test_overlap_atomic_and_channels_are_not_recommended():
    shared = TensorRegion('output',(0,),(8,),MemLoc.GM,'float32')
    write = MirOp('ts.duplicate',effects=[Effect.write(shared)])
    with pytest.raises(UnsupportedSafety,match='overlap'):
        independent_accesses(_graph(write),SymbolEnv())
    atomic = MirOp('ts.set_atomic_add')
    with pytest.raises(UnsupportedSafety,match='Unsupported operation'):
        independent_accesses(_graph(atomic),SymbolEnv())
    graph = _graph(write)
    graph.dependencies={'1':{'0'}}
    with pytest.raises(UnsupportedSafety,match='dependencies'):
        independent_accesses(graph,SymbolEnv())


def test_non_overlap_and_symbolic_failure_and_budget():
    region = TensorRegion('output',('i*8',),(8,),MemLoc.GM,'float32')
    write = MirOp('ts.duplicate',effects=[Effect.write(region)])
    assert independent_accesses(_graph(write),SymbolEnv())
    invalid = MirOp('ts.duplicate',effects=[Effect.write(replace(region,offsets=('missing',)))])
    with pytest.raises(UnsupportedSafety):
        independent_accesses(_graph(invalid),SymbolEnv())
    with pytest.raises(UnsupportedSafety,match='budget'):
        independent_accesses(_graph(write),SymbolEnv(),max_operations=1)


def test_options_validation_and_unsafe_report():
    with pytest.raises(ValueError):
        ts.predict_operator(uniform_copy,bottleneck_analysis={'options':{'load_balance':{'max_tasks':0}}})
    # Physical pointer copies cannot be proven safe from a one-element MIR view.
    a = TensorRegion('a',(0,),(1,),MemLoc.GM,'float32')
    b = TensorRegion('b',(0,),(128,),MemLoc.UB,'float32')
    with pytest.raises(UnsupportedSafety,match='extent'):
        independent_accesses(_graph(MirOp('ts.copy',effects=[Effect.read(a),Effect.write(replace(b,mem_loc=MemLoc.GM))])),SymbolEnv())


def test_external_local_scratch_is_not_assumed_private():
    region = TensorRegion('shared_ub',(0,),(8,),MemLoc.UB,'float32')
    with pytest.raises(UnsupportedSafety,match='allocated inside'):
        independent_accesses(_graph(MirOp('ts.duplicate',effects=[Effect.write(region)])),SymbolEnv())


def test_safety_indexes_storage_and_skips_read_read_comparisons():
    reads = [MirOp('ts.add', effects=[Effect.read(TensorRegion(
        f'input{j}', (0,), (8,), MemLoc.GM, 'float32'))]) for j in range(16)]
    write = MirOp('ts.duplicate', effects=[Effect.write(TensorRegion(
        'output', ('i*8',), (8,), MemLoc.GM, 'float32'))])
    graph = _graph(write, count=64)
    for task in graph.subtasks:
        task.body = reads + [write]
    stats = {}
    assert independent_accesses(graph, SymbolEnv(), max_operations=4000, stats=stats)
    assert stats['expanded_nodes'] == 64 * 17
    assert stats['overlap_checks'] == 64 * 63 // 2
    assert stats['unique_accesses'] == 64 * 17


def test_safety_deduplicates_same_task_accesses_without_hiding_conflicts():
    region = TensorRegion('output', ('i*8',), (8,), MemLoc.GM, 'float32')
    write = MirOp('ts.duplicate', effects=[Effect.write(region)])
    graph = _graph(write)
    for task in graph.subtasks:
        task.body = [write] * 10
    stats = {}
    assert independent_accesses(graph, SymbolEnv(), stats=stats)
    assert stats['duplicate_accesses'] == 18
    assert stats['overlap_checks'] == 1
    graph.subtasks[1].index_env['i'] = 0
    with pytest.raises(CrossTaskConflict):
        independent_accesses(graph, SymbolEnv())


@pytest.mark.parametrize('write_first', [False, True])
def test_safety_preserves_raw_war_alias_and_partial_overlap_checks(write_first):
    a = TensorRegion('arg_a', (0,), (8,), MemLoc.GM, 'float32', alias_set='shared')
    b = TensorRegion('arg_b', (4,), (8,), MemLoc.GM, 'float32', alias_set='shared')
    reader = MirOp('ts.add', effects=[Effect.read(a)])
    writer = MirOp('ts.duplicate', effects=[Effect.write(b)])
    graph = _graph(reader)
    graph.subtasks[0].body = [writer if write_first else reader]
    graph.subtasks[1].body = [reader if write_first else writer]
    with pytest.raises(CrossTaskConflict, match='overlap'):
        independent_accesses(graph, SymbolEnv())


def test_budget_exhaustion_keeps_its_type_and_reports_incomplete_analysis():
    region = TensorRegion('output', ('i*8',), (8,), MemLoc.GM, 'float32')
    graph = _graph(MirOp('ts.duplicate', effects=[Effect.write(region)]))
    with pytest.raises(SafetyBudgetExceeded):
        independent_accesses(graph, SymbolEnv(), max_operations=1)
    prediction = ts.predict_operator(uniform_copy, bottleneck_analysis={
        'options': {'load_balance': {'max_safety_operations': 1}}})
    report = prediction.bottleneck_analysis
    stage = report['analyses']['load_balance']['stages'][0]
    assert stage['status'] == 'budget_exceeded'
    assert stage['safety_check']['expanded_nodes'] == 1
    assert 'candidate_latency_us' not in stage
    assert [f for f in report['findings'] if f['bottleneck_type'] == 'load_balance'] == []


def test_simulator_search_retains_original_when_all_candidates_are_worse():
    calls = []
    baseline = SimpleNamespace(latency=10.0)
    def replay(assignment):
        calls.append(assignment)
        return SimpleNamespace(latency=11.0)
    best, result, report = search_placements([0,0,1,1], [0,1,0,1], [4,3,2,1], 2,
                                            replay, baseline, max_evaluations=8)
    assert best == (0,0,1,1)
    assert result is baseline
    assert report['selected_is_original']
    assert report['baseline_included']
    assert len(calls) == len(set(calls))
    assert report['evaluations'] == len(calls) + 1 <= 8
    assert (0,0,1,1) not in calls
    assert {r['source'].rsplit('_',1)[-1] for r in report['evaluated_candidates']} >= {'move','swap'}


def test_simulator_search_uses_real_objective_and_preserves_budget():
    baseline = SimpleNamespace(latency=10.0)
    # A seed with perfectly balanced additive weights is slower; a nearby
    # placement wins according to the simulator's actual objective.
    def replay(assignment):
        return SimpleNamespace(latency=12.0 if assignment == (0,1,0,1) else 8.0)
    best, result, report = search_placements([0,0,1,1], [0,1,0,1], [1,1,1,1], 2,
                                            replay, baseline, max_evaluations=6)
    assert result.latency == 8.0
    assert best not in ((0,0,1,1), (0,1,0,1))
    assert not report['global_optimality_proven']
    assert report['evaluations'] <= 6
    def forbidden(_):
        raise AssertionError('baseline-only budget must not replay')
    best, result, report = search_placements([0,0,1,1], [0,1,0,1], [1,1,1,1], 2,
                                            forbidden, baseline, max_evaluations=1)
    assert result is baseline
    assert report['evaluations'] == 1


def test_simulator_search_ties_keep_original_and_are_deterministic():
    baseline = SimpleNamespace(latency=10.0)
    def replay(_):
        return SimpleNamespace(latency=10.0)
    args = ([0,1,0,1], [0,1,0,1], [1,1,1,1], 2, replay, baseline)
    first = search_placements(*args, max_evaluations=5)
    second = search_placements(*args, max_evaluations=5)
    assert first[0] == (0,1,0,1)
    assert first[1] is baseline
    assert first[2] == second[2]


def test_small_improvement_is_distinguished_from_no_better_plan():
    result = ts.simulate_operator(causal_scores,
        target=ts.BuiltinHardwareTarget(ts.ArchName.N910B1, aic_core_num=4, aiv_core_num=8),
        core_mapping=ts.by_index(lambda row: row // 2),
        bottleneck_analysis={'options': {'load_balance': {'min_improvement_ratio': 1.0}}})
    report = result.bottleneck_analysis
    stage = report['analyses']['load_balance']['stages'][0]
    assert stage['status'] == 'below_improvement_threshold'
    assert stage['candidate_latency_us'] < stage['current_latency_us']
    assert not stage['search']['selected_is_original']
    assert [f for f in report['findings'] if f['bottleneck_type'] == 'load_balance'] == []
