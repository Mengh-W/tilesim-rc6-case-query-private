from types import SimpleNamespace
import pytest
from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, resolve_backend
from core.backend.evaluation.duration_provider import DurationResult
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning import DefaultExecutionPlanner
from core.frontend.adaptor.hivm.hivm_to_ir import build_mir_from_hivm


class Durations:
    def estimate(self, event):
        return DurationResult(latency=1.0 if event.resource else 0.0)


def text():
    return '''module {
func.func @probe_mix_aic() attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIC>} {
 %zero = llvm.mlir.constant(0 : i32) : i32
 %addr0 = llvm.mlir.constant(0 : i64) : i64
 %addr1 = llvm.mlir.constant(1024 : i64) : i64
 %p0 = llvm.inttoptr %addr0 : i64 to !llvm.ptr<11>
 %p1 = llvm.inttoptr %addr1 : i64 to !llvm.ptr<11>
 llvm.store volatile %zero, %p0 : i32, !llvm.ptr<11>
 llvm.store volatile %zero, %p1 : i32, !llvm.ptr<11>
 %c0 = arith.constant 0 : index
 %c1 = arith.constant 1 : index
 %c3 = arith.constant 3 : index
 scf.for %round = %c0 to %c3 step %c1 {
  hivm.hir.sync_block_set[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 0
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 1
  %a = llvm.load volatile %p0 : !llvm.ptr<11> -> i32
  %b = llvm.load volatile %p1 : !llvm.ptr<11> -> i32
  %count = arith.addi %a, %b : i32
  scf.for %i = %c0 to %count step %c1 {
   %marker = arith.muli %i, %c1 : index
  }
 }
 return
}
func.func @probe_mix_aiv() attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>} {
 %lane = hivm.hir.get_sub_block_idx -> i64
 %c1024 = arith.constant 1024 : i64
 %addr = arith.muli %lane, %c1024 : i64
 %p = llvm.inttoptr %addr : i64 to !llvm.ptr<11>
 %c0 = arith.constant 0 : index
 %c1 = arith.constant 1 : index
 %c3 = arith.constant 3 : index
 scf.for %round = %c0 to %c3 step %c1 {
  hivm.hir.sync_block_wait[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 0
  %old = llvm.load volatile %p : !llvm.ptr<11> -> i32
  %new = arith.addi %old, %c1 : i32
  llvm.store volatile %new, %p : i32, !llvm.ptr<11>
  hivm.hir.sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 1
 }
 return
}
}'''


def run(source, groups=1, retain_trace=True, reverse=False):
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579)))
    module = build_mir_from_hivm(source, SimpleNamespace(), backend)
    from core.frontend.ir.mir.core import IndexVar
    from core.frontend.ir.mir.verifier import verify_module
    if groups > 1:
        for task in module.funcs[0].body:
            task.indices.insert(0, IndexVar('group', groups))
            task.ranges.insert(0, groups)
    verify_module(module)
    plan = DefaultExecutionPlanner(cv_group_num=groups, aiv_lanes_per_group=2).build_func(module.funcs[0])
    if reverse:
        from dataclasses import replace
        from core.backend.planning.execution_plan import OrderingPlan
        plan = replace(plan, ordering=OrderingPlan(tuple(reversed(plan.ordering.subtask_order))))
    evaluator = EventEvaluator(duration_provider=Durations(), execution_plan=plan, retain_events=True, retain_trace=retain_trace, cv_group_num=groups)
    result = evaluator.run_func(module.funcs[0])
    return evaluator, result


def test_two_vector_lanes_update_actual_loop_bounds_and_fifo_flags():
    evaluator, result = run(text())
    markers = [e for e in result.events if e.attrs.get('raw_inst_name') == 'arith.muli' and 'mix_aic' in e.task_id]
    assert len(markers) == 12  # 2 + 4 + 6, not one lane and not a frozen initial value.
    stats = evaluator._fast_mode_metadata['hivm_shared_state']
    assert sorted(stats['final_cells'].values()) == [3, 3]
    assert stats['block_waits'] == 9
    operator = result.operator_result
    comparison = operator.tuning_result["aiv_lane_comparison"]
    rows = [row for row in operator.pipe_utilization if row["core_type"] == "AIV"]
    scalar = [row["pipe_busy_us"].get("aiv_scalar", 0) for row in rows]
    assert len(rows) == 2
    assert comparison["lane_max_us"]["aiv_scalar"] == max(scalar)
    assert comparison["raw_sum_us"]["aiv_scalar"] == sum(scalar)
    assert comparison["complete"]

    cube_waits = [e for e in result.events if e.attrs.get('sync_type') == 'hivm.hir.sync_block_wait' and 'mix_aic' in e.task_id]
    for event in cube_waits:
        assert len([p for p in event.predecessors if p.reason == 'matching directed MIX flag']) == 2


def test_missing_signal_reports_deadlock_instead_of_reusing_old_flag():
    source = text().replace('flag = 1\n }\n return', 'flag = 2\n }\n return')
    with pytest.raises(ValueError, match='synchronization deadlock'):
        run(source)


def test_read_without_initial_store_is_not_defaulted_to_zero():
    source = text().replace(' llvm.store volatile %zero, %p1 : i32, !llvm.ptr<11>\n', '')
    with pytest.raises(ValueError, match='Uninitialized SSBuffer'):
        run(source)


def test_load_is_a_snapshot_not_a_live_memory_expression():
    source = text().replace('  %b = llvm.load', '  llvm.store volatile %zero, %p0 : i32, !llvm.ptr<11>\n  %b = llvm.load')
    evaluator, result = run(source)
    markers = [e for e in result.events if e.attrs.get('raw_inst_name') == 'arith.muli' and 'mix_aic' in e.task_id]
    assert len(markers) == 9  # (1+1)+(1+2)+(1+3); resetting p0 must not alter captured a.
    assert sorted(evaluator._fast_mode_metadata['hivm_shared_state']['final_cells'].values()) == [0, 3]


def test_bidirectional_flags_with_same_number_are_distinct():
    evaluator, result = run(text().replace('flag = 1', 'flag = 0'))
    assert sorted(evaluator._fast_mode_metadata['hivm_shared_state']['final_cells'].values()) == [3, 3]


def test_each_wait_consumes_one_signal_per_lane():
    source = text().replace(' %c3 = arith.constant 3 : index', ' %c3 = arith.constant 3 : index\n %c2 = arith.constant 2 : index')
    source = source.replace('  hivm.hir.sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 1',
        '  %emit = arith.cmpi slt, %round, %c2 : index\n  scf.if %emit {\n   hivm.hir.sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 1\n  }')
    with pytest.raises(ValueError, match='synchronization deadlock'):
        run(source)


def test_launches_with_equal_addresses_and_flags_do_not_share_state():
    source = text().rstrip()[:-1] + text().replace('probe_mix', 'other_mix').split('module {', 1)[1]
    evaluator, result = run(source)
    assert sorted(evaluator._fast_mode_metadata['hivm_shared_state']['final_cells'].values()) == [3, 3, 3, 3]


def test_zero_iterations_do_not_fabricate_signals_or_work():
    evaluator, result = run(text().replace('constant 3 : index', 'constant 0 : index'))
    stats = evaluator._fast_mode_metadata['hivm_shared_state']
    assert stats['loads'] == stats['block_waits'] == stats['block_sets'] == 0
    assert sorted(stats['final_cells'].values()) == [0, 0]


def test_sibling_region_ssa_names_do_not_overwrite_loop_bound_values():
    source = text().replace(' %c3 = arith.constant 3 : index', ' %c3 = arith.constant 3 : index\n %true = arith.constant true')
    source = source.replace('  %count = arith.addi %a, %b : i32', '''  %left = scf.if %true -> (i32) {
   %tmp = arith.addi %a, %c1 : i32
   scf.yield %tmp : i32
  } else {
   scf.yield %a : i32
  }
  %right = scf.if %true -> (i32) {
   %tmp = arith.addi %b, %c3 : i32
   scf.yield %tmp : i32
  } else {
   scf.yield %b : i32
  }
  %count = arith.addi %left, %right : i32''')
    evaluator, result = run(source)
    markers = [e for e in result.events if e.attrs.get('raw_inst_name') == 'arith.muli' and 'mix_aic' in e.task_id]
    assert len(markers) == 24  # (1+1+4) + (2+2+4) + (3+3+4).


def test_cv_groups_have_separate_memory_and_tokens():
    evaluator, result = run(text(), groups=2)
    stats = evaluator._fast_mode_metadata['hivm_shared_state']
    assert sorted(stats['final_cells'].values()) == [3, 3, 3, 3]
    assert stats['block_waits'] == 18


def test_streaming_aggregation_preserves_times_and_counts():
    a, traced = run(text(), retain_trace=True)
    b, streamed = run(text(), retain_trace=False)
    assert traced.operator_result.latency == streamed.operator_result.latency
    assert a._component_time_agg == b._component_time_agg
    assert a._op_counts == b._op_counts
    assert traced.operator_result.pipe_utilization == streamed.operator_result.pipe_utilization
    assert not streamed.operator_result.trace


def test_semantics_do_not_depend_on_cube_being_visited_first():
    a, first = run(text())
    b, reversed_order = run(text(), reverse=True)
    assert a._op_counts == b._op_counts
    assert (a._fast_mode_metadata['hivm_shared_state']['final_cells'] ==
            b._fast_mode_metadata['hivm_shared_state']['final_cells'])


NO_SSBUFFER_MIX = '''module {
func.func @fifo_mix_aic() attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIC>} {
 %c0 = arith.constant 0 : index
 %c1 = arith.constant 1 : index
 %c3 = arith.constant 3 : index
 scf.for %round = %c0 to %c3 step %c1 {
  %produce = arith.muli %round, %c1 : index
  hivm.hir.sync_block_set[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 0
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 1
 }
 return
}
func.func @fifo_mix_aiv() attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>} {
 %lane = hivm.hir.get_sub_block_idx -> i64
 %c0 = arith.constant 0 : index
 %c1 = arith.constant 1 : index
 %c3 = arith.constant 3 : index
 scf.for %round = %c0 to %c3 step %c1 {
  hivm.hir.sync_block_wait[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 0
  %consume = arith.muli %round, %c1 : index
  hivm.hir.sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 1
 }
 return
}
}'''


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('groups', [1, 2])
def test_mix_without_ssbuffer_uses_per_round_fifo_and_two_lanes(reverse, groups):
    evaluator, result = run(NO_SSBUFFER_MIX, groups=groups, reverse=reverse)
    producers = [e for e in result.events if e.attrs.get('raw_inst_name') == 'arith.muli' and 'mix_aic' in e.task_id]
    consumers = [e for e in result.events if e.attrs.get('raw_inst_name') == 'arith.muli' and 'mix_aiv' in e.task_id]
    assert len(producers) == 3 * groups
    assert len(consumers) == 6 * groups
    waits = [e for e in result.events if e.attrs.get('sync_type') == 'hivm.hir.sync_block_wait']
    assert len(waits) == 9 * groups
    matched = []
    for event in waits:
        sources = [p.event_id for p in event.predecessors if p.reason == 'matching directed MIX flag']
        assert len(sources) == (2 if 'mix_aic' in event.task_id else 1)
        matched.extend((event.subtask_id, source) for source in sources)
        assert evaluator._timings[event.id].start >= max(evaluator._timings[i].end for i in sources)
    # A consumer stream never reuses the final signal for all iterations.
    assert len(matched) == len(set(matched))
    assert evaluator._fast_mode_metadata['hivm_shared_state']['final_cells'] == {}


def test_mix_without_ssbuffer_missing_token_is_a_deadlock():
    source = NO_SSBUFFER_MIX.replace('sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 1', 'sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 2')
    with pytest.raises(ValueError, match='synchronization deadlock'):
        run(source)


def test_isolated_vector_entry_is_not_replicated_as_mix():
    source = '''func.func @standalone_mix_aiv() attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>} {
 %lane = hivm.hir.get_sub_block_idx -> i64
 return
}'''
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579)))
    module = build_mir_from_hivm(source, SimpleNamespace(), backend)
    task = module.funcs[0].body[0]
    assert not task.attrs.get('hivm_shared_state')
    assert not task.indices
