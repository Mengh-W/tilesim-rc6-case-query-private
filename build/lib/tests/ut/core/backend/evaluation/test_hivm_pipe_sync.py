"""HiVM pipe synchronization must preserve independent pipeline progress."""
from core.backend.evaluation.duration_provider import DurationResult
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning import DefaultExecutionPlanner
from core.common.entity import CoreUnit, DType, MemLoc
from core.frontend.ir.mir.core import FuncOp, TaskOp, MirOp
from core.frontend.ir.mir.effects import Effect, TensorRegion


def copy(name, src, dst):
    return MirOp('ts.copy', effects=[
        Effect.read(TensorRegion(name+'_in', (0,), (16,), src, DType.FP16)),
        Effect.write(TensorRegion(name+'_out', (0,), (16,), dst, DType.FP16)),
    ])


def sync(kind, **attrs):
    return MirOp('ts.'+kind, attrs={'sync_type':'hivm.hir.'+('pipe_barrier' if kind=='barrier' else kind), **attrs})


class Durations:
    def estimate(self, event):
        unit = event.resource.unit if event.resource else None
        latency = 0.0 if unit is None else (10.0 if unit == CoreUnit.AIV_MTE3 else 1.0)
        return DurationResult(latency=latency)


def run(body):
    func=FuncOp('kernel', body=[TaskOp('task', indices=[], ranges=[], body=body, attrs={'core_type':'aiv'})])
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
    return EventEvaluator(duration_provider=Durations(), execution_plan=plan, retain_events=True).run_func(func)


def operations(result):
    return [e for e in result.events if e.resource]


def test_set_wait_waits_for_source_and_only_blocks_destination():
    result=run([
        copy('store',MemLoc.UB,MemLoc.GM),
        sync('set_flag',src_unit=CoreUnit.AIV_MTE3,dst_unit=CoreUnit.VEC,flag_id='0'),
        sync('wait_flag',src_unit=CoreUnit.AIV_MTE3,dst_unit=CoreUnit.VEC,flag_id='0'),
        copy('independent_load',MemLoc.GM,MemLoc.UB),
        MirOp('ts.vf'),
    ])
    store,load,vec=operations(result)
    assert result.timings[load.id].start == 0
    assert result.timings[vec.id].start == result.timings[store.id].end == 10


def test_pipe_barrier_does_not_serialize_other_pipelines():
    result=run([
        copy('store',MemLoc.UB,MemLoc.GM),
        sync('barrier',barrier_units=[CoreUnit.AIV_MTE3]),
        copy('load',MemLoc.GM,MemLoc.UB),
        copy('store2',MemLoc.UB,MemLoc.GM),
    ])
    store,load,store2=operations(result)
    assert result.timings[load.id].start == 0
    assert result.timings[store2.id].start == result.timings[store.id].end == 10


def test_pipe_all_barrier_waits_for_slowest_pipeline():
    result=run([
        copy('store',MemLoc.UB,MemLoc.GM),
        sync('barrier',barrier_units=[CoreUnit.AIV_MTE2,CoreUnit.AIV_MTE3,CoreUnit.VEC,CoreUnit.AIV_SCALAR]),
        copy('load',MemLoc.GM,MemLoc.UB),
    ])
    store,load=operations(result)
    assert result.timings[load.id].start == result.timings[store.id].end == 10


def test_local_flags_are_scoped_by_task_and_direction():
    from types import SimpleNamespace
    def event(task, src, dst):
        return SimpleNamespace(subtask_id=task, attrs={'src_unit':src,'dst_unit':dst,'flag_id':'0'})
    key=EventEvaluator._hivm_flag_key
    assert key(event('a',CoreUnit.VEC,CoreUnit.AIV_MTE2)) != key(event('b',CoreUnit.VEC,CoreUnit.AIV_MTE2))
    assert key(event('a',CoreUnit.VEC,CoreUnit.AIV_MTE2)) != key(event('a',CoreUnit.VEC,CoreUnit.AIV_MTE3))
