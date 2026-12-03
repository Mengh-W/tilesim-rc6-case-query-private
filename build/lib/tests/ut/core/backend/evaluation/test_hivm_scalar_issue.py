"""HiVM scalar preparation orders issue without draining independent pipes."""
import pytest
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning import DefaultExecutionPlanner
from core.common.entity import MemLoc
from core.frontend.ir.mir.core import FuncOp, TaskOp, MirOp
from .test_hivm_pipe_sync import copy, Durations


@pytest.mark.parametrize('strict', [True, False])
def test_scalar_preparation_precedes_copy_but_does_not_wait_for_copy(strict):
    body = [MirOp('ts.scalar_aiv'), copy('store', MemLoc.UB, MemLoc.GM),
            MirOp('ts.scalar_aiv'), copy('load', MemLoc.GM, MemLoc.UB), MirOp('ts.vf')]
    func = FuncOp('kernel', body=[TaskOp('task', indices=[], ranges=[], body=body,
                   attrs={'core_type': 'aiv', 'hivm_strict_semantics': strict})])
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
    result = EventEvaluator(duration_provider=Durations(), execution_plan=plan, retain_events=True).run_func(func)
    first, store, second, load, vf = result.events
    t = result.timings
    assert t[store.id].start == (t[first.id].end if strict else 0)
    assert t[second.id].start < t[store.id].end
    assert t[load.id].start == (t[second.id].end if strict else 0)
    assert t[vf.id].start == (t[second.id].end if strict else 0)
