"""Three chunks, two slots, two rows/chunk; only bounds opt-in changes."""

from core.frontend.dsl import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning import DefaultExecutionPlanner
from core.common.entity import CoreUnit


@T.prim_func
def two_slots(A: T.Tensor((384,), "float32"), B: T.Tensor((384,), "float32")):
    with T.task("buffered", grid=(1,), core_type="AIV"):
        x = T.alloc.ub((4, 64), "float32")
        y = T.alloc.ub((4, 64), "float32")
        reg = T.alloc.reg((64,), "float32")
        for chunk in T.serial(3):
            offset = (chunk % 2) * 2
            T.copy(A[chunk * 128 : chunk * 128 + 128], x[offset : offset + 2, 0:64])
            with T.vf(vf_id="rows", bound_memory_regions=True):
                for row in T.serial(2):
                    T.vinst.vlds(reg, x[offset + row : offset + row + 1, 0:64])
                    T.vinst.vsts(y[offset + row : offset + row + 1, 0:64], reg)
            T.copy(y[offset : offset + 2, 0:64], B[chunk * 128 : chunk * 128 + 128])


def test_adjacent_slot_can_prefetch_but_same_slot_keeps_waits():
    func = dsl_to_mir(two_slots).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(
        func
    )
    result = EventEvaluator(execution_plan=plan, retain_events=True).run_func(func)
    loads = [e for e in result.events if e.resource.unit == CoreUnit.AIV_MTE2]
    stores = [e for e in result.events if e.resource.unit == CoreUnit.AIV_MTE3]
    vectors = [e for e in result.events if e.op_code.value == "vf_begin"]
    assert len(loads) == len(stores) == len(vectors) == 3
    assert not any(
        p.event_id == vectors[0].id and p.kind.value == "war"
        for p in loads[1].predecessors
    )
    assert any(
        p.event_id == vectors[0].id and p.kind.value == "war"
        for p in loads[2].predecessors
    )
    assert any(
        p.event_id == stores[0].id and p.kind.value == "war"
        for p in vectors[2].predecessors
    )
    for load, vector, store in zip(loads, vectors, stores):
        assert any(
            p.event_id == load.id and p.kind.value == "raw" for p in vector.predecessors
        )
        assert any(
            p.event_id == vector.id and p.kind.value == "raw"
            for p in store.predecessors
        )
        assert result.timings[store.id].start >= result.timings[vector.id].end
