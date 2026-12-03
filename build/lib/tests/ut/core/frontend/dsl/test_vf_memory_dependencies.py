"""VF memory effects must survive local uses and buffer reuse.

Fixed conditions: one AIV, two iterations, two UB buffers, no fitted costs.
The evaluator's default durations are used only to test causal ordering.
"""

from core.common.entity import CoreUnit
from core.frontend.dsl import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning import DefaultExecutionPlanner
from core.frontend.ir.mir.verifier import verify_module


@T.prim_func
def reused_outputs(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
    with T.task("vec", grid=(1,), core_type="AIV"):
        data = T.alloc.ub((64,), "float32")
        scale = T.alloc.ub((64,), "float32")
        reg = T.alloc.reg((64,), "float32")
        for iteration in T.serial(2):
            T.copy(A[iteration * 64 : iteration * 64 + 64], data)
            with T.vf(vf_id="update", has_barrier=False):
                for i in T.serial(2):
                    T.vinst.vlds(reg, data)
                    T.vinst.vadds(reg, reg, scalar=1.0)
                    T.vinst.vsts(data, reg)
                    T.vinst.vsts(scale, reg)
                    T.vinst.vplaceholder(reg, scale, source_op="STORE_LAYOUT")
            T.copy(data, B[iteration * 64 : iteration * 64 + 64])
            T.copy(scale, B[iteration * 64 : iteration * 64 + 64])


def test_memory_read_write_effects_survive_nested_loops_and_placeholder():
    module = dsl_to_mir(reused_outputs)
    verify_module(module)
    loop = module.funcs[0].body[0].body[-1]
    vf = next(n for n in loop.body if getattr(n, "op", None) == "ts.vf")
    assert {e.region.base for e in vf.effects if e.reads} == {"data"}
    assert {e.region.base for e in vf.effects if e.writes} == {"data", "scale"}
    assert len(vf.effects) == 3
    assert all(v.name != "reg" for v in vf.inputs + vf.outputs)


def test_outputs_wait_for_vf_and_reused_buffers_wait_for_prior_readers():
    func = dsl_to_mir(reused_outputs).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(
        func
    )
    result = EventEvaluator(execution_plan=plan, retain_events=True).run_func(func)
    events = result.events
    vf = [e for e in events if e.op_code.value == "vf_begin"]
    assert len(vf) == 2
    stores = [e for e in events if e.resource.unit == CoreUnit.AIV_MTE3]
    loads = [e for e in events if e.resource.unit == CoreUnit.AIV_MTE2]
    assert len(stores) == 4 and len(loads) == 2
    for i in range(2):
        assert any(
            p.event_id == loads[i].id and p.kind.value == "raw"
            for p in vf[i].predecessors
        )
        for store in stores[2 * i : 2 * i + 2]:
            assert any(
                p.event_id == vf[i].id and p.kind.value == "raw"
                for p in store.predecessors
            )
            assert result.timings[store.id].start >= result.timings[vf[i].id].end
    assert any(
        p.event_id == stores[0].id and p.kind.value == "war"
        for p in loads[1].predecessors
    )
    assert any(
        p.event_id == stores[1].id and p.kind.value == "war" for p in vf[1].predecessors
    )


@T.prim_func
def modulo_slots(O: T.Tensor((4,), "float32")):
    with T.task("vec", grid=(1,), core_type="AIV") as task_row:
        buf = T.alloc.ub((4,), "float32")
        reg = T.alloc.reg((1,), "float32")
        with T.vf(bound_memory_regions=True, has_barrier=False):
            for vf_row in T.serial(2):
                T.vinst.vsts(buf[vf_row % 2:vf_row % 2 + 1], reg)
        T.copy(buf[2:3], O[2:3])
        T.copy(buf[1:2], O[1:2])


def test_modulo_slots_keep_only_actual_memory_dependencies():
    func = dsl_to_mir(modulo_slots).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(
        func
    )
    result = EventEvaluator(execution_plan=plan, retain_events=True).run_func(func)
    vf, disjoint, overlap = [e for e in result.events if e.op_code.value in {"vf_begin", "copy"}]
    assert vf.writes[0].offsets == (0,) and vf.writes[0].sizes == (2,)
    assert not any(p.event_id == vf.id and p.kind.value == "raw" for p in disjoint.predecessors)
    assert any(p.event_id == vf.id and p.kind.value == "raw" for p in overlap.predecessors)
    assert result.timings[disjoint.id].start < result.timings[vf.id].end


@T.prim_func
def two_loop_contexts(O: T.Tensor((8,), "float32")):
    with T.task("vec", grid=(1,), core_type="AIV"):
        buf = T.alloc.ub((8,), "float32")
        reg = T.alloc.reg((1,), "float32")
        with T.vf(bound_memory_regions=True, has_barrier=False):
            for row in T.serial(2):
                T.vinst.vsts(buf[row:row + 1], reg)
            for row in T.serial(4):
                T.vinst.vlds(reg, buf[row:row + 1])
        T.copy(buf[3:4], O[3:4])


def test_read_write_contexts_are_collected_separately():
    func = dsl_to_mir(two_loop_contexts).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(
        func
    )
    result = EventEvaluator(execution_plan=plan, retain_events=True).run_func(func)
    vf = next(e for e in result.events if e.op_code.value == "vf_begin")
    assert vf.reads[0].sizes == (4,)
    assert vf.writes[0].sizes == (2,)
