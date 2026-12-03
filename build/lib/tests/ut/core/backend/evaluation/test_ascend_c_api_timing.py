"""Calibrated API timing through memoization and event resource scheduling."""
from dataclasses import replace

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.evaluation.duration_provider import MirCostModelDurationProvider
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning import DefaultExecutionPlanner
from core.common.backend_config import (
    BackendConfig, CostModelSelection, CostModelSuite, resolve_backend,
)
from core.common.entity import CoreUnit, DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.dsl import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.effects import TensorRegion
from core.frontend.ir.mir.event_view import Event, ResourceId


def provider():
    return MirCostModelDurationProvider(resolve_backend(BackendConfig(
        target=BuiltinHardwareTarget(ArchName.N910B1),
        costmodel=CostModelSelection(suite=CostModelSuite.ASCEND_C_API, fallback_suite=None),
    )))


@T.prim_func
def gelu_to_fixed_pipe():
    pipe = T.QueuePipe("gelu_out", shape=(128,), dtype="float16", mem_loc="UB",
                       capacity=1, fixed_slots=True)
    with T.task("writer", grid=(1,), core_type="AIV") as t:
        src = T.alloc.ub((128,), "float16")
        scratch = T.alloc.ub((512,), "uint8")
        T.compute.gelu(src, scratch, dst=pipe[0:128], data_size=128)
        pipe.push(token=t, slot=0)
    with T.task("reader", grid=(1,), core_type="AIV") as t:
        pipe.pop(token=t)
        T.compute.rsqrt(pipe[0:128], count=128)


def test_fixed_gelu_output_operand_matches_write_effect():
    func = dsl_to_mir(gelu_to_fixed_pipe).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
    result = EventEvaluator(cv_group_num=1, aiv_lanes_per_group=2, duration_provider=provider(),
                            execution_plan=plan, retain_events=True).run_func(func)
    event = next(e for e in result.events if e.op_code is TileOpCode.GELU)
    # GELU writes both scratch and destination, but has only one output operand.
    (output,) = event.attrs["_output_regions"]
    destination = next(r for r in event.writes if r.attrs.get("workspace") == "gelu_out")
    assert output.storage_key == destination.storage_key
    assert output.attrs["workspace_slot"] == destination.attrs["workspace_slot"] == 0
    assert (output.offsets, output.sizes) == (destination.offsets, destination.sizes)


def rsqrt_event(count, *, env=None, barrier=False):
    return Event(
        id=0, op_code=TileOpCode.RSQRT, resource=ResourceId(CoreUnit.VEC, 0, 0),
        reads=[TensorRegion("src", (0,), (512,), MemLoc.UB, DType.FP32)],
        writes=[TensorRegion("dst", (0,), (512,), MemLoc.UB, DType.FP32)],
        duration_model_key="RSQRT",
        attrs={"count": count, "pipe_barrier_after": barrier, "_eval_env": env or {}},
    )


@pytest.mark.parametrize("counts", [(64, 512), (512, 64)])
def test_dynamic_count_memo_matches_independent_literal_calls(counts):
    cached = provider()
    predictions = []
    for count in counts:
        actual = cached.estimate(rsqrt_event("n", env={"n": count}))
        expected = provider().estimate(rsqrt_event(count))
        assert actual.cycles == pytest.approx(expected.cycles)
        assert actual.latency == pytest.approx(expected.latency)
        predictions.append(actual.cycles)
    assert predictions[0] != predictions[1]


@pytest.mark.parametrize("barriers", [(False, True), (True, False)])
def test_dynamic_barrier_memo_preserves_the_completion_wait(barriers):
    cached = provider()
    predictions = []
    for barrier in barriers:
        actual = cached.estimate(rsqrt_event(64, env={"last": barrier}, barrier="last"))
        expected = provider().estimate(rsqrt_event(64, barrier=barrier))
        assert actual.cycles == pytest.approx(expected.cycles)
        assert actual.latency == pytest.approx(expected.latency)
        predictions.append(actual.cycles)
    assert predictions[0] != predictions[1]


def test_equal_resolved_parameters_still_reuse_the_model_result(monkeypatch):
    cached = provider()
    dispatches = []
    dispatch = cached._predict_with_selection

    def record(tile_op, event):
        dispatches.append(tile_op.attrs["count"])
        return dispatch(tile_op, event)

    monkeypatch.setattr(cached, "_predict_with_selection", record)
    for expression, env in [("n", {"n": 64}), ("2 * n", {"n": 32}), (64, {"unrelated": 9})]:
        cached.estimate(rsqrt_event(expression, env=env))
    assert dispatches == [64]


@T.prim_func
def rsqrt_loop():
    with T.task("vector", grid=(1,), core_type="AIV") as group:
        src = T.alloc.ub((512,), "float32")
        for step in T.serial(2):
            T.compute.rsqrt(src, count=64 + 448 * step, pipe_barrier_after=step == 1)


def test_declared_symbolic_attrs_reach_costmodel_through_dsl_loop():
    func = dsl_to_mir(rsqrt_loop).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
    result = EventEvaluator(
        cv_group_num=1, aiv_lanes_per_group=2, duration_provider=provider(),
        execution_plan=plan, retain_events=True,
    ).run_func(func)
    events = [event for event in result.events if event.op_code is TileOpCode.RSQRT]
    assert len(events) == 2
    for event, count, barrier in zip(events, (64, 512), (False, True)):
        expected = provider().estimate(rsqrt_event(count, barrier=barrier))
        assert event.attrs["_cycles"] == pytest.approx(expected.cycles)
        assert result.timings[event.id].duration == pytest.approx(expected.latency)
    assert events[0].attrs["_cycles"] != events[1].attrs["_cycles"]


@T.prim_func
def copies_after_vector(A: T.Tensor((128,), "float32"), O: T.Tensor((256,), "float32")):
    with T.task("copy", grid=(1, 2), core_type="AIV") as (group, lane):
        src = T.alloc.ub((128,), "float32")
        dependency = T.compute.rsqrt(src, count=128, pipe_barrier_after=True)
        first = T.alloc.ub((128,), "float32")
        second = T.alloc.ub((128,), "float32")
        T.compute.data_copy_pad(A, dst=first, after=dependency, block_count=1, block_len=512)
        T.compute.data_copy_pad(A, dst=second, after=dependency, block_count=1, block_len=512)
        T.compute.data_copy_pad(second, dst=O[lane * 128:(lane + 1) * 128],
                                after=dependency, block_count=1, block_len=512)


def test_copy_after_keeps_lane_dependencies_and_mte_serialization():
    func = dsl_to_mir(copies_after_vector).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
    durations = provider()
    result = EventEvaluator(
        cv_group_num=1, aiv_lanes_per_group=2, duration_provider=durations,
        execution_plan=plan, retain_events=True,
    ).run_func(func)
    copies = [event for event in result.events if event.op_code is TileOpCode.DATA_COPY_PAD]
    assert len(copies) == 6
    assert {event.resource.lane for event in copies} == {0, 1}
    for task in {event.subtask_id for event in copies}:
        producer = next(event for event in result.events
                        if event.subtask_id == task and event.op_code is TileOpCode.RSQRT)
        transfers = [event for event in copies if event.subtask_id == task]
        first, second, output = transfers
        assert first.resource == second.resource == replace(producer.resource, unit=CoreUnit.AIV_MTE2)
        assert output.resource == replace(first.resource, unit=CoreUnit.AIV_MTE3)
        assert result.timings[first.id].start >= result.timings[producer.id].end
        assert result.timings[second.id].start >= result.timings[first.id].end
        assert result.timings[output.id].start >= result.timings[second.id].end
        for event in transfers:
            # The extra dependency remains in reads but is not an API operand.
            assert len(event.reads) == 2
            assert len(event.attrs["_input_regions"]) == 1
            assert durations._to_tile_op(event).context.core_num == 2
            assert sum(event.attrs["_data_transfer"].values()) == 512
