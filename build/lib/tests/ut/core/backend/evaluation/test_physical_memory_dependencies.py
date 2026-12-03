"""Physical aliases and partial views must preserve RAW/WAR/WAW hazards."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.evaluation.l2_scheduler import SDCMEventEvaluator
from core.backend.evaluation.copy_overlap import CopyOverlapEvaluator
from core.backend.evaluation.memory_geometry import gm_spans
from core.common.entity import MemLoc, DType, CoreUnit
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.effects import TensorRegion
from core.frontend.ir.mir.event_view import Event, ResourceId, PredecessorKind
from .test_copy_overlap import Provider


def gm(name, offset, shape=(64,), strides=(2,), dtype=DType.FP16):
    return TensorRegion(name, (0,)*len(shape), shape, MemLoc.GM, dtype,
                        attrs={'gm_allocation':'allocation', 'gm_byte_offset':offset, 'byte_strides':strides})


def bind(s, region):
    return s._bind_region(region, SimpleNamespace(id='task', index_env={}, cv_group=0))


def schedule(cls, events):
    s = cls(duration_provider=Provider(), retain_events=True)
    s._reset_runtime_state()
    # Provider prepares explicitly for the ordinary streaming evaluator.
    for e in events:
        e.subtask_id = 'task'
        e.reads = [bind(s, r) if r.mem_loc == MemLoc.GM else r for r in e.reads]
        e.writes = [bind(s, r) if r.mem_loc == MemLoc.GM else r for r in e.writes]
        if cls is EventEvaluator:
            s.duration_provider.prepare(e)
        s._add_predecessors(e); s._schedule_event(e); s._record_event(e)
    if cls is not EventEvaluator:
        s._finish_event_preparation()
    return s


def write(i, region, unit=CoreUnit.AIV_MTE3):
    return Event(i, TileOpCode.ADD, ResourceId(unit, 0, 0), writes=[region], attrs={'test_duration':1})


def read(i, region, unit=CoreUnit.VEC):
    return Event(i, TileOpCode.ADD, ResourceId(unit, 0, 0), reads=[region], attrs={'test_duration':10})


def has(event, source, kind):
    return any(p.event_id == source and p.kind == kind for p in event.predecessors)


@pytest.mark.parametrize('cls', [EventEvaluator, SDCMEventEvaluator, CopyOverlapEvaluator])
def test_same_view_different_addresses_not_false_waw_and_different_view_aliases(cls):
    a, b, c = write(0, gm('same_view', 0)), write(1, gm('same_view', 128)), read(2, gm('other_view', 0))
    schedule(cls, [a, b, c])
    assert not has(b, 0, PredecessorKind.WAW)
    assert has(c, 0, PredecessorKind.RAW)
    assert not has(c, 1, PredecessorKind.RAW)


@pytest.mark.parametrize('cls', [EventEvaluator, SDCMEventEvaluator, CopyOverlapEvaluator])
def test_partial_write_cannot_retire_reader_of_remaining_tail(cls):
    full = TensorRegion('ub', (0,), (128,), MemLoc.UB, DType.FP16)
    a, b, c = read(0, full), write(1, replace(full, sizes=(32,))), write(2, replace(full, offsets=(96,), sizes=(32,)), CoreUnit.AIV_MTE2)
    s = schedule(cls, [a, b, c])
    assert has(b, 0, PredecessorKind.WAR)
    assert has(c, 0, PredecessorKind.WAR)
    assert s._timings[c.id].start >= s._timings[a.id].end


@pytest.mark.parametrize('cls', [EventEvaluator, SDCMEventEvaluator, CopyOverlapEvaluator])
def test_same_origin_smaller_writer_does_not_erase_larger_footprint(cls):
    full = TensorRegion('ub', (0,), (128,), MemLoc.UB, DType.FP16)
    a, b, c = write(0, full), write(1, replace(full, sizes=(32,))), read(2, replace(full, offsets=(96,), sizes=(32,)))
    schedule(cls, [a, b, c])
    assert has(c, 0, PredecessorKind.RAW)


@pytest.mark.parametrize('cls', [EventEvaluator, SDCMEventEvaluator, CopyOverlapEvaluator])
def test_same_origin_smaller_reader_does_not_erase_larger_footprint(cls):
    full = TensorRegion('ub', (0,), (128,), MemLoc.UB, DType.FP16)
    a, b, c = read(0, full), read(1, replace(full, sizes=(32,))), write(2, replace(full, offsets=(96,), sizes=(32,)))
    schedule(cls, [a, b, c])
    assert has(c, 0, PredecessorKind.WAR)


@pytest.mark.parametrize('cls', [EventEvaluator, SDCMEventEvaluator, CopyOverlapEvaluator])
def test_partial_offset_waw_and_unknown_pointers_remain_conservative(cls):
    a, b, c = write(0, gm('first', 0)), write(1, gm('second', 64)), read(2, gm('unknown', 'runtime_pointer'))
    schedule(cls, [a, b, c])
    assert has(b, 0, PredecessorKind.WAW)
    assert has(c, 0, PredecessorKind.RAW) and has(c, 1, PredecessorKind.RAW)


def test_strided_holes_dtype_alias_empty_and_negative_stride():
    s = EventEvaluator();s._reset_runtime_state()
    a = bind(s, gm('a', 0, (2, 8), (64, 2)))
    b = bind(s, gm('b', 16, (2, 8), (64, 2)))
    assert not s._may_overlap_same_storage(a, b)
    c = bind(s, gm('c', 8, (2,), (4,), DType.FP32))
    assert s._may_overlap_same_storage(a, c)
    assert gm_spans(gm('empty', 0, (0,), (2,))) == ()
    assert gm_spans(gm('reverse', 6, (4,), (-2,))) == ((0, 8),)
    assert gm_spans(gm('bad_stride', 0, (2,), ('runtime_stride',))) is None


def test_copy_issue_overlap_for_disjoint_gm_writes():
    # Constant 10-us latency, one-us service: two disjoint COPYs can issue
    # together and finish at 10/11, whereas an actual alias waits to 20.
    def pair(second_offset):
        return [Event(i, TileOpCode.COPY, ResourceId(CoreUnit.AIV_MTE3,0,0),
                      writes=[gm('out', offset)]) for i, offset in enumerate([0, second_offset])]
    s = schedule(CopyOverlapEvaluator, pair(128))
    assert s._timings[1].start == 0 and s._timings[1].end == 11
    s = schedule(CopyOverlapEvaluator, pair(0))
    assert s._timings[1].start == 10 and s._timings[1].end == 20
