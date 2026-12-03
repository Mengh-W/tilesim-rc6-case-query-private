"""Public scalar semantics, independent scheduling and bounded hazard history."""
from types import SimpleNamespace
import pytest
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.evaluation.hivm_shared_state import _CrossTaskMemoryAudit
from core.backend.planning.subtask_graph import SubTask
from core.common.affine_expr import fold_affine_expr
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.core import MirOp, ForOp, WhileOp, IndexVar
from core.frontend.ir.mir.scalar import ScalarAssign, ScalarSnapshot, ScalarCarry, WhileControl
from core.frontend.ir.mir.effects import TensorRegion
from core.frontend.ir.mir.event_view import Event, PredecessorKind


def test_public_scalar_assign_carry_while_and_snapshot_without_hivm():
    body = [MirOp('ts.scalar_aiv', scalar_effect=ScalarAssign('x', 2)),
            ForOp(IndexVar('i'), 0, 3, scalar_carries=(ScalarCarry('acc','x','acc+i','total'),)),
            WhileOp(IndexVar('unused'),0,0, control=WhileControl(('total',),('n',),0,'n < 8',('n',),('a',),('a+1',),('result',))),
            MirOp('ts.scalar_aiv', scalar_effect=ScalarSnapshot('snapshot','data','result-7',2))]
    task=SubTask('plain','plain',(),{'data':[10,20,30]},'aiv',0,0,body)
    env={}
    evaluator=EventEvaluator()
    evaluator._reset_runtime_state()
    list(evaluator._iter_ops(body,task,env))
    assert env == {'x':2,'total':5,'result':8,'snapshot':(20,30)}


def test_while_rejects_malformed_arity_and_bounds():
    with pytest.raises(ValueError,match='arity'):
        WhileControl((0,),(),0,True,(),(),(),())
    with pytest.raises(ValueError):
        WhileOp(IndexVar('i'),0,0,control=WhileControl((),(),1,False,(),(),(),()))


def test_copy_overlap_has_no_sdcm_inheritance():
    from core.backend.evaluation.copy_overlap import CopyOverlapEvaluator
    from core.backend.evaluation.graph_scheduler import GraphEventEvaluator
    from core.backend.evaluation.l2_scheduler import SDCMEventEvaluator
    assert issubclass(CopyOverlapEvaluator,GraphEventEvaluator)
    assert not issubclass(CopyOverlapEvaluator,SDCMEventEvaluator)


def test_bounded_integer_cast_folding_proves_no_wrap():
    expr='((128*i + 2147483648) % 4294967296 - 2147483648)'
    assert fold_affine_expr(expr,bounds={'i':(0,511)}) == '(128) * i'
    assert '%' in fold_affine_expr(expr,bounds={'i':(0,2**32)})
    assert '%' in fold_affine_expr(expr)
    for i in (-1,0,511):
        assert eval(fold_affine_expr(expr,bounds={'i':(-1,511)})) == eval(expr)


def test_audit_gc_preserves_hazards_and_bounds_repeated_writes():
    audit=_CrossTaskMemoryAudit(EventEvaluator())
    region=TensorRegion('shared',(0,),(16,),MemLoc.GM,DType.FP16)
    for i in range(2000):
        event=Event(i,TileOpCode.COPY,subtask_id='a',writes=[region])
        if i: event.add_predecessor(i-1,PredecessorKind.WAW,'same writer')
        audit.check(event)
        audit.prune({i})
        assert len(audit.clocks)==len(audit.stamps)==1
    # A live predecessor carries the full completion proof after reclamation.
    read=Event(2000,TileOpCode.COPY,subtask_id='b',reads=[region])
    read.add_predecessor(1999,PredecessorKind.SYNC,'completion')
    audit.check(read)
    audit.prune(set())
    # Hazard stamps outlive clocks and still reject unsynchronized overwrites.
    bad=Event(2001,TileOpCode.COPY,subtask_id='c',writes=[region])
    with pytest.raises(RuntimeError,match='completion synchronization'):
        audit.check(bad)


def test_cooperative_audit_collects_live_roots_over_long_loop(monkeypatch):
    from tests.ut.core.backend.evaluation.test_hivm_shared_state import text,run
    original = _CrossTaskMemoryAudit.__init__
    def initialize(self, evaluator):
        original(self, evaluator)
        self.shared_storages = None
    monkeypatch.setattr(_CrossTaskMemoryAudit, '__init__', initialize)
    evaluator,result=run(text().replace('constant 3 : index','constant 40 : index'))
    stats=evaluator._fast_mode_metadata['hivm_shared_state']
    assert evaluator._fast_mode_metadata['memory_audit']['prune_count'] > 2
    assert evaluator._fast_mode_metadata['memory_audit']['retained_clocks'] < 300
    assert sorted(stats['final_cells'].values()) == [40,40]
