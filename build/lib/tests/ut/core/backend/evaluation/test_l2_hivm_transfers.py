"""HiVM-specific GM transfers must participate in the shared cache history."""
import pytest
from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, EvalConfig, resolve_backend
from core.common.entity import CoreUnit, DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.event_view import Event, ResourceId
from core.frontend.ir.mir.effects import TensorRegion
from core.backend.evaluation.l2_evaluation import OnlineSDCMDurationProvider
from core.backend.evaluation.l2_scheduler import SDCMEventEvaluator


def scheduler():
    backend=resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579), eval_config=EvalConfig(l2_cache={'model':'sdcm'})))
    s=SDCMEventEvaluator(duration_provider=OnlineSDCMDurationProvider(backend))
    s._reset_runtime_state()
    return s


def prepare(s,event):
    s._add_predecessors(event);s._schedule_event(event);s._record_event(event)


def test_plain_fixpipe_write_allocates_before_dependent_gm_read():
    s=scheduler()
    cube=TensorRegion('acc',(0,0),(16,16),MemLoc.L0C,DType.FP32)
    gm=TensorRegion('output',(0,0),(16,16),MemLoc.GM,DType.FP16)
    ub=TensorRegion('local',(0,0),(16,16),MemLoc.UB,DType.FP16)
    write=Event(0,TileOpCode.FIXPIPE,ResourceId(CoreUnit.AIC_FIXPIPE,0),reads=[cube],writes=[gm])
    read=Event(1,TileOpCode.COPY,ResourceId(CoreUnit.AIV_MTE2,0,0),reads=[gm],writes=[ub])
    prepare(s,write);prepare(s,read);s._finish_event_preparation()
    stats=s.duration_provider.history.result.statistics
    assert stats.write_access_bytes==512
    assert stats.read_access_bytes==stats.read_hit_bytes==512
    assert read.attrs['_l2_probabilities']==(1.0,)
    assert s._timings[1].start==s._timings[0].end>0


@pytest.mark.parametrize('shape',[(0,128),(128,0)])
def test_empty_copy_has_no_cache_access_or_duration(shape):
    s=scheduler()
    gm=TensorRegion('input',(0,0),shape,MemLoc.GM,DType.FP16)
    ub=TensorRegion('local',(0,0),shape,MemLoc.UB,DType.FP16)
    event=Event(0,TileOpCode.COPY,ResourceId(CoreUnit.AIV_MTE2,0,0),reads=[gm],writes=[ub])
    prepare(s,event);s._finish_event_preparation()
    assert s._timings[0].duration==0
    assert not s.duration_provider.transfers
    assert s.duration_provider.history.result.statistics.read_access_bytes==0
