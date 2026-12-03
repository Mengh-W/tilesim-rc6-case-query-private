"""Physical address oracles independent of tensor/view SSA names."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, resolve_backend
from core.common.entity import CoreUnit, DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.hivm.hivm_to_ir import HIVMToIrBuilder
from core.frontend.adaptor.hivm import gm_address
from core.frontend.adaptor.mir_utils import tensor_to_region, _value_from_obj
from core.frontend.ir.mir.effects import TensorRegion
from core.frontend.ir.mir.event_view import Event, ResourceId
from core.backend.evaluation.l2_access import extract_l2_transfers, UnsupportedL2Access
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning.subtask_graph import SubTask
from tests.ut.core.backend.evaluation.test_l2_hivm_transfers import scheduler, prepare

GM='#hivm.address_space<gm>'

def builder():
    backend=resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579)))
    b=HIVMToIrBuilder('',SimpleNamespace(),backend)
    b.current_func_name='kernel_mix_aiv'
    b._gm_parameter_names={'%arg0','%arg1','%unknown'}
    b.tensor_registry['%arg0']=b._parse_memref_to_tensor(f'memref<?xf16, {GM}>','%arg0')
    return b


def view(b,name,offset,shape=(16,),strides=(1,),src='%arg0'):
    b._handle_memref_reinterpret_cast(name, f'memref.reinterpret_cast {src} to offset: [{offset}], sizes: [{", ".join(map(str,shape))}], strides: [{", ".join(map(str,strides))}] : memref<?xf16, {GM}> to memref<{"x".join(map(str,shape))}xf16, {GM}>')
    return b.tensor_registry[name]


def transfer(tensor, env=None):
    evaluator=EventEvaluator();evaluator._reset_runtime_state()
    task=SubTask('test','test',(),{},'aiv',0,0,[])
    task.task_attrs['hivm_strict_semantics']=True
    r=evaluator._bind_region(tensor_to_region(tensor),task,env or {})
    event=Event(0,TileOpCode.COPY,ResourceId(CoreUnit.AIV_MTE2,0,0),reads=[r])
    import math
    return extract_l2_transfers(event,{'transfer_instructions':[{'instruction':'plain_copy','src_mem':'GM','dst_mem':'UB','bytes':math.prod(r.sizes)*2}]})[0]


def test_gelu_disjoint_blocks_are_not_reuse_and_true_alias_still_hits():
    b=builder();s=scheduler();expected=[]
    for i,offset in enumerate([x*16384 for x in range(0,640,56)]+[0]):
        t=view(b,f'%v{i}',offset,(16384,))
        expected.append((offset*2,(offset+16384)*2))
        r=tensor_to_region(t)
        event=Event(i,TileOpCode.COPY,ResourceId(CoreUnit.AIV_MTE2,0,0),reads=[r],writes=[TensorRegion('ub',(0,),(16384,),MemLoc.UB,DType.FP16)])
        prepare(s,event)
    s._finish_event_preparation()
    stats=s.duration_provider.history.result.statistics
    assert stats.read_access_bytes==13*32768
    assert (stats.read_access_bytes-stats.read_hit_bytes)==12*32768
    assert stats.read_hit_bytes==32768
    assert [s.duration_provider.transfers[i][0].spans[0] for i in range(13)]==expected


def test_reinterpret_uses_underlying_pointer_not_previous_offset():
    b=builder();view(b,'%first',9,(4,4),(16,2))
    t=view(b,'%second',0,(2,2),(4,2),src='%first')
    assert transfer(t).spans==((0,2),(4,6),(8,10),(12,14))
    assert transfer(t).storage==('hivm_gm','kernel:%arg0')


def test_subview_composes_offset_and_stride():
    b=builder();view(b,'%first',9,(4,4),(16,2))
    b._handle_memref_subview('%second',f'memref.subview %first[1, 1] [2, 2] [2, 2] : memref<4x4xf16, {GM}> to memref<2x2xf16, {GM}>')
    assert transfer(b.tensor_registry['%second']).spans==((54,56),(62,64),(118,120),(126,128))


def test_cast_call_alias_and_value_fallback_keep_descriptor():
    b=builder();t=view(b,'%first',100)
    b._handle_memref_cast('%cast',f'memref.cast %first : memref<16xf16, {GM}> to memref<?xf16, {GM}>')
    b._alias_ssa_value('%result','%cast')
    assert transfer(b.tensor_registry['%result']).spans==((200,232),)
    r=EventEvaluator()._region_from_value(_value_from_obj(b.tensor_registry['%result'],{}))
    assert r.attrs==tensor_to_region(t).attrs


def test_expand_and_collapse_preserve_nonzero_base_and_pitch():
    b=builder();view(b,'%first',11,(2,12),(20,1))
    b._handle_memref_reshape('%expanded',f'memref.expand_shape %first [[0], [1, 2]] : memref<2x12xf16, {GM}> into memref<2x3x4xf16, {GM}>')
    b._handle_memref_reshape('%collapsed',f'memref.collapse_shape %expanded [[0], [1, 2]] : memref<2x3x4xf16, {GM}> into memref<2x12xf16, {GM}>')
    assert transfer(b.tensor_registry['%expanded']).spans==((22,46),(62,86))
    assert transfer(b.tensor_registry['%collapsed']).spans==((22,46),(62,86))


@pytest.mark.parametrize('iteration',[0,1,11])
def test_dynamic_address_is_bound_per_event(iteration):
    b=builder();b.scalar_expr_registry['%offset']='i * 917504'
    assert transfer(view(b,'%v','%offset',(16384,)),{'i':iteration}).spans==((iteration*1835008,iteration*1835008+32768),)


def test_allocation_distinguishes_parameters_but_mix_functions_share():
    b=builder();a=transfer(view(b,'%a',0))
    b.tensor_registry['%arg1']=b._parse_memref_to_tensor(f'memref<?xf16, {GM}>','%arg1')
    c=transfer(view(b,'%c',0,src='%arg1'))
    assert a.storage!=c.storage
    b.current_func_name='kernel_mix_aic'
    b.tensor_registry['%arg0']=b._parse_memref_to_tensor(f'memref<?xf16, {GM}>','%arg0')
    assert transfer(view(b,'%aic',0)).storage==a.storage
    b.current_func_name='other_kernel'
    b.tensor_registry['%arg0']=b._parse_memref_to_tensor(f'memref<?xf16, {GM}>','%arg0')
    assert transfer(view(b,'%other',0)).storage!=a.storage


@pytest.mark.parametrize('condition',[False,True])
def test_runtime_selected_allocation_and_offset(condition):
    b=builder();a=view(b,'%a',4)
    b.tensor_registry['%arg1']=b._parse_memref_to_tensor(f'memref<?xf16, {GM}>','%arg1')
    c=view(b,'%c',64,src='%arg1')
    t=replace(a,name='%selection',physical_address=gm_address.select('condition',a,c))
    result=transfer(t,{'condition':condition})
    assert result.spans==(((8,40) if condition else (128,160)),)
    assert result.storage==('hivm_gm','kernel:%arg0' if condition else 'kernel:%arg1')


def test_unknown_dynamic_descriptor_and_negative_address_fail_closed():
    b=builder();root=b._parse_memref_to_tensor(f'memref<16xf16, strided<[?], offset: ?>, {GM}>','%unknown')
    with pytest.raises(UnsupportedL2Access,match='missing runtime'):
        transfer(root)
    with pytest.raises(UnsupportedL2Access,match='GM byte offset'):
        transfer(view(b,'%negative',-1))
    with pytest.raises(UnsupportedL2Access,match='GM byte offset'):
        transfer(view(b,'%unbound','%unknown_offset'))


def test_reinterpret_supplies_unknown_source_layout():
    b=builder();b.tensor_registry['%arg0']=b._parse_memref_to_tensor(f'memref<?xf16, strided<[?], offset: ?>, {GM}>','%arg0')
    assert transfer(view(b,'%view',4)).spans==((8,40),)


def test_unrecognized_gm_value_is_not_assumed_to_be_a_new_allocation():
    b=builder()
    t=b._parse_memref_to_tensor(f'memref<16xf16, {GM}>','%unsupported_view')
    with pytest.raises(UnsupportedL2Access,match='unknown GM allocation producer'):
        transfer(t)


def test_canonical_partitions_reuse_geometry_without_dropping_dynamic_accesses(monkeypatch):
    from core.backend.evaluation import l2_access
    b=builder();a=transfer(view(b,'%a',0));c=transfer(view(b,'%c',16))
    monkeypatch.setattr(l2_access,'MAX_CANONICAL_BLOCKS',2)
    transfers=[replace(a,key=(i,0)) for i in range(10)]+[replace(c,key=(10,0))]
    groups=l2_access.canonical_groups(transfers,1024)
    assert len(groups)==11
    assert groups[0].accesses is groups[9].accesses
    assert groups[10].accesses!=groups[0].accesses


def test_runtime_alias_base_offset_survives_reinterpret_reset():
    b=builder();b.param.gm_allocations={'arg0':{'allocation':'shared_runtime_buffer','byte_offset':1024}}
    b.tensor_registry['%arg0']=b._parse_memref_to_tensor(f'memref<?xf16, {GM}>','%arg0')
    view(b,'%first',9)
    t=view(b,'%second',1,src='%first')
    a=transfer(t)
    assert a.storage==('hivm_gm','shared_runtime_buffer')
    assert a.spans==((1026,1058),)


def test_gm_to_ub_metadata_snapshot_controls_subsequent_loop():
    from .test_hivm_scalar_state import stream
    evaluator, task=stream('''
%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
%c2 = arith.constant 2 : index
%ub = hivm.hir.pointer_cast(%c0) : memref<2xi32, #hivm.address_space<ub>>
scf.for %i = %c0 to %c2 step %c1 {
 %off = arith.muli %i, %c2 : index
 %view = memref.reinterpret_cast %arg0 to offset: [%off], sizes: [2], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<2xi32, #hivm.address_space<gm>>
 hivm.hir.load ins(%view : memref<2xi32, #hivm.address_space<gm>>) outs(%ub : memref<2xi32, #hivm.address_space<ub>>)
 %value = memref.load %ub[%c1] : memref<2xi32, #hivm.address_space<ub>>
 scf.for %j = %c0 to %value step %c1 {
  %marker = arith.addi %j, %c1 : index
 }
}
''',{'arg0':[4,7,6,9]})
    evaluator._reset_runtime_state()
    ops=[op for op, env in evaluator._iter_ops(task.body,task)]
    assert sum(op.attrs.get('raw_inst_name')=='arith.addi' for op in ops)==16
    assert sum(op.op=='ts.copy' for op in ops)==2


def test_metadata_snapshot_rejects_out_of_bounds_instead_of_python_short_slice():
    from core.frontend.ir.mir.core import MirOp
    from core.backend.planning.symbols import SymbolEnv
    e=EventEvaluator(symbols=SymbolEnv({'hivm_data_arg0':[1,2]}));e._reset_runtime_state()
    task=SubTask('test','test',(),{},'aiv',0,0,[])
    from core.frontend.ir.mir.scalar import ScalarSnapshot
    op=MirOp(op='ts.copy',scalar_effect=ScalarSnapshot('snapshot','hivm_data_arg0',1,2))
    with pytest.raises(ValueError,match='Invalid/missing scalar snapshot input'):
        list(e._iter_ops([op],task))


def test_hivm_event_must_not_fall_back_to_legacy_zero_offset_geometry():
    r=TensorRegion('missing',(0,),(16,),MemLoc.GM,DType.FP16)
    event=Event(0,TileOpCode.COPY,ResourceId(CoreUnit.AIV_MTE2,0,0),reads=[r],attrs={'hivm_gm_address_required':True})
    with pytest.raises(UnsupportedL2Access,match='missing its explicit physical descriptor'):
        extract_l2_transfers(event,{'transfer_instructions':[{'instruction':'plain_copy','src_mem':'GM','dst_mem':'UB','bytes':32}]})


def test_parsed_if_yield_selects_physical_offset_each_iteration():
    from .test_hivm_scalar_state import stream
    e,task=stream('''
%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
%c2 = arith.constant 2 : index
%ub = hivm.hir.pointer_cast(%c0) : memref<16xi32, #hivm.address_space<ub>>
%a = memref.reinterpret_cast %arg0 to offset: [4], sizes: [16], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<16xi32, #hivm.address_space<gm>>
%b = memref.reinterpret_cast %arg0 to offset: [64], sizes: [16], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<16xi32, #hivm.address_space<gm>>
scf.for %i = %c0 to %c2 step %c1 {
 %condition = arith.cmpi eq, %i, %c0 : index
 %selected = scf.if %condition -> (memref<16xi32, #hivm.address_space<gm>>) {
  scf.yield %a : memref<16xi32, #hivm.address_space<gm>>
 } else {
  scf.yield %b : memref<16xi32, #hivm.address_space<gm>>
 }
 hivm.hir.load ins(%selected : memref<16xi32, #hivm.address_space<gm>>) outs(%ub : memref<16xi32, #hivm.address_space<ub>>)
}
''')
    e._reset_runtime_state();offsets=[]
    for op,env in e._iter_ops(task.body,task):
        if op.op=='ts.copy':
            region=next(effect.region for effect in op.effects if effect.reads)
            offsets.append(e._bind_region(region,task,env).attrs['gm_byte_offset'])
    assert offsets==[16,256]


def test_unresolved_layout_alias_is_not_assumed_row_major():
    b=builder()
    root=b._parse_memref_to_tensor(f'memref<16xf16, #unknown_layout, {GM}>','%arg0')
    with pytest.raises(UnsupportedL2Access,match='unsupported root layout'):
        transfer(root)


def test_local_metadata_view_proof_is_per_tensor_not_reused_ssa_name():
    from core.frontend.adaptor.mir_utils import TensorRef
    b=builder();b.tensor_registry['%ub']=TensorRef('%ub',[16],DType.INT32,MemLoc.UB)
    b._handle_memref_subview('%same', 'memref.subview %ub[0] [8] [1] : memref<16xi32, #hivm.address_space<ub>> to memref<8xi32, #hivm.address_space<ub>>')
    first=b.tensor_registry['%same']
    b._handle_memref_subview('%same', 'memref.subview %ub[4] [8] [1] : memref<16xi32, #hivm.address_space<ub>> to memref<8xi32, #hivm.address_space<ub>>')
    assert first.metadata_zero_based_view
    assert not b.tensor_registry['%same'].metadata_zero_based_view


def test_metadata_input_indices_are_relative_to_parameter_not_allocation_alias():
    from core.frontend.adaptor.mir_utils import TensorRef
    from core.common.static_expr import eval_static_expr
    b=builder();b.param.gm_allocations={'arg0':{'allocation':'shared','byte_offset':1024}}
    b.tensor_data={'%arg0':[7,9]}
    b.tensor_registry['%arg0']=b._parse_memref_to_tensor(f'memref<2xi32, {GM}>','%arg0')
    b.tensor_registry['%ub']=TensorRef('%ub',[2],DType.INT32,MemLoc.UB)
    node=b._parse_hivm_instruction(f'hivm.hir.load ins(%arg0 : memref<2xi32, {GM}>) outs(%ub : memref<2xi32, #hivm.address_space<ub>>)')
    assert eval_static_expr(node.attrs['hivm_metadata_copy']['start'],{})==0


def test_overlapping_geometries_share_atoms_without_changing_sdcm_results(monkeypatch):
    from core.backend.evaluation import l2_access
    from core.backend.evaluation.l2_sdcm import AccessGroup, CacheAccess, OnlineSDCM
    b=builder()
    transfers=[replace(transfer(view(b,'%a',0)),key=(0,0)),
               replace(transfer(view(b,'%b',8)),key=(1,0)),
               replace(transfer(view(b,'%c',0,(24,))),key=(2,0))]
    monkeypatch.setattr(l2_access,'MAX_CANONICAL_BLOCKS',3)
    groups=l2_access.canonical_groups(transfers,1024)
    assert [len(g.accesses) for g in groups]==[2,2,3]
    assert groups[0].accesses[1] is groups[1].accesses[0]
    materialized=[AccessGroup(g.key,g.kind,tuple(CacheAccess(a.key,a.size) for a in g.accesses)) for g in groups]
    left=OnlineSDCM(groups,1024,24);right=OnlineSDCM(materialized,1024,24)
    for g in groups:
        assert left.visit(g)==right.visit(right.groups[g.key])
    assert left.result.statistics==right.result.statistics


def test_atom_interning_still_bounds_distinct_partition_reference_storage(monkeypatch):
    from core.backend.evaluation import l2_access
    b=builder()
    transfers=[replace(transfer(view(b,'%a',0)),key=(0,0)),
               replace(transfer(view(b,'%b',8)),key=(1,0)),
               replace(transfer(view(b,'%c',0,(24,))),key=(2,0))]
    monkeypatch.setattr(l2_access,'MAX_CANONICAL_REFERENCES',6)
    with pytest.raises(UnsupportedL2Access,match='reference storage exceeds budget'):
        l2_access.canonical_groups(transfers,1024)


def test_off_profile_signature_freezes_resolved_runtime_metadata():
    from core.backend.evaluation.subtask_profiles import _signature_value
    from types import SimpleNamespace
    data = [1, {"indices": [2, 3], "literal": "unbound_symbol"}]
    calls = []
    def resolve(value, subtask, env):
        calls.append(value)
        return data
    evaluator = SimpleNamespace(_eval_region_dim=resolve)
    first = _signature_value(evaluator, "hivm_data_arg4", None, {})
    cache = {first: "profile"}
    assert cache[first] == "profile"
    assert calls == ["hivm_data_arg4"]
    data[1]["indices"][0] = 9
    second = _signature_value(evaluator, "hivm_data_arg4", None, {})
    assert first != second
    assert first == (1, (("indices", (2, 3)), ("literal", "unbound_symbol")))
