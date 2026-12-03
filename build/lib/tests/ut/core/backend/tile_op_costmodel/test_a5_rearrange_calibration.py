"""CANN 9.1 dav_3510 compiler evidence for Brcb/GatherMask/Extract/Sort32."""
from unittest.mock import patch
import pytest
from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce, reset_tile_op_cache
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import predict_cce_cycles
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType


def make(api, dtype=DType.FP32, repeat=3, **attrs):
    def t(name, dt=dtype):return TileEntity(name, dt, MemLoc.UB, [2048])
    inputs=[t('input')];outputs=[t('output')]
    if api is TileOpCode.SORT32:inputs.append(t('indices',DType.INT32))
    if api is TileOpCode.EXTRACT:outputs.append(t('indices',DType.INT32))
    return TileOpEntity('calibration',api,inputs,outputs,
        TileOpContext(load_arc_config('950PR_9599'),1,False,False),
        attrs={'repeat_time':repeat,'src1_pattern':1,'mask':63,'reduce_mode':False,**attrs})


def lower(op):
    reset_tile_op_cache()
    result=tile_op_dispatch_cce(op,TileOpType.ASCEND_C_API,version=1)
    return result,next((x.vf_entity for x in result.cce_list if x.vf_entity is not None),None)


def leaves(nodes):
    for n in nodes:
        if hasattr(n,'body'):yield from leaves(n.body)
        else:yield n


@pytest.mark.parametrize('dtype',[DType.FP16,DType.FP32])
def test_brcb_preserves_eight_scalar_expansion_and_store_geometry(dtype):
    _,s=lower(make(TileOpCode.BRCB,dtype,dst_block_stride=0,dst_repeat_stride=16))
    seq=list(leaves(s.body));assert [n.attrs['source_op'] for n in seq]==[f'PSET_B{dtype.size*8}',f'VLDS_DIST_E2B_B{dtype.size*8}','VSSTB']
    assert s.body[1].count==3
    load,store=seq[1:];assert load.dst[0]==store.src[0]
    assert s.values[load.src[0]].offsets==('Brcb_repeat * 8',)
    assert s.values[store.dst[0]].offsets==(f'Brcb_repeat * {16*32//dtype.size}',)
    assert store.attrs['dst_block_stride']==1
    assert all(n.name=='VPLACEHOLDER' for n in seq)


@pytest.mark.parametrize('reduce',[False,True])
@pytest.mark.parametrize('pattern',[1,7])
@pytest.mark.parametrize('dtype',[DType.FP16,DType.FP32])
def test_gather_uses_real_block_load_store_and_ar_state(dtype,pattern,reduce):
    result,s=lower(make(TileOpCode.GATHER_MASK,dtype,src1_pattern=pattern,reduce_mode=reduce))
    seq=list(leaves(s.body));ops=[n.attrs['source_op'] for n in seq]
    assert 'VSLDB' in ops and 'VLDS' not in ops
    assert 'BuildSolidPatternMask' not in ops
    assert ('SPRCLR' in ops)==(pattern!=7 or reduce)
    assert ('PAND' in ops)==(pattern!=7)
    assert ('VSQZ' in ops)==(pattern!=7 or reduce)
    assert ops[-1]==('VSTAR' if pattern!=7 or reduce else 'VSTAS')
    assert ('VSTUR' in ops)==(pattern!=7 or reduce)
    if pattern!=7:
        assert result.cce_list[0].vf_entity is None # Public SetVectorMask is outside VF.
        assert f'MOVP_B{dtype.size*8}' in ops
    if pattern!=7 or reduce:
        clear=next(x for x in seq if x.attrs['source_op']=='SPRCLR')
        squeeze=next(x for x in seq if x.attrs['source_op']=='VSQZ')
        store=next(x for x in seq if x.attrs['source_op']=='VSTUR')
        ar=clear.dst[0];assert ar in squeeze.src and ar in squeeze.dst and ar in store.src
        assert squeeze.attrs['gather_mode']=='STORE_REG'


@pytest.mark.parametrize('dtype',[DType.FP16,DType.FP32])
def test_extract_tail_cse_bitwidth_and_distinct_outputs(dtype):
    _,s=lower(make(TileOpCode.EXTRACT,dtype))
    seq=list(leaves(s.body));loads=[x for x in seq if x.name=='VLDS']
    assert len(loads)==1 # Two equal source loads are CSE'd by bisheng.
    load=loads[0];assert s.values[load.src[0]].dtype=='fp32'
    assert s.values[load.src[0]].offsets==(128,)
    deint=next(x for x in seq if x.attrs.get('source_api')=='Reg::DeInterleave')
    assert deint.src==[load.dst[0],load.dst[0]]
    pair=s.body[2 if dtype is DType.FP16 else 1]
    assert s.values[pair.body[0].src[0]].offsets==('ExtractVf_pairs * 128',)
    if dtype is DType.FP16:
        sq=[x for x in seq if x.attrs.get('source_api')=='Reg::Squeeze']
        assert len(sq)==2 and all(x.attrs['gather_mode']=='NO_STORE_REG' for x in sq)
        assert 'PSET_B16_Q' in [x.attrs.get('source_op') for x in seq]


@pytest.mark.parametrize('api',[TileOpCode.BRCB,TileOpCode.GATHER_MASK,TileOpCode.EXTRACT])
def test_unavailable_timing_fails_before_any_vfsim_fallback(api):
    op=make(api)
    with patch('vfsimulator.predict_from_program',side_effect=AssertionError('unvalidated VFSim fallback')):
        with pytest.raises(NotImplementedError,match='A5'):
            tile_op_dispatch(op,TileOpType.ASCEND_C_API,version=1)


def test_parent_cce_evaluation_prices_vf_external_sort_without_vfsim():
    op=make(TileOpCode.SORT32);result,_=lower(op)
    assert result.cce_list[0].vf_entity is None
    with patch('vfsimulator.predict_from_program', side_effect=AssertionError('sort is outside VF')):
        assert predict_cce_cycles(op.context.arc_config,result.cce_list).cycles == 35 + 3 * 16


@pytest.mark.parametrize('api',[TileOpCode.BRCB,TileOpCode.GATHER_MASK,TileOpCode.EXTRACT])
def test_zero_repeat_does_not_hide_unmodeled_control_boundary(api):
    # These repeat APIs still contain VF mask/AR setup or finalization.
    # Zero data iterations alone do not prove a zero-cost complete API.
    op=make(api,repeat=0)
    # The common structural helper drops zero data repeats. The evaluator
    # must still avoid claiming a measured zero-cost full API boundary.
    lower(op)
    with pytest.raises(NotImplementedError):
        tile_op_dispatch(op,TileOpType.ASCEND_C_API,version=1)
