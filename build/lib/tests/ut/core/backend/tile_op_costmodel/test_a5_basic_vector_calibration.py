"""Regression for load/store and predicate omissions found by 950PR_9579 kernels."""
from unittest.mock import patch
import pytest
from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce, reset_tile_op_cache
from core.backend.vf_costmodel.vf_program import collect_vf_placeholders
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
import vfsimulator

@pytest.mark.parametrize('opcode,compute', [(TileOpCode.MAXS,'VMAXS'),(TileOpCode.MINS,'VMINS'),(TileOpCode.RELU,'RELU')])
@pytest.mark.parametrize('dtype', [DType.FP16,DType.FP32])
@pytest.mark.parametrize('geometry', ['full','tail','multi'])
def test_a5_count_submits_real_memory_flow(opcode, compute, dtype, geometry, tmp_path):
    lanes = 256 // dtype.size
    count = {'full':lanes,'tail':lanes+1,'multi':4*lanes}[geometry]
    arc = load_arc_config('950PR_9599')
    op = TileOpEntity('calibration',opcode,[TileEntity('src',dtype,MemLoc.UB,[1,count])],
        [TileEntity('dst',dtype,MemLoc.UB,[1,count],start_addr=8192)],
        TileOpContext(arc,1,False,False),attrs={'overload':'count','scalar':.5})
    reset_tile_op_cache()
    low = tile_op_dispatch_cce(op,TileOpType.ASCEND_C_API,version=1)
    assert len(low.cce_list)==1 and low.cce_list[0].vf_entity is not None
    placeholders=collect_vf_placeholders(low.cce_list[0].vf_entity)
    assert [p['source_op'] for p in placeholders]==['PLT_B16' if dtype is DType.FP16 else 'PLT_B32']
    programs=[]
    original=vfsimulator.predict_from_program
    def capture(program,**kwargs):
        programs.append(program)
        kwargs['out_dir']=str(tmp_path)
        return original(program,**kwargs)
    with patch.object(vfsimulator,'predict_from_program',capture):
        result=tile_op_dispatch(op,TileOpType.ASCEND_C_API,version=1)
    assert result.cycles>0 and len(programs)==1
    loop=programs[0].body[0]
    assert loop.count==(count+lanes-1)//lanes
    load,calc,store=loop.body
    assert [load.op,calc.op,store.op]==['VLDS',compute,'VSTS']
    assert calc.src[0]==load.dst[0]
    assert store.src[0]==calc.dst[0]
    assert load.src!=store.dst
    assert programs[0].config['tail_elements']==count%lanes


@pytest.mark.parametrize('dtype,source', [(DType.UINT8,'PSET_B8'),(DType.FP16,'PSET_B16'),(DType.FP32,'PSET_B32')])
def test_create_mask_is_pset_not_updating_plt(dtype, source):
    from core.backend.tile_op_costmodel.ascend_c_api.reg_api import lower_reg_create_mask
    from core.backend.vf_costmodel.entity import VfStorageKind, VfValueEntity
    mask=VfValueEntity('mask', VfStorageKind.REGISTER, 'bool')
    node=lower_reg_create_mask(mask,dtype,pattern='ALL')
    assert node.attrs['source_op']==source
    assert node.attrs['source_api']=='Reg::CreateMask'
    assert not node.src and len(node.dst)==1
    assert not node.attrs.get('updates_scalar',False)
