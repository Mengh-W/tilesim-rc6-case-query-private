"""Regression cases backed by CANN 9.1 compiled ReduceSumCounterMode IR."""
import pytest
from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce, reset_tile_op_cache
from core.backend.vf_costmodel.entity import VfLoopEntity
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType


def op(dtype, count, workspace=False):
    inputs=[TileEntity("src", dtype, MemLoc.UB, [count])]
    if workspace: inputs.append(TileEntity("workspace", dtype, MemLoc.UB, [32]))
    return TileOpEntity("sum",TileOpCode.REDUCE_SUM,inputs,[TileEntity("dst",dtype,MemLoc.UB,[1])],
                        TileOpContext(load_arc_config("950PR_9599"),1,False,False),
                        attrs={"overload":"count","count":count})


@pytest.mark.parametrize("dtype",[DType.FP16,DType.FP32])
@pytest.mark.parametrize("scope",[2,3,4])
def test_small_sum_uses_register_add_tree_and_no_workspace(dtype,scope):
    width=256//dtype.size
    segment=tile_op_dispatch_cce(op(dtype,(scope-1)*width+1),TileOpType.ASCEND_C_API,version=1).cce_list[0].vf_entity
    assert segment.attrs["shape_scope"] == scope
    assert all(not isinstance(node,VfLoopEntity) for node in segment.body)
    loads=[node for node in segment.body if node.name == "VLDS"]
    adds=[node for node in segment.body if node.name == "VADD"]
    assert len(loads)==scope
    assert [segment.values[node.src[0]].offsets for node in loads]==[(i*width,) for i in range(scope)]
    assert len(adds)==scope-1
    merges=[node for node in segment.body if node.attrs.get("source_op")=="VMOV"]
    assert len(merges)==1
    assert merges[0].src[1] in [node.dst[0] for node in adds]
    assert segment.body[-2].name=="VCADD"
    assert segment.body[-1].name=="VSTS"
    assert segment.body[-1].src[-1] == segment.body[2].dst[0]
    assert segment.body[2].attrs["mask_pattern"]=="VL1"
    assert segment.body[-2].src[0] == (merges[0].dst[0] if scope<4 else adds[-1].dst[0])


@pytest.mark.parametrize("count",[64,65,129,256,257])
def test_sum_reaches_real_vfsim_without_non_scalar_metadata_failure(count):
    reset_tile_op_cache()
    result=tile_op_dispatch(op(DType.FP32,count,workspace=True),TileOpType.ASCEND_C_API,version=1)
    assert result.cycles>0


@pytest.mark.parametrize("dtype",[DType.FP16,DType.FP32])
def test_reduce_max_submits_unmasked_vbr_to_real_simulator(dtype):
    request=op(dtype,256//dtype.size)
    request.opcode=TileOpCode.REDUCE_MAX
    reset_tile_op_cache()
    lowered=tile_op_dispatch_cce(request,TileOpType.ASCEND_C_API,version=1)
    assert lowered.cce_list[0].vf_entity.body[1].name=="VBR"
    result=tile_op_dispatch(request,TileOpType.ASCEND_C_API,version=1)
    assert result.cycles>0
