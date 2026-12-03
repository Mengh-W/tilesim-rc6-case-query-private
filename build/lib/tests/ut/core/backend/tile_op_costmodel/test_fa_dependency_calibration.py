"""Source semantics and independent 910B1 hardware regressions for FA APIs."""
import json
from dataclasses import replace
from pathlib import Path

import pytest

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst

BASELINE = json.loads((Path(__file__).parent / 'fa_calibration_baselines' /
                      'a2_910b1_cann9_fa_dependencies_v1.json').read_text())
LOAD_DATA_ROWS = [row for row in BASELINE['rows'] if row['kind'] == 'components']

@pytest.fixture(scope='module')
def arc():
    return load_arc_config('910B1')


def tensor(name, shape, mem=MemLoc.UB, dtype=DType.FP32):
    return TileEntity(name, dtype, mem, list(shape))


def flash(arc, m=8, k=1024, update=False, **attrs):
    inputs = [tensor('src', (m,k))]
    outputs = [tensor('dst',(m,k)),tensor('sum',(m,8)),tensor('max',(m,8))]
    if update:
        inputs += [tensor('in_sum',(m,8)),tensor('in_max',(m,8))]
        outputs += [tensor('expmax',(m,8))]
    return TileOpEntity('flash', TileOpCode.SOFTMAX_FLASH_V2, inputs, outputs,
                        TileOpContext(arc,1,True,False),
                        attrs={'is_update':update,'is_basic_block':m%8==0 and k%64==0,**attrs})


def predict(arc,row):
    case=row['case']
    if row['kind']=='softmax':
        op=flash(arc,case['m'],case['k'],case['update'],is_basic_block=case['basic'])
    elif row['kind']=='components':
        op=load_data_op(arc,row,barrier=True)
    else:
        op=TileOpEntity('cast',TileOpCode.CAST,[tensor('src',(row['count'],))],
            [tensor('dst',(row['count'],),dtype=DType.BF16 if case['bf16'] else DType.FP16)],
            TileOpContext(arc,1,True,False),attrs={'round_mode':'CAST_ROUND' if row['kind']=='cast_round' else 'CAST_RINT' if case['bf16'] else 'CAST_NONE'})
    result=tile_op_dispatch(op,TileOpType.ASCEND_C_API)
    if row['kind'] in ('cast','cast_round'):
        # The FA Cast harness has only a terminal observation fence, with an
        # empty-loop slope of 3 cycles. The complete-call calibration uses
        # leading/trailing fences and a 14-cycle empty control. Normalize the
        # observer (14-3), without inventing an internal API PIPE_V. The new
        # matched Cast ladder measures C=5, internal PIPE_V=16 at R=1.
        return result.cycles + 11
    return result.cycles


@pytest.mark.parametrize('kind',['softmax','cast','cast_round'])
def test_independent_npu_sweeps(arc,kind):
    rows=[r for r in BASELINE['rows'] if r['kind']==kind]
    errors=[abs(predict(arc,r)/r['measured_cycles']-1) for r in rows]
    assert rows
    assert max(errors)<0.15
    assert sum(errors)/len(errors)<0.10


def load_data_op(arc, row, *, barrier):
    dst = {'l12l0a': MemLoc.L0A, 'l12l0b': MemLoc.L0B}[row['case']['name']]
    return TileOpEntity('load', TileOpCode.LOAD_DATA,
        [tensor('src', (row['count']//2,), MemLoc.L1, DType.FP16)],
        [tensor('dst', (row['count']//2,), dst, DType.FP16)],
        TileOpContext(arc, 1, barrier, False), attrs={'repeat_time': row['count']//512})


@pytest.mark.parametrize('barrier', [False, True])
@pytest.mark.parametrize('row', LOAD_DATA_ROWS,
                         ids=lambda row: f"{row['case']['name']}_{row['count']}B")
def test_load_data_baseline_shapes_use_plain_copy_timing(arc, row, barrier):
    """Retain all historical transfer sizes without mixing timing contracts."""
    op = load_data_op(arc, row, barrier=barrier)
    actual = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
    expected = tile_op_dispatch(replace(op, opcode=TileOpCode.COPY, attrs={}), TileOpType.PLAIN)
    assert actual.cycles == pytest.approx(expected.cycles)
    assert actual.latency == pytest.approx(expected.latency)
    assert actual.unit_latency == pytest.approx(expected.unit_latency)
    assert actual.data_transfer == expected.data_transfer == {
        (MemLoc.L1, op.o_operand[0].buffer_type): row['count'],
    }
    assert sum(item.args.get('bytes', 0) for item in actual.cce_list) == row['count']


def test_update_uses_merged_max_before_scores_and_preserves_local_sum(arc):
    result=tile_op_dispatch(flash(arc,update=True),TileOpType.ASCEND_C_API)
    seq=result.cce_list
    assert all(i.inst is not VInst.VDIV for i in seq)
    merged=next(n for n,i in enumerate(seq) if i.args.get('writes')==['max'])
    shifted=next(n for n,i in enumerate(seq) if i.args.get('writes')==['shifted'])
    assert merged<shifted
    assert 'max' in seq[shifted].args['reads']
    last_add=next(i for i in reversed(seq) if i.inst is VInst.VADD)
    assert last_add.args['reads']==['scaled_sum','tile_sum_broadcast']
    assert result.metadata['normalizes_output'] is False


def test_flash_rejects_m1_and_unresolved_or_padded_shapes(arc):
    op=flash(arc)
    op.o_operand[1].shape=[8,1]
    with pytest.raises(NotImplementedError,match='M1'):
        tile_op_dispatch(op,TileOpType.ASCEND_C_API)
    with pytest.raises(TypeError,match='resolve to bool'):
        tile_op_dispatch(flash(arc,is_basic_block='False'),TileOpType.ASCEND_C_API)
    with pytest.raises(NotImplementedError,match='padded'):
        tile_op_dispatch(flash(arc,shape_info={'originalSrcK':1000}),TileOpType.ASCEND_C_API)


def test_load2d_plain_copy_timing_does_not_add_recorded_startup(arc):
    # Keep the observation in the CSV, but COPY timing does not add it.
    assert arc.cce_intrinsic('LOAD2D',DType.FP16,'startup').ready_cycles == 27
    assert load_arc_config('910B3').cce_intrinsic('LOAD2D',DType.FP16,'startup') is None
    op=TileOpEntity('load',TileOpCode.LOAD_DATA,[tensor('src',(256,),MemLoc.L1,DType.FP16)],
        [tensor('dst',(256,),MemLoc.L0A,DType.FP16)],TileOpContext(arc,1,True,False),attrs={'repeat_time':1})
    regular=tile_op_dispatch(op,TileOpType.ASCEND_C_API)
    op.attrs['if_transpose']=True
    transposed=tile_op_dispatch(op,TileOpType.ASCEND_C_API)
    assert regular.cycles==pytest.approx(transposed.cycles)
    op.opcode=TileOpCode.COPY
    assert regular.cycles==pytest.approx(tile_op_dispatch(op,TileOpType.PLAIN).cycles)
    assert regular.data_transfer=={(MemLoc.L1,MemLoc.L0A):512}


@pytest.mark.parametrize('dtype,expected',[(DType.FP16,VInst.VCONV_F322F16A),(DType.BF16,VInst.VCONV_F322BF16A)])
def test_fa_cast_uses_round_away_intrinsic(arc,dtype,expected):
    op=TileOpEntity('cast',TileOpCode.CAST,[tensor('src',(512,))],
        [tensor('dst',(512,),dtype=dtype)],TileOpContext(arc,1,True,False),attrs={'round_mode':'CAST_ROUND'})
    seq=tile_op_dispatch(op,TileOpType.ASCEND_C_API).cce_list
    assert any(i.inst is expected for i in seq)
