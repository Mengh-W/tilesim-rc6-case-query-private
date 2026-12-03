from core.frontend.adaptor.hivm.vf_lowering import _lower_hivm_vf_call
"""Public adaptor contracts and executable VF control/address semantics."""
from types import SimpleNamespace as NS
import pytest
from core.common.entity import DType, MemLoc
from core.frontend.adaptor.mir_utils import TensorRef, RangeRef, tensor_to_region
from core.backend.evaluation.evaluator import EventEvaluator
from core.frontend.adaptor.hivm.hivm_to_ir import build_mir_from_hivm
from core.frontend.ir.vf.vf_ir import VfLoopOp
from .test_hivm_sync_pipeline import _mk_backend_config
from .test_hivm_vf_contract import lower, DESCRIPTORS


@pytest.mark.parametrize('shape,dynamic,offset,size', [([RangeRef(4,8)],{},4,4), (['N'],{'N':4},0,4)])
def test_common_tensor_conversion_preserves_resolved_geometry(shape,dynamic,offset,size):
    region = tensor_to_region(TensorRef('x',shape,DType.FP16,MemLoc.UB),dynamic)
    assert 'hivm_local_view' not in region.attrs
    ev=EventEvaluator();ev._reset_runtime_state()
    bound=ev._bind_region(region,NS(id='task',index_env={},cv_group=0))
    assert bound.offsets==(offset,) and bound.sizes==(size,)


def source(body, bound=7):
    return f'''module {{
func.func @entry() attributes {{hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>}} {{
 %n = arith.constant {bound} : i32
 func.call @vf(%n) {{hivm.vector_function}} : (i32) -> ()
 return
}}
func.func @vf(%n: i32) attributes {{hivm.vector_function}} {{
{body}
 return
}}
}}'''


def public_segment(body,bound=7):
    module=build_mir_from_hivm(source(body,bound),None,_mk_backend_config())
    return next(op for op in module.funcs[0].body[0].body if op.op=='ts.vf').attrs['_vf_root']


LOOP='''%c0 = arith.constant 0 : i32
%c1 = arith.constant 1 : i32
scf.for %i = %c0 to %n step %c1 : i32 {
 %v = "hivm_regbaseintrins.intr.hivm.vbr"(%n) : (i32) -> vector<64xi32>
}'''


def test_public_call_binds_vf_loop_scalar_formal():
    segment=public_segment(LOOP)
    assert isinstance(segment.body[0],VfLoopOp) and segment.body[0].count==7


def test_unresolved_vf_loop_is_explicit_error():
    with pytest.raises(ValueError,match='Unresolved HiVM VF loop'):
        lower(LOOP)


def test_zero_trip_vf_has_no_placeholder_or_work():
    assert public_segment(LOOP,0).body==[]
    from core.backend.vf_costmodel.vf_program import vf_segment_to_entity,predict_vf_latency
    result=predict_vf_latency(vf_segment_to_entity(public_segment(LOOP,0)),None)
    assert result.latency==0 and result.cycles==0


def test_constant_if_executes_only_selected_branch():
    segment=public_segment('''%false = arith.constant false
scf.if %false {
 %unreachable = "hivm_regbaseintrins.intr.hivm.vbr"(%n) : (i32) -> vector<64xi32>
} else {
 %live = "hivm_regbaseintrins.intr.hivm.vbr"(%n) : (i32) -> vector<64xi32>
}''')
    assert len(segment.body)==1
    assert 'live' in segment.body[0].dst[0].name


def test_dynamic_if_is_not_flattened():
    with pytest.raises(ValueError,match='Unresolved HiVM VF branch'):
        lower('''scf.if %condition {
 %x = "hivm_regbaseintrins.intr.hivm.vbr"(%a) : (f32) -> vector<64xf32>
}''')


@pytest.mark.parametrize('op,value,expected',[('zext',257,1),('sext',255,-1),('zext',255,255)])
def test_llvm_integer_casts_preserve_address_bits(op,value,expected):
    p=lower(DESCRIPTORS+f'''
%x = llvm.mlir.constant({value} : i64) : i64
%small = llvm.trunc %x : i64 to i8
%big = llvm.{op} %small : i8 to i64
%castp = llvm.getelementptr %aligned[%big] : (!llvm.ptr<6>, i64) -> !llvm.ptr<6>, f32
%v = "hivm_regbaseintrins.intr.hivm.vldsx1.v64f32"(%castp, %z, %z, %z) : (!llvm.ptr<6>, i32, i32, i32) -> vector<64xf32>
''')
    assert p.values['%castp'].offsets==(expected,)


def test_known_empty_vf_has_no_memory_effects():
    from core.frontend.adaptor.mir_utils import OpNode
    from core.common.tile_op_enum import TileOpCode
    op=_lower_hivm_vf_call(OpNode(TileOpCode.VF_BEGIN,
        inputs=[TensorRef('ub',[16],DType.FP16,MemLoc.UB)],
        attrs={'_hivm_vf_call':{'source_op':'hivm.vector_function','callee':'empty',
                              'body_present':True,'_vf_instructions':[],'_vf_formals':['%arg']}}),{})
    assert op.attrs['_vf_root'].body==[] and op.effects==[]


@pytest.mark.parametrize('branch', [
    'cf.cond_br %false, ^then, ^else',
    'llvm.cond_br %false, ^then, ^else',
    'cf.cond_br %false, ^bb2(%n : i32), ^bb3',
])
def test_public_unrecovered_cfg_is_rejected_regardless_of_label(branch):
    with pytest.raises(ValueError, match='Unsupported HiVM VF control flow'):
        public_segment(f'''%false = arith.constant false
{branch}
^then:
 %x = "hivm_regbaseintrins.intr.hivm.vbr"(%n) : (i32) -> vector<64xi32>
 cf.br ^end
^else:
 %y = "hivm_regbaseintrins.intr.hivm.vbr"(%n) : (i32) -> vector<64xi32>
 cf.br ^end
^end:''')
