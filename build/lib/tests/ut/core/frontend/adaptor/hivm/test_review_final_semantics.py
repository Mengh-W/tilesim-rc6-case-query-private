"""Final review: ABI pointer identity and integer execution semantics."""
from types import SimpleNamespace
import pytest
from core.common.entity import DType, MemLoc
from core.common.static_expr import eval_static_expr
from core.frontend.adaptor.hivm.scalar_cast import integer_operation_expr
from core.frontend.adaptor.hivm.hivm_parser import parse_arith_operation
from core.frontend.adaptor.hivm.hivm_to_ir import build_mir_from_hivm
from core.frontend.adaptor.mir_utils import TensorRef
from core.frontend.adaptor.hivm import gm_address
from core.frontend.ir.mir.core import MirOp
from core.frontend.ir.mir.effects import Effect, TensorRegion
from core.frontend.ir.mir.verifier import _verify_mem_loc_policy, VerifyContext, VerificationError
from tests.ut.core.frontend.adaptor.hivm.test_hivm_shape_semantics import builder


@pytest.mark.parametrize('op,a,b,expected',[
 ('cmpi ult,',-1,0,False), ('cmpi slt,',-1,0,True), ('cmpi eq,',-1,4294967295,True),
 ('shrui',-1,1,2147483647), ('shrsi',-1,1,-1),
 ('divui',-1,2,2147483647), ('remui',-1,2,1), ('minui',-1,1,1), ('maxui',-1,1,4294967295),
 ('divsi',-3,2,-1), ('divsi',3,-2,-1), ('divsi',-3,-2,1),
 ('remsi',-3,2,-1), ('remsi',3,-2,1), ('remsi',-3,-2,-1),
 ('ceildivsi',-3,2,-1), ('ceildivsi',3,-2,-1), ('ceildivsi',-3,-2,2),
 ('addi',2147483647,1,-2147483648), ('shli',1,31,-2147483648),
])
def test_constant_and_dynamic_integer_evaluation_agree(op,a,b,expected):
    line=f'%r = arith.{op} %a, %b : i32'
    info=parse_arith_operation(line)
    build=builder()
    build.scalar_expr_registry.update({'%a':'input_a','%b':'input_b'})
    expression=build._canonical_scalar_expr(info)
    assert eval_static_expr(expression,{'input_a':a,'input_b':b}) == expected
    build.var_registry.update({'%a':a,'%b':b})
    build._try_eval_arith_op(info)
    assert build.var_registry['%r'] == expected


@pytest.mark.parametrize('op,a,b',[('divui',1,0),('divsi',-2147483648,-1),('shrui',1,32),('shli',1,-1)])
def test_invalid_integer_execution_does_not_fabricate_a_value(op,a,b):
    expression=integer_operation_expr('arith.'+op,[str(a),str(b)],f'%r = arith.{op} %a, %b : i32')
    with pytest.raises(ZeroDivisionError):eval_static_expr(expression)


def test_dynamic_layout_retains_external_allocation_through_reinterpret():
    b=builder(); b.current_func_name='kernel'; b._gm_parameter_names.add('%arg0')
    b.param=SimpleNamespace(gm_allocations={'arg0':{'allocation':'shared','byte_offset':1024,'byte_strides':[2]}})
    source=b._parse_memref_to_tensor('memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<gm>>','%arg0')
    assert source.physical_address['gm_allocation']=='shared'
    b.tensor_registry['%arg0']=source
    b._handle_memref_reinterpret_cast('%view', 'memref.reinterpret_cast %arg0 to offset: [4], sizes: [16], strides: [1] : memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<gm>> to memref<16xf16, #hivm.address_space<gm>>')
    view=b.tensor_registry['%view'].physical_address
    assert 'gm_address_error' not in view
    assert view['gm_allocation']=='shared'
    from core.backend.evaluation.memory_geometry import gm_spans
    region=TensorRegion('arg0',(0,),(16,),MemLoc.GM,DType.FP16,attrs=view)
    assert gm_spans(region)==((1032,1064),)
    from core.backend.evaluation.evaluator import EventEvaluator
    from core.backend.planning.subtask_graph import SubTask
    bound=EventEvaluator()._bind_region(region,SubTask('t','t',(),{},'AIV',0,0,[]))
    assert bound.storage_key=='hivm_gm:shared'
    assert bound.attrs['gm_dependency_spans']==((1032,1064),)


def test_dynamic_layout_still_validates_external_binding():
    tensor=TensorRef('arg0',[16],DType.FP16,MemLoc.GM)
    with pytest.raises(ValueError,match='gm_allocations'):
        gm_address.root_descriptor(tensor,'memref<16xf16, strided<[?], offset: ?>>','arg0',int,{'allocation':123})


def test_plain_broadcast_l1_is_rejected_but_ub_is_valid():
    r=TensorRegion('dst',(0,),(16,),MemLoc.L1,DType.FP16)
    with pytest.raises(VerificationError,match='UB/GM'):
        _verify_mem_loc_policy(MirOp('ts.broadcast',effects=[Effect.write(r)]),VerifyContext())
    from dataclasses import replace
    _verify_mem_loc_policy(MirOp('ts.broadcast',effects=[Effect.write(replace(r,mem_loc=MemLoc.UB))]),VerifyContext())


def test_l1_vbrc_has_actionable_unsupported_error():
    b=builder()
    with pytest.raises(ValueError,match='rank-one scalar fills'):
        b._parse_hivm_instruction('hivm.hir.vbrc ins(%a : memref<1xf16, #hivm.address_space<cbuf>>) outs(%b : memref<16xf16, #hivm.address_space<cbuf>>)')


def test_unsigned_after_cast_controls_runtime_branch():
    from tests.ut.core.frontend.adaptor.hivm.test_hivm_scalar_state import stream
    ev,task=stream('''
%cneg = arith.constant -1 : index
%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
%zero = arith.constant 0 : i32
scf.for %i = %cneg to %c0 step %c1 {
 %bits = arith.index_cast %i : index to i32
 %condition = arith.cmpi ult, %bits, %zero : i32
 scf.if %condition {
  %wrong = arith.addi %i, %c1 : index
 }
}
''')
    assert not any(op.attrs.get('raw_inst_name')=='arith.addi' for op,env in ev._iter_ops(task.body,task))
