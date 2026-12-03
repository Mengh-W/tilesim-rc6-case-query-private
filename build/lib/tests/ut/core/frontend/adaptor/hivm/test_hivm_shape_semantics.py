from core.frontend.adaptor.hivm.vf_lowering import _lower_hivm_vf_call
import pytest
from types import SimpleNamespace

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, resolve_backend
from core.common.entity import DType, MemLoc
from core.common.static_expr import eval_static_expr
from core.frontend.adaptor.hivm.affine_expr import affine_expr_to_python
from core.frontend.adaptor.hivm.hivm_to_ir import HIVMToIrBuilder
from core.frontend.adaptor.mir_utils import TensorRef
from .test_hivm_scalar_state import stream


@pytest.mark.parametrize('value', [-17, -1, 0, 1, 16, 17, 128])
def test_affine_ceildiv_preserves_signed_integer_semantics(value):
    expression = affine_expr_to_python('(d0 ceildiv 16)', {'d0':'value'})
    assert eval_static_expr(expression, {'value':value}) == -(-value//16)


def test_affine_operator_precedence_and_nested_maps():
    expression = affine_expr_to_python('((d0 + s0) ceildiv 16 * 2 + d0 mod 3)', {'d0':'x','s0':'5'})
    assert eval_static_expr(expression, {'x':17}) == 6
    with pytest.raises(ValueError):
        affine_expr_to_python('(d0 / 2)', {'d0':'x'})


def builder():
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579)))
    return HIVMToIrBuilder('', SimpleNamespace(), backend)


@pytest.mark.parametrize('rows', [0, 1, 3])
def test_rope_collapse_shape_uses_actual_subview_extent(rows):
    b=builder()
    b.tensor_registry['%source']=TensorRef(name='%source',shape=['rows',32,128],dtype=DType.BF16,mem_loc=MemLoc.UB)
    b._handle_memref_reshape('%result', 'memref.collapse_shape %source [[0], [1, 2]] : memref<?x32x128xbf16, #hivm.address_space<ub>> into memref<?x4096xbf16, #hivm.address_space<ub>>')
    dims=[eval_static_expr(str(x), {'rows':rows}) for x in b.tensor_registry['%result'].shape]
    assert dims==[rows,4096]
    assert dims[0]*dims[1]*2<=24576


def test_expand_shape_recovers_dynamic_extent_and_rejects_ambiguity():
    b=builder()
    b.tensor_registry['%source']=TensorRef(name='%source',shape=[96,128],dtype=DType.FP16,mem_loc=MemLoc.UB)
    b._handle_memref_reshape('%result', 'memref.expand_shape %source [[0, 1], [2]] : memref<96x128xf16> into memref<?x32x128xf16>')
    assert b.tensor_registry['%result'].shape==[3,32,128]
    with pytest.raises(ValueError,match='Ambiguous'):
        b._handle_memref_reshape('%bad', 'memref.expand_shape %source [[0, 1], [2]] : memref<96x128xf16> into memref<?x?x128xf16>')


def test_runtime_scalar_while_gcd_results_control_following_for():
    evaluator, task=stream('''
%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
%c4 = arith.constant 4 : index
%c6 = arith.constant 6 : index
%c7 = arith.constant 7 : index
scf.for %i = %c6 to %c7 step %c1 {
 %result:2 = scf.while (%a = %i, %b = %c4) : (index, index) -> (index, index) {
  %condition = arith.cmpi ne, %b, %c0 : index
  scf.condition(%condition) %a, %b : index, index
 } do {
 ^bb0(%x: index, %y: index):
  %remainder = arith.remui %x, %y : index
  scf.yield %y, %remainder : index, index
 }
 scf.for %j = %c0 to %result#0 step %c1 {
  %marker = arith.addi %j, %c1 : index
 }
}
''')
    ops=[op.attrs.get('raw_inst_name') for op,env in evaluator._iter_ops(task.body,task)]
    assert ops.count('arith.addi')==2
    assert ops.count('arith.cmpi')==3
    assert ops.count('arith.remui')==2


def test_scalar_while_zero_trip_forwards_before_region_values():
    evaluator, task=stream('''
%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
%c3 = arith.constant 3 : index
%result = scf.while (%a = %c3) : (index) -> (index) {
 %condition = arith.cmpi slt, %a, %c0 : index
 %forward = arith.addi %a, %c1 : index
 scf.condition(%condition) %forward : index
} do {
^bb0(%x: index):
 scf.yield %x : index
}
scf.for %j = %c0 to %result step %c1 {
 %marker = arith.muli %j, %c1 : index
}
''')
    ops=[op.attrs.get('raw_inst_name') for op,env in evaluator._iter_ops(task.body,task)]
    assert ops.count('arith.muli')==4


def test_unresolved_hivm_condition_and_loop_bound_do_not_default():
    evaluator, task=stream('return')
    task.task_attrs['hivm_strict_semantics']=True
    with pytest.raises(ValueError,match='Unresolved HiVM condition'):
        evaluator._eval_condition('unknown > 0',task,{})
    with pytest.raises(ValueError,match='Unresolved HiVM loop bound'):
        evaluator._static_int('unknown',default=1,subtask=task)


def test_vf_effects_preserve_read_only_input_and_write_only_output():
    from core.frontend.adaptor.hivm.vf_memory import vector_memory_effects
    from core.frontend.adaptor.mir_utils import OpNode
    from core.common.tile_op_enum import TileOpCode
    lines='''
%base, %offset, %size, %stride = memref.extract_strided_metadata %arg0 : memref<128xf16>
%view = memref.reinterpret_cast %base to offset: [0], sizes: [128], strides: [1] : memref<f16> to memref<128xf16>
%desc = builtin.unrealized_conversion_cast %view : memref<128xf16> to !llvm.struct<(ptr<6>)>
%ptr = llvm.extractvalue %desc[0] : !llvm.struct<(ptr<6>)>
%addr = llvm.getelementptr %ptr[0] : (!llvm.ptr<6>) -> !llvm.ptr<6>, f16
%v = "hivm_regbaseintrins.intr.hivm.vldsx1"(%addr) : (!llvm.ptr<6>) -> vector<128xf16>
"hivm_regbaseintrins.intr.hivm.vstsx1"(%v, %arg1) : (vector<128xf16>, !llvm.ptr<6>) -> ()
'''.splitlines()
    effects=vector_memory_effects(lines,['%arg0','%arg1'])
    assert effects=={'%arg0':['read'],'%arg1':['write']}
    tensors=[TensorRef(name=n,shape=[128],dtype=DType.FP16,mem_loc=MemLoc.UB) for n in ('input','output')]
    node=OpNode(TileOpCode.VF_BEGIN,inputs=tensors,outputs=tensors,attrs={'_hivm_vf_call':{
        'source_op':'hivm.vector_function','callee':'test','reason':'test',
        '_vf_formals':['%arg0','%arg1'],'_vf_memory_effects':effects}})
    mir=_lower_hivm_vf_call(node,{})
    assert [(e.reads,e.writes) for e in mir.effects]==[(True,False),(False,True)]
    assert vector_memory_effects(lines+['"hivm_regbaseintrins.intr.hivm.vldsx1"(%unknown) : (!llvm.ptr<6>) -> vector<128xf16>'],['%arg0','%arg1']) is None


def test_unknown_dimensions_remain_symbolic_until_bound():
    b=builder()
    assert b._parse_memref_to_tensor('memref<?x128xf16>', '%arg0').shape == ['hivm_dim_arg0_0',128]
    b.scalar_expr_registry['%size']='tile_size + 1'
    assert b._parse_dim_value('%size')=='tile_size + 1'
    with pytest.raises(ValueError,match='missing an explicit dimension'):
        b._parse_dim_value(None)
