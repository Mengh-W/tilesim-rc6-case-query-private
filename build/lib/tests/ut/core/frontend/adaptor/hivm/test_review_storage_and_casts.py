from core.frontend.adaptor.hivm.vf_lowering import _hivm_vf_formal_memory
from core.frontend.adaptor.hivm.vf_lowering import _lower_hivm_vf_call
"""PR review regressions: real allocations, byte origins and integer widths."""
from types import SimpleNamespace
import pytest
from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, resolve_backend
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.common.static_expr import eval_static_expr
from core.backend.evaluation.duration_provider import DurationResult, _bind_vf_segment
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning import DefaultExecutionPlanner
from core.frontend.adaptor.hivm.hivm_to_ir import build_mir_from_hivm
from core.frontend.adaptor.hivm.scalar_cast import integer_cast_expr
from core.frontend.adaptor.mir_utils import TensorRef
from tests.ut.core.frontend.adaptor.hivm.test_hivm_shape_semantics import builder


class FixedCosts:
    def estimate(self, event):
        return DurationResult({TileOpCode.COPY: 10., TileOpCode.RELU: 2.}.get(event.op_code, 0.))


def execute(source, input_dict=None):
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579)))
    module = build_mir_from_hivm(source, SimpleNamespace(input_dict=input_dict or {}), backend)
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(module.funcs[0])
    ev = EventEvaluator(duration_provider=FixedCosts(), execution_plan=plan, retain_events=True)
    return ev.run_func(module.funcs[0])


SELECT = '''func.func @test(%gm: memref<16xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>} {
 %c0 = arith.constant 0 : index
 %c1 = arith.constant 1 : index
 %c2 = arith.constant 2 : index
 %a = hivm.hir.pointer_cast(%c0) : memref<16xf16, #hivm.address_space<ub>>
 %b = hivm.hir.pointer_cast(%c0) : memref<16xf16, #hivm.address_space<ub>>
 %out = hivm.hir.pointer_cast(%c0) : memref<16xf16, #hivm.address_space<ub>>
 hivm.hir.load ins(%gm : memref<16xf16, #hivm.address_space<gm>>) outs(%a : memref<16xf16, #hivm.address_space<ub>>)
 scf.for %i = %c0 to %c2 step %c1 {
  %cond = arith.cmpi eq, %i, %c0 : index
  %selected = arith.select %cond, %a, %b : memref<16xf16, #hivm.address_space<ub>>
  hivm.hir.vrelu ins(%selected : memref<16xf16, #hivm.address_space<ub>>) outs(%out : memref<16xf16, #hivm.address_space<ub>>)
 }
 return
}'''


@pytest.mark.parametrize('constant', [False, True])
def test_selected_allocation_waits_for_original_dma(constant):
    source = SELECT.replace('%cond = arith.cmpi eq, %i, %c0 : index', '%cond = arith.constant true') if constant else SELECT
    result = execute(source)
    copy = next(e for e in result.events if e.op_code == TileOpCode.COPY)
    uses = [e for e in result.events if e.op_code == TileOpCode.RELU]
    assert len(uses) == 2
    assert uses[0].reads[0].storage_key == copy.writes[0].storage_key
    assert result.timings[uses[0].id].start >= result.timings[copy.id].end
    assert (uses[1].reads[0].storage_key == copy.writes[0].storage_key) == constant


@pytest.mark.parametrize('offset,step,expected', [(8,1,16),(8,2,16),('%start',1,32)])
def test_local_subview_byte_offset_and_nested_stride(offset,step,expected):
    b = builder()
    b.scalar_expr_registry['%start'] = 'tile * 8'
    b.tensor_registry['%base'] = TensorRef('%base',[64],DType.FP16,MemLoc.UB)
    b._handle_memref_subview('%view',f'memref.subview %base[{offset}] [8] [{step}] : memref<64xf16, #hivm.address_space<ub>> to memref<8xf16, #hivm.address_space<ub>>')
    first = _hivm_vf_formal_memory(b.tensor_registry['%view'], {})
    assert first['root'] == '%base'
    assert eval_static_expr(str(first['byte_offset']),{'tile':2}) == expected
    b._handle_memref_subview('%next','memref.subview %view[2] [2] [1] : memref<8xf16, #hivm.address_space<ub>> to memref<2xf16, #hivm.address_space<ub>>')
    second = _hivm_vf_formal_memory(b.tensor_registry['%next'], {})
    assert eval_static_expr(str(second['byte_offset']),{'tile':2}) == expected + 4*step


@pytest.mark.parametrize('op,src,dst,value,expected',[
 ('trunci','i64','i8',257,1),('trunci','i64','i8',255,-1),
 ('extsi','i8','i64',255,-1),('extui','i8','i64',-1,255),
 ('index_cast','i8','index',255,-1),('index_castui','i8','index',-1,255),
 ('index_cast','index','i8',257,1),('index_castui','index','i8',-1,255),
])
def test_integer_casts_preserve_bit_patterns(op,src,dst,value,expected):
    expression = integer_cast_expr('arith.'+op,'x',f'%r = arith.{op} %x : {src} to {dst}')
    assert eval_static_expr(expression,{'x':value}) == expected


def test_truncated_runtime_value_controls_loop_count():
    from tests.ut.core.frontend.adaptor.hivm.test_hivm_scalar_state import stream
    ev,task = stream('''
 %zero = arith.constant 0 : index
 %one = arith.constant 1 : index
 %n = arith.constant 257 : i64
 %small = arith.trunci %n : i64 to i8
 %end = arith.index_cast %small : i8 to index
 scf.for %i = %zero to %end step %one {
  %mark = arith.addi %i, %one : index
 }
''')
    assert sum(op.attrs.get('raw_inst_name') == 'arith.addi' for op,env in ev._iter_ops(task.body,task)) == 1


@pytest.mark.parametrize('condition,root,offset', [(True,'left',8),(False,'right',16)])
def test_selected_subview_reaches_vfsim_with_runtime_allocation(condition,root,offset):
    from core.frontend.adaptor.hivm.hivm_parser import parse_arith_operation
    from core.frontend.adaptor.mir_utils import  OpNode
    from core.backend.vf_costmodel.vf_program import vf_ir_to_vfsim_program
    b = builder()
    for name,start in [('left',8),('right',16)]:
        base = TensorRef(name,[64],DType.FP16,MemLoc.UB)
        b.tensor_registry['%'+name] = TensorRef(name+'_slice',[16],DType.FP16,MemLoc.UB,
                                                raw_tensor=base,offsets=[start])
    b._parse_arith_instruction(parse_arith_operation(
        '%chosen = arith.select %cond, %left, %right : memref<16xf16, #hivm.address_space<ub>>'))
    config = {'source_op':'hivm.vector_function','callee':'test','_vf_formals':['%formal'],
              '_vf_formal_types':['memref<16xf16>'],'_vf_instructions':[{
                'inst':'VLDS','raw_name':'vldsx1','operands':['%ptr'],'results':['%value'],
                'operand_types':['!llvm.ptr<6>'],'result_types':['vector<16xf16>'],
                'dtype':'f16','memory_operands':{'%ptr':{'root':'%formal','byte_offset':0}}}]}
    op = _lower_hivm_vf_call(OpNode(TileOpCode.VF_BEGIN,inputs=[b.tensor_registry['%chosen']],
                                    attrs={'_hivm_vf_call':config}),{})
    program = vf_ir_to_vfsim_program(_bind_vf_segment(op.attrs['_vf_root'],{'cond':condition}))
    assert program.values['%ptr'].storage_object_id == root
    assert program.values['%ptr'].offsets == (offset,)


@pytest.mark.parametrize('read_start,overlap', [(6,True),(16,False)])
def test_nonzero_local_subview_dependency_uses_physical_interval(read_start,overlap):
    source = f'''func.func @test(%gm: memref<8xf16, #hivm.address_space<gm>>) attributes {{hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>}} {{
 %c0 = arith.constant 0 : index
 %base = hivm.hir.pointer_cast(%c0) : memref<64xf16, #hivm.address_space<ub>>
 %out = hivm.hir.pointer_cast(%c0) : memref<4xf16, #hivm.address_space<ub>>
 %dst = memref.subview %base[4] [8] [1] : memref<64xf16, #hivm.address_space<ub>> to memref<8xf16, #hivm.address_space<ub>>
 %src = memref.subview %base[{read_start}] [4] [1] : memref<64xf16, #hivm.address_space<ub>> to memref<4xf16, #hivm.address_space<ub>>
 hivm.hir.load ins(%gm : memref<8xf16, #hivm.address_space<gm>>) outs(%dst : memref<8xf16, #hivm.address_space<ub>>)
 hivm.hir.vrelu ins(%src : memref<4xf16, #hivm.address_space<ub>>) outs(%out : memref<4xf16, #hivm.address_space<ub>>)
 return
}}'''
    result=execute(source)
    copy=next(e for e in result.events if e.op_code==TileOpCode.COPY)
    use=next(e for e in result.events if e.op_code==TileOpCode.RELU)
    assert copy.writes[0].attrs['hivm_dependency_view']=={'offsets':(8,), 'sizes':(16,)}
    assert use.reads[0].attrs['hivm_dependency_view']=={'offsets':(2*read_start,), 'sizes':(8,)}
    assert (result.timings[use.id].start >= result.timings[copy.id].end) == overlap


def test_local_descriptor_accepts_tensorref_string_dtype():
    tensor = TensorRef('base', [64], 'float16', MemLoc.UB, offsets=[8])
    assert _hivm_vf_formal_memory(tensor, {}) == {'root': 'base', 'root_is_expr': False, 'byte_offset': 16}
