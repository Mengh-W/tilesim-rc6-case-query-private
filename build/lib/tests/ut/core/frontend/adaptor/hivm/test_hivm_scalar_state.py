from types import SimpleNamespace

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, resolve_backend
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning.subtask_graph import SubTask
from core.backend.planning.symbols import SymbolEnv
from core.frontend.adaptor.hivm.hivm_to_ir import HIVMToIrBuilder, build_mir_from_hivm


def stream(body, tensor_data=None):
    text = '''module {
      func.func @test(%arg0: memref<?xi32, #hivm.address_space<gm>>) attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    ''' + body + '\n return\n }\n}'
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579)))
    module = build_mir_from_hivm(text, SimpleNamespace(tensor_data=tensor_data or {}), backend)
    task = module.funcs[0].body[0]
    subtask = SubTask('test', 'test', (), {}, 'aiv', 0, 0, task.body)
    evaluator = EventEvaluator(symbols=SymbolEnv({'hivm_data_' + k:v for k,v in (tensor_data or {}).items()}))
    return evaluator, subtask


def test_numeric_ssa_names_and_projections_are_valid_identifiers():
    assert HIVMToIrBuilder._python_symbol('%23#1').isidentifier()
    assert HIVMToIrBuilder._python_symbol('%23') != '23'


def test_tensor_loaded_loop_carried_scalar_controls_following_loop():
    evaluator, task = stream('''
%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
%c3 = arith.constant 3 : index
%sum = scf.for %i = %c0 to %c3 step %c1 iter_args(%acc = %c0) -> (index) {
 %view = memref.reinterpret_cast %arg0 to offset: [%i], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, #hivm.address_space<gm>>
 %value = memref.load %view[%c0] : memref<1xi32, #hivm.address_space<gm>>
 %next = arith.addi %acc, %value : index
 scf.yield %next : index
}
scf.for %j = %c0 to %sum step %c1 {
 %marker = arith.addi %j, %c1 : index
}
''', {'arg0': [2, 3, 4]})
    seen=[]
    for op, env in evaluator._iter_ops(task.body, task):
        if op.attrs.get('raw_inst_name') == 'arith.addi':seen.append(dict(env))
    # Three accumulator updates, followed by 2+3+4 iterations.
    assert len(seen) == 12
    carried = [next(v for k,v in e.items() if k.startswith('acc')) for e in seen[:3]]
    assert carried == [0, 2, 5]


def test_double_buffer_counter_and_tail_copy_extent_are_evaluated():
    evaluator, task = stream('''
%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
%c2 = arith.constant 2 : index
%c128 = arith.constant 128 : index
%c300 = arith.constant 300 : index
%counter = memref.alloca() : memref<1xi64>
memref.store %c0, %counter[%c0] : memref<1xi64>
%a = hivm.hir.pointer_cast(%c0) : memref<128xf16, #hivm.address_space<ub>>
%b = hivm.hir.pointer_cast(%c128) : memref<128xf16, #hivm.address_space<ub>>
scf.for %i = %c0 to %c300 step %c128 {
 %count = memref.load %counter[%c0] : memref<1xi64>
 %slot = arith.remui %count, %c2 : index
 %odd = arith.cmpi eq, %slot, %c1 : index
 %buf = arith.select %odd, %b, %a : memref<128xf16, #hivm.address_space<ub>>
 %end = arith.addi %i, %c128 : index
 %bounded = arith.minsi %end, %c300 : index
 %size = arith.subi %bounded, %i : index
 %src = memref.reinterpret_cast %arg0 to offset: [%i], sizes: [128], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<128xf16, #hivm.address_space<gm>>
 %in = memref.subview %src[0] [%size] [1] : memref<128xf16, #hivm.address_space<gm>> to memref<?xf16, #hivm.address_space<gm>>
 %out = memref.subview %buf[0] [%size] [1] : memref<128xf16, #hivm.address_space<ub>> to memref<?xf16, #hivm.address_space<ub>>
 hivm.hir.load ins(%in : memref<?xf16, #hivm.address_space<gm>>) outs(%out : memref<?xf16, #hivm.address_space<ub>>)
 %next = arith.addi %count, %c1 : index
 memref.store %next, %counter[%c0] : memref<1xi64>
}
''')
    copies=[]
    for op, env in evaluator._iter_ops(task.body, task):
        if op.op == 'ts.copy':
            ns=evaluator.symbols.merged(env)
            view = op.effects[1].region.attrs['hivm_local_view']
            while 'selection' in view:
                condition, yes, no = view['selection']
                view = yes if ns.resolve(condition) else no
            copies.append((view['root'], ns.resolve(view['byte_offset']), ns.resolve(view['shape'][0])))
    assert copies == [('%a',0,128),('%b',0,128),('%a',0,44)]


def test_multi_result_if_projection_is_preserved_in_scalar_arithmetic():
    from core.frontend.adaptor.hivm.hivm_parser import parse_arith_operation
    assert parse_arith_operation('%x = arith.addi %pair#0, %pair#1 : index').operands == ['%pair#0', '%pair#1']
    evaluator, task = stream("""
%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
%c2 = arith.constant 2 : index
%c3 = arith.constant 3 : index
%true = arith.constant true
%pair:2 = scf.if %true -> (index, index) {
 scf.yield %c2, %c3 : index, index
} else {
 scf.yield %c0, %c0 : index, index
}
%count = arith.addi %pair#0, %pair#1 : index
scf.for %i = %c0 to %count step %c1 {
 %marker = arith.addi %i, %c1 : index
}
""")
    seen=[op for op, env in evaluator._iter_ops(task.body, task) if op.attrs.get('raw_inst_name') == 'arith.addi']
    assert len(seen) == 6


def test_empty_masked_dma_does_not_query_positive_bandwidth_model():
    from core.backend.tile_op_costmodel.plain_ops.copy_op import plain_copy
    from core.common.entity import MemLoc
    op = SimpleNamespace(i_operand=[SimpleNamespace(shape=[0,128],buffer_type=MemLoc.GM)],
                         o_operand=[SimpleNamespace(shape=[0,128],buffer_type=MemLoc.UB)], context=None)
    result=plain_copy(op)
    assert result.latency == 0 and sum(result.data_transfer.values()) == 0


def test_scalar_stack_cells_do_not_escape_their_allocating_loop():
    evaluator, task = stream("""
%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
%c2 = arith.constant 2 : index
scf.for %outer = %c0 to %c2 step %c1 {
 %cell = memref.alloca() : memref<i32>
 memref.store %c0, %cell[] : memref<i32>
 scf.for %inner = %c0 to %c2 step %c1 {
  %old = memref.load %cell[] : memref<i32>
  %new = arith.addi %old, %c1 : index
  memref.store %new, %cell[] : memref<i32>
 }
}
scf.for %later = %c0 to %c2 step %c1 {
 %marker = arith.addi %later, %c1 : index
}
""")
    seen=[op for op, env in evaluator._iter_ops(task.body, task) if op.attrs.get('raw_inst_name') == 'arith.addi']
    assert len(seen) == 6
