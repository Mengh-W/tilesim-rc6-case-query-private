import pytest
from tests.ut.core.frontend.adaptor.hivm.test_hivm_scalar_state import stream


@pytest.mark.parametrize('count,expected', [(0, 'a'), (1, 'b'), (2, 'a'), (3, 'b')])
def test_local_memref_loop_carries_exchange_addresses_and_publish_result(count, expected):
    ev,task=stream(f'''
%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
%cn = arith.constant {count} : index
%c128 = arith.constant 128 : index
%a = hivm.hir.pointer_cast(%c0) : memref<16xi32, #hivm.address_space<ub>>
%b = hivm.hir.pointer_cast(%c128) : memref<16xi32, #hivm.address_space<ub>>
%result:2 = scf.for %i = %c0 to %cn step %c1 iter_args(%x = %a, %y = %b) -> (memref<16xi32, #hivm.address_space<ub>>, memref<16xi32, #hivm.address_space<ub>>) {{
 scf.yield %y, %x : memref<16xi32, #hivm.address_space<ub>>, memref<16xi32, #hivm.address_space<ub>>
}}
hivm.hir.store ins(%result#0 : memref<16xi32, #hivm.address_space<ub>>) outs(%arg0 : memref<?xi32, #hivm.address_space<gm>>)
''')
    ev._static_ns = ev._eval_namespace({})
    operations=list(ev._iter_ops(task.body,task))
    op, env=next((op,env) for op,env in operations if op.op=='ts.copy')
    event=ev._event_from_op(op,task,env)
    assert event.reads[0].base.endswith(':'+expected) or event.reads[0].base.endswith(':%'+expected)


def test_vf_memory_binding_keeps_carried_root_as_expression():
    from core.frontend.adaptor.hivm.local_address import formal_memory
    binding = formal_memory(dict(root='result_view_root', root_is_expr=True, byte_offset='result_view_byte_offset'))
    assert binding['root_is_expr'] is True
    assert eval(binding['root'], {'__builtins__':{}}, {'result_view_root':'buffer_b'}) == 'buffer_b'


def test_local_memref_loop_preserves_static_layout_for_collapse():
    ev,task=stream('''
%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
%a = hivm.hir.pointer_cast(%c0) : memref<2x8xi32, #hivm.address_space<ub>>
%result = scf.for %i = %c0 to %c1 step %c1 iter_args(%x = %a) -> (memref<2x8xi32, #hivm.address_space<ub>>) {
 %flat = memref.collapse_shape %x [[0, 1]] : memref<2x8xi32, #hivm.address_space<ub>> into memref<16xi32, #hivm.address_space<ub>>
 hivm.hir.store ins(%flat : memref<16xi32, #hivm.address_space<ub>>) outs(%arg0 : memref<?xi32, #hivm.address_space<gm>>)
 scf.yield %x : memref<2x8xi32, #hivm.address_space<ub>>
}
%flat_result = memref.collapse_shape %result [[0, 1]] : memref<2x8xi32, #hivm.address_space<ub>> into memref<16xi32, #hivm.address_space<ub>>
hivm.hir.store ins(%flat_result : memref<16xi32, #hivm.address_space<ub>>) outs(%arg0 : memref<?xi32, #hivm.address_space<gm>>)
''')
    ev._static_ns=ev._eval_namespace({})
    reads=[]
    for op,env in ev._iter_ops(task.body,task):
        if op.op=='ts.copy':reads.append(ev._event_from_op(op,task,env).reads[0])
    assert len(reads)==2
    assert reads[0].base == reads[1].base
    assert reads[0].base.endswith(':%a')
    assert all(r.attrs['hivm_dependency_view']=={'offsets':(0,), 'sizes':(64,)} for r in reads)
