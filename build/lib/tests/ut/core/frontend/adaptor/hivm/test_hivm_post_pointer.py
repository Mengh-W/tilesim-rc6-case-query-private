"""Byte-accurate post-increment and scf.for pointer results."""
import pytest
from core.frontend.adaptor.hivm.vf_address import vector_pointer_descriptors

PREFIX = '''
%desc = builtin.unrealized_conversion_cast %buf : memref<1024xf32> to !llvm.struct<(ptr<6>, ptr<6>, i64)>
%base = llvm.extractvalue %desc[1] : !llvm.struct<(ptr<6>, ptr<6>, i64)>
%c3 = arith.constant 3 : i32
%ptr = llvm.getelementptr %base[%c3] : (!llvm.ptr<6>, i32) -> !llvm.ptr<6>, f32
'''

def descriptors(body):
    return vector_pointer_descriptors((PREFIX + body).strip().splitlines(), [('%buf', 'memref<1024xf32>')])

@pytest.mark.parametrize('form,increment', [('b16',16),('b32',8)])
def test_predicate_pack_increments_bytes(form, increment):
    result = descriptors(f'''
%a = "hivm_regbaseintrins.intr.hivm.pstu.{form}"(%mask, %ptr, %state) : () -> !llvm.struct<(vector<32xi8>, ptr<6>)>
%p1 = llvm.extractvalue %a[1] : !llvm.struct<(vector<32xi8>, ptr<6>)>
%b = "hivm_regbaseintrins.intr.hivm.pstu.{form}"(%mask, %p1, %state) : () -> !llvm.struct<(vector<32xi8>, ptr<6>)>
%p2 = llvm.extractvalue %b[1] : !llvm.struct<(vector<32xi8>, ptr<6>)>
''')
    assert result['%p1'] == {'root':'%buf', 'byte_offset':12+increment}
    assert result['%p2']['byte_offset'] == 12+2*increment

@pytest.mark.parametrize('op,slot,args', [('vldus.post.f32',2,'%ptr, %state, %inc'), ('vstus.post.f32',1,'%data, %ptr, %inc, %state')])
def test_intrinsic_increment_is_already_bytes(op, slot, args):
    result = descriptors(f'''
%inc = arith.constant 64 : i32
%a = "hivm_regbaseintrins.intr.hivm.{op}"({args}) : () -> !llvm.struct<(vector<64xf32>, vector<32xi8>, ptr<6>)>
%next = llvm.extractvalue %a[{slot}] : !llvm.struct<(vector<64xf32>, vector<32xi8>, ptr<6>)>
''')
    assert result['%next'] == {'root':'%buf', 'byte_offset':76}

@pytest.mark.parametrize('trips', [0,1,3])
def test_loop_pointer_carry_and_result(trips):
    body = f'''
%c0 = arith.constant 0 : i32
%c1 = arith.constant 1 : i32
%n = arith.constant {trips} : i32
%out = scf.for %i = %c0 to %n step %c1 iter_args(%p = %ptr) -> (!llvm.ptr<6>) : i32 {{
  %a = "hivm_regbaseintrins.intr.hivm.pstu.b32"(%mask, %p, %state) : () -> !llvm.struct<(vector<32xi8>, ptr<6>)>
  %next = llvm.extractvalue %a[1] : !llvm.struct<(vector<32xi8>, ptr<6>)>
  scf.yield %next : !llvm.ptr<6>
}}
'''
    result=descriptors(body)
    assert result['%out'] == {'root':'%buf','byte_offset':12+8*trips}
    if trips:
        expression = str(result['%p']['byte_offset'])
        import re
        iv = re.search(r'hivm_vf_loop_\d+', expression)[0]
        assert eval(expression, {'__builtins__':{}}, {iv:0}) == 12
        assert eval(expression, {'__builtins__':{}}, {iv:2}) == 28


def test_unknown_predicate_pack_form_stays_unresolved():
    result=descriptors('''
%a = "hivm_regbaseintrins.intr.hivm.pstu.b8"(%mask, %ptr, %state) : () -> !llvm.struct<(vector<32xi8>, ptr<6>)>
%next = llvm.extractvalue %a[1] : !llvm.struct<(vector<32xi8>, ptr<6>)>
''')
    assert 'unresolved_post_update_' in str(result['%next']['byte_offset'])


def test_post_load_pointer_keeps_read_effect_provenance():
    from core.frontend.adaptor.hivm.vf_memory import vector_memory_effects
    body=(PREFIX+'''
%state = "hivm_regbaseintrins.intr.hivm.vldas"(%ptr) : (!llvm.ptr<6>) -> vector<32xi8>
%a = "hivm_regbaseintrins.intr.hivm.vldus.post.f32"(%ptr, %state, %c3) : (!llvm.ptr<6>, vector<32xi8>, i32) -> !llvm.struct<(vector<64xf32>, vector<32xi8>, ptr<6>)>
%next = llvm.extractvalue %a[2] : !llvm.struct<(vector<64xf32>, vector<32xi8>, ptr<6>)>
%v = "hivm_regbaseintrins.intr.hivm.vldsx1.v64f32"(%next, %c3, %c3, %c3) : (!llvm.ptr<6>, i32, i32, i32) -> vector<64xf32>
''').strip().splitlines()
    assert vector_memory_effects(body, ['%buf']) == {'%buf':['read']}
