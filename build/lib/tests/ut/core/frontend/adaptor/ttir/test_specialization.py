"""Control/data semantics independent of SGLang and synthetic latency fixtures."""
import pytest
from core.frontend.adaptor.ttir.parser import extract_arith_operations_as_tensor_data
from core.frontend.adaptor.ttir.specialization import SpecializedSemantics
from core.frontend.adaptor.ttir.semantics import UnsupportedTTIR


def execute(body,values):
    text='module { tt.func public @test(%x: !tt.ptr<i32>, %y: !tt.ptr<i32>) {\n'+body+'\ntt.return\n}}'
    context={}
    events=extract_arith_operations_as_tensor_data(text,context=context)
    semantics=SpecializedSemantics(events,context,{},values)
    semantics.run()
    return semantics,events


def test_branch_result_loop_carry_and_store_forwarding():
    body='''
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %three = arith.constant 3 : i32
    %a = tt.load %x : !tt.ptr<i32>
    %condition = arith.cmpi sgt, %a, %zero : i32
    %b = scf.if %condition -> (i32) {
      %r = scf.for %i = %zero to %three step %one iter_args(%acc = %a) -> (i32) : i32 {
        %next = arith.addi %acc, %one : i32
        scf.yield %next : i32
      }
      scf.yield %r : i32
    } else {
      scf.yield %zero : i32
    }
    tt.store %x, %b : !tt.ptr<i32>
    %readback = tt.load %x : !tt.ptr<i32>
    tt.store %y, %readback : !tt.ptr<i32>
    '''
    for initial,expected,adds in ((2,5,3),(-2,0,0)):
        inputs={'x':[initial],'y':[99]}
        semantics,events=execute(body,inputs)
        assert semantics.tensor_inputs['y']==[expected]
        assert inputs['x']==[initial]
        assert sum(e.raw_inst_name=='arith.addi' for e in events)==adds
        assert not semantics.diagnostics
    with pytest.raises(UnsupportedTTIR,match='explicit scalar/index tensor input'):
        execute(body,{})


def test_masked_indexed_store_updates_only_active_addresses():
    body='''
    %r = tt.make_range {start=0 : i32,end=4 : i32} : tensor<4xi32>
    %two = arith.constant dense<2> : tensor<4xi32>
    %offsets = arith.muli %r, %two : tensor<4xi32>
    %p = tt.splat %x : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %q = tt.addptr %p, %offsets : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %mask = arith.cmpi slt, %r, %two : tensor<4xi32>
    %v = arith.constant dense<7> : tensor<4xi32>
    tt.store %q, %v, %mask : tensor<4x!tt.ptr<i32>>
    %one = arith.constant 1 : i32
    %p1 = tt.addptr %x, %one : !tt.ptr<i32>, i32
    %a = tt.load %p1 : !tt.ptr<i32>
    tt.store %y, %a : !tt.ptr<i32>
    '''
    semantics,events=execute(body,{'x':[0,1,2,3,4,5,6,7],'y':[0]})
    assert semantics.tensor_inputs['x']==[7,1,7,3,4,5,6,7]
    assert semantics.tensor_inputs['y']==[1]
    stores=[e for e in events if e.raw_inst_name=='tt.store']
    assert len(stores)==3
    addresses = [event.attrs['physical_address'] for event in stores]
    assert [(a['gm_allocation'], a['gm_byte_offset']) for a in addresses] == [('x', 0), ('x', 8), ('y', 0)]
    assert all(a['byte_strides'] == [4, 4] for a in addresses)


def test_integer_wrap_and_signed_division_use_ttir_semantics():
    body='''
    %a = arith.constant 2147483647 : i32
    %one = arith.constant 1 : i32
    %wrapped = arith.addi %a, %one : i32
    %minus = arith.constant -7 : i32
    %three = arith.constant 3 : i32
    %q = arith.divsi %minus, %three : i32
    %r = arith.remsi %minus, %three : i32
    tt.store %x, %q : !tt.ptr<i32>
    tt.store %y, %r : !tt.ptr<i32>
    '''
    semantics,_=execute(body,{'x':[0],'y':[0]})
    assert semantics.env['%wrapped']['value']==-2147483648
    assert semantics.tensor_inputs['x']==[-2]
    assert semantics.tensor_inputs['y']==[-1]


def test_reinterpreted_load_and_store_use_backing_allocation_bytes():
    body = '''
    %one = arith.constant 1 : i32
    %next = tt.addptr %x, %one : !tt.ptr<i32>, i32
    %source = tt.bitcast %next : !tt.ptr<i32> -> !tt.ptr<i8>
    %byte = tt.load %source : !tt.ptr<i8>
    %out = tt.bitcast %y : !tt.ptr<i32> -> !tt.ptr<i8>
    %dest = tt.addptr %out, %one : !tt.ptr<i8>, i32
    tt.store %dest, %byte : !tt.ptr<i8>
    '''
    semantics, _ = execute(body, {'x': [0, 0x12345678], 'y': [0x01020304]})
    assert semantics.tensor_inputs['y'] == [0x01027804]


def test_unsigned_comparison_and_zero_extension():
    body='''
    %negative = arith.constant -1 : i32
    %one = arith.constant 1 : i32
    %test = arith.cmpi ult, %negative, %one : i32
    %wide = arith.extui %negative : i32 to i64
    '''
    semantics,_=execute(body,{})
    assert semantics.env['%test']['value'] is False
    assert semantics.env['%wide']['value']==4294967295


@pytest.mark.parametrize('name,literal,left,constant',[
    ('addi',0,False,False),('addi',0,True,False),('subi',0,False,False),
    ('muli',1,False,False),('muli',1,True,False),('muli',0,False,True)])
def test_integer_identity_needs_no_known_input(name,literal,left,constant):
    operands='%c, %a' if left else '%a, %c'
    semantics,events=execute(f'''%a = tt.load %x : !tt.ptr<i32>
    %c = arith.constant {literal} : i32
    %b = arith.{name} {operands} : i32
    tt.store %y, %b : !tt.ptr<i32>''',{})
    assert not any(e.raw_inst_name=='arith.'+name for e in events)
    value=semantics.env['%b']
    assert value['kind']==('constant' if constant else 'tensor')
    if not constant:assert value['ref']==semantics.env['%a']['ref']


def test_broadcast_constant_materialization_uses_consumer_shape():
    semantics,events=execute('''%a = tt.load %x : !tt.ptr<i32>
    %c = arith.constant 3 : i32
    %s = tt.splat %c : i32 -> tensor<4xi32>
    %v = tt.splat %a : i32 -> tensor<4xi32>
    %b = arith.cmpi sgt, %v, %s : tensor<4xi32>''',{})
    from core.common.tile_op_enum import TileOpCode
    fills=[e for e in events if e.attrs.get('op_code') is TileOpCode.VEC_DUP]
    assert fills and fills[-1].output_tensors[0].shape==[1,4]


@pytest.mark.parametrize('name,literal',[('addf','0.0'),('subf','0.0'),('mulf','1.0'),('mulf','0.0')])
def test_float_special_literal_is_not_an_integer_identity(name,literal):
    text=f'''module {{ tt.func public @test(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>) {{
    %a = tt.load %x : !tt.ptr<f32>
    %c = arith.constant {literal} : f32
    %b = arith.{name} %a, %c : f32
    tt.store %y, %b : !tt.ptr<f32>
    tt.return
    }} }}'''
    context={}
    events=extract_arith_operations_as_tensor_data(text,context=context)
    SpecializedSemantics(events,context,{},{}).run()
    assert any(e.raw_inst_name=='arith.'+name for e in events)
