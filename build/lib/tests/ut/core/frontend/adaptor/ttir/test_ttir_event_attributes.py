"""Exercise syntax and semantic contracts without a compiler installation."""
from dataclasses import fields

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.tile_op_costmodel.triton.contracts import validate_module
from core.common.backend_config import BackendConfig, CostModelSelection, CostModelSuite, resolve_backend
from core.frontend.adaptor.ttir.parser import extract_arith_operations_as_tensor_data
from core.frontend.adaptor.ttir.ttir_to_ir import build_mir_from_ttir
from core.frontend.ir.mir.core import ForOp
from core.frontend.adaptor.ttir.ttir_utils import TTIRExtraParam


def lower(text, **kwargs):
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579),
                                           costmodel=CostModelSelection(suite=CostModelSuite.TRITON)))
    return build_mir_from_ttir(text, TTIRExtraParam(**kwargs), backend)


def module(body, arguments='%a: tensor<64xf32>, %b: tensor<64xf32>'):
    return f'module {{ tt.func public @kernel({arguments}) {{\n{body}\n tt.return\n}} }}'


def test_generic_and_custom_multiline_arithmetic_have_the_same_mir():
    custom = module('''%r = arith.addf
      %a,
      %b : tensor<64xf32> // %undefined is only a comment
      %s = math.exp %r : tensor<64xf32>''')
    generic = module('''%r = "arith.addf"(%a, %b) :
        (tensor<64xf32>, tensor<64xf32>) -> tensor<64xf32>
      %s = "math.exp"(%r) : (tensor<64xf32>) -> tensor<64xf32>''')
    a, b = (lower(t).funcs[0].body[0].body for t in (custom, generic))
    assert [op.op for op in a] == [op.op for op in b] == ['ts.add', 'ts.exp']
    assert [[v.name for v in op.inputs] for op in a] == [[v.name for v in op.inputs] for op in b]
    assert [op.attrs for op in a] == [op.attrs for op in b]


def test_same_line_operations_are_not_dropped():
    text = module('%r = arith.addf %a, %b : tensor<64xf32> %s = math.exp %r : tensor<64xf32>')
    result = lower(text, ttir_path='input.ttir')
    ops = result.funcs[0].body[0].body
    assert [op.op for op in ops] == ['ts.add', 'ts.exp']
    assert all(op.loc.file == 'input.ttir' for op in ops)
    assert ops[0].loc.line == ops[1].loc.line
    assert ops[0].loc.column < ops[1].loc.column
    assert len(result.attrs['ttir_context']['source_locations']) == 2


@pytest.mark.parametrize('body, message', [
    ('%r = arith.addf %missing, %b : tensor<64xf32>', 'Undefined SSA'),
    ('%r = arith.addf %a, %b : tensor<128xf32>', 'type mismatch'),
    ('%r = arith.addf %a : tensor<64xf32>', 'count'),
    ('%a = math.exp %b : tensor<64xf32>', 'Duplicate SSA'),
    ('%r = arith.addf %a, %b : tensor<64xf32', 'delimiter'),
])
def test_invalid_input_is_rejected(body, message):
    with pytest.raises(ValueError, match=message):
        lower(module(body))


def test_multiple_entries_and_actual_scalar_bindings():
    text = '''module {
      tt.func public @left(%x: tensor<64xf32>, %factor: f32) {
        %c = "arith.constant"() <{value = 0.5 : f32}> : () -> f32
        %scale = arith.addf %factor, %c : f32
        %broadcast = tt.splat %scale : f32 -> tensor<64xf32>
        %r = arith.mulf %x, %broadcast : tensor<64xf32>
        tt.return
      }
      tt.func public @right() { tt.return }
    }'''
    with pytest.raises(ValueError, match='entry'):
        lower(text)
    result = lower(text, entry='left', bindings={'factor': .25})
    ops = result.funcs[0].body[0].body
    assert [op.op for op in ops] == ['ts.muls']
    assert ops[0].attrs['scalar'] == .75
    assert lower(text, entry='right').funcs[0].body[0].body == []


def test_region_ssa_scopes_and_original_source_locations():
    text = module('''%r = "tt.reduce"(%a) <{axis = 0 : i32}> ({
      ^bb0(%x: f32, %y: f32):
        %z = arith.addf %x, %y : f32
        tt.reduce.return %z : f32
    }) : (tensor<64xf32>) -> f32 loc("source.py":5:2)
    %s = "tt.reduce"(%b) <{axis = 0 : i32}> ({
      ^bb0(%x: f32, %y: f32):
        %z = arith.maxnumf %x, %y : f32
        tt.reduce.return %z : f32
    }) : (tensor<64xf32>) -> f32''')
    events = extract_arith_operations_as_tensor_data(text, context={})
    reductions = [event.attrs['ttir'] for event in events if event.raw_inst_name in ('tt.reduce_add', 'tt.reduce_max')]
    assert reductions[0]['regions'][0][0]['arguments'][0]['id'] != reductions[1]['regions'][0][0]['arguments'][0]['id']
    result = lower(text)
    ops = result.funcs[0].body[0].body
    assert [op.op for op in ops] == ['ts.reduce_sum', 'ts.reduce_max']
    loc = result.attrs['ttir_context']['source_locations'][f'{ops[0].loc.line}:{ops[0].loc.column}']
    assert loc['mlir'] == '"source.py":5:2'


def test_unknown_operations_and_feedback_remain_diagnostics():
    text = module('''%zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %loop = scf.for %i = %zero to %two step %one iter_args(%state = %a) -> (tensor<64xf32>) {
      %next = "custom.compute"(%state) {label = "ignore %fake = { }"} : (tensor<64xf32>) -> tensor<64xf32>
      scf.yield %next : tensor<64xf32>
    }''')
    result = lower(text)
    assert isinstance(result.funcs[0].body[0].body[0], ForOp)
    codes = {d['code'] for d in result.attrs['ttir_context']['diagnostics']}
    assert {'loop_carried_value', 'unsupported_operation'} <= codes


def test_parser_selection_is_not_a_public_parameter():
    assert 'frontend' not in {field.name for field in fields(TTIRExtraParam)}


def test_scalar_comparison_and_cast_attributes_follow_their_operands():
    result = lower(module('''%scale = arith.constant dense<0.5> : tensor<64xf32>
    %sum = arith.addf %a, %b : tensor<64xf32>
    %scaled = arith.mulf %sum, %scale : tensor<64xf32>
    %condition = arith.cmpf olt, %a, %b : tensor<64xf32>
    %selected = arith.select %condition, %scaled, %b : tensor<64xi1>, tensor<64xf32>
    %half = arith.truncf %selected : tensor<64xf32> to tensor<64xf16>
    %wide = arith.extf %half : tensor<64xf16> to tensor<64xf32>'''))
    ops = result.funcs[0].body[0].body
    assert [op.op for op in ops] == ['ts.add', 'ts.muls', 'ts.less', 'ts.select', 'ts.cast', 'ts.cast']
    assert ops[1].attrs['scalar'] == .5
    assert ops[2].attrs['arithmetic_flags'] == 'predicate=olt'
    assert [v.name for v in ops[3].inputs] == [ops[2].outputs[0].name, ops[1].outputs[0].name, 'input1']
    assert all(op.attrs['round_mode'] == 'operation_default' for op in ops[-2:])
    assert not result.attrs['ttir_context']['diagnostics']


def test_load_aliases_and_store_order_remain_visible():
    result = lower(module('''%offsets = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %base = tt.splat %x : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %ptr = tt.addptr %base, %offsets : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
    %first = tt.load %ptr : tensor<64x!tt.ptr<f32>>
    %again = tt.load %ptr : tensor<64x!tt.ptr<f32>>
    %sum = arith.addf %first, %again : tensor<64xf32>
    tt.store %ptr, %sum : tensor<64x!tt.ptr<f32>>
    %after = tt.load %ptr : tensor<64x!tt.ptr<f32>>''', arguments='%x: !tt.ptr<f32>'))
    ops = result.funcs[0].body[0].body
    add = next(op for op in ops if op.op == 'ts.add')
    assert add.inputs[0].name == add.inputs[1].name == 'input0'
    codes = [d['code'] for d in result.attrs['ttir_context']['diagnostics']]
    assert codes == ['interleaved_memory_effect']
    with pytest.raises(ValueError, match='interleaved_memory_effect'):
        validate_module(result)


@pytest.mark.parametrize('operation,source,destination,kind', [
    ('arith.bitcast','f32','i32','bitcast'),
    ('arith.uitofp','i32','f32','unsigned'),
    ('arith.fptoui','f32','i32','unsigned'),
    ('arith.sitofp','i32','f32','numeric'),
])
def test_cast_preserves_conversion_kind(operation,source,destination,kind):
    text=module(f'%out = {operation} %a : tensor<64x{source}> to tensor<64x{destination}>',
                arguments=f'%a: tensor<64x{source}>')
    result=lower(text)
    op,=result.funcs[0].body[0].body
    assert op.op=='ts.cast'
    assert op.attrs['cast_kind']==kind
