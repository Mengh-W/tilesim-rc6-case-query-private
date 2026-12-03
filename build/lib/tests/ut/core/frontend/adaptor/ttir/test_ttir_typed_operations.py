"""TTIR compute operations must carry actual operand types and nonzero work."""
import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, resolve_backend
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.ttir.typed_events import extract_engineering_events, parse_typed_operation
from core.frontend.adaptor.ttir.ttir_to_ir import build_mir_from_ttir
from core.frontend.adaptor.ttir.parser import extract_arith_operations_as_tensor_data


def module(body):
    return 'module {\n tt.func public @test() {\n' + body + '\n tt.return\n }\n}'


def lower(body):
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N910B1)))
    return build_mir_from_ttir(module(body), None, backend).funcs[0].body[0].body


@pytest.mark.parametrize('name,code', [
    ('math.floor', TileOpCode.FLOOR), ('math.absf', TileOpCode.ABS),
    ('arith.minsi', TileOpCode.MIN), ('arith.maxsi', TileOpCode.MAX),
    ('arith.minnumf', TileOpCode.MIN), ('arith.andi', TileOpCode.BITWISE_AND),
    ('arith.ori', TileOpCode.BITWISE_OR),
])
def test_compute_does_not_fall_back_to_null(name, code):
    dtype = 'i32' if name in {'arith.minsi', 'arith.maxsi', 'arith.andi', 'arith.ori'} else 'f32'
    args = '%a' if name.startswith('math.') else '%a, %a'
    event = parse_typed_operation(f'%out = {name} {args} : tensor<128x{dtype}>', 0)
    assert event.tile_opcode == code
    # Duplicate operands are positional operands, not a set of SSA names.
    assert len(event.input_tensors) == (1 if name.startswith('math.') else 2)
    assert event.output_tensors[0].shape == [128]


@pytest.mark.parametrize('opcode,source,target', [('extf', 'f16', 'f32'), ('fptosi', 'f32', 'i32'),
                                                       ('sitofp', 'i32', 'f32'), ('extsi', 'i32', 'i64')])
def test_cast_preserves_source_and_destination_types(opcode, source, target):
    event = parse_typed_operation(f'%out = arith.{opcode} %a : tensor<256x{source}> to tensor<256x{target}>', 0)
    assert event.tile_opcode == TileOpCode.CAST
    assert event.input_tensors[0].d_type != event.output_tensors[0].d_type
    assert event.input_tensors[0].shape == event.output_tensors[0].shape == [256]


def test_gather_preserves_index_type_and_output_extent():
    event = parse_typed_operation('%r = tt.gather %src[%idx] {axis = 0 : i32} : '
                                  '(tensor<128xf32>, tensor<32xi32>) -> tensor<32xf32>', 0)
    assert event.tile_opcode == TileOpCode.GATHER
    assert [(x.shape, x.d_type) for x in event.input_tensors] == [([128], 'FP32'), ([32], 'INT32')]
    assert event.output_tensors[0].shape == [32]


def test_bitcast_is_reinterpretation_not_numeric_cast():
    event = parse_typed_operation('%r = tt.bitcast %a : tensor<128xf32> -> tensor<128xi32>', 0)
    assert event.tile_opcode == TileOpCode.NULL_OP
    assert event.input_tensors[0].d_type == 'FP32'
    assert event.output_tensors[0].d_type == 'INT32'
    with pytest.raises(NotImplementedError):
        parse_typed_operation('%r = tt.bitcast %a : tensor<128xf32> -> tensor<128xi64>', 0)


@pytest.mark.parametrize('predicate,expected', [('slt', TileOpCode.LESS), ('sge', TileOpCode.GREATER_EQUAL), ('eq', TileOpCode.EQUAL)])
def test_compare_keeps_predicate_and_boolean_result(predicate, expected):
    event = parse_typed_operation(f'%r = arith.cmpi {predicate}, %a, %b : tensor<128xi32>', 0)
    assert event.tile_opcode == expected
    assert event.input_tensors[0].d_type == 'INT32'
    assert event.output_tensors[0].d_type == 'BOOL'


def test_xor_expansion_has_correct_dependencies_and_bitwise_identity():
    ops = lower('%r = arith.xori %a, %b : tensor<128xi32>')
    ops = [op for op in ops if op.op.startswith('ts.bitwise')]
    assert [op.op for op in ops] == ['ts.bitwise_or', 'ts.bitwise_and', 'ts.bitwise_not', 'ts.bitwise_and']
    for a in [-1, 0, 1, 0x12345678]:
        for b in [-1, 0, 1, 0x76543210]:
            values = {'%a': a, '%b': b}
            for op in ops:
                args = [values[x.name] for x in op.inputs]
                value = (args[0] | args[1] if op.op == 'ts.bitwise_or' else
                         ~args[0] if op.op == 'ts.bitwise_not' else args[0] & args[1])
                values[op.outputs[0].name] = value
            assert values['%r'] == a ^ b


REDUCE = '''%r = "tt.reduce"(%src) <{axis = 1 : i32}> ({
^bb0(%a: i32, %b: i32):
  %v = arith.minsi %a, %b : i32
  tt.reduce.return %v : i32
}) : (tensor<4x128xi32>) -> tensor<4xi32>'''


def test_reduce_min_axis_and_integer_scalar_result():
    event = next(e for e in extract_engineering_events(module(REDUCE)) if e.raw_inst_name == 'tt.reduce_min')
    assert event.tile_opcode == TileOpCode.REDUCE_MIN
    assert event.attrs == {'axis': 1, 'independent_reductions': True}
    assert event.output_tensors[0].shape == [4]
    scalar = REDUCE.replace('axis = 1', 'axis = 0').replace('tensor<4x128xi32>', 'tensor<128xi32>').replace('-> tensor<4xi32>', '-> i32')
    event = next(e for e in extract_engineering_events(module(scalar)) if e.raw_inst_name == 'tt.reduce_min')
    assert event.output_tensors[0].shape == [1]
    assert event.output_tensors[0].d_type == 'INT32'


def test_unsupported_reduction_does_not_silently_disappear():
    with pytest.raises(NotImplementedError, match='reduction'):
        extract_engineering_events(module(REDUCE.replace('arith.minsi', 'arith.xori')))


def test_data_dependent_while_rejected_before_straight_line_lowering():
    with pytest.raises(NotImplementedError, match='scf.while'):
        lower('scf.while : () -> () {\n scf.condition(%c)\n} do {\n scf.yield\n}')


def test_eng_parser_does_not_change_legacy_theoretical_events():
    text = module('%r = math.floor %a : tensor<128xf32>')
    legacy = extract_arith_operations_as_tensor_data(text)
    assert any(e.raw_inst_name == 'math.floor' and '(raw)' in e.inst_name for e in legacy)
    assert any(e.tile_opcode == TileOpCode.FLOOR for e in extract_engineering_events(text) if hasattr(e, 'tile_opcode'))
