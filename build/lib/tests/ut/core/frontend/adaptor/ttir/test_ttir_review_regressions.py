"""PR 170 regressions through the public prediction API and MIR execution."""
from collections import Counter
from pathlib import Path

import pytest

from api.operator_api.op_latency_predict import op_latency_predict
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.ttir.typed_events import parse_typed_operation
from tests.ut.core.frontend.adaptor.ttir.test_ttir_while import COUNTER


def predict(tmp_path, text, bindings):
    path = tmp_path / 'counter.ttir'
    path.write_text(text)
    result = op_latency_predict({
        'op_name': 'TTIR', 'backend_type': 'eng', 'input_dict': bindings,
        'target': {'type': 'builtin', 'arch': '910B3', 'aiv_core_num': 20},
        'extra_param': {'ttir_path': str(path)},
    })
    assert 'error' not in result, result
    counts = result['tiling_info']['event_summary']['op_counts']
    return result, Counter({'ts.' + name: count for name, count in counts.items()})


@pytest.mark.parametrize('bound', [0, 3])
@pytest.mark.parametrize('consumer', ['for', 'while'])
def test_exit_result_drives_following_loop(tmp_path, bound, consumer):
    tail = ''' scf.for %k = %zero to %result step %one {
 %tail = arith.subf %x, %x : tensor<128xf32>
 }'''
    if consumer == 'while':
        tail = ''' %other = scf.while (%i = %zero) : (i32) -> (i32) {
 %condition = arith.cmpi slt, %i, %result : i32
 scf.condition(%condition) %i : i32
 } do {
 ^bb0(%j: i32):
 %tail = arith.subf %x, %x : tensor<128xf32>
 %next = arith.addi %j, %one : i32
 scf.yield %next : i32
 }'''
    text = COUNTER.replace('arith.addi %j, %two', 'arith.addi %j, %one').replace(' tt.return', tail + '\n tt.return')
    _, counts = predict(tmp_path, text, {'arg0': bound})
    assert counts['ts.mul'] == counts['ts.sub'] == bound
    assert counts['ts.add'] == bound + 1


@pytest.mark.parametrize('bound,first,second', [(0, 1, 2), (1, 2, 1), (2, 1, 2), (3, 2, 1)])
def test_swapped_carries_are_consumed(tmp_path, bound, first, second):
    text = COUNTER.replace(
        '%result = scf.while (%i = %zero) : (i32) -> (i32)',
        '%result:3 = scf.while (%i = %zero, %a = %one, %b = %two) : (i32, i32, i32) -> (i32, i32, i32)',
    ).replace('scf.condition(%condition) %i : i32',
              'scf.condition(%condition) %i, %a, %b : i32, i32, i32')
    text = text.replace('^bb0(%j: i32):', '^bb0(%j: i32, %a: i32, %b: i32):')
    text = text.replace('arith.addi %j, %two', 'arith.addi %j, %one')
    text = text.replace('scf.yield %next : i32', 'scf.yield %next, %b, %a : i32, i32, i32')
    text = text.replace(' tt.return', ''' scf.for %k = %zero to %result#1 step %one {
 %tail = arith.subf %x, %x : tensor<128xf32>
 }
 scf.for %k = %zero to %result#2 step %one {
 %tail = arith.divf %x, %x : tensor<128xf32>
 }
 tt.return''')
    _, counts = predict(tmp_path, text, {'arg0': bound})
    assert counts['ts.sub'] == first
    assert counts['ts.div'] == second


@pytest.mark.parametrize('predicate,opcode', [('ueq', TileOpCode.EQUAL), ('une', TileOpCode.NOT_EQUAL),
    ('ult', TileOpCode.LESS), ('ule', TileOpCode.LESS_EQUAL), ('ugt', TileOpCode.GREATER), ('uge', TileOpCode.GREATER_EQUAL)])
def test_unordered_comparison_cost_mapping(predicate, opcode):
    event = parse_typed_operation(f'%r = arith.cmpf {predicate}, %a, %b : tensor<128xf32>', 0)
    assert event.tile_opcode == opcode
    assert event.output_tensors[0].d_type == 'BOOL'


def test_existing_cat_example(tmp_path):
    root = Path(__file__).resolve().parents[6]
    source = root / 'examples/api/operator_api/ttir_examples/ttir_code/triton_unk_fused_cat_8.ttir'
    result, counts = predict(tmp_path, source.read_text(), {'%arg2': 4, '%arg3': 7})
    assert result['kernel_body_latency'] > 0
    assert counts['ts.not_equal'] > 0
    assert result['tiling_info']['event_summary']['op_durations']['not_equal'] > 0


@pytest.mark.parametrize('bound,expected', [(0, 1), (3, 4)])
def test_before_region_forwarded_expression_at_exit(tmp_path, bound, expected):
    text = COUNTER.replace('arith.addi %j, %two', 'arith.addi %j, %one')
    text = text.replace('%result = scf.while', '%result:2 = scf.while')
    text = text.replace(': (i32) -> (i32) {', ': (i32) -> (i32, i32) {')
    text = text.replace('scf.condition(%condition) %i : i32',
                        '%forwarded = arith.addi %i, %one : i32\n'
                        '   scf.condition(%condition) %i, %forwarded : i32, i32')
    text = text.replace('^bb0(%j: i32):', '^bb0(%j: i32, %forwarded: i32):')
    text = text.replace(' tt.return', ''' scf.for %k = %zero to %result#1 step %one {
 %tail = arith.subf %x, %x : tensor<128xf32>
 }
 tt.return''')
    _, counts = predict(tmp_path, text, {'arg0': bound})
    assert counts['ts.sub'] == expected


@pytest.mark.parametrize('bound', [0, 2, 3])
@pytest.mark.parametrize('constant', [False, True])
def test_integer_andi_carry_consumed_by_store_and_loop(tmp_path, bound, constant):
    text = COUNTER.replace('@counter(%arg0: i32)', '@counter(%arg0: i32, %out: !tt.ptr<i32>)')
    text = text.replace('%result = scf.while (%i = %zero) : (i32) -> (i32)',
        '%result:2 = scf.while (%i = %zero, %flag = %zero) : (i32, i32) -> (i32, i32)')
    text = text.replace('scf.condition(%condition) %i : i32', 'scf.condition(%condition) %i, %flag : i32, i32')
    text = text.replace('^bb0(%j: i32):', '^bb0(%j: i32, %oldflag: i32):')
    text = text.replace('arith.addi %j, %two', 'arith.addi %j, %one')
    left = '%two' if constant else '%next'
    text = text.replace('scf.yield %next : i32', f'%newflag = arith.andi {left}, %one : i32\n scf.yield %next, %newflag : i32, i32')
    text = text.replace(' tt.return', ''' tt.store %out, %result#1 : !tt.ptr<i32>
 scf.for %k = %zero to %result#1 step %one {
 %tail = arith.subf %x, %x : tensor<128xf32>
 }
 tt.return''')
    _, counts = predict(tmp_path, text, {'arg0': bound})
    assert counts['ts.mul'] == bound
    assert counts['ts.copy'] == 1
    assert counts['ts.sub'] == (0 if constant else bound & 1)
