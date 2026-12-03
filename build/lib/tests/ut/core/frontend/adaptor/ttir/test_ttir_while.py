"""Counted while work uses existing runtime scalar bindings and real region counts."""
from pathlib import Path

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, resolve_backend
from core.frontend.adaptor.ttir.ttir_to_ir import build_mir_from_ttir
from core.frontend.adaptor.ttir.while_lowering import lower_while_loops
from core.frontend.ir.mir.core import ForOp, MirOp

COUNTER = '''module {
 tt.func public @counter(%arg0: i32) {
 %zero = arith.constant 0 : i32
 %one = arith.constant 1 : i32
 %two = arith.constant 2 : i32
 %x = arith.constant dense<1.0> : tensor<128xf32>
 %result = scf.while (%i = %zero) : (i32) -> (i32) {
   %before = arith.addf %x, %x : tensor<128xf32>
   %condition = arith.cmpi slt, %i, %arg0 : i32
   scf.condition(%condition) %i : i32
 } do {
 ^bb0(%j: i32):
   %after = arith.mulf %x, %x : tensor<128xf32>
   %next = arith.addi %j, %two : i32
   scf.yield %next : i32
 }
 tt.return
 }
}'''


def lower(text, bindings):
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N910B3)))
    return build_mir_from_ttir(text, None, backend, dynamic_shape=bindings).funcs[0].body[0].body


def executed_counts(nodes):
    counts = {}
    for node in nodes:
        if isinstance(node, ForOp):
            repetitions = len(range(node.start, node.end, node.step))
            for name, count in executed_counts(node.body).items():
                counts[name] = counts.get(name, 0) + repetitions * count
        elif isinstance(node, MirOp):
            counts[node.op] = counts.get(node.op, 0) + 1
    return counts


@pytest.mark.parametrize('key', ['%arg0', 'arg0'])
@pytest.mark.parametrize('bound,expected', [(0, 0), (-2, 0), (1, 1), (5, 3), (8, 4)])
def test_counter_bindings_and_final_condition_evaluation(key, bound, expected):
    counts = executed_counts(lower(COUNTER, {key: bound}))
    assert counts.get('ts.mul', 0) == expected
    assert counts['ts.add'] == expected + 1


def test_decreasing_inclusive_counter():
    text = COUNTER.replace('%i = %zero', '%i = %arg0').replace('slt, %i, %arg0', 'sge, %i, %zero').replace('arith.addi %j, %two', 'arith.subi %j, %two')
    counts = executed_counts(lower(text, {'%arg0': 4}))
    assert counts['ts.mul'] == 3
    assert counts['ts.add'] == 4


def test_missing_counter_binding_rejected():
    with pytest.raises(ValueError, match='input_dict.*%arg0'):
        lower(COUNTER, {})


def test_nonprogressing_counter_rejected():
    text = COUNTER.replace('arith.addi %j, %two', 'arith.addi %j, %zero')
    with pytest.raises(NotImplementedError, match='step'):
        lower(text, {'arg0': 3})


def test_invariant_expression_bound():
    text = COUNTER.replace('%result = scf.while', '%bound = arith.addi %arg0, %one : i32\n %result = scf.while').replace('slt, %i, %arg0', 'slt, %i, %bound')
    assert executed_counts(lower(text, {'arg0': 4}))['ts.mul'] == 3


def nms_text():
    root = Path(__file__).resolve().parents[6]
    return (root / 'tests/st/ttir/fixtures/nms_while.ttir').read_text()


@pytest.mark.parametrize('bindings,expected', [({'%N': 4}, 4), ({'N': 1}, 1), ({'%N': 0}, 0), ({'%N': 300}, 256), ({}, 256)])
def test_nms_maximum_and_warning(bindings, expected, caplog):
    counts = executed_counts(lower(nms_text(), bindings))
    assert counts.get('ts.reduce_min', 0) == expected
    assert counts['ts.reduce_sum'] == expected + 1
    assert f'maximum {expected} body iterations' in caplog.text
    assert 'actual iterations may be smaller' in caplog.text


def test_nms_result_and_region_names_are_not_collapsed():
    text = lower_while_loops(nms_text(), {'%N': 2}).text
    assert '%count#1' not in text
    assert '%tilesim_while_0_result_1' in text
    assert '%tilesim_while_0_before_4' in text
    assert '%tilesim_while_0_after_4' in text
    assert '%tilesim_while_0_exit_4' in text


def test_mask_that_does_not_remove_candidates_is_rejected():
    text = nms_text().replace('scf.yield %alive_58, %count_59', 'scf.yield %alive_22, %count_59')
    with pytest.raises(NotImplementedError, match='finite counter or NMS'):
        lower(text, {'%N': 4})


def test_unknown_while_is_not_assigned_an_arbitrary_bound():
    text = COUNTER.replace('arith.cmpi slt, %i, %arg0', 'arith.cmpi slt, %arg0, %two')
    with pytest.raises(NotImplementedError, match='finite counter or NMS'):
        lower(text, {'arg0': 4})


def _located_operations(nodes):
    for node in nodes:
        if isinstance(node, MirOp):
            yield node
        if hasattr(node, 'body'):
            yield from _located_operations(node.body)


@pytest.mark.parametrize('prefix', ['', '\n\n'])
def test_while_preserves_original_compute_and_transfer_locations(prefix):
    text = prefix + COUNTER.replace(
        '@counter(%arg0: i32)', '@counter(%arg0: i32, %ptr: tensor<128x!tt.ptr<f32>>)',
    ).replace(
        '%before = arith.addf %x, %x : tensor<128xf32>',
        '%loaded = tt.load %ptr : tensor<128x!tt.ptr<f32>>\n'
        '   %before = arith.addf %loaded, %x : tensor<128xf32>',
    ).replace(
        '%after = arith.mulf %x, %x : tensor<128xf32>',
        '%after = arith.mulf %x, %x : tensor<128xf32>\n'
        '   tt.store %ptr, %after : tensor<128x!tt.ptr<f32>>',
    ).replace(' tt.return', ' %tail = arith.subf %x, %x : tensor<128xf32>\n tt.return')
    original = text.splitlines()
    line_of = lambda fragment: next(i for i, line in enumerate(original, 1) if fragment in line)
    nodes = list(_located_operations(lower(text, {'arg0': 5})))
    assert [n.loc.line for n in nodes if n.op == 'ts.add'] == [line_of('%before =')] * 2
    assert [n.loc.line for n in nodes if n.op == 'ts.mul'] == [line_of('%after =')]
    assert [n.loc.line for n in nodes if n.op == 'ts.sub'] == [line_of('%tail =')]
    copies = [n.loc.line for n in nodes if n.op == 'ts.copy']
    assert copies.count(line_of('tt.load')) == 2
    assert copies.count(line_of('tt.store')) == 1

    lowered = lower_while_loops(text, {'arg0': 5})
    assert len(lowered.source_lines) == len(lowered.text.splitlines())
    for line, source in zip(lowered.text.splitlines(), lowered.source_lines):
        if 'tilesim.alias' in line or 'scf.for' in line or '_bound = ' in line:
            assert source is None


def test_no_while_keeps_source_lines_including_leading_blanks():
    text = '\n\nmodule {\n tt.func public @plain() {\n' + (
        ' %x = arith.constant dense<1.0> : tensor<128xf32>\n'
        ' %y = arith.addf %x, %x : tensor<128xf32>\n tt.return\n }\n}'
    )
    lowered = lower_while_loops(text)
    assert lowered.text == text
    assert lowered.source_lines == tuple(range(1, len(text.splitlines()) + 1))
    nodes = list(_located_operations(lower(text, {})))
    assert [n.loc.line for n in nodes if n.op == 'ts.add'] == [6]
