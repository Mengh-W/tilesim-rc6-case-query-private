"""Public MIR tools must preserve typed control-flow diagnostics and invariants."""
from dataclasses import replace
import pytest
from core.frontend.ir.mir.core import ForOp, FuncOp, IndexVar, MirOp, Module, WhileOp
from core.frontend.ir.mir.scalar import ScalarAssign, ScalarCarry, ScalarSnapshot, WhileControl
from core.frontend.ir.mir.printer import module_to_text
from core.frontend.ir.mir.verifier import VerificationError, verify_module, verify_op


def while_node():
    return WhileOp(IndexVar('unused'), 0, 0, body=[
        MirOp('ts.scalar_aiv', scalar_effect=ScalarAssign('next', 'n + 1')),
        MirOp('ts.scalar_aiv', scalar_effect=ScalarSnapshot('snap', 'data', 0, 2)),
    ], control=WhileControl((0,), ('n',), 1, 'next < 3', ('next',), ('x',), ('x',), ('result',), 17))


def test_printer_distinguishes_while_regions_and_preserves_scalar_state():
    node = while_node()
    loop = ForOp(IndexVar('i'), 0, 2, scalar_carries=(ScalarCarry('sum', 0, 'sum + i', 'total'),))
    text = module_to_text(Module(funcs=[FuncOp('probe', body=[node, loop])]))
    assert 'ts.while (n=0) -> (result) max_iterations=17' in text
    assert 'ts.for unused' not in text
    assert 'ts.condition next < 3 forward=(next)' in text
    assert 'after (x)' in text and 'ts.yield (x)' in text
    assert text.index('scalar.assign next = n + 1') < text.index('ts.condition') < text.index('after (x)')
    assert 'scalar.snapshot snap = data start=0 count=2' in text
    assert 'carries=(sum=0 -> total)' in text and 'ts.yield (sum + i)' in text
    assert node.control.before_count == 1  # Printing must not rewrite the tree.


@pytest.mark.parametrize('mutation', ['missing_control', 'bad_split', 'ignored_carries', 'duplicate_carries', 'untyped_carry'])
def test_verifier_rejects_contracts_corrupted_after_construction(mutation):
    node = while_node()
    if mutation == 'missing_control':
        node.control = None
    elif mutation == 'bad_split':
        node.control = replace(node.control, before_count=3)
    elif mutation == 'ignored_carries':
        node.scalar_carries = (ScalarCarry('a', 0, 'a', 'b'),)
    else:
        node = ForOp(IndexVar('i'), 0, 2)
        carry = ScalarCarry('a', 0, 'a', 'b')
        node.scalar_carries = (carry, carry) if mutation == 'duplicate_carries' else ({'name': 'a'},)
    with pytest.raises(VerificationError, match='invalid scalar/control contract'):
        verify_module(Module(funcs=[FuncOp('probe', body=[node])]))


def test_verifier_rejects_mutated_scalar_effect_even_when_called_directly():
    node = MirOp('ts.scalar_aiv')
    node.scalar_effect = {'result': 'x', 'expression': 1}
    with pytest.raises(VerificationError, match='scalar_effect'):
        verify_op(node)


def test_verifier_accepts_symbolic_scalar_and_while_contracts_without_mutating():
    node = while_node()
    control = node.control
    verify_module(Module(funcs=[FuncOp('probe', body=[node])]))
    assert node.control is control
