"""Reject malformed public MIR before the walker silently drops state."""
import pytest
from core.frontend.ir.mir.core import ForOp, IndexVar, MirOp, WhileOp
from core.frontend.ir.mir.scalar import ScalarAssign, ScalarCarry, ScalarSnapshot, WhileControl


@pytest.mark.parametrize('effect', [{}, 'assignment', 1])
def test_reject_untyped_scalar_effect(effect):
    with pytest.raises(TypeError, match='scalar_effect'):
        MirOp('ts.scalar_aiv', scalar_effect=effect)


@pytest.mark.parametrize('carries', [None, ({'name': 'x'},)])
def test_reject_untyped_carry(carries):
    with pytest.raises(TypeError, match='scalar_carries'):
        ForOp(IndexVar('i'), 0, 2, scalar_carries=carries)


@pytest.mark.parametrize('names,results', [(('x', 'x'), ('a', 'b')), (('x', 'y'), ('a', 'a'))])
def test_reject_duplicate_carry_bindings(names, results):
    carries = tuple(ScalarCarry(n, 0, n, r) for n, r in zip(names, results))
    with pytest.raises(ValueError, match='distinct'):
        ForOp(IndexVar('i'), 0, 2, scalar_carries=carries)


def test_carry_cannot_be_overwritten_by_induction_variable():
    with pytest.raises(ValueError, match='induction variable'):
        ForOp(IndexVar('i'), 0, 2, scalar_carries=(ScalarCarry('i', 7, 'i', 'result'),))


def test_while_cannot_silently_ignore_for_carries():
    control = WhileControl((), (), 0, False, (), (), (), ())
    with pytest.raises(ValueError, match='WhileControl'):
        WhileOp(IndexVar('i'), 0, 0, scalar_carries=(ScalarCarry('x', 0, 'x', 'r'),), control=control)


def test_valid_scalar_contracts_are_preserved():
    for effect in (None, ScalarAssign('x', 1), ScalarSnapshot('snap', 'source', 0, 1)):
        assert MirOp('ts.scalar_aiv', scalar_effect=effect).scalar_effect is effect
    carries = (ScalarCarry('x', 0, 'x + 1', 'x'), ScalarCarry('y', 1, 'x', 'y'))
    assert ForOp(IndexVar('i'), 0, 3, scalar_carries=carries).scalar_carries == carries
    control = WhileControl((0,), ('x',), 0, 'x < 2', ('x',), ('y',), ('y + 1',), ('r',))
    assert WhileOp(IndexVar('i'), 0, 0, control=control).control is control


def test_scalar_normalization_preserves_typed_carries_on_second_pass():
    from core.frontend.adaptor.hivm.scalar_mir import normalize_scalar_control
    from core.frontend.ir.mir.core import Module, FuncOp
    loop = ForOp(IndexVar('i'), 0, 2, attrs={'hivm_scalar_carries': [
        {'name': 'x', 'init': 1, 'yield': 'x + 1', 'result': 'r'}]})
    module = Module(funcs=[FuncOp('entry', body=[loop])])
    normalize_scalar_control(module)
    expected = module.funcs[0].body[0].scalar_carries
    normalize_scalar_control(module)
    assert module.funcs[0].body[0].scalar_carries == expected
    assert expected == (ScalarCarry('x', 1, 'x + 1', 'r'),)


def test_scalar_normalization_validates_duplicate_raw_carries():
    from core.frontend.adaptor.hivm.scalar_mir import normalize_scalar_control
    from core.frontend.ir.mir.core import Module, FuncOp
    carry = {'name': 'x', 'init': 1, 'yield': 'x + 1', 'result': 'r'}
    loop = ForOp(IndexVar('i'), 0, 2, attrs={'hivm_scalar_carries': [carry, carry]})
    with pytest.raises(ValueError, match='distinct'):
        normalize_scalar_control(Module(funcs=[FuncOp('entry', body=[loop])]))
