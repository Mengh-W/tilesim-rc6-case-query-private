"""The public TTIR entry owns lowering and evaluation for every cost suite."""
import importlib

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, CostModelSelection, CostModelSuite, resolve_backend
from core.frontend.adaptor.ttir.semantics import UnsupportedTTIR
from core.frontend.ir.mir.core import FuncOp, Module
from core.frontend.adaptor.ttir.ttir_utils import TTIRExtraParam

pipeline = importlib.import_module('core.pipeline.triton.ttir_to_eng_sim')


def backend(suite=CostModelSuite.TRITON):
    return resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579),
        costmodel=CostModelSelection(suite=suite)))


def test_lowering_validation_and_evaluation_use_one_module(monkeypatch):
    module, result, calls = Module(), object(), []
    param = TTIRExtraParam(bindings={'epsilon': 1e-6})

    def build(text, resolved_param, resolved_backend, *, dynamic_shape):
        calls.append(('lower', text))
        assert resolved_param.bindings == {'epsilon': 1e-6, 'scale': 0.5}
        assert dynamic_shape == resolved_param.bindings
        return module

    def validate(actual):
        calls.append(('validate', actual))

    def evaluate(actual, resolved_backend, **kwargs):
        calls.append(('evaluate', actual))
        assert actual is module
        assert kwargs['symbols'].values['ttir_scale'] == .5
        return result

    monkeypatch.setattr(pipeline, 'build_mir_from_ttir', build)
    monkeypatch.setattr(pipeline, 'validate_module', validate)
    monkeypatch.setattr(pipeline, 'mir_module_to_eng_sim', evaluate)
    value = pipeline.ttir_to_eng_sim('input', backend(), dynamic_shape={'%scale': .5}, param=param)
    assert value is result
    assert calls == [('lower', 'input'), ('validate', module), ('evaluate', module)]
    assert param.bindings == {'epsilon': 1e-6}  # caller's configuration is not mutated


def test_conflicting_binding_rejected_before_lowering(monkeypatch):
    def must_not_lower(*args):
        pytest.fail('Invalid input contract reached the parser')
    monkeypatch.setattr(pipeline, 'build_mir_from_ttir', must_not_lower)
    with pytest.raises(ValueError, match='Conflicting'):
        pipeline.ttir_to_eng_sim('input', backend(), dynamic_shape={'scale': .5},
            param=TTIRExtraParam(bindings={'scale': .25}))


@pytest.mark.parametrize('suite', [CostModelSuite.TRITON, 'triton', 'TRITON'])
def test_triton_suite_checks_structure_without_report(monkeypatch, suite):
    module = Module(funcs=[FuncOp('kernel')])
    monkeypatch.setattr(pipeline, 'build_mir_from_ttir', lambda *args, **kwargs: module)
    with pytest.raises(UnsupportedTTIR, match='requires TTIR semantic annotations'):
        pipeline.ttir_to_eng_sim('input', backend(suite))


def test_triton_suite_checks_ttir_target():
    text = '''module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
      tt.func public @kernel(%p: !tt.ptr<f32>, %n: i32) {
        tt.return
      }
    }'''
    with pytest.raises(ValueError, match='target conflicts'):
        pipeline.ttir_to_eng_sim(text, backend())
