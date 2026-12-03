"""Keep VFSim 0.4 fallback diagnostics without reusing a prior run's warnings."""
import importlib
import json
from types import SimpleNamespace

import vfsimulator


def test_warning_file_is_forwarded_and_cleared_between_runs(monkeypatch, tmp_path):
    adapter = importlib.import_module('core.backend.vf_costmodel.vf_program')
    program = SimpleNamespace(params={}, config={}, body=[])
    monkeypatch.setattr(adapter, 'vf_ir_to_vfsim_program', lambda _: program)
    monkeypatch.setattr(adapter, 'dtype_fallback_records', lambda _: [])
    warning = {'kind': 'unsupported_isa_op', 'op': 'TEST_UNSUPPORTED'}
    calls = []

    def predict(program, *, out_dir, **kwargs):
        path = tmp_path / 'model_warnings.json'
        assert not path.exists()
        if not calls:
            path.write_text(json.dumps({'instruction_fallback_warnings': [warning]}))
        calls.append(True)
        return {'cycles': 10, 'raw': {}}

    monkeypatch.setattr(vfsimulator, 'predict_from_program', predict)
    segment = SimpleNamespace(body=[object()], attrs={})
    arc = SimpleNamespace(clock_freq=1000)
    first = adapter.predict_vf_latency(segment, arc, out_dir=tmp_path)
    second = adapter.predict_vf_latency(segment, arc, out_dir=tmp_path)
    assert first.metadata['vf_backend_warnings'] == [warning]
    assert 'vf_backend_warnings' not in second.metadata
    assert first.cycles == second.cycles == 10
