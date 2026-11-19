"""End-to-end ENG smoke tests: modeled TTIR work must reach nonzero cost events."""
from pathlib import Path

import pytest

from api.operator_api.op_latency_predict import op_latency_predict


def predict(tmp_path, body):
    path = tmp_path / 'compute.ttir'
    path.write_text('module {\n tt.func public @compute() {\n' + body + '\n tt.return\n }\n}')
    return op_latency_predict({
        'op_name': 'TTIR', 'backend_type': 'eng', 'input_dict': {},
        'target': {'type': 'builtin', 'arch': '910B3', 'aiv_core_num': 20},
        'extra_param': {'ttir_path': str(path)},
    })


@pytest.mark.parametrize('body,expected', [
    ('''%x = arith.constant dense<1.5> : tensor<128xf32>
%floored = math.floor %x : tensor<128xf32>
%converted = arith.fptosi %floored : tensor<128xf32> to tensor<128xi32>
%float = arith.sitofp %converted : tensor<128xi32> to tensor<128xf32>
%absolute = math.absf %float : tensor<128xf32>
%minimum = arith.minnumf %absolute, %x : tensor<128xf32>''', {'floor': 1, 'cast': 2, 'abs': 1, 'min': 1}),
    ('''%x = arith.constant dense<7> : tensor<128xi32>
%i = arith.constant dense<0> : tensor<128xi32>
%g = tt.gather %x[%i] {axis = 0 : i32} : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi32>
%xor = arith.xori %g, %x : tensor<128xi32>
%v = arith.minsi %xor, %x : tensor<128xi32>''', {'gather': 1, 'bitwise_or': 1, 'bitwise_and': 2, 'bitwise_not': 1, 'min': 1}),
    ('''%x = arith.constant dense<7> : tensor<128xi32>
%r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
^bb0(%a: i32, %b: i32):
  %v = arith.minsi %a, %b : i32
  tt.reduce.return %v : i32
}) : (tensor<128xi32>) -> i32''', {'reduce_min': 1}),
])
def test_ttir_compute_reaches_costmodel(tmp_path, body, expected):
    result = predict(tmp_path, body)
    assert 'error' not in result, result
    events = result['tiling_info']['event_summary']
    for opcode, count in expected.items():
        assert events['op_counts'][opcode] == count
        assert events['op_durations'][opcode] > 0
    assert result['kernel_body_latency'] > 0


def test_api_reports_data_dependent_loop_instead_of_latency(tmp_path):
    result = predict(tmp_path, 'scf.while : () -> () {\n scf.condition(%c)\n} do {\n scf.yield\n}')
    assert 'scf.while' in result['error']
    assert 'latency' not in result


@pytest.mark.parametrize('n', [0, 1, 4])
def test_nms_uses_existing_case_sensitive_input_dict(n, caplog):
    result = op_latency_predict({
        'op_name': 'TTIR', 'backend_type': 'eng', 'input_dict': {'%N': n, '%THRESHOLD': 0.5},
        'target': {'type': 'builtin', 'arch': '910B3', 'aiv_core_num': 20},
        'extra_param': {'ttir_path': str(Path(__file__).parent / 'fixtures/nms_while.ttir')},
    })
    assert 'error' not in result, result
    counts = result['tiling_info']['event_summary']['op_counts']
    assert counts.get('reduce_min', 0) == n
    assert counts['reduce_sum'] == n + 1
    assert f'maximum {n} body iterations' in caplog.text
