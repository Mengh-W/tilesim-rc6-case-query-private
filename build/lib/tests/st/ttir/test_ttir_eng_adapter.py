"""End-to-end ENG smoke tests: modeled TTIR work must reach nonzero cost events."""
from pathlib import Path

import pytest

from api.operator_api.op_latency_predict import op_latency_predict


def predict(tmp_path, body, **extra_param):
    path = tmp_path / 'compute.ttir'
    path.write_text('module {\n tt.func public @compute() {\n' + body + '\n tt.return\n }\n}')
    return op_latency_predict({
        'op_name': 'TTIR', 'backend_type': 'eng', 'input_dict': {},
        'target': {'type': 'builtin', 'arch': '910B3', 'aiv_core_num': 20},
        'extra_param': {'ttir_path': str(path), **extra_param},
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


@pytest.mark.parametrize('comment', ['', ' // lane < limit'])
def test_eng_compare_with_trailing_comment(tmp_path, comment):
    body = '''%x = arith.constant dense<2> : tensor<64xi32>
%n = arith.constant dense<7> : tensor<64xi32>
%m = arith.cmpi slt, %x, %n : tensor<64xi32>'''
    result = predict(tmp_path, body + comment)
    assert result['tiling_info']['event_summary']['op_counts']['less'] == 1


def test_api_reports_data_dependent_loop_instead_of_latency(tmp_path):
    result = predict(tmp_path, 'scf.while : () -> () {\n scf.condition(%c)\n} do {\n scf.yield\n}')
    assert 'scf.while' in result['error']
    assert 'latency' not in result


def test_eng_counts_ops_after_nested_loops(tmp_path):
    body = '''%zero = arith.constant 0 : index
%one = arith.constant 1 : index
%two = arith.constant 2 : index
%v = arith.constant dense<1.0> : tensor<8xf32>
scf.for %i = %zero to %two step %one {
  scf.for %j = %zero to %two step %one {
    scf.for %k = %zero to %two step %one {
      %inner = math.exp %v : tensor<8xf32>
    }
    %after_k = arith.addf %v, %v : tensor<8xf32>
  }
  %after_j = arith.addf %v, %v : tensor<8xf32>
}
%after_i = arith.addf %v, %v : tensor<8xf32>'''
    counts = predict(tmp_path, body)['tiling_info']['event_summary']['op_counts']
    assert counts['exp'] == 2 * 2 * 2
    assert counts['add'] == 2 * 2 + 2 + 1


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


def test_eng_accepts_input_dict_with_internal_ssa(tmp_path):
    path = tmp_path / 'scale.ttir'
    path.write_text('''module {
  tt.func public @scale(%x: tensor<64xf32>, %factor: f32) {
    %s = tt.splat %factor : f32 -> tensor<64xf32>
    %r = arith.mulf %x, %s : tensor<64xf32>
    tt.return
  }
}''')
    result = op_latency_predict({
        'op_name': 'TTIR', 'backend_type': 'eng', 'input_dict': {'%factor': 0.5, '%r': 32},
        'target': {'type': 'builtin', 'arch': '910B3'},
        'extra_param': {'ttir_path': str(path)},
    })
    assert 'error' not in result, result
    counts = result['tiling_info']['event_summary']['op_counts']
    assert counts['mul'] == 1
    assert 'muls' not in counts


def test_eng_directs_launch_options_to_predict_ttir(tmp_path):
    result = predict(tmp_path, '', grid=[2])
    assert 'predict_ttir' in result['error']
    assert 'latency' not in result
