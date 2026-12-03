"""The shared parser and THEO-only scope/loop conversion have separate contracts."""
from pathlib import Path

from ops.theo.common.adaptors.ttir import triton_op

from api.operator_api.op_latency_predict import op_latency_predict
from core.frontend.adaptor.ttir.events import InstEvent, TensorData
from core.frontend.adaptor.ttir.loop_analyzer import create_mlir_loop_calculator
from core.frontend.adaptor.ttir.loop_expansion_theo import expand_all_loops
from core.frontend.adaptor.ttir.parser import extract_arith_operations_as_tensor_data
from core.frontend.adaptor.ttir.parser_theo import analyze_mlir_code
from core.backend.theoretical_costmodel.basic_stage_roofline import basic_cost_api


SOURCE = Path(__file__).resolve().parents[6] / 'examples/api/operator_api/ttir_examples/ttir_code/small_packets.ttir'


def test_theo_window_does_not_limit_shared_parser():
    text = SOURCE.read_text()
    full = extract_arith_operations_as_tensor_data(text)
    theo = analyze_mlir_code(text)
    assert len(full) > len(theo)
    assert [e.inst_name for e in theo] == ['MTE2', 'MTE2', 'VADD', 'MTE3']
    assert all(isinstance(e, InstEvent) for e in full + theo)
    assert basic_cost_api.InstEvent is InstEvent
    assert basic_cost_api.TensorData is TensorData


def test_theo_counted_loop_expansion():
    text = '''module {
 tt.func public @test() {
 %c0 = arith.constant 0 : i32
 %c1 = arith.constant 1 : i32
 %c2 = arith.constant 2 : i32
 scf.for %i = %c0 to %c2 step %c1 {
 %x = arith.addi %c1, %c2 : i32
 }
 tt.return
 }
}'''
    formulas = create_mlir_loop_calculator(text, 20)['formulas']
    expanded = expand_all_loops(text, formulas, {})
    assert 'scf.for' not in expanded
    assert expanded.count('%x = arith.addi') == 2


def test_theo_public_prediction_after_parser_move(monkeypatch):
    # Isolate parsing/dispatch from the existing GM->L2 cost-model configuration.
    calls = []
    def cost(events, tile_num, arch, level):
        calls.append(events)
        assert [e.inst_name for e in events] == ['MTE2', 'MTE2', 'VADD', 'MTE3']
        assert tile_num == 1 and level.value == 2
        return 4., 2., 1., 1.
    monkeypatch.setattr(triton_op, 'get_ttir_op_time', cost)
    result = op_latency_predict({
        'op_name': 'TTIR', 'backend_type': 'theo', 'input_dict': {},
        'target': {'type': 'builtin', 'arch': '910B3', 'aiv_core_num': 20},
        'extra_param': {'ttir_path': str(SOURCE), 'model_level': 2},
    })
    assert 'error' not in result, result
    assert result['latency'] > 0
    assert len(calls) == 1
