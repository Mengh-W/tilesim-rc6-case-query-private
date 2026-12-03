# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Exercise runtime bounds through TTIR lowering and the execution iterator."""
import importlib

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning.subtask_graph import SubTask
from core.common.backend_config import BackendConfig, resolve_backend

pipeline = importlib.import_module('core.pipeline.triton.ttir_to_eng_sim')

TEXT = '''module {
  tt.func public @runtime_loop(%arg0: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %value = arith.constant dense<1.0> : tensor<128xf32>
    %bound = arith.addi %arg0, %c1 : i32
    scf.for %i = %c0 to %bound step %c2 {
      %sum = arith.addf %value, %value : tensor<128xf32>
    }
    tt.return
  }
}'''


def run_iterations(monkeypatch, text, bindings):
    """Use actual lowering/evaluation, isolating unrelated costmodel/arity failures."""
    def count_iterations(module, backend, *, symbols, retain_trace,
                         collect_pipe_utilization, collect_debug_timeline, retain_analysis_inputs=False,
                         collect_small_packets=False):
        task = module.funcs[0].body[0]
        subtask = SubTask('test', 'test', (), {}, 'aiv', 0, 0, task.body)
        evaluator = EventEvaluator(symbols=symbols, retain_trace=retain_trace,
            collect_pipe_utilization=collect_pipe_utilization,
            collect_debug_timeline=collect_debug_timeline)
        return sum(op.op == 'ts.add' for op, _ in evaluator._iter_ops(task.body, subtask))
    monkeypatch.setattr(pipeline, 'mir_module_to_eng_sim', count_iterations)
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N910B1)))
    return pipeline.ttir_to_eng_sim(text, backend, dynamic_shape=bindings)


@pytest.mark.parametrize('key', ['%arg0', 'arg0'])
def test_scalar_binding_changes_composite_loop_trip_count(monkeypatch, key):
    assert run_iterations(monkeypatch, TEXT, {key: 3}) == 2
    assert run_iterations(monkeypatch, TEXT, {key: 7}) == 4


def test_numeric_ssa_binding(monkeypatch):
    assert run_iterations(monkeypatch, TEXT.replace('%arg0', '%16'), {'%16': 5}) == 3


def test_unbound_loop_does_not_silently_run_once(monkeypatch):
    with pytest.raises(ValueError):
        run_iterations(monkeypatch, TEXT, {})


def test_nested_bound_uses_outer_loop_variable(monkeypatch):
    text = TEXT.replace(
        '      %sum = arith.addf %value, %value : tensor<128xf32>',
        '''      scf.for %j = %c0 to %i step %c1 {
        %sum = arith.addf %value, %value : tensor<128xf32>
      }''',
    )
    # Outer indices 0, 2, 4: inner work is 0 + 2 + 4.
    assert run_iterations(monkeypatch, text, {'%arg0': 4}) == 6


def test_ordinary_eng_runs_add_after_three_nested_loops_once(monkeypatch):
    text = '''module {
      tt.func public @nested(%x: tensor<8xf32>) {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        scf.for %i = %c0 to %c2 step %c1 {
          scf.for %j = %c0 to %c2 step %c1 {
            scf.for %k = %c0 to %c2 step %c1 {
              %y = math.exp %x : tensor<8xf32>
            }
          }
        }
        %sum = arith.addf %x, %x : tensor<8xf32>
        tt.return
      }
    }'''
    assert run_iterations(monkeypatch, text, {}) == 1
