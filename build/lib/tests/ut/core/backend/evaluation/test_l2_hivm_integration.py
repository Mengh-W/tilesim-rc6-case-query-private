"""Chronological L2 preparation must retain existing HiVM synchronization."""
import pytest
from core.backend.evaluation.l2_scheduler import SDCMEventEvaluator
from tests.ut.core.backend.evaluation import test_hivm_pipe_sync as pipe
from tests.ut.core.backend.evaluation import test_hivm_shared_state as shared


def prepared_provider(base):
    class Prepared(base):
        def prepare(self, event):
            pass

        def initialize_history(self):
            pass

        def on_start(self, event, start):
            pass
    return Prepared


@pytest.mark.parametrize('name', [
    'test_set_wait_waits_for_source_and_only_blocks_destination',
    'test_pipe_barrier_does_not_serialize_other_pipelines',
    'test_pipe_all_barrier_waits_for_slowest_pipeline',
])
def test_online_preparation_preserves_pipe_contract(monkeypatch, name):
    monkeypatch.setattr(pipe, 'EventEvaluator', SDCMEventEvaluator)
    monkeypatch.setattr(pipe, 'Durations', prepared_provider(pipe.Durations))
    getattr(pipe, name)()


@pytest.mark.parametrize('reverse', [False, True])
def test_shared_state_finishes_preparation_and_matches_streaming(monkeypatch, reverse):
    old, expected = shared.run(shared.text(), reverse=reverse)
    monkeypatch.setattr(shared, 'EventEvaluator', SDCMEventEvaluator)
    monkeypatch.setattr(shared, 'Durations', prepared_provider(shared.Durations))
    evaluator, result = shared.run(shared.text(), reverse=reverse)
    assert evaluator.online_profile['l2_event_count'] == len(expected.events)
    assert result.operator_result.latency == expected.operator_result.latency > 0
    assert result.timings == expected.timings
    assert evaluator._fast_mode_metadata['hivm_shared_state'] == old._fast_mode_metadata['hivm_shared_state']
