import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common import BackendType
from core.common.backend_config import BackendConfig, resolve_backend
from core.pipeline.basic_operator import BasicOperator, OperatorInput, OperatorResult


class InvalidExtraParamOperator(BasicOperator):
    extra_param_class = dict

    @property
    def backend_type(self) -> BackendType:
        return BackendType.ENG

    def _input_check(self):
        return None

    def _dynamic_shape_assign(self):
        return {}

    def run(self):
        raise NotImplementedError


def test_op_input_convert_rejects_extra_param_class_that_is_not_operator_extra_param():
    with pytest.raises(ValueError, match="illegal extra_param format"):
        InvalidExtraParamOperator.op_input_convert({
            "target": BuiltinHardwareTarget(ArchName.N910B1, aic_core_num=1, aiv_core_num=2),
            "input_shapes": [[16]],
            "output_shapes": [[16]],
            "input_dtypes": ["float16"],
            "output_dtypes": ["float16"],
            "extra_param": {},
        })


def test_resolved_backend_cv_group_num_is_the_single_derived_core_group_count():
    backend = resolve_backend(BackendConfig(
        target=BuiltinHardwareTarget(ArchName.N910B1, aic_core_num=4, aiv_core_num=10),
    ))

    assert backend.cv_group_num == 4


def test_append_result_offsets_second_trace_segment():
    left = OperatorResult(
        latency=3.0,
        trace=[{"event_id": 1, "start": 1.0, "end": 3.0, "duration": 2.0, "predecessors": []}],
    )
    right = OperatorResult(
        latency=5.0,
        trace=[{
            "event_id": 1,
            "start": 0.0,
            "end": 5.0,
            "duration": 5.0,
            "predecessors": [{"event_id": 1, "kind": "resource"}],
        }],
    )

    left.append_result(right)

    assert left.latency == 8.0
    assert left.trace[1]["event_id"] == 2
    assert left.trace[1]["start"] == 3.0
    assert left.trace[1]["end"] == 8.0
    assert left.trace[1]["predecessors"][0]["event_id"] == 2
    assert left.tuning_result["trace_segments"] == [{"start": 0.0, "end": 3.0}, {"start": 3.0, "end": 8.0}]
