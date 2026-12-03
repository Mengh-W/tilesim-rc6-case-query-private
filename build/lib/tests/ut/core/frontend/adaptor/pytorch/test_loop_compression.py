import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from core.frontend.adaptor.pytorch.loop_compression import (
    discover_auto_loop,
    repeated_increment_is_stable,
    repeated_region_is_stable,
)
from core.frontend.adaptor.pytorch.pipeline import (
    TheoFrontendConfig,
    _project_loop_result,
    pt_to_mir,
)
from core.pipeline.basic_operator import OperatorResult


class RegularRecurrentLoop(nn.Module):
    def forward(self, x):
        state = torch.zeros_like(x[:, 0])
        output = torch.zeros_like(x)
        for index in range(x.shape[1]):
            state = state + x[:, index]
            output[:, index] = state
        return output


class IterationDependentBranch(nn.Module):
    def forward(self, x):
        output = torch.zeros_like(x)
        for index in range(x.shape[1]):
            if index % 2:
                output[:, index] = x[:, index] + 1
            else:
                output[:, index] = x[:, index]
        return output


class NestedUniformRecurrentLoop(nn.Module):
    def forward(self, x):
        output = torch.zeros_like(x)
        for batch in range(x.shape[0]):
            state = torch.zeros_like(x[batch, 0])
            for index in range(x.shape[1]):
                state = state + x[batch, index]
                output[batch, index] = state
        return output


class NestedNonUniformLoop(nn.Module):
    def forward(self, x):
        state = torch.zeros_like(x[0])
        for length in (16, 24):
            for index in range(length):
                state = state + x[index]
        return state


class RuntimeListIndexedLoop(nn.Module):
    def forward(self, x, offsets):
        bounds = offsets.tolist()
        output = torch.zeros_like(x)
        for batch in range(len(bounds) - 1):
            start, end = bounds[batch], bounds[batch + 1]
            output[start:end] = x[start:end] + 1
        return output


def test_regular_range_loop_is_discovered_without_operator_allowlist():
    inputs = [torch.randn(2, 32, 8)]
    plan = discover_auto_loop(RegularRecurrentLoop(), inputs, min_trip_count=16)

    assert plan is not None
    assert plan.trip_count == 32
    assert plan.induction_variable == "index"
    assert plan.one_iteration_model(*inputs).shape == inputs[0].shape
    assert plan.two_iteration_model(*inputs).shape == inputs[0].shape


def test_iteration_dependent_branch_falls_back_conservatively():
    plan = discover_auto_loop(
        IterationDependentBranch(), [torch.randn(2, 32, 8)], min_trip_count=16,
    )
    assert plan is None


def test_pipeline_builds_constant_size_loop_projection():
    inputs = [torch.randn(2, 32, 8)]
    result = pt_to_mir(
        RegularRecurrentLoop(),
        inputs,
        theo_frontend_config=TheoFrontendConfig(
            frontend="legacy_fx",
            loop_handling="auto",
            loop_min_trip_count=16,
        ),
    )

    assert result.loop_projection is not None
    assert result.loop_projection.trip_count == 32
    report = result.frontend_report["auto_loop"]
    assert report["compressed"] is True
    assert report["state_transfer_policy"] == "conservative_per_iteration"


def test_nested_uniform_loop_collects_all_outer_invocations():
    inputs = [torch.randn(2, 32, 8)]
    plan = discover_auto_loop(
        NestedUniformRecurrentLoop(), inputs, min_trip_count=16,
    )

    assert plan is not None
    assert plan.trip_count == 32
    assert plan.invocation_count == 2
    assert plan.nesting_depth == 1


def test_pipeline_projects_nested_uniform_loop():
    inputs = [torch.randn(2, 32, 8)]
    result = pt_to_mir(
        NestedUniformRecurrentLoop(),
        inputs,
        theo_frontend_config=TheoFrontendConfig(
            frontend="legacy_fx",
            loop_handling="auto",
            loop_min_trip_count=16,
        ),
    )

    assert result.loop_projection is not None
    report = result.frontend_report["auto_loop"]
    assert report["compressed"] is True
    assert report["invocation_count"] == 2
    assert report["nesting_depth"] == 1


def test_nested_nonuniform_loop_falls_back_conservatively():
    plan = discover_auto_loop(
        NestedNonUniformLoop(), [torch.randn(32, 8)], min_trip_count=16,
    )

    assert plan is None


def test_runtime_tolist_indexed_loop_falls_back_conservatively():
    offsets = torch.tensor(
        [0, 8, 9, 10, 17, 25, 32, 35, 41, 48, 50, 58, 64, 69, 72, 80,
         88, 89, 96, 101, 104, 112, 120, 124, 128, 136, 140, 144, 152,
         160, 168, 176, 184],
        dtype=torch.int64,
    )
    plan = discover_auto_loop(
        RuntimeListIndexedLoop(),
        [torch.randn(184, 8), offsets],
        min_trip_count=16,
    )

    assert plan is None


def test_uniform_runtime_tolist_indexed_loop_can_still_compress():
    offsets = torch.arange(0, 33 * 8, 8, dtype=torch.int64)
    plan = discover_auto_loop(
        RuntimeListIndexedLoop(),
        [torch.randn(32 * 8, 8), offsets],
        min_trip_count=16,
    )

    assert plan is not None
    assert plan.trip_count == 32


def test_export_can_resolve_generated_loop_helper_from_owner_module():
    inputs = [torch.randn(2, 32, 8)]
    result = pt_to_mir(
        RegularRecurrentLoop(),
        inputs,
        theo_frontend_config=TheoFrontendConfig(
            frontend="export",
            fallback_to_legacy_fx=False,
            loop_handling="force",
            loop_min_trip_count=16,
        ),
    )

    assert result.frontend_report["frontend"] == "export"
    assert result.frontend_report["auto_loop"]["compressed"] is True
    assert result.loop_projection.trip_count == 32


def test_repeated_region_validator_rejects_non_growth():
    class Node:
        op = "add"
        target = "aten.add.Tensor"
        input_shapes = [(2, 8)]
        output_shapes = [(2, 8)]
        input_dtypes = []
        output_dtypes = []
        kwargs = {}

    stable, diagnostics = repeated_region_is_stable([Node()], [Node()])
    assert stable is False
    assert diagnostics["reason"] == "two-iteration graph did not grow"


def test_increment_validator_rejects_induction_dependent_shapes():
    class Node:
        op = "matmul"
        target = "aten.matmul.default"
        input_dtypes = []
        output_dtypes = []
        kwargs = {}

        def __init__(self, width):
            self.input_shapes = [(4, width), (width, 4)]
            self.output_shapes = [(4, 4)]

    prefix = Node(0)
    suffix = Node(0)
    body1 = Node(1)
    body2 = Node(2)
    body3 = Node(3)

    assert repeated_increment_is_stable(
        [prefix, body1, suffix],
        [prefix, body1, body2, suffix],
        [prefix, body1, body2, body3, suffix],
    ) is False


def test_loop_projection_scales_body_but_charges_launch_once():
    first = OperatorResult(
        aiv_vec_time=0.5, aiv_mte2_time=2.0, aiv_mte3_time=1.0,
        data_transfer={"GM_2_UB": 30.0}, kernel_launch_overhead=2.6,
    )
    second = OperatorResult(
        aiv_vec_time=1.0, aiv_mte2_time=3.0, aiv_mte3_time=2.0,
        data_transfer={"GM_2_UB": 50.0}, kernel_launch_overhead=2.6,
    )

    result = _project_loop_result(first, second, trip_count=4)

    assert result.aiv_vec_time == 2.0
    assert result.aiv_mte2_time == 5.0
    assert result.aiv_mte3_time == 4.0
    assert result.aiv_time == 9.0
    assert result.latency == 9.0
    assert result.data_transfer["GM_2_UB"] == 90.0
    assert result.kernel_launch_overhead == 2.6

    parallel_result = _project_loop_result(
        first, second, trip_count=4, aiv_mte23_parallel=True,
    )
    assert parallel_result.aiv_time == 5.0
    assert parallel_result.latency == 5.0
