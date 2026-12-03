"""Configured vector-intrinsic performance prediction."""

from dataclasses import dataclass
import math
from typing import Any

from core.arch.performance.registry import PERFORMANCE_FUNCTIONS
from core.common.entity import CycleType, DType, VecOpType

_PREDICATE_BLOCK_STATE = "PREDICATE_BLOCK"


@dataclass(frozen=True)
class VectorRequest:
    intrinsic: VecOpType | str
    dtype: DType
    cycle_type: CycleType = CycleType.COMPUTING_CYCLES
    no_bank_conflict: bool = False
    repeat: int = 1
    partial_last_repeat: bool = False
    active_elements_last_repeat: int | None = None
    elements_per_repeat: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.intrinsic, VecOpType):
            try:
                intrinsic = VecOpType(self.intrinsic)
            except ValueError:
                intrinsic = VecOpType.from_str(str(self.intrinsic))
            if intrinsic is None:
                raise ValueError(f"Unknown vector intrinsic: {self.intrinsic}")
            object.__setattr__(self, "intrinsic", intrinsic)
        if self.repeat <= 0:
            raise ValueError("Vector repeat must be positive")
        if self.active_elements_last_repeat is not None:
            if self.active_elements_last_repeat <= 0:
                raise ValueError("Active elements in the last repeat must be positive")
            if self.elements_per_repeat is None or self.elements_per_repeat <= 0:
                raise ValueError("Elements per repeat must be positive when active elements are provided")
            if self.active_elements_last_repeat > self.elements_per_repeat:
                raise ValueError("Active elements in the last repeat cannot exceed elements per repeat")


@dataclass(frozen=True)
class VectorPrediction:
    cycles: float
    latency: float
    # Common occupied PIPE_V boundary cost. Mask protocol and the final API
    # observation endpoint are handled by the source-sequence evaluator.
    pipe_barrier_cycles: float = 0.0


def _lookup_dtype(config: dict[str, Any], dtype: DType) -> dict[str, Any] | None:
    return config.get(dtype.desc) or config.get("FP32")


@PERFORMANCE_FUNCTIONS.register("linear_repeat_v1")
def _linear_repeat(request: dict[str, Any], params: dict[str, Any]) -> float:
    return float(params.get("startup_cycles", 0.0)) + float(request["repeat"]) * float(params["cycles_per_beat"])


@PERFORMANCE_FUNCTIONS.register("aligned_repeat_tail_v1")
def _aligned_repeat_tail(request: dict[str, Any], params: dict[str, Any]) -> float:
    """Signed completion correction relative to a full final repeat."""
    active = request["active_elements_last_repeat"]
    width = request["elements_per_repeat"]
    grain = int(params["granule_elements"])
    alignment = int(params["alignment_bytes"])
    if grain <= 0 or alignment <= 0 or not 0 < active <= width:
        raise ValueError("Invalid vector tail geometry")
    work_delta = float(request["computing_cycles"]) * (
        math.ceil(active / grain) / math.ceil(width / grain) - 1
    )
    unaligned = active * request["element_bytes"] % alignment != 0
    return work_delta + float(params["unaligned_cycles"]) * unaligned


def _predict_cycle_models(models: dict[str, dict], request: dict[str, Any]) -> float:
    """Share linear completion parameters across issue, completion and head."""
    cycle_type = CycleType(request["cycle_type"])

    def evaluate(key: str, curve_request: dict[str, Any]) -> float:
        if key not in models and key in {
            CycleType.COMPUTING_CYCLES.value, CycleType.HEAD_CYCLES.value,
        }:
            completion = models[CycleType.COMPLETION_CYCLES.value]
            if completion["model"] != "linear_repeat_v1":
                raise KeyError(f"Nonlinear completion model requires an explicit {key} curve")
            slope = float(completion["cycles_per_beat"])
            if key == CycleType.HEAD_CYCLES.value:
                slope += float(completion.get("startup_cycles", 0))
            curve = {"model": "linear_repeat_v1", "startup_cycles": 0, "cycles_per_beat": slope}
        else:
            curve = models[key]
        return PERFORMANCE_FUNCTIONS.evaluate(curve["model"], curve_request, curve)

    # Predicate-block transitions are independent of the repeat-curve family.
    state = request.get("predicate_state")
    if state is not None and cycle_type in {
        CycleType.COMPUTING_CYCLES, CycleType.COMPLETION_CYCLES,
    }:
        repeat = int(request["repeat"])
        cycles = evaluate(cycle_type.value, request)
        if repeat * state.bytes_per_repeat % state.block_bytes:
            cycles += state.partial_block_cycles
        return cycles

    cycles = evaluate(cycle_type.value, request)
    if cycle_type == CycleType.COMPLETION_CYCLES and request.get("partial_last_repeat", False):
        if request.get("active_elements_last_repeat") is None:
            raise ValueError("Partial completion requires the active tail element count")
        tail_request = {**request, "computing_cycles": evaluate(
            CycleType.COMPUTING_CYCLES.value, {**request, "repeat": 1},
        )}
        cycles += evaluate("tail_cycles", tail_request)
    return cycles


def _legacy_cycle_models(item) -> dict[str, dict]:
    """Translate legacy CSV timings to the same explicit observation curves."""
    def linear(startup, slope):
        return {"model": "linear_repeat_v1", "startup_cycles": startup, "cycles_per_beat": slope}

    computing = item.computing_cycles
    completion = item.completion_cycles if item.completion_cycles is not None else item.head_cycles
    models = {CycleType.COMPLETION_CYCLES.value: linear(completion - computing, computing)}
    if completion != item.head_cycles:
        models[CycleType.HEAD_CYCLES.value] = linear(0, item.head_cycles)
    return models


@PERFORMANCE_FUNCTIONS.register("constant_cycles_v1")
def _constant_cycles(request: dict[str, Any], params: dict[str, Any]) -> float:
    return float(params["cycles"])


@PERFORMANCE_FUNCTIONS.register("exp_fill_v1")
def _exp_fill(request: dict[str, Any], params: dict[str, Any]) -> float:
    repeat = float(request["repeat"])
    limit = params.get("valid_repeat_max")
    if limit is not None and int(request["repeat"]) > int(limit):
        repeat = float(limit)
    return (
        float(params["c0"])
        + float(params["cs"]) * repeat
        + float(params["cf"]) * math.exp(-repeat / float(params["tau"]))
    )


@PERFORMANCE_FUNCTIONS.register("piecewise_repeat_v1")
def _piecewise_repeat(request: dict[str, Any], params: dict[str, Any]) -> float:
    """Predict repeat-dependent vector cycles from measured repeat anchors.

    Some CCE intrinsics are not well represented by a single linear steady-state
    slope. ``VCOPY`` on 910B3 is the current example: small repeats are cheap,
    while large repeats follow a quadratic trend. This model uses measured
    anchor points inside the benchmarked range and an optional quadratic tail
    for extrapolation.
    """

    raw_points = params.get("points") or {}
    if not raw_points:
        raise ValueError("piecewise_repeat_v1 requires non-empty points")
    points = sorted((float(repeat), float(cycles)) for repeat, cycles in raw_points.items())
    repeat = float(request["repeat"])

    for point_repeat, cycles in points:
        if repeat == point_repeat:
            return cycles
    if repeat <= points[0][0]:
        return points[0][1]
    for (lhs_repeat, lhs_cycles), (rhs_repeat, rhs_cycles) in zip(points, points[1:]):
        if lhs_repeat <= repeat <= rhs_repeat:
            ratio = (repeat - lhs_repeat) / (rhs_repeat - lhs_repeat)
            return lhs_cycles + ratio * (rhs_cycles - lhs_cycles)

    tail = params.get("tail") or {}
    if tail.get("model") == "quadratic_repeat_v1":
        cycles = (
            float(tail["a"]) * repeat * repeat
            + float(tail["b"]) * repeat
            + float(tail["c"])
        )
        return max(0.0, cycles)

    lhs_repeat, lhs_cycles = points[-2]
    rhs_repeat, rhs_cycles = points[-1]
    slope = (rhs_cycles - lhs_cycles) / (rhs_repeat - lhs_repeat)
    return rhs_cycles + (repeat - rhs_repeat) * slope


class ConfiguredVectorPredictor:
    def __init__(
        self,
        config: dict[str, Any],
        intrinsics: dict,
        no_bank_conflict_intrinsics: dict,
        clock_mhz: float,
        states: dict | None = None,
    ):
        self._config = config or {}
        self._intrinsics = intrinsics
        self._no_bank_conflict_intrinsics = no_bank_conflict_intrinsics
        self._states = states or {}
        self._clock_mhz = float(clock_mhz)

    def set_clock_mhz(self, clock_mhz: float) -> None:
        if clock_mhz <= 0:
            raise ValueError("Vector clock must be positive")
        self._clock_mhz = float(clock_mhz)

    def predict(self, request: VectorRequest) -> VectorPrediction:
        unsupported = self._config.get("unsupported_intrinsics", {}) or {}
        unsupported_dtypes = unsupported.get(request.intrinsic.name) or unsupported.get(request.intrinsic.value)
        if unsupported_dtypes is not None and (
            "*" in unsupported_dtypes or request.dtype.desc in unsupported_dtypes
        ):
            raise KeyError(
                f"Vector intrinsic {request.intrinsic.value}/{request.dtype.desc} is unsupported by this profile"
            )

        result_state = None if request.no_bank_conflict else (
            self._states.get((request.intrinsic, request.dtype, _PREDICATE_BLOCK_STATE))
            or self._states.get((request.intrinsic, DType.FP32, _PREDICATE_BLOCK_STATE))
        )
        timing_request = {
            "repeat": request.repeat,
            "intrinsic": request.intrinsic.name,
            "dtype": request.dtype.desc,
            "element_bytes": request.dtype.size,
            "cycle_type": request.cycle_type.value,
            "partial_last_repeat": request.partial_last_repeat,
            "active_elements_last_repeat": request.active_elements_last_repeat,
            "elements_per_repeat": request.elements_per_repeat,
            "predicate_state": result_state,
        }
        configured = self._config.get("intrinsics", {}).get(request.intrinsic.name)
        dtype_config = _lookup_dtype(configured, request.dtype) if configured else None
        barrier_profile = dtype_config if not request.no_bank_conflict else None
        barrier_cycles = float((barrier_profile or {}).get(
            "pipe_barrier_cycles", self._config.get("pipe_barrier_cycles", 0.0),
        ))
        if not math.isfinite(barrier_cycles) or barrier_cycles < 0:
            raise ValueError("Vector PIPE_V completion overhead must be finite and non-negative")
        if dtype_config is not None and not request.no_bank_conflict:
            if CycleType.COMPLETION_CYCLES.value in dtype_config:
                cycles = _predict_cycle_models(dtype_config, timing_request)
                return VectorPrediction(cycles=cycles, latency=cycles / self._clock_mhz,
                                        pipe_barrier_cycles=barrier_cycles)
            if request.cycle_type in {
                CycleType.COMPUTING_CYCLES, CycleType.COMPLETION_CYCLES,
            }:
                cycles = PERFORMANCE_FUNCTIONS.evaluate(
                    dtype_config.get("model", "linear_repeat_v1"), timing_request, dtype_config,
                )
                return VectorPrediction(cycles=cycles, latency=cycles / self._clock_mhz,
                                        pipe_barrier_cycles=barrier_cycles)

        table = self._no_bank_conflict_intrinsics if request.no_bank_conflict else self._intrinsics
        item = table.get((request.intrinsic, request.dtype)) or table.get((request.intrinsic, DType.FP32))
        if item is None and request.no_bank_conflict:
            item = self._intrinsics.get((request.intrinsic, request.dtype)) or self._intrinsics.get(
                (request.intrinsic, DType.FP32)
            )
        if item is None:
            raise KeyError(
                f"No vector performance model for {request.intrinsic.value}/{request.dtype.desc}"
            )
        cycles = _predict_cycle_models(_legacy_cycle_models(item), timing_request)
        return VectorPrediction(cycles=cycles, latency=cycles / self._clock_mhz,
                                pipe_barrier_cycles=barrier_cycles)
