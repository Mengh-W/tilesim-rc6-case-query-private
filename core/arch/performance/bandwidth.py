"""Configured bandwidth prediction for physical memory paths."""

from dataclasses import dataclass, replace
from math import ceil, expm1, isfinite
import math
from typing import Any

from core.arch.performance.registry import PERFORMANCE_FUNCTIONS
from core.common.entity import CoreType, MemLoc

# Microbenchmark GB/s is decimal: 1 GB/s = 1000 B/us.
_GBPS_TO_BYTES_PER_US = 1000.0


@dataclass(frozen=True)
class SharedHBMConfig:
    """Aggregate decimal GB/s; one total cap, with proportional scaling of native demand."""

    capacity_GBs: float
    allocation: str = "total_demand_proportional"
    group_read_capacity_GBs: float | None = None
    aic_write_capacity_GBs: float | None = None
    aiv_write_capacity_GBs: float | None = None
    scope: str = "all_groups"

    def __post_init__(self):
        if (
            isinstance(self.capacity_GBs, bool)
            or not isinstance(self.capacity_GBs, (int, float))
            or not isfinite(self.capacity_GBs)
            or self.capacity_GBs <= 0
        ):
            raise ValueError("shared_hbm.capacity_GBs must be positive and finite")
        for name in (
            "group_read_capacity_GBs",
            "aic_write_capacity_GBs",
            "aiv_write_capacity_GBs",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    f"shared_hbm.{name} must be positive and finite or None"
                )
        if self.scope != "all_groups":
            raise ValueError(
                "shared_hbm.scope must be all_groups"
            )
        if self.allocation != "total_demand_proportional":
            raise ValueError("shared_hbm.allocation must be total_demand_proportional")


@dataclass(frozen=True)
class BandwidthRequest:
    burst: int
    burst_len: int
    src_mem: MemLoc
    dst_mem: MemLoc
    core_type: CoreType
    core_count: int = 1
    src_stride: int = 0
    dst_stride: int = 0
    # Explicit instruction-specific calibration; None uses the physical path default.
    instruction: str | None = None
    l2_hit_probability: float | None = None

    def __post_init__(self) -> None:
        if self.burst <= 0 or self.burst_len <= 0:
            raise ValueError("Bandwidth burst and burst_len must be positive")
        if self.core_count <= 0:
            raise ValueError("Bandwidth core_count must be positive")
        h = self.l2_hit_probability
        if h is not None:
            if not math.isfinite(h) or not 0 <= h <= 1:
                raise ValueError("l2_hit_probability must be finite and in [0, 1]")
            if self.src_mem != MemLoc.GM or self.dst_mem in {MemLoc.GM, MemLoc.L2}:
                raise ValueError("l2_hit_probability requires a GM-to-local read")

    @property
    def bytes_per_core(self) -> int:
        return self.burst * self.burst_len


@dataclass(frozen=True)
class BandwidthPrediction:
    """Aggregate effective bandwidth (B/us), latency (us), and aggregate bytes."""

    bandwidth: float
    latency: float
    total_bytes: int
    reference_bandwidth: float | None = None
    bandwidth_ratio: float | None = None
    is_small_packet: bool = False
    reference_bytes: int | None = None


@PERFORMANCE_FUNCTIONS.register("startup_hill_peak_v1")
def _startup_hill_peak(request: dict[str, Any], params: dict[str, Any]) -> float:
    """Return aggregate GB/s for startup, Hill-transition, and peak segments."""
    tile_bytes = max(float(request["burst"]) * float(request["burst_len"]), 1.0)
    cores = max(float(request["core_count"]), 1.0)
    startup_limit = float(params.get("startup_max_bytes", 0.0))
    if tile_bytes <= startup_limit:
        startup_us = float(params["startup_us"])
        initial_gbps = tile_bytes * cores / startup_us / _GBPS_TO_BYTES_PER_US
        return min(initial_gbps, float(params["peak_gbps"]))

    vmax = float(params["vmax_gbps"])
    k_tile = float(params["k_tile_bytes"])
    k_cores = float(params["k_cores"])
    n = float(params.get("tile_exponent", 1.0))
    m = float(params.get("core_exponent", 1.0))
    tile_term = tile_bytes ** n / (k_tile ** n + tile_bytes ** n)
    core_term = cores ** m / (k_cores ** m + cores ** m)
    return min(vmax * tile_term * core_term, float(params["peak_gbps"]))


@PERFORMANCE_FUNCTIONS.register("constant_per_core_bandwidth_v1")
def _constant_per_core_bandwidth(request: dict[str, Any], params: dict[str, Any]) -> float:
    return float(params["gbps_per_core"]) * max(float(request["core_count"]), 1.0)


@PERFORMANCE_FUNCTIONS.register("percore_inverse_power_saturation_v1")
def _percore_inverse_power_saturation(request: dict[str, Any], params: dict[str, Any]) -> float:
    """Return aggregate GB/s: b0 * N**(1-alpha) / (1 + (d0/D)**beta).

    D is physical bytes per core and N counts participating AICs/AIVs.
    b0 is the model's large-payload asymptote at N=1. The N-core aggregate
    asymptote is b0 * N**(1-alpha); alpha=1 makes it independent of N.
    Completion calibration uses
    T_us = N*D/(1000*B_aggregate), never summed cross-core durations.

    Optional single_core parameters describe N=1 separately. In that case the
    outer parameters apply to N>1; each domain uses the same original formula.
    """
    data_size = max(float(request["burst"]) * float(request["burst_len"]), 1.0)
    cores = max(float(request["core_count"]), 1.0)
    if cores == 1.0 and "single_core" in params:
        params = params["single_core"]
    b0 = float(params["b0_gbps_per_core"])
    alpha = float(params["core_alpha"])
    d0 = max(float(params.get("d0_bytes", 0.0)), 0.0)
    beta = float(params.get("data_beta", 1.0))
    if beta <= 0:
        raise ValueError("percore_inverse_power_saturation_v1 requires positive data_beta")

    data_term = 1.0 + (d0 / data_size) ** beta
    per_core_gbps = b0 / (cores ** alpha * data_term)
    return per_core_gbps * cores


@PERFORMANCE_FUNCTIONS.register("percore_linear_plateau_v1")
def _percore_linear_plateau(request: dict[str, Any], params: dict[str, Any]) -> float:
    """Aggregate GB/s for a linear rise followed by a constant plateau."""
    d = float(request["burst"]) * float(request["burst_len"])
    n = float(request["core_count"])
    b, t = float(params["peak_gbps_per_core"]), float(params["t0_ns"])
    if not all(isfinite(v) and v > 0 for v in (d, n, b, t)) or not n.is_integer():
        raise ValueError("linear plateau requires positive finite parameters and integer cores")
    return n * min(d / t, b)


@PERFORMANCE_FUNCTIONS.register("percore_quantized_bandwidth_v1")
def _percore_quantized_bandwidth(request: dict[str, Any], params: dict[str, Any]) -> float:
    """Return aggregate GB/s: N*D / max(t0, q*ceil(D/q)/B).

    D=burst*burst_len is physical bytes per core, q is an empirical quantum
    in bytes, B is peak GB/s per core, and t0 is in ns. Bytes/ns equals
    decimal GB/s. Core scaling is linear (alpha=0).

    t0 describes the steady-state throughput floor of a continuous COPY
    loop, not isolated COPY latency. The fitted quantum does not establish
    hardware transfer granularity or validate unmeasured sizes/strides.
    """
    data_size = max(float(request["burst"]) * float(request["burst_len"]), 1.0)
    cores = max(float(request["core_count"]), 1.0)
    peak = float(params["peak_gbps_per_core"])
    floor_ns = float(params["t0_ns"])
    quantum = float(params["quantum_bytes"])
    if not all(isfinite(value) and value > 0 for value in (peak, floor_ns, quantum)):
        raise ValueError(
            "percore_quantized_bandwidth_v1 requires positive finite "
            "peak_gbps_per_core, t0_ns, and quantum_bytes"
        )

    transfer_ns = max(floor_ns, quantum * ceil(data_size / quantum) / peak)
    return cores * data_size / transfer_ns


@PERFORMANCE_FUNCTIONS.register("percore_gated_quantized_latency_v1")
def _percore_gated_quantized_latency(request: dict[str, Any], params: dict[str, Any]) -> float:
    """Return aggregate GB/s for a quantized transfer plus fading small-tile cost.

    Per-core b = D / [q*ceil(D/q)/B + (t0+A*(1-exp(-D/s)))/(1+(D/k)**p)].
    D, q, s and k are bytes; t0 and A are ns; B is decimal GB/s.
    The gate is an empirical description of the same-address ND/DN-to-NZ
    transition, not proof of a hardware algorithm switch or transfer quantum.
    Parameters are shared across calibrated core counts (linear aggregate
    scaling). This continuous-loop fit does not model isolated COPY latency.
    """
    size = float(request["burst"]) * float(request["burst_len"])
    cores = float(request["core_count"])
    peak, quantum, scale, knee, exponent = (float(params[key]) for key in
        ("peak_gbps_per_core", "quantum_bytes", "latency_scale_bytes",
         "transition_bytes", "transition_exponent"))
    floor, rise = float(params["t0_ns"]), float(params["latency_rise_ns"])
    if (not all(isfinite(v) and v > 0 for v in
                (size, cores, peak, quantum, scale, knee, exponent))
            or not cores.is_integer()
            or not all(isfinite(v) and v >= 0 for v in (floor, rise))):
        raise ValueError("gated quantized latency requires positive finite size, integer "
                         "core_count and scales, and nonnegative finite latency terms")
    # Evaluate powers of ratios <= 1 to avoid overflow for a sharp transition.
    if size <= knee:
        gate = 1.0 / (1.0 + (size / knee) ** exponent)
    else:
        ratio = (knee / size) ** exponent
        gate = ratio / (1.0 + ratio)
    latency_ns = (quantum * ceil(size / quantum) / peak
                  + (floor + rise * (-expm1(-size / scale))) * gate)
    return cores * size / latency_ns


@PERFORMANCE_FUNCTIONS.register("percore_short_linear_quantized_completion_v1")
def _percore_short_linear_quantized_completion(request: dict[str, Any], params: dict[str, Any]) -> float:
    """Return aggregate GB/s for the measured L0C-to-UB sawtooth.

    D is bytes/core, B is peak GB/s/core, t0 is ns, and q is bytes.
    T=t0+D/B for D<=q/2; otherwise T=max(t0+D/B,q*ceil(D/q)/B).
    Aggregate bandwidth is N*D/T; core scaling is linear (alpha=0).
    Calibrated on m=16 FP32 NZ-to-ND, single-UB, same-address loops.
    q is an empirical scale and t0 is not isolated COPY latency.
    """
    data_size = max(float(request["burst"]) * float(request["burst_len"]), 1.0)
    cores = max(float(request["core_count"]), 1.0)
    peak = float(params["peak_gbps_per_core"])
    floor_ns = float(params["t0_ns"])
    quantum = float(params["quantum_bytes"])
    if not all(isfinite(value) and value > 0 for value in (peak, floor_ns, quantum)):
        raise ValueError(
            "percore_short_linear_quantized_completion_v1 requires positive finite "
            "peak_gbps_per_core, t0_ns, and quantum_bytes"
        )
    transfer_ns = floor_ns + data_size / peak
    if data_size > quantum / 2:
        transfer_ns = max(transfer_ns, quantum * ceil(data_size / quantum) / peak)
    return cores * data_size / transfer_ns


@PERFORMANCE_FUNCTIONS.register("percore_alignment_latency_dual_ceiling_v1")
def _percore_alignment_latency_dual_ceiling(request: dict[str, Any], params: dict[str, Any]) -> float:
    """Return aggregate GB/s for the measured L0C-to-GM alignment/core effects.

    I=1 for D>4096 and D%2048!=0, otherwise 0. D is physical bytes/core.
    A=b0/N**alpha, U=u0/N**gamma, B=A if I=0 else min(A,U).
    T=(t0+tc*(1-1/N)+s*D/1024)*(1+rho*I) in ns; b=min(B,D/T).
    Return N*b, using a common completion window rather than summed core time.

    Empirical domain: m=16 FP32 NZ-to-ND, same-address GM write loops,
    integer-KiB sizes 1..240 KiB and N=1..28 AICs. The size predicate is
    specific to that geometry; other layouts/strides and off-grid sizes are
    unvalidated. T is an effective loop time, not isolated COPY latency.
    """
    data_size = max(float(request["burst"]) * float(request["burst_len"]), 1.0)
    cores = max(float(request["core_count"]), 1.0)
    aligned_peak = float(params["aligned_b0_GBs"])
    aligned_alpha = float(params["aligned_core_alpha"])
    unaligned_peak = float(params["unaligned_b0_GBs"])
    unaligned_alpha = float(params["unaligned_core_alpha"])
    floor_ns = float(params["t0_ns"])
    core_delta_ns = float(params["core_latency_delta_ns"])
    odd_ratio = float(params["odd_latency_ratio"])
    slope = float(params["latency_slope_ns_per_KiB"])
    if not all(isfinite(value) and value > 0 for value in (aligned_peak, unaligned_peak, floor_ns)):
        raise ValueError(
            "percore_alignment_latency_dual_ceiling_v1 requires positive finite "
            "aligned_b0_GBs, unaligned_b0_GBs, and t0_ns"
        )
    if not all(isfinite(value) and value >= 0 for value in
               (aligned_alpha, unaligned_alpha, core_delta_ns, odd_ratio, slope)):
        raise ValueError(
            "percore_alignment_latency_dual_ceiling_v1 requires nonnegative finite "
            "core exponents, core_latency_delta_ns, odd_latency_ratio, and latency_slope_ns_per_KiB"
        )

    odd_size = data_size > 4096 and data_size % 2048 != 0
    ceiling = aligned_peak / cores ** aligned_alpha
    if odd_size:
        ceiling = min(ceiling, unaligned_peak / cores ** unaligned_alpha)
    transfer_ns = (floor_ns + core_delta_ns * (1 - 1 / cores) + slope * data_size / 1024)
    if odd_size:
        transfer_ns *= 1 + odd_ratio
    return cores * min(ceiling, data_size / transfer_ns)


@PERFORMANCE_FUNCTIONS.register("percore_latency_shared_ceiling_v1")
def _percore_latency_shared_ceiling(request: dict[str, Any], params: dict[str, Any]) -> float:
    """Return aggregate GB/s: min(N*D/(t0+A*(1-exp(-D/s))+D/B), G).

    D=burst*burst_len is bytes/core; t0 and A are ns, s is bytes, B is
    local GB/s/core and G is shared GB/s. A small transfer is latency limited;
    large transfers may reach the shared ceiling earlier at larger N.

    Calibrated on GM->UB sequential, ordered-copy loops with >=256 MiB
    footprint and msprof op whole-kernel timing. These are empirical shape
    terms, not isolated COPY latency or independently measured HBM limits.
    In particular the fitted t0/A decomposition is weakly identified.
    """
    data_size = max(float(request["burst"]) * float(request["burst_len"]), 1.0)
    cores = max(float(request["core_count"]), 1.0)
    local_peak = float(params["local_peak_GBs"])
    floor_ns = float(params["latency_floor_ns"])
    rise_ns = float(params["latency_rise_ns"])
    scale_bytes = float(params["latency_scale_bytes"])
    shared_peak = float(params["shared_peak_GBs"])
    if not all(isfinite(value) and value > 0 for value in
               (local_peak, floor_ns, scale_bytes, shared_peak)):
        raise ValueError(
            "percore_latency_shared_ceiling_v1 requires positive finite "
            "local_peak_GBs, latency_floor_ns, latency_scale_bytes, and shared_peak_GBs"
        )
    if not isfinite(rise_ns) or rise_ns < 0:
        raise ValueError(
            "percore_latency_shared_ceiling_v1 requires nonnegative finite latency_rise_ns"
        )
    transfer_ns = floor_ns + rise_ns * (-expm1(-data_size / scale_bytes)) + data_size / local_peak
    return min(cores * data_size / transfer_ns, shared_peak)


@PERFORMANCE_FUNCTIONS.register("percore_latency_table_v1")
def _percore_latency_table(request: dict[str, Any], params: dict[str, Any]) -> float:
    """Independent curves per measured N; return aggregate decimal GB/s.

    Each entry predicts per-core D/(t0+A*(1-exp(-D/s))+D/B), optionally
    capped by ceiling_GBs. Optional empirical tail terms are only meaningful
    within their calibrated size range. D is bytes/core and latency terms ns.
    Between measured counts interpolate predicted per-core bandwidth, then
    multiply by the requested N. Counts outside the table are rejected.
    """
    data_size = float(request["burst"]) * float(request["burst_len"])
    cores = float(request["core_count"])
    if not isfinite(data_size) or data_size <= 0 or not isfinite(cores) or cores < 1 or not cores.is_integer():
        raise ValueError("percore_latency_table_v1 requires positive size and integer core_count")
    table = {int(key): value for key, value in params.get("per_core", {}).items()}
    if not table or min(table) < 1:
        raise ValueError("percore_latency_table_v1 requires positive per_core keys")
    if cores < min(table) or cores > max(table):
        raise ValueError("core_count is outside the calibrated per_core table")

    def evaluate(item: dict[str, Any]) -> float:
        peak, floor, rise, scale = (float(item[key]) for key in
            ("local_peak_GBs", "latency_floor_ns", "latency_rise_ns", "latency_scale_bytes"))
        if not all(isfinite(v) and v > 0 for v in (peak, floor, scale)) or not isfinite(rise) or rise < 0:
            raise ValueError("per_core latency parameters must be finite and positive (rise may be zero)")
        bandwidth = data_size / (floor + rise * (-expm1(-data_size / scale)) + data_size / peak)
        if "ceiling_GBs" in item:
            ceiling = float(item["ceiling_GBs"])
            if not isfinite(ceiling) or ceiling <= 0:
                raise ValueError("ceiling_GBs must be finite and positive")
            bandwidth = min(bandwidth, ceiling)
        if "tail_strength" in item:
            strength, start, width = (float(item[key]) for key in
                ("tail_strength", "tail_start_bytes", "tail_scale_bytes"))
            if not all(isfinite(v) for v in (strength, start, width)) or strength < 0 or start < 0 or width <= 0:
                raise ValueError("invalid per_core tail parameters")
            bandwidth /= 1 + strength * (max(data_size - start, 0) / width) ** 2
        return bandwidth

    count = int(cores)
    if count in table:
        return cores * evaluate(table[count])
    lower = max(key for key in table if key < cores)
    upper = min(key for key in table if key > cores)
    fraction = (cores - lower) / (upper - lower)
    return cores * ((1 - fraction) * evaluate(table[lower]) + fraction * evaluate(table[upper]))


@PERFORMANCE_FUNCTIONS.register("percore_uniform_curve_v1")
def _percore_uniform_curve(request: dict[str, Any], params: dict[str, Any]) -> float:
    """One curve formula per path, with per-count or shared core-range parameters."""
    model = params["curve_model"]
    allowed = {"percore_linear_plateau_v1", "percore_quantized_bandwidth_v1", "percore_latency_shared_ceiling_v1",
               "percore_gated_quantized_latency_v1"}
    if model not in allowed:
        raise ValueError("Unsupported uniform curve model")
    if ("per_core" in params) == ("core_groups" in params):
        raise ValueError("Specify exactly one of per_core and core_groups")
    if "per_core" in params:
        table = {n: {**p, "model": model} for n, p in params["per_core"].items()}
        return _percore_curve_table(request, {"per_core": table})
    cores = float(request["core_count"])
    if not isfinite(cores) or cores < 1 or not cores.is_integer():
        raise ValueError("core_count must be a positive integer")
    table = {}
    for group in params["core_groups"]:
        low, high = group["min_cores"], group["max_cores"]
        if not isinstance(low, int) or not isinstance(high, int) or low < 1 or high < low:
            raise ValueError("Invalid core group bounds")
        p = {k: v for k, v in group.items() if k not in {"min_cores", "max_cores"}}
        for n in range(low, high + 1):
            if n in table:
                raise ValueError("Overlapping core groups")
            table[n] = {**p, "model": model}
    if int(cores) not in table:
        raise ValueError("core_count is outside the configured groups")
    return _percore_curve_table(request, {"per_core": table})


@PERFORMANCE_FUNCTIONS.register("percore_curve_table_v1")
def _percore_curve_table(request: dict[str, Any], params: dict[str, Any]) -> float:
    """Evaluate an independently fitted single-core curve for each measured N.

    Entries use existing curve functions, evaluated with core_count=1. Their
    decimal GB/s outputs are per-core quantities even when an inner parameter
    is named shared_peak_GBs. Interpolate bandwidth (not fitted parameters) for
    unmeasured integer counts, then multiply by requested N exactly once.
    Size extrapolation follows the curve; only the recorded calibration domain
    is validated. Counts outside the table are rejected.
    """
    cores = float(request["core_count"])
    size = float(request["burst"]) * float(request["burst_len"])
    if (not isfinite(cores) or cores < 1 or not cores.is_integer()
            or not isfinite(size) or size <= 0):
        raise ValueError("percore_curve_table_v1 requires positive size and integer core_count")
    entries = params.get("per_core", {})
    table = {int(key): value for key, value in entries.items()}
    if not table or min(table) < 1 or len(table) != len(entries):
        raise ValueError("percore_curve_table_v1 requires distinct positive per_core keys")
    if cores < min(table) or cores > max(table):
        raise ValueError("core_count is outside the calibrated per_core table")

    def evaluate(count: int) -> float:
        item = table[count]
        model = item["model"]
        # No nested tables or arbitrary recursive model dispatch.
        if model not in {"percore_linear_plateau_v1", "percore_quantized_bandwidth_v1",
                         "percore_latency_shared_ceiling_v1",
                         "percore_gated_quantized_latency_v1"}:
            raise ValueError(f"Unsupported single-core curve model: {model}")
        value = PERFORMANCE_FUNCTIONS.evaluate(model, {**request, "core_count": 1}, item)
        if not isfinite(value) or value <= 0:
            raise ValueError("single-core curve must return positive finite bandwidth")
        return value

    count = int(cores)
    if count in table:
        return cores * evaluate(count)
    lower = max(key for key in table if key < cores)
    upper = min(key for key in table if key > cores)
    weight = (cores - lower) / (upper - lower)
    return cores * ((1 - weight) * evaluate(lower) + weight * evaluate(upper))


@PERFORMANCE_FUNCTIONS.register("table_per_core_bandwidth_v1")
def _table_per_core_bandwidth(request: dict[str, Any], params: dict[str, Any]) -> float:
    cores = int(request["core_count"])
    table = {int(key): float(value) for key, value in params.get("per_core_gbps", {}).items()}
    if cores in table:
        per_core = table[cores]
    elif "default_gbps_per_core" in params:
        per_core = float(params["default_gbps_per_core"])
    elif table:
        nearest = min(table, key=lambda item: abs(item - cores))
        per_core = table[nearest]
    else:
        raise ValueError("Bandwidth table has no default or per-core values")
    return per_core * cores


@PERFORMANCE_FUNCTIONS.register("percore_piecewise_hill_peak_v1")
def _percore_piecewise_hill_peak(request: dict[str, Any], params: dict[str, Any]) -> float:
    """Return aggregate GB/s from per-core-count Hill parameters."""
    tile_bytes = max(float(request["burst"]) * float(request["burst_len"]), 1.0)
    cores = int(request["core_count"])
    table = {int(key): value for key, value in params.get("per_core", {}).items()}
    if not table:
        raise ValueError("percore_piecewise_hill_peak_v1 requires per_core parameters")
    key = cores if cores in table else min(table, key=lambda item: abs(item - cores))
    item = table[key]
    vmax = float(item["vmax_gbps"])
    if tile_bytes >= float(item["knee_99pct_bytes"]):
        return vmax

    floor = float(item["b_floor_gbps"])
    k = float(item["k_bytes"])
    n = float(item["hill_n"])
    tile_term = tile_bytes ** n / (k ** n + tile_bytes ** n)
    return floor + (vmax - floor) * tile_term


@PERFORMANCE_FUNCTIONS.register("percore_three_stage_v1")
def _percore_three_stage(request: dict[str, Any], params: dict[str, Any]) -> float:
    """Return aggregate GB/s from the 910B3 three-stage bandwidth fit.

    The model comes from the dense A2/A3 micro-benchmark suite:
    stage 1 is a concave startup curve for small tiles, stage 2 is a no-floor
    Hill transition, and stage 3 is a constant platform bandwidth.
    """

    tile_bytes = max(float(request["burst"]) * float(request["burst_len"]), 1.0)
    cores = int(request["core_count"])
    table = {int(key): value for key, value in params.get("per_core", {}).items()}
    if not table:
        raise ValueError("percore_three_stage_v1 requires per_core parameters")
    key = cores if cores in table else min(table, key=lambda item: abs(item - cores))
    item = table[key]

    vmax = float(item["vmax_gbps"])
    t1 = float(item["t1_bytes"])
    t2 = float(item["t2_knee_bytes"])
    if tile_bytes <= t1:
        slope = float(item["linear_slope"])
        q = float(item.get("stage1_q", 0.0))
        return max(slope * tile_bytes - q * tile_bytes * tile_bytes, 1e-9)
    if tile_bytes >= t2:
        return vmax

    k = float(item["k_bytes"])
    n = float(item["hill_n"])
    tile_term = tile_bytes ** n / (k ** n + tile_bytes ** n)
    return vmax * tile_term


class ConfiguredBandwidthPredictor:
    def __init__(self, config: dict[str, Any]):
        self._config = config
        self._bandwidth_scale = 1.0
        self._reference_cache = {}
        self._l2_hit_rate: float | None = None  # §84: effective bandwidth via harmonic HIT/MISS blend

    def copy_service_us(self, request: BandwidthRequest) -> float:
        """Approximate payload service from the configured completion curve.

        Gated quantized curves explicitly separate transfer from fading delay:
        use their quantized transfer term, not a derivative across the gate.
        Twice the latency increment from D/2 to D removes a constant startup
        term for other curves. Keep geometry, core count, instruction and cache
        probability. This decomposition is not an independently fitted issue time.
        """

        full = self.predict(request).latency
        path = f"{request.src_mem.value}->{request.dst_mem.value}"
        config = self._service_path_config(path, request)
        h = request.l2_hit_probability
        if h is None and request.src_mem == MemLoc.GM:
            h = self._l2_hit_rate
        hit_path = f"L2->{request.dst_mem.value}"
        hit_config = (
            self._service_path_config(hit_path, request)
            if h is not None and hit_path in self._config["paths"]
            else None
        )
        payload = self._gated_payload_curve(config)
        hit_payload = (
            self._gated_payload_curve(hit_config) if hit_config is not None else None
        )
        if payload is not None or hit_payload is not None:

            def path_service(curve, payload_curve):
                def latency(r, c):
                    return (
                        r.bytes_per_core
                        * r.core_count
                        / (
                            self._predict_gbps(c, r)
                            * _GBPS_TO_BYTES_PER_US
                            * self._bandwidth_scale
                        )
                    )

                completion = latency(request, curve)
                if payload_curve is not None:
                    return min(completion, latency(request, payload_curve))
                if request.burst_len <= 1:
                    return completion
                half = replace(request, burst_len=request.burst_len // 2)
                fraction = 1 - half.bytes_per_core / request.bytes_per_core
                service = (completion - latency(half, curve)) / fraction
                return (
                    min(service, completion)
                    if isfinite(service) and service > 0
                    else completion
                )

            service = path_service(config, payload)
            if hit_config is not None:
                service = (1 - h) * service + h * path_service(hit_config, hit_payload)
            return min(service, full)
        if request.burst_len <= 1:
            return full
        half = replace(request, burst_len=max(1, request.burst_len // 2))
        fraction = 1 - half.bytes_per_core / request.bytes_per_core
        service = (full - self.predict(half).latency) / fraction
        return min(service, full) if isfinite(service) and service > 0 else full

    def _service_path_config(self, path: str, request: BandwidthRequest) -> dict:
        config = self._config["paths"][path]
        if request.instruction is not None and "instructions" in config:
            config = config["instructions"][request.instruction]
        return config

    def _gated_payload_curve(self, config: dict) -> dict | None:
        """Keep the configured quantization, rate and core interpolation intact.

        Zero only the additive delay in T=q*ceil(D/q)/B + delay(D). The
        original completion configuration is never modified. Other curve
        families retain the existing service approximation.
        """
        model = config.get("model", self._config.get("model"))
        if model == "percore_gated_quantized_latency_v1":
            return {**config, "model": model, "t0_ns": 0.0, "latency_rise_ns": 0.0}
        if model == "percore_uniform_curve_v1":
            if config["curve_model"] != "percore_gated_quantized_latency_v1":
                return None
            if "per_core" in config:
                return {
                    **config,
                    "per_core": {
                        n: {**p, "t0_ns": 0.0, "latency_rise_ns": 0.0}
                        for n, p in config["per_core"].items()
                    },
                }
            return {
                **config,
                "core_groups": [
                    {**p, "t0_ns": 0.0, "latency_rise_ns": 0.0}
                    for p in config["core_groups"]
                ],
            }
        if model == "percore_curve_table_v1":
            entries = {
                n: self._gated_payload_curve(p) for n, p in config["per_core"].items()
            }
            if entries and all(p is not None for p in entries.values()):
                return {**config, "per_core": entries}
        return None

    def set_bandwidth_scale(self, scale: float) -> None:
        if scale <= 0:
            raise ValueError("Bandwidth scale must be positive")
        self._bandwidth_scale = float(scale)

    @property
    def l2_hit_rate(self) -> float | None:
        return self._l2_hit_rate

    def set_l2_hit_rate(self, hit_rate: float | None) -> None:
        """Set a global L2 hit rate for equivalent-bandwidth MTE2 adjustment (§84).

        When set (0 < h < 1), every GM->X prediction checks for a corresponding
        L2->X curve and computes harmonic effective bandwidth:
            B_eff = 1 / (h/B_hit + (1-h)/B_miss)
        Pass None to disable (pure MISS, the default).
        """
        if hit_rate is not None and not (0.0 < hit_rate < 1.0):
            raise ValueError("L2 hit rate must be in (0, 1) or None")
        self._l2_hit_rate = hit_rate

    def supports(self, src_mem: MemLoc, dst_mem: MemLoc) -> bool:
        return f"{src_mem.value}->{dst_mem.value}" in self._config.get("paths", {})

    def _predict_gbps(self, path_config: dict, request: BandwidthRequest) -> float:
        """Evaluate the bandwidth model function for a single path config."""
        model = path_config.get("model", self._config.get("model"))
        return PERFORMANCE_FUNCTIONS.evaluate(
            model,
            {
                "burst": request.burst,
                "burst_len": request.burst_len,
                "core_count": request.core_count,
                "src_stride": request.src_stride,
                "dst_stride": request.dst_stride,
            },
            path_config,
        )

    def predict(self, request: BandwidthRequest) -> BandwidthPrediction:
        prediction = self._predict_raw(request)
        path_config = self._config["paths"][f"{request.src_mem.value}->{request.dst_mem.value}"]
        if request.instruction is not None and "instructions" in path_config:
            path_config = path_config["instructions"][request.instruction]
        reference_bytes = path_config.get("small_packet_reference_bytes",
                                         self._config.get("small_packet_reference_bytes", 1024 * 1024))
        if type(reference_bytes) is not int or reference_bytes <= 0:
            raise ValueError("small_packet_reference_bytes must be a positive integer")
        # A standard contiguous large request, preserving path, core count,
        # instruction and HIT probability. Never change actual timing.
        reference_request = replace(request, burst=1, burst_len=reference_bytes, src_stride=0, dst_stride=0)
        key = (reference_request, self._bandwidth_scale, self._l2_hit_rate)
        reference = self._reference_cache.get(key)
        if reference is None:
            reference = self._predict_raw(reference_request).bandwidth
            if not isfinite(reference) or reference <= 0:
                raise ValueError("small packet reference bandwidth must be positive and finite")
            self._reference_cache[key] = reference
        ratio = prediction.bandwidth / reference
        return replace(prediction, reference_bandwidth=reference, bandwidth_ratio=ratio,
                       is_small_packet=ratio < 0.9, reference_bytes=reference_request.bytes_per_core)

    def _predict_raw(self, request: BandwidthRequest) -> BandwidthPrediction:
        if request.l2_hit_probability is not None and self._l2_hit_rate is not None:
            raise ValueError("per-transfer L2 probability conflicts with global L2 hit rate")
        path = f"{request.src_mem.value}->{request.dst_mem.value}"
        try:
            path_config = self._config["paths"][path]
        except KeyError as exc:
            raise KeyError(f"No microarchitecture bandwidth model for physical path {path}") from exc

        # A path without instruction variants uses its single path-level curve.
        # Multi-instruction paths retain strict dispatch (including unknown-name errors).
        if request.instruction is not None and "instructions" in path_config:
            try:
                path_config = path_config["instructions"][request.instruction]
            except KeyError as exc:
                raise KeyError(
                    f"No bandwidth model for instruction {request.instruction} on {path}"
                ) from exc

        aggregate_gbps = self._predict_gbps(path_config, request)

        if request.l2_hit_probability is not None:
            l2_path = f"L2->{request.dst_mem.value}"
            if l2_path not in self._config["paths"]:
                raise KeyError(f"No SDCM hit bandwidth model for physical path {l2_path}")
            l2_config = self._config["paths"][l2_path]
            if request.instruction is not None and "instructions" in l2_config:
                try:
                    l2_config = l2_config["instructions"][request.instruction]
                except KeyError as exc:
                    raise KeyError(
                        f"No bandwidth model for instruction {request.instruction} on {l2_path}"
                    ) from exc
            hit_gbps = self._predict_gbps(l2_config, request)
            if aggregate_gbps <= 0 or hit_gbps <= 0:
                raise ValueError("SDCM requires positive HIT and MISS bandwidths")
            h = request.l2_hit_probability
            aggregate_gbps = 1.0 / (h / hit_gbps + (1 - h) / aggregate_gbps)

        # §84 equivalent bandwidth: if this is a GM->X path, an L2->X curve exists,
        # and a hit rate is configured, blend using harmonic mean.
        if (self._l2_hit_rate is not None
                and request.src_mem == MemLoc.GM
                and aggregate_gbps > 0):
            l2_path = f"{MemLoc.L2.value}->{request.dst_mem.value}"
            l2_config = self._config.get("paths", {}).get(l2_path)
            if l2_config is not None:
                if request.instruction is not None and "instructions" in l2_config:
                    try:
                        l2_config = l2_config["instructions"][request.instruction]
                    except KeyError as exc:
                        raise KeyError(
                            f"No bandwidth model for instruction {request.instruction} on {l2_path}"
                        ) from exc
                hit_gbps = self._predict_gbps(l2_config, request)
                if hit_gbps > 0:
                    h = self._l2_hit_rate
                    aggregate_gbps = 1.0 / (h / hit_gbps + (1.0 - h) / aggregate_gbps)

        if aggregate_gbps <= 0:
            raise ValueError(f"Bandwidth model for {path} returned a non-positive value")
        aggregate_bandwidth = aggregate_gbps * _GBPS_TO_BYTES_PER_US * self._bandwidth_scale
        total_bytes = request.bytes_per_core * request.core_count
        latency = total_bytes / aggregate_bandwidth
        return BandwidthPrediction(
            bandwidth=aggregate_bandwidth,
            latency=latency,
            total_bytes=total_bytes,
        )

    def predict_many(self, requests: list[BandwidthRequest]) -> BandwidthPrediction:
        predictions = [self.predict(request) for request in requests]
        total_latency = sum(item.latency for item in predictions)
        total_bytes = sum(item.total_bytes for item in predictions)
        bandwidth = total_bytes / total_latency if total_latency else float("inf")
        return BandwidthPrediction(bandwidth=bandwidth, latency=total_latency, total_bytes=total_bytes)
