"""Physical transfer completion models.

A request moves D = burst * burst_len bytes on each of N cores. For a common
completion time T in ns, aggregate GB/s is N*D/T. Registered functions return
this rate; BandwidthPrediction exposes the completion time in microseconds.
"""

from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass, replace
from math import ceil, expm1, isfinite
import math
from typing import Any

from core.arch.bandwidth_config import (
    ALIGNMENT_CURVE, ALL_CORES, BandwidthConfig, CompletionCurveParameters,
)
from core.arch.performance.registry import PERFORMANCE_FUNCTIONS
from core.common.entity import CoreType, MemLoc

# Microbenchmark GB/s is decimal: 1 GB/s = 1000 B/us.
_GBPS_TO_BYTES_PER_US = 1000.0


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
    # Requested payload occupancy in microseconds, excluding modeled startup.
    service_us: float | None = None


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


@PERFORMANCE_FUNCTIONS.register("percore_alignment_latency_dual_ceiling_v1")
def _percore_alignment_latency_dual_ceiling(request: dict[str, Any], params: dict[str, Any]) -> float:
    """Return aggregate GB/s for the measured L0C-to-GM alignment/core effects.

    I=1 for D>4096 and D%2048!=0, otherwise 0. D is physical bytes/core.
    A=b0/N**alpha, U=u0/N**gamma, B=A if I=0 else min(A,U).
    The latency term is L=(t0+tc*(1-1/N)+s*D/1024)*(1+rho*I) in ns.
    Completion time is max(L,D/B); all N cores share this completion window.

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
    """Compute aggregate GB/s for N cores each completing D bytes in T ns.

    The latency side is t0 + A*(1-exp(-D/s)) + D/local_peak_GBs. The rise
    and the local transfer term are optional. The throughput side requires at
    least Q/peak_gbps_per_core ns. Q is D rounded up to quantum_bytes above
    quantize_after_bytes (default 0), otherwise D. With a quantum, the
    throughput peak defaults to the local peak. All rates are decimal GB/s.

    The larger duration determines completion. A shared ceiling caps the
    aggregate rate; a fitted tail further slows large transfers. Core-count
    tables evaluate each row at N=1 before combining per-core rates.
    """
    # Offline callers can invoke the registry directly with an unparsed coefficient row.
    if not isinstance(params, CompletionCurveParameters):
        params = CompletionCurveParameters(params)
    size = float(request["burst"]) * float(request["burst_len"])
    cores = float(request["core_count"])
    if (not isfinite(size) or size <= 0 or not isfinite(cores) or cores < 1
            or not cores.is_integer()):
        raise ValueError("completion curve requires positive finite size and integer core_count")
    latency_ns = params["latency_floor_ns"]
    if "latency_rise_ns" in params or "latency_scale_bytes" in params:
        rise_ns = float(params["latency_rise_ns"])
        if not isfinite(rise_ns) or rise_ns < 0:
            raise ValueError("latency_rise_ns must be nonnegative finite")
        scale = params["latency_scale_bytes"]
        latency_ns += rise_ns * (-expm1(-size / scale))

    local_peak = None
    if "local_peak_GBs" in params:
        local_peak = params["local_peak_GBs"]
        latency_ns += size / local_peak
    throughput_peak = None
    if "peak_gbps_per_core" in params:
        throughput_peak = params["peak_gbps_per_core"]
    if local_peak is None and throughput_peak is None:
        raise ValueError("completion curve requires local_peak_GBs or peak_gbps_per_core")

    if "quantize_after_bytes" in params and "quantum_bytes" not in params:
        raise ValueError("quantize_after_bytes requires quantum_bytes")
    if "quantum_bytes" in params:
        quantum = params["quantum_bytes"]
        threshold = float(params.get("quantize_after_bytes", 0))
        if not isfinite(threshold) or threshold < 0:
            raise ValueError("quantize_after_bytes must be nonnegative finite")
        charged_bytes = quantum * ceil(size / quantum) if size > threshold else size
        if throughput_peak is None:
            throughput_peak = local_peak
        latency_ns = max(latency_ns, charged_bytes / throughput_peak)
        bandwidth = cores * size / latency_ns
    elif throughput_peak is not None:
        # Preserve the unrounded plateau's arithmetic at the small-packet cutoff.
        bandwidth = cores * min(size / latency_ns, throughput_peak)
    else:
        bandwidth = cores * size / latency_ns

    if "shared_peak_GBs" in params:
        bandwidth = min(bandwidth, params["shared_peak_GBs"])
    if "tail_strength" in params:
        strength = float(params["tail_strength"])
        start = float(params["tail_start_bytes"])
        width = float(params["tail_scale_bytes"])
        if not all(isfinite(v) for v in (strength, start, width)) or strength < 0 or start < 0 or width <= 0:
            raise ValueError("invalid per_core tail parameters")
        bandwidth /= 1 + strength * (max(size - start, 0) / width) ** 2
    return bandwidth


class ConfiguredBandwidthPredictor:
    def __init__(self, config: dict[str, Any]):
        self._config = config if isinstance(config, BandwidthConfig) else BandwidthConfig(config)
        self._bandwidth_scale = 1.0
        self._reference_cache = {}
        self._l2_hit_rate: float | None = None  # §84: effective bandwidth via harmonic HIT/MISS blend

    def _service_us(self, request: BandwidthRequest, full: float) -> float:
        """Approximate payload service from the configured completion curve.

        Gated quantized curves explicitly separate transfer from fading delay:
        use their quantized transfer term, not a derivative across the gate.
        Twice the latency increment from D/2 to D removes a constant startup
        term for other curves. Keep geometry, core count, instruction and cache
        probability. This decomposition is not an independently fitted issue time.
        """

        path = f"{request.src_mem.value}->{request.dst_mem.value}"
        config = self._path_config(path, request.instruction)
        h = request.l2_hit_probability
        if h is None and request.src_mem == MemLoc.GM:
            h = self._l2_hit_rate
        hit_path = f"L2->{request.dst_mem.value}"
        hit_config = (
            self._path_config(hit_path, request.instruction)
            if h is not None and hit_path in self._config["paths"]
            else None
        )
        if config["cores"].gated or (hit_config is not None and hit_config["cores"].gated):

            def path_service(curve, completion=None):
                def latency(r, *, payload_only=False):
                    gbps = self._predict_gbps(curve, r, payload_only=payload_only)
                    return r.bytes_per_core * r.core_count / (
                        gbps * _GBPS_TO_BYTES_PER_US * self._bandwidth_scale
                    )

                if completion is None:
                    completion = latency(request)
                if curve["cores"].gated:
                    return min(completion, latency(request, payload_only=True))
                if request.burst_len <= 1:
                    return completion
                half = replace(request, burst_len=request.burst_len // 2)
                fraction = 1 - half.bytes_per_core / request.bytes_per_core
                service = (completion - latency(half)) / fraction
                return (
                    min(service, completion)
                    if isfinite(service) and service > 0
                    else completion
                )

            service = path_service(config, full if hit_config is None else None)
            if hit_config is not None:
                service = (1 - h) * service + h * path_service(hit_config)
            return min(service, full)
        if request.burst_len <= 1:
            return full
        half = replace(request, burst_len=max(1, request.burst_len // 2))
        fraction = 1 - half.bytes_per_core / request.bytes_per_core
        service = (full - self.predict(half).latency) / fraction
        return min(service, full) if isfinite(service) and service > 0 else full

    def _path_config(self, path: str, instruction: str | None) -> dict:
        try:
            path_config = self._config["paths"][path]
        except KeyError as exc:
            raise KeyError(f"No microarchitecture bandwidth model for physical path {path}") from exc
        variants = path_config["intrinsic"]
        if instruction is None:
            return variants["default"]
        if len(variants) == 1 and "default" in variants and not path_config.get("strict_instructions"):
            return variants["default"]
        try:
            return variants[instruction]
        except KeyError as exc:
            raise KeyError(f"No bandwidth model for instruction {instruction} on {path}") from exc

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

    def _predict_gbps(self, config: dict, request: BandwidthRequest, *, payload_only=False) -> float:
        """Evaluate a universal fit, a measured core count, or two adjacent fits."""
        geometry = {
            "burst": request.burst,
            "burst_len": request.burst_len,
            "core_count": request.core_count,
            "src_stride": request.src_stride,
            "dst_stride": request.dst_stride,
        }
        cores = config["cores"]
        model = config["model"]

        def evaluate(params, curve, count):
            if payload_only:
                # The gated model's payload excludes its additive startup and rise terms.
                params = {**params, "t0_ns": 0.0, "latency_rise_ns": 0.0}
            geometry["core_count"] = count
            return PERFORMANCE_FUNCTIONS.evaluate(curve, geometry, params)

        if ALL_CORES in cores:
            params = cores[ALL_CORES]
            return evaluate(params, params.get("model", model), request.core_count)

        count = request.core_count
        if not float(count).is_integer() or count < 1 or not isfinite(request.bytes_per_core):
            raise ValueError("core-count selection requires positive size and integer core_count")

        def calibrated_rate(measured_count, *, per_core=False):
            params = cores[measured_count]
            curve = params.get("model", model)
            # Alignment fits model the measured N-core transfer directly. The other
            # calibration rows describe one core, including any fitted bandwidth cap.
            evaluated_count = measured_count if curve == ALIGNMENT_CURVE else 1
            rate = evaluate(params, curve, evaluated_count)
            if not isfinite(rate) or rate <= 0:
                raise ValueError("bandwidth curve must return positive finite bandwidth")
            if per_core:
                return rate / evaluated_count
            return rate if measured_count == evaluated_count else measured_count * rate

        if count in cores:
            return calibrated_rate(count)
        if cores.policy == "exact":
            raise ValueError("core_count is outside the configured groups")

        anchors = cores.anchors
        pos = bisect_left(anchors, count)
        if cores.policy == "nearest_aggregate":
            neighbors = anchors[max(0, pos - 1):pos + 1]
            # On a tie use the first row in the calibration file.
            nearest = min(neighbors, key=lambda n: (abs(n - count), cores.order[n]))
            return calibrated_rate(nearest)
        if pos == 0 or pos == len(anchors):
            raise ValueError("core_count is outside the calibrated per_core table")
        lower, upper = anchors[pos - 1], anchors[pos]
        weight = (count - lower) / (upper - lower)
        return count * ((1 - weight) * calibrated_rate(lower, per_core=True)
                        + weight * calibrated_rate(upper, per_core=True))

    def predict(self, request: BandwidthRequest) -> BandwidthPrediction:
        path = f"{request.src_mem.value}->{request.dst_mem.value}"
        path_config = self._path_config(path, request.instruction)
        prediction = self._predict_raw(request, path_config)
        reference_bytes = path_config.get("small_pkt_bytes", self._config["small_pkt_bytes"])
        if type(reference_bytes) is not int or reference_bytes <= 0:
            raise ValueError("small_packet_reference_bytes must be a positive integer")
        # A standard contiguous large request, preserving path, core count,
        # instruction and HIT probability. Never change actual timing.
        reference_request = replace(request, burst=1, burst_len=reference_bytes, src_stride=0, dst_stride=0)
        key = (reference_request, self._bandwidth_scale, self._l2_hit_rate)
        reference = self._reference_cache.get(key)
        if reference is None:
            reference = self._predict_raw(reference_request, path_config).bandwidth
            if not isfinite(reference) or reference <= 0:
                raise ValueError("small packet reference bandwidth must be positive and finite")
            self._reference_cache[key] = reference
        ratio = prediction.bandwidth / reference
        return replace(prediction, reference_bandwidth=reference, bandwidth_ratio=ratio,
                       is_small_packet=ratio < 0.9, reference_bytes=reference_request.bytes_per_core)

    def _predict_raw(self, request: BandwidthRequest, path_config: dict) -> BandwidthPrediction:
        if request.l2_hit_probability is not None and self._l2_hit_rate is not None:
            raise ValueError("per-transfer L2 probability conflicts with global L2 hit rate")
        aggregate_gbps = self._predict_gbps(path_config, request)

        if request.l2_hit_probability is not None:
            l2_path = f"L2->{request.dst_mem.value}"
            if l2_path not in self._config["paths"]:
                raise KeyError(f"No SDCM hit bandwidth model for physical path {l2_path}")
            l2_config = self._path_config(l2_path, request.instruction)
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
            if l2_path in self._config["paths"]:
                l2_config = self._path_config(l2_path, request.instruction)
                hit_gbps = self._predict_gbps(l2_config, request)
                if hit_gbps > 0:
                    h = self._l2_hit_rate
                    aggregate_gbps = 1.0 / (h / hit_gbps + (1.0 - h) / aggregate_gbps)

        if aggregate_gbps <= 0:
            path = f"{request.src_mem.value}->{request.dst_mem.value}"
            raise ValueError(f"Bandwidth model for {path} returned a non-positive value")
        aggregate_bandwidth = aggregate_gbps * _GBPS_TO_BYTES_PER_US * self._bandwidth_scale
        total_bytes = request.bytes_per_core * request.core_count
        latency = total_bytes / aggregate_bandwidth
        return BandwidthPrediction(
            bandwidth=aggregate_bandwidth,
            latency=latency,
            total_bytes=total_bytes,
        )

    def predict_many(
        self,
        requests: BandwidthRequest | Iterable[BandwidthRequest],
        *,
        include_service: bool = False,
    ) -> BandwidthPrediction:
        """Predict serial completion and, when requested, total payload occupancy (µs).

        Each request uses its own path, geometry, core count and cache probability.
        Bandwidth is always total bytes divided by completion time (B/µs).
        """
        single = isinstance(requests, BandwidthRequest)
        batch = (requests,) if single else requests
        predictions = []
        for request in batch:
            prediction = self.predict(request)
            if include_service:
                prediction = replace(prediction, service_us=self._service_us(request, prediction.latency))
            predictions.append(prediction)
        if single:
            return predictions[0]
        total_latency = sum(item.latency for item in predictions)
        total_bytes = sum(item.total_bytes for item in predictions)
        bandwidth = total_bytes / total_latency if total_latency else float("inf")
        return BandwidthPrediction(
            bandwidth=bandwidth, latency=total_latency, total_bytes=total_bytes,
            service_us=sum(item.service_us for item in predictions) if include_service else None,
        )
