"""Conservative hardware-parameter calibration for Computer-Comm-Fuse-Model.

The fitted model is anchored to the bundled 950DT_9582 profile and 48 active
AIVs.  This module does not refit or mutate fitted coefficients.  It derives
per-pipeline multiplicative factors from TileSim's existing hardware config,
then lets Stage 2 consume the adjusted Stage 1 predictions.

Only effects with an explicit mapping are adjusted:
- MTE2: the local GM->UB share of the MTE2 byte ledger;
- MTE3: the local UB->GM share of the MTE3 byte ledger;
- Scalar/Vector: nominal AIV clock ratio.
Remote Window/HCCL traffic, AIC/Cube, cache capacity and memory-capacity
threshold effects are intentionally not inferred from unrelated local paths.
"""
from __future__ import annotations

from functools import lru_cache
import math
from typing import Any

from core.arch.loader import load_arch_config
from core.arch.performance.bandwidth import BandwidthRequest
from core.common.entity import CoreType, MemLoc

REFERENCE_SPEC = "950DT_9582"
REFERENCE_ACTIVE_AIV_CORES = 48
CALIBRATION_VERSION = "tilesim_hardware_parameter_adjustment_v1"
PIPELINES = ("mte2", "mte3", "scalar", "vec")


def _feature_values(rows: list[dict[str, Any]], pipe: str) -> dict[str, float]:
    """Match the fitted runtime's last-write-wins ledger reduction."""
    values: dict[str, float] = {}
    for row in rows:
        if str(row.get("pipe", "")).strip().lower() != pipe:
            continue
        name = str(row.get("feature", "")).strip().lower()
        value = float(row.get("value", 0.0))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {pipe} hardware-calibration feature {name}={value!r}")
        values[name] = value
    return values


@lru_cache(maxsize=1)
def _reference_config():
    return load_arch_config(REFERENCE_SPEC)


def _transfer_latency_us(config, src: MemLoc, dst: MemLoc, bytes_per_core: float) -> float:
    if not math.isfinite(bytes_per_core) or bytes_per_core <= 0:
        raise ValueError(f"Transfer bytes per AIV must be positive and finite, got {bytes_per_core!r}")
    if not config.performance.supports_bandwidth(src, dst):
        raise ValueError(f"TileSim hardware profile has no {src.value}->{dst.value} bandwidth model")
    request = BandwidthRequest(
        burst=1,
        burst_len=max(1, math.ceil(bytes_per_core)),
        src_mem=src,
        dst_mem=dst,
        core_type=CoreType.AIV,
        core_count=REFERENCE_ACTIVE_AIV_CORES,
    )
    prediction = config.performance.predict_bandwidth(request)
    latency = float(prediction.latency)
    if not math.isfinite(latency) or latency <= 0:
        raise ValueError(f"TileSim returned invalid {src.value}->{dst.value} latency: {latency!r}")
    return latency


def _local_fraction(values: dict[str, float], local_name: str, other_names: tuple[str, ...]) -> float:
    local = values.get(local_name, 0.0)
    total = local + sum(values.get(name, 0.0) for name in other_names)
    if total <= 0:
        return 0.0
    return min(max(local / total, 0.0), 1.0)


def _blend_factor(local_fraction: float, target_over_reference_latency: float) -> float:
    factor = 1.0 + local_fraction * (target_over_reference_latency - 1.0)
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError(f"Invalid blended hardware calibration factor: {factor!r}")
    return factor


def identity_hardware_calibration(*, enabled: bool, spec_name: str) -> dict[str, Any]:
    return {
        "version": CALIBRATION_VERSION,
        "enabled": enabled,
        "reference_spec": REFERENCE_SPEC,
        "target_spec": spec_name,
        "reference_active_aiv_cores": REFERENCE_ACTIVE_AIV_CORES,
        "factors": {pipe: 1.0 for pipe in PIPELINES},
        "details": {},
        "limitations": [
            "No coefficient or fitted-model artifact is modified.",
            "Remote Window/HCCL paths, AIC/Cube, and memory-capacity effects are not adjusted.",
        ],
    }


def build_hardware_calibration(hardware, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive safe first-order pipeline factors from the selected TileSim config.

    The current fitted model is only released for 950DT_9582.  Custom profiles
    may override parameters while retaining this spec_name; other SKUs remain
    rejected by the operator's existing model-domain guard.
    """
    target_config = hardware.config
    target_spec = target_config.spec_name
    if target_spec != REFERENCE_SPEC:
        raise ValueError(
            f"Hardware calibration reference is {REFERENCE_SPEC}; got {target_spec!r}"
        )
    if hardware.aiv_core_num < REFERENCE_ACTIVE_AIV_CORES:
        raise ValueError(
            f"Computer-Comm-Fuse-Model requires at least {REFERENCE_ACTIVE_AIV_CORES} AIV cores; "
            f"selected hardware has {hardware.aiv_core_num}"
        )

    reference_config = _reference_config()
    reference_clock = float(reference_config.aiv_clock_freq)
    target_clock = float(target_config.aiv_clock_freq)
    if not all(math.isfinite(v) and v > 0 for v in (reference_clock, target_clock)):
        raise ValueError("Reference and target AIV clocks must be positive and finite")

    mte2 = _feature_values(rows, "mte2")
    mte3 = _feature_values(rows, "mte3")
    mte2_local_fraction = _local_fraction(
        mte2,
        "local_input_bytes",
        ("window_local_bytes", "window_intra_bytes", "window_inter_bytes"),
    )
    mte3_local_fraction = _local_fraction(
        mte3,
        "local_output_bytes",
        ("send_local_bytes", "send_intra_bytes", "send_inter_bytes"),
    )

    details: dict[str, Any] = {
        "aiv_clock_mhz": {
            "reference": reference_clock,
            "target": target_clock,
            "duration_ratio": reference_clock / target_clock,
        },
        "mte2_gm_to_ub": {"local_byte_fraction": mte2_local_fraction},
        "mte3_ub_to_gm": {"local_byte_fraction": mte3_local_fraction},
    }
    mte2_factor = 1.0
    if mte2_local_fraction > 0:
        bytes_per_core = mte2.get("local_input_bytes", 0.0)
        ref_latency = _transfer_latency_us(reference_config, MemLoc.GM, MemLoc.UB, bytes_per_core)
        target_latency = _transfer_latency_us(target_config, MemLoc.GM, MemLoc.UB, bytes_per_core)
        ratio = target_latency / ref_latency
        mte2_factor = _blend_factor(mte2_local_fraction, ratio)
        details["mte2_gm_to_ub"].update({
            "bytes_per_aiv": bytes_per_core,
            "reference_latency_us": ref_latency,
            "target_latency_us": target_latency,
            "target_over_reference_latency": ratio,
        })

    mte3_factor = 1.0
    if mte3_local_fraction > 0:
        bytes_per_core = mte3.get("local_output_bytes", 0.0)
        ref_latency = _transfer_latency_us(reference_config, MemLoc.UB, MemLoc.GM, bytes_per_core)
        target_latency = _transfer_latency_us(target_config, MemLoc.UB, MemLoc.GM, bytes_per_core)
        ratio = target_latency / ref_latency
        mte3_factor = _blend_factor(mte3_local_fraction, ratio)
        details["mte3_ub_to_gm"].update({
            "bytes_per_aiv": bytes_per_core,
            "reference_latency_us": ref_latency,
            "target_latency_us": target_latency,
            "target_over_reference_latency": ratio,
        })

    clock_factor = reference_clock / target_clock
    factors = {
        "mte2": mte2_factor,
        "mte3": mte3_factor,
        "scalar": clock_factor,
        "vec": clock_factor,
    }
    if any(not math.isfinite(v) or v <= 0 for v in factors.values()):
        raise ValueError(f"Invalid hardware calibration factors: {factors}")

    return {
        "version": CALIBRATION_VERSION,
        "enabled": True,
        "reference_spec": REFERENCE_SPEC,
        "target_spec": target_spec,
        "reference_active_aiv_cores": REFERENCE_ACTIVE_AIV_CORES,
        "target_aiv_core_capacity": int(hardware.aiv_core_num),
        "factors": factors,
        "details": details,
        "limitations": [
            "MTE2 correction applies only to the local_input_bytes share; Window traffic is not assigned a GM->UB path.",
            "MTE3 correction applies only to the local_output_bytes share; inter/intra-rank sends are not assigned a UB->GM path.",
            "Scalar/Vector use nominal AIV clock ratio as a first-order correction; instruction-level A5 timing is not independently calibrated here.",
            "AIC/Cube, L2 hit rate/capacity, UB capacity thresholds, remote communication and contention are not adjusted.",
            "The 950DT_9582 bandwidth curves include documented extrapolations; this adjustment is a TileSim-config-relative estimate, not a new hardware measurement.",
        ],
    }
