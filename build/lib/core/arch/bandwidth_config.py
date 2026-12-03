"""Build the bandwidth predictor's path, instruction and core-count indexes."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite

ALL_CORES = -1
GATED_CURVE = "percore_gated_quantized_latency_v1"
ALIGNMENT_CURVE = "percore_alignment_latency_dual_ceiling_v1"
COMPLETION_CURVE = "percore_latency_shared_ceiling_v1"
_SINGLE_CORE_CURVES = {COMPLETION_CURVE, GATED_CURVE}
_BUILTIN_CURVES = _SINGLE_CORE_CURVES | {ALIGNMENT_CURVE}
_LEGACY_TABLE = "percore_curve_table_v1"
_INTERPOLATE = "interpolate_per_core"
_NEAREST = "nearest_aggregate"


class CompletionCurveParameters(dict):
    """Completion-curve coefficients with finite positive latency, size and rate scales."""

    def __init__(self, row):
        super().__init__(row)
        for key in ("latency_floor_ns", "latency_scale_bytes", "local_peak_GBs",
                    "peak_gbps_per_core", "quantum_bytes", "shared_peak_GBs"):
            if key in row:
                value = float(row[key])
                if not isfinite(value) or value <= 0:
                    raise ValueError(f"{key} must be positive finite")
                self[key] = value


class CoreParameters(dict):
    """Integer core counts map to coefficient dictionaries; grouped counts share a row."""

    def __init__(self, rows, model, policy, completion_rows):
        super().__init__(rows)
        for count, row in rows.items():
            if row.get("model", model) == COMPLETION_CURVE:
                key = id(row)
                if key not in completion_rows:
                    # Groups and YAML aliases can share a row across instructions. Keep
                    # the source alive until loading finishes so its id cannot be reused.
                    completion_rows[key] = (row, CompletionCurveParameters(row))
                self[count] = completion_rows[key][1]
        self.policy = policy
        self.anchors = tuple(sorted(n for n in self if n != ALL_CORES))
        # Equidistant nearest-aggregate calibrations use the first declared row.
        self.order = {n: i for i, n in enumerate(self)} if policy == _NEAREST else {}
        self.gated = bool(self) and all(row.get("model", model) == GATED_CURVE for row in self.values())


def _group_rows(groups):
    rows = {}
    for group in groups:
        if "core_counts" in group:
            counts = group["core_counts"]
            if ("min_cores" in group or "max_cores" in group or not isinstance(counts, list)
                    or not counts or any(type(n) is not int or n < 1 for n in counts)):
                raise ValueError("core_counts requires a nonempty list of positive integers without bounds")
        else:
            low, high = group.get("min_cores"), group.get("max_cores")
            if type(low) is not int or type(high) is not int or low < 1 or high < low:
                raise ValueError("Invalid core group bounds")
            counts = range(low, high + 1)
        row = {k: v for k, v in group.items() if k not in ("core_counts", "min_cores", "max_cores")}
        for n in counts:
            if n in rows:
                raise ValueError("Overlapping core groups")
            rows[n] = row
    return rows


def _legacy_calibration(config, model, policy):
    if ("per_core" in config) == ("core_groups" in config):
        raise ValueError("Specify exactly one of per_core and core_groups")
    if "core_groups" in config:
        if policy == _NEAREST:
            raise ValueError("nearest_aggregate requires per_core calibration rows")
        policy = "exact"
        rows = _group_rows(config["core_groups"])
    else:
        entries = config["per_core"]
        rows = {int(key): row for key, row in entries.items()}
        if not rows or min(rows) < 1 or len(rows) != len(entries):
            raise ValueError("per_core requires distinct positive core counts")

    if model == _LEGACY_TABLE:
        # A table-wide selector in a saved profile overrides each row's selector.
        if "curve_model" in config:
            model = config["curve_model"]
            if model not in _SINGLE_CORE_CURVES:
                raise ValueError(f"Unsupported single-core curve model: {model}")
            stripped = {}
            for n, row in rows.items():
                if "model" in row and row["model"] != model:
                    if id(row) not in stripped:
                        stripped[id(row)] = {k: v for k, v in row.items() if k != "model"}
                    rows[n] = stripped[id(row)]
        elif rows:
            for row in rows.values():
                if row["model"] not in _SINGLE_CORE_CURVES:
                    raise ValueError(f"Unsupported single-core curve model: {row['model']}")
            model = next(iter(rows.values()))["model"]
    return rows, model, policy


def _variant(config, default_model, default_policy, completion_rows, *, native):
    model = config.get("model", default_model)
    policy = default_policy
    if native or model == _LEGACY_TABLE or model in _BUILTIN_CURVES:
        policy = config.get("core_count_policy", default_policy)
    if policy not in (_INTERPOLATE, _NEAREST):
        raise ValueError(f"Unknown core_count_policy: {policy}")

    if native:
        rows = config["cores"]
        if isinstance(rows, CoreParameters):
            # Retain exact group coverage when reusing an indexed variant in a new profile.
            policy = rows.policy
        elif (not isinstance(rows, Mapping) or not rows
                or any(type(n) is not int or (n < 1 and n != ALL_CORES) for n in rows)
                or (ALL_CORES in rows and len(rows) != 1)):
            raise ValueError("cores requires positive integer keys or -1 alone for all cores")
    elif model == _LEGACY_TABLE or model in _BUILTIN_CURVES and ("per_core" in config or "core_groups" in config):
        rows, model, policy = _legacy_calibration(config, model, policy)
    else:
        if model in _BUILTIN_CURVES:
            selectors = {"model", "instructions", "core_count_policy", "scenario", "source_intrinsic",
                         "small_packet_reference_bytes", "small_pkt_bytes"}
            params = {k: v for k, v in config.items() if k not in selectors}
        else:
            # Extensions own their complete parameter mapping, including fields named per_core or cores.
            params = config
        rows = {ALL_CORES: params}

    if ALL_CORES not in rows:
        for row in rows.values():
            curve = row.get("model", model)
            if curve not in _BUILTIN_CURVES:
                raise ValueError(f"Unsupported single-core curve model: {curve}")
    result = {"model": model, "cores": CoreParameters(rows, model, policy, completion_rows)}
    for key in ("scenario", "source_intrinsic"):
        if key in config:
            result[key] = config[key]
    if "small_pkt_bytes" in config or "small_packet_reference_bytes" in config:
        result["small_pkt_bytes"] = config.get("small_pkt_bytes", config.get("small_packet_reference_bytes"))
    return result


def _shared_hbm_parameters(raw):
    """Validate shared HBM limits once alongside the bandwidth path configuration."""
    if not isinstance(raw, Mapping):
        raise TypeError("bandwidth.shared_hbm must be a mapping")
    if "capacity_GBs" not in raw:
        raise TypeError("shared_hbm.capacity_GBs is required")
    capacities = ("capacity_GBs", "group_read_capacity_GBs", "aic_write_capacity_GBs",
                  "aiv_write_capacity_GBs", "aic_l2_write_capacity_GBs", "aiv_l2_write_capacity_GBs")
    policies = {
        "scope": ("all_groups",),
        "allocation": ("total_demand_proportional",),
        "group_read_allocation": ("demand_proportional", "cube_vector_1_2"),
        "aiv_write_allocation": ("demand_proportional", "equal_active_lanes"),
    }
    unexpected = raw.keys() - set(capacities) - policies.keys() - {"write_l2_hit_probability"}
    if unexpected:
        raise TypeError(f"Unknown shared_hbm fields: {sorted(unexpected)}")

    limits = {}
    for name in capacities:
        value = raw.get(name)
        if name == "capacity_GBs" or value is not None:
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not isfinite(value) or value <= 0):
                raise ValueError(f"shared_hbm.{name} must be positive and finite")
        limits[name] = value
    hit = raw.get("write_l2_hit_probability", 0.0)
    if isinstance(hit, bool) or not isinstance(hit, (int, float)) or not isfinite(hit) or not 0 <= hit <= 1:
        raise ValueError("shared_hbm.write_l2_hit_probability must be finite and in [0, 1]")
    limits["write_l2_hit_probability"] = hit
    for name, supported in policies.items():
        value = raw.get(name, supported[0])
        if value not in supported:
            raise ValueError(f"Unsupported shared_hbm.{name}: {value}")
        limits[name] = value
    return limits


class BandwidthConfig(dict):
    """Runtime bandwidth map indexed by physical path, instruction and integer core count."""

    def __init__(self, config):
        default_policy = config.get("core_count_policy", _INTERPOLATE)
        paths = {}
        policies = set()
        completion_rows = {}
        for path, source in config.get("paths", {}).items():
            variants = source.get("intrinsic")
            # A legacy registered model may itself take an argument named intrinsic.
            native = (isinstance(variants, Mapping) and "model" not in source
                      and all(isinstance(v, Mapping) and "cores" in v for v in variants.values()))
            if not native:
                variants = {"default": source, **source.get("instructions", {})}
            indexed = {}
            for name, raw in variants.items():
                variant = _variant(raw, config.get("model"), default_policy, completion_rows, native=native)
                indexed[name] = variant
                policy = variant["cores"].policy
                if policy != "exact":
                    policies.add(policy)
            paths[path] = {"intrinsic": indexed}
            if ("instructions" in source and not source["instructions"]) or source.get("strict_instructions"):
                # A saved empty instruction table explicitly rejects every named instruction.
                paths[path]["strict_instructions"] = True

        super().__init__({k: v for k, v in config.items()
                          if k not in ("model", "paths", "small_packet_reference_bytes")})
        if "core_count_policy" not in config and len(policies) == 1:
            default_policy = next(iter(policies))
        self["core_count_policy"] = default_policy
        self["small_pkt_bytes"] = config.get("small_pkt_bytes", config.get("small_packet_reference_bytes", 1024 ** 2))
        self["paths"] = paths
        if config.get("shared_hbm") is not None:
            self["shared_hbm"] = _shared_hbm_parameters(config["shared_hbm"])
