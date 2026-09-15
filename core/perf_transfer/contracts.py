"""Version 1 interchange contracts. No parsing, simulation or hardware defaults."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from hashlib import sha256
import json
import math
import re
from typing import Any, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from core.frontend.ir.core.ir import KernelIR

SCHEMA_VERSION = "1.0"
METHODS = {"physics_raw", "physics_calibrated", "paired_body_ratio"}


def require(condition: bool, message: str):
    if not condition:
        raise ValueError(message)


def number(value, name, positive=False):
    require(type(value) in (int, float) and math.isfinite(value)
            and (value > 0 if positive else value >= 0), f"{name}: expected finite {'positive' if positive else 'nonnegative'} number")


def canonical_json(value: Any) -> str:
    """Sorted string keys, UTF-8, compact JSON, finite numbers, preserved null.

    Integers and floats retain their JSON spelling (1 differs from 1.0).
    """
    def check(obj):
        if isinstance(obj, dict):
            require(all(isinstance(k, str) for k in obj), "JSON keys must be strings")
            for v in obj.values():
                check(v)
        elif isinstance(obj, list):
            for v in obj:
                check(v)
        else:
            require(obj is None or type(obj) in (str, bool, int, float), "expected JSON value")
            if isinstance(obj, float):
                require(math.isfinite(obj), "NaN/Infinity are forbidden")
    check(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def artifact_hash(content: bytes) -> str:
    return sha256(content).hexdigest()


def semantic_hash(value: Any) -> str:
    """Hash an explicit semantic projection; never pass a whole provenance record.

    No recursive key deletion: a binding named 'path' can be semantic.
    Contract identity/profile methods build the appropriate projection.
    """
    return artifact_hash(canonical_json(value).encode("utf-8"))


def digest(value, name="sha256"):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None, f"{name}: expected SHA-256 hex")


def required_keys(obj, names, label):
    require(isinstance(obj, dict), f"{label}: expected object")
    require(set(names) <= obj.keys(), f"{label}: missing {set(names) - obj.keys()}")


def artifact(value):
    required_keys(value, ("path", "sha256", "entry_symbol", "dialect_version", "compiler_version", "compiler_flags", "target_attr"), "artifact")
    digest(value["sha256"])
    require(bool(value["entry_symbol"]), "artifact entry_symbol is required")


def artifact_identity(value):
    return {k: v for k, v in value.items() if k not in {"path", "collected_at"}}


def launch(value):
    required_keys(value, ("grid", "compiled_block_dim", "subblock_dim", "dispatch_policy_id", "entry_bundle"), "launch")
    require(isinstance(value["grid"], list) and len(value["grid"]) == 3, "grid must have three dimensions")
    for v in value["grid"] + [value["compiled_block_dim"], value["subblock_dim"]]:
        require(type(v) is int and v > 0, "launch dimensions must be positive integers")
    require(bool(value["dispatch_policy_id"]), "dispatch_policy_id required")
    require(isinstance(value["entry_bundle"], list) and bool(value["entry_bundle"]), "entry_bundle required")
    for entry in value["entry_bundle"]:
        required_keys(entry, ("symbol", "core_kind", "role"), "entry_bundle")


@dataclass(kw_only=True)
class Contract:
    schema_version: str
    # Unknown nullable fields are paired with an explicit field-name -> reason map.
    unknown_reasons: dict[str, str] = field(default_factory=dict)
    extensions: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.validate()

    def validate(self):
        require(isinstance(self.schema_version, str) and re.fullmatch(r"1\.\d+", self.schema_version) is not None, "unsupported schema version; expected 1.x")
        canonical_json(self._data())
        require(all(isinstance(v, str) and bool(v.strip()) for v in self.unknown_reasons.values()), "unknown reasons must be nonempty")

    def _data(self):
        def encode(v):
            if isinstance(v, Contract):
                return v.to_dict()
            if isinstance(v, list):
                return [encode(x) for x in v]
            if isinstance(v, dict):
                return {k: encode(x) for k, x in v.items()}
            return v
        return {f.name: encode(getattr(self, f.name)) for f in fields(self) if f.metadata.get("serialize", True)}

    def to_dict(self):
        self.validate()
        return self._data()

    @classmethod
    def from_dict(cls, data):
        require(isinstance(data, dict), "contract must be an object")
        return cls(**data)

    def nullable(self, name, value):
        if value is None:
            require(bool(self.unknown_reasons.get(name)), f"{name}: null requires unknown_reasons entry")


@dataclass(kw_only=True)
class Evidence(Contract):
    kind: str
    source_ref: str | None
    source_hash: str | None
    device_id: str | None
    collected_at: str | None
    scope: str
    uncertainty: dict | None
    transfer_policy: str

    def validate(self):
        super().validate()
        require(self.kind in {"measured", "vendor_spec", "user_provided_spec", "derived", "assumed", "unknown"}, "invalid evidence kind")
        require(self.transfer_policy in {"shared_model", "source_only", "target_only", "unknown"}, "invalid transfer policy")
        for name in ("source_ref", "source_hash", "device_id", "collected_at", "uncertainty"):
            self.nullable(name, getattr(self, name))
        if self.source_hash is not None:
            digest(self.source_hash)
        require(bool(self.scope), "evidence scope required")


@dataclass(kw_only=True)
class WorkloadCase(Contract):
    case_id: str
    workload_id: str
    family_id: str
    source_group_id: str
    artifact: dict
    arguments: list[dict]
    launch: dict
    mode: str
    target_artifact: dict | None = None
    target_launch: dict | None = None
    pairing_evidence_refs: list[str] = field(default_factory=list)
    compatibility_evidence_refs: list[str] = field(default_factory=list)

    def validate(self):
        super().validate()
        require(all(isinstance(x, str) and x for x in (self.case_id, self.workload_id, self.family_id, self.source_group_id)), "all identity fields required")
        artifact(self.artifact)
        launch(self.launch)
        require(self.mode in {"frozen_schedule", "target_compiled"}, "invalid mode")
        require(isinstance(self.arguments, list), "arguments must be a list")
        if self.mode == "target_compiled":
            require(self.target_artifact is not None and self.target_launch is not None and bool(self.pairing_evidence_refs), "target_compiled requires target artifact, launch and pairing evidence")
            artifact(self.target_artifact)
            launch(self.target_launch)

    def identity_hash(self):
        return semantic_hash({"artifact": artifact_identity(self.artifact), "arguments": self.arguments, "launch": self.launch})


@dataclass(kw_only=True)
class Measurement(Contract):
    case_id: str
    device_profile_id: str
    samples_us: list[float] | None
    statistic: str
    latency_us: float | None
    sample_count: int | None
    dispersion_us: float | None
    timer_scope: str | None
    timer_resolution_us: float | None
    timer_resolution_evidence: list[dict]
    included_overheads: dict
    warmup: int | None
    repetitions: int | None
    cache_state: str | None
    clocks: dict
    runtime_version: str | None
    compiler_version: str | None
    provenance: dict

    def validate(self):
        super().validate()
        require(bool(self.case_id) and bool(self.device_profile_id), "measurement identity required")
        require(self.timer_scope in {None, "kernel_body", "device_elapsed", "host_wall", "graph_replay"}, "invalid timer scope")
        for name in ("samples_us", "latency_us", "sample_count", "dispersion_us", "timer_scope", "timer_resolution_us", "warmup", "repetitions", "cache_state", "runtime_version", "compiler_version"):
            self.nullable(name, getattr(self, name))
        for name in ("latency_us", "dispersion_us", "timer_resolution_us", "warmup", "repetitions", "sample_count"):
            value = getattr(self, name)
            if value is not None:
                number(value, name)
        for item in self.timer_resolution_evidence:
            Evidence.from_dict(item)
        if self.samples_us is not None:
            require(isinstance(self.samples_us, list) and bool(self.samples_us), "samples must be nonempty or null")
            for value in self.samples_us:
                number(value, "sample_us")
            require(self.sample_count == len(self.samples_us), "sample_count disagrees with samples")


@dataclass(kw_only=True)
class DeviceProfile(Contract):
    profile_id: str
    model_name: str
    silicon_revision: str | None
    mode: str
    core_topology: dict
    clocks: dict
    instruction_capabilities: dict
    local_memory: dict
    shared_memory: dict
    bandwidth_routes: dict
    compute_tables: dict
    launch_model: dict
    evidence: dict[str, dict]
    dependency_hashes: dict[str, str]
    content_hash: str | None = None

    def hash_content(self):
        # Provenance timestamps/locations do not change physical model identity.
        names = ("model_name", "silicon_revision", "mode", "core_topology", "clocks", "instruction_capabilities", "local_memory", "shared_memory", "bandwidth_routes", "compute_tables", "launch_model", "dependency_hashes")
        return semantic_hash({name: getattr(self, name) for name in names})

    def validate(self):
        super().validate()
        self.nullable("silicon_revision", self.silicon_revision)
        require(bool(self.profile_id) and bool(self.model_name), "profile identity required")
        for value in self.evidence.values():
            Evidence.from_dict(value)
        for value in self.dependency_hashes.values():
            digest(value, "dependency hash")
        if self.content_hash is not None:
            require(self.content_hash == self.hash_content(), "profile content_hash mismatch")


@dataclass(kw_only=True)
class CoverageReport(Contract):
    ops: list[dict]
    static_op_count: int
    dynamic_op_count: int | None
    unknown_items: list[str]
    assumptions: list[str]

    def validate(self):
        super().validate()
        require(type(self.static_op_count) is int and self.static_op_count == len(self.ops), "static_op_count mismatch")
        self.nullable("dynamic_op_count", self.dynamic_op_count)
        if self.dynamic_op_count is not None:
            number(self.dynamic_op_count, "dynamic_op_count")
        for op in self.ops:
            required_keys(op, ("source_span", "op_name", "lowering_status", "model_status", "diagnostics", "op_kind"), "coverage op")
            require(op["op_kind"] in {"cost", "metadata"}, "invalid op_kind")
            for key in ("lowering_status", "model_status"):
                require(op[key] in {"exact", "modeled", "approximate", "unsupported"}, f"invalid {key}")


@dataclass(kw_only=True)
class KernelWorkload(Contract):
    case_id: str
    semantic_hash: str
    ir_ref: dict
    launch_plan: dict
    argument_bindings: dict
    memory_views: list[dict]
    resource_usage: dict
    coverage: dict
    ir: KernelIR | None = field(default=None, repr=False, metadata={"serialize": False})

    def validate(self):
        super().validate()
        digest(self.semantic_hash, "semantic_hash")
        artifact(self.ir_ref)
        CoverageReport.from_dict(self.coverage)
        if self.ir is not None:
            from core.frontend.ir.core.ir import KernelIR
            require(isinstance(self.ir, KernelIR), "ir must be existing KernelIR")

    @classmethod
    def from_dict(cls, data, *, ir_resolver: Callable | None = None):
        result = cls(**data)
        if ir_resolver is not None:
            result.ir = ir_resolver(result.ir_ref)
            result.validate()
        return result


@dataclass(kw_only=True)
class SimulationTrace(Contract):
    case_id: str
    profile_hash: str
    events: list[dict]
    resource_busy_us: dict[str, float]
    critical_path: list[str]
    makespan_us: float | None

    def validate(self):
        super().validate()
        digest(self.profile_hash)
        self.nullable("makespan_us", self.makespan_us)
        ids = [e.get("event_id") for e in self.events]
        require(all(isinstance(i, str) and i for i in ids) and len(ids) == len(set(ids)), "trace ids must be nonempty and unique")
        for event in self.events:
            required_keys(event, ("event_id", "source_span", "logical_program_id", "physical_core_id", "subblock_id", "resource", "op_class", "op_kind", "dtype", "shape", "useful_work", "issued_work", "logical_bytes", "transferred_bytes", "predecessors", "service_us", "start_us", "end_us", "wait_reasons", "model_key", "evidence_refs"), "trace event")
            require(event["op_kind"] in {"cost", "metadata"}, "invalid trace op_kind")
            for key in ("service_us", "start_us", "end_us"):
                number(event[key], key)
            require(event["end_us"] >= event["start_us"], "trace end before start")
            for predecessor in event["predecessors"]:
                required_keys(predecessor, ("id", "reason"), "predecessor")
                require(predecessor["id"] in ids and predecessor["id"] != event["event_id"] and bool(predecessor["reason"]), "invalid predecessor")
        require(set(self.critical_path) <= set(ids), "unknown critical path event")
        for value in self.resource_busy_us.values():
            number(value, "resource_busy_us")
        if self.makespan_us is not None:
            number(self.makespan_us, "makespan_us")


@dataclass(kw_only=True)
class CalibrationArtifact(Contract):
    calibration_id: str
    dataset_hash: str
    source_profile_hash: str
    split_manifest: dict
    parameter_values: dict[str, dict]
    parameter_bounds: dict[str, list[float]]
    parameter_transfer_policy: dict[str, str]
    frozen_parameters: list[str]
    identifiability_report: dict
    validation_metrics: dict
    model_version: str
    seed: int
    provenance: dict

    def validate(self):
        super().validate()
        digest(self.dataset_hash)
        digest(self.source_profile_hash)
        selectors = []
        for name, parameter in self.parameter_values.items():
            required_keys(parameter, ("value", "quantity", "selector", "applicability_domain", "transfer_evidence_refs"), "parameter")
            require(parameter["quantity"] == "service_cost_multiplier", "v1 supports service cost multipliers only")
            number(parameter["value"], name, positive=True)
            bounds = self.parameter_bounds.get(name)
            require(isinstance(bounds, list) and len(bounds) == 2, "bounds required")
            for value in bounds:
                number(value, "bound", positive=True)
            require(bounds[0] <= parameter["value"] <= bounds[1], "parameter outside bounds")
            policy = self.parameter_transfer_policy.get(name)
            require(policy in {"shared_model", "source_only", "target_only", "unknown"}, "parameter transfer policy required")
            if policy == "shared_model":
                require(bool(parameter["transfer_evidence_refs"]), "shared_model needs transfer evidence")
            selector = parameter["selector"]
            require(isinstance(selector, dict) and set(selector) <= {"resource", "op_class", "dtype", "memory_route"}, "invalid selector keys")
            require(all(isinstance(v, str) and bool(v) for v in selector.values()), "selectors use exact strings; omitted keys are wildcards")
            for previous in selectors:
                require(any(k in previous and previous[k] != v for k, v in selector.items()), "overlapping selectors forbidden in v1")
            selectors.append(selector)


@dataclass(kw_only=True)
class PredictionRecord(Contract):
    case_id: str
    workload_id: str
    mode: str
    source_profile_hash: str | None
    target_profile_hash: str | None
    source_ir_hash: str | None
    target_ir_hash: str | None
    calibration_id: str | None
    scenario_id: str
    run_id: str
    source_measured_us: float | None
    estimates: dict[str, dict]
    selected_method: str | None
    selection_reason: str
    target_predicted_us: float | None
    measured_source_over_target: float | None
    model_source_over_target: float | None
    execution_status: str
    estimate_status: str
    target_validation: str
    target_validation_evidence_refs: list[str] = field(default_factory=list)
    dominant_resources: list[str] = field(default_factory=list)
    critical_path: list[str] = field(default_factory=list)
    bottleneck_changed: bool | None = None
    memory_traffic: dict = field(default_factory=dict)
    wave_count: int | None = None
    coverage: dict | None = None
    assumptions: list[str] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    interval: dict | None = None

    def validate(self):
        super().validate()
        require(self.mode in {"frozen_schedule", "target_compiled"}, "invalid mode")
        require(self.execution_status in {"ok", "invalid_input", "unsupported", "incomplete_profile", "simulation_error"}, "invalid execution_status")
        require(self.estimate_status in {"model_only", "conditional", "source_calibrated"}, "invalid estimate_status")
        require(self.target_validation in {"unvalidated", "heldout_validated"}, "invalid target_validation")
        for name in ("source_profile_hash", "target_profile_hash", "source_ir_hash", "target_ir_hash"):
            if getattr(self, name) is not None:
                digest(getattr(self, name), name)
            else:
                self.nullable(name, None)
        if self.target_validation == "heldout_validated":
            require(bool(self.target_validation_evidence_refs), "heldout validation needs DT evidence")
        if self.estimate_status == "source_calibrated":
            require(bool(self.calibration_id), "source_calibrated requires calibration_id")
        if self.source_measured_us is not None:
            number(self.source_measured_us, "source_measured_us")
        for method, estimate in self.estimates.items():
            require(method in METHODS, "invalid method")
            required_keys(estimate, ("source_body_us", "source_overhead_us", "source_total_us", "target_body_us", "target_overhead_us", "target_total_us", "eligibility", "reasons"), "estimate")
            require(type(estimate["eligibility"]) is bool, "eligibility must be bool")
            for side in ("source", "target"):
                values = [estimate[f"{side}_{part}_us"] for part in ("body", "overhead", "total")]
                for value in values:
                    if value is not None:
                        number(value, "estimate_us")
                if None not in values:
                    require(math.isclose(values[0] + values[1], values[2], rel_tol=1e-9, abs_tol=1e-12), "body + overhead must equal total")
                if any(v is None for v in values):
                    require(bool(estimate["reasons"]), "null estimate components require reasons")
            if not estimate["eligibility"]:
                require(bool(estimate["reasons"]), "ineligible estimate requires reasons")
        if self.execution_status != "ok":
            require(self.target_predicted_us is None and self.selected_method is None and self.measured_source_over_target is None and self.model_source_over_target is None and self.interval is None, "failure cannot contain predictions")
            require(all(all(e[k] is None for k in e if k.endswith("_us")) for e in self.estimates.values()), "failure estimate latencies must be null")
            require(bool(self.selection_reason), "failure requires diagnostic")
        else:
            require(self.selected_method in self.estimates, "selected_method missing")
            selected = self.estimates[self.selected_method]
            require(selected["eligibility"], "selected method is ineligible")
            number(self.target_predicted_us, "target_predicted_us")
            require(self.target_predicted_us == selected["target_total_us"], "selected target total mismatch")
            for name, numerator in (("measured_source_over_target", self.source_measured_us), ("model_source_over_target", selected["source_total_us"])):
                expected = numerator / self.target_predicted_us if numerator is not None and self.target_predicted_us > 0 else None
                actual = getattr(self, name)
                require(actual is None if expected is None else type(actual) in (int, float) and math.isclose(actual, expected), f"{name} mismatch")
        if self.interval is not None:
            required_keys(self.interval, ("kind", "lower_us", "upper_us", "scenario_ids", "calibration_domain"), "interval")
            require(self.interval["kind"] in {"sensitivity", "empirical_prediction"}, "invalid interval kind")
            number(self.interval["lower_us"], "interval lower")
            number(self.interval["upper_us"], "interval upper")
            require(self.interval["lower_us"] <= self.interval["upper_us"], "reversed interval")
            if self.interval["kind"] == "empirical_prediction":
                require(bool(self.target_validation_evidence_refs), "empirical target interval needs DT evidence")


@dataclass(kw_only=True)
class IssueReview(Contract):
    """Software acceptance is separate from PredictionRecord validation."""
    issue_id: str
    status: str
    human_review: dict | None

    def validate(self):
        super().validate()
        require(self.status in {"awaiting_human_review", "changes_requested", "reviewed_complete"}, "invalid issue review status")
        if self.status == "reviewed_complete":
            required_keys(self.human_review, ("reviewer", "artifact_hash", "reviewed_at", "review_url", "confirmed"), "human_review")
            require(self.human_review["confirmed"] is True and all(self.human_review[k] for k in ("reviewer", "artifact_hash", "reviewed_at", "review_url")), "human confirmation required")
            digest(self.human_review["artifact_hash"])


def adapt_operator_result(result, *, split_verified: bool = False) -> dict:
    """Read legacy OperatorResult without altering it; caller attests split validity."""
    number(result.latency, "legacy latency")
    body = result.kernel_body_latency if split_verified else None
    overhead = result.kernel_launch_overhead if split_verified else None
    if split_verified:
        number(body, "legacy body")
        number(overhead, "legacy overhead")
        require(math.isclose(body + overhead, result.latency, rel_tol=1e-9, abs_tol=1e-12), "legacy split disagrees with latency")
    return {"body_us": body, "overhead_us": overhead, "total_us": result.latency,
            "reasons": [] if split_verified else ["Legacy body/overhead separation not verified; default zeros are not evidence."]}
