import copy
import math

import pytest

from core.perf_transfer import (
    CalibrationArtifact, CoverageReport, DeviceProfile, Evidence, IssueReview,
    KernelWorkload, Measurement, PredictionRecord, SCHEMA_VERSION,
    SimulationTrace, WorkloadCase, adapt_operator_result, canonical_json,
)
from core.pipeline.basic_operator import OperatorResult

SHA_A, SHA_B = "a" * 64, "b" * 64


def _artifact(path="ir/kernel.mlir", digest=SHA_A):
    return {"path": path, "sha256": digest, "entry_symbol": "kernel",
            "dialect_version": "test-v1", "compiler_version": "test-compiler",
            "compiler_flags": [], "target_attr": "synthetic"}


def _launch(grid=None):
    return {"grid": grid or [1, 1, 1], "compiled_block_dim": 1,
            "subblock_dim": 1, "block_mapping": "linear_xyz",
            "core_kind": "AIV", "subblock_mapping": "identity",
            "specialized_grid": False, "resource_requirements": {},
            "dispatch_policy_id": "synthetic-list-v1",
            "entry_bundle": [{"symbol": "kernel", "core_kind": "AIV", "role": "main"}]}


def _evidence(kind="user_provided_spec"):
    return Evidence(schema_version=SCHEMA_VERSION, kind=kind, source_ref="task input",
                    source_hash=None, device_id="950DT", collected_at=None,
                    scope="aggregate HBM; decimal TB/s", uncertainty=None,
                    transfer_policy="target_only",
                    unknown_reasons={"source_hash": "no source file",
                                     "collected_at": "not provided",
                                     "uncertainty": "not provided"})


def _workload(mode="frozen_schedule"):
    target = ({"target_artifact": _artifact("target.mlir", SHA_B),
               "target_launch": _launch([2, 1, 1]),
               "pairing_evidence_refs": ["pair-1"]}
              if mode == "target_compiled" else {})
    return WorkloadCase(schema_version=SCHEMA_VERSION, case_id="case-1",
                        workload_id="workload-1", family_id="family-1",
                        source_group_id="lineage-1", artifact=_artifact(),
                        arguments=[{"name": "n", "ssa": "%arg0", "value": 128}],
                        launch=_launch(), mode=mode, **target)


def _coverage():
    return CoverageReport(schema_version=SCHEMA_VERSION,
        ops=[{"source_span": "kernel.mlir:1", "op_name": "hivm.hir.vadd",
              "lowering_status": "exact", "model_status": "modeled",
              "diagnostics": [], "op_kind": "cost"}], static_op_count=1,
        dynamic_op_count=None, unknown_items=[], assumptions=[],
        unknown_reasons={"dynamic_op_count": "not expanded"})


def test_canonical_json_is_stable_and_strict():
    assert canonical_json({"β": [1, None], "a": True}) == '{"a":true,"β":[1,null]}'
    with pytest.raises(ValueError, match="NaN/Infinity"):
        canonical_json({"latency": math.nan})
    with pytest.raises(ValueError, match="keys must be strings"):
        canonical_json({1: "bad"})


def test_evidence_roundtrip_unknown_major_and_null_reason():
    value = _evidence()
    assert Evidence.from_dict(value.to_dict()).to_dict() == value.to_dict()
    data = value.to_dict(); data["schema_version"] = "2.0"
    with pytest.raises(ValueError, match="unsupported schema"):
        Evidence.from_dict(data)
    data = value.to_dict(); data["unknown_reasons"].pop("source_hash")
    with pytest.raises(ValueError, match="source_hash"):
        Evidence.from_dict(data)


def test_workload_identity_ignores_path_but_tracks_semantics():
    base = _workload(); moved = _workload()
    moved.artifact["path"] = "/another/root/kernel.mlir"
    assert moved.identity_hash() == base.identity_hash()
    changed = _workload(); changed.arguments[0]["value"] = 256
    assert changed.identity_hash() != base.identity_hash()
    changed = _workload(); changed.artifact["sha256"] = SHA_B
    assert changed.identity_hash() != base.identity_hash()
    changed = _workload(); changed.launch["grid"] = [2, 1, 1]
    assert changed.identity_hash() != base.identity_hash()


def test_target_compiled_requires_target_identity():
    assert _workload("target_compiled").target_artifact["sha256"] == SHA_B
    data = _workload().to_dict(); data["mode"] = "target_compiled"
    with pytest.raises(ValueError, match="target artifact"):
        WorkloadCase.from_dict(data)


def test_measurement_preserves_scope_repetitions_and_resolution():
    value = Measurement(schema_version=SCHEMA_VERSION, case_id="case-1",
        device_profile_id="950PR", samples_us=[1.0, 1.2], statistic="median",
        latency_us=1.1, sample_count=2, dispersion_us=None,
        timer_scope="device_elapsed", timer_resolution_us=.01,
        timer_resolution_evidence=[_evidence("measured").to_dict()],
        included_overheads={"launch": True}, warmup=10, repetitions=2,
        cache_state="warm", clocks={}, runtime_version=None,
        compiler_version=None, provenance={"file": "measurements.csv"},
        unknown_reasons={"dispersion_us": "not reported",
                         "runtime_version": "not provided",
                         "compiler_version": "not provided"})
    assert Measurement.from_dict(value.to_dict()).to_dict() == value.to_dict()
    data = value.to_dict(); data["sample_count"] = 3
    with pytest.raises(ValueError, match="sample_count"):
        Measurement.from_dict(data)


def test_profile_hash_tracks_tables_not_evidence_location():
    kwargs = dict(schema_version=SCHEMA_VERSION, profile_id="950DT-profile",
        model_name="950DT", silicon_revision=None, mode="engineering",
        core_topology={}, clocks={}, instruction_capabilities={}, local_memory={},
        shared_memory={}, bandwidth_routes={"HBM": {"bytes_per_us": 4_000_000}},
        compute_tables={}, launch_model={}, evidence={"hbm": _evidence().to_dict()},
        dependency_hashes={"bandwidth_table": SHA_A},
        unknown_reasons={"silicon_revision": "not provided"})
    profile = DeviceProfile(**kwargs); same = DeviceProfile(**copy.deepcopy(kwargs))
    same.evidence["hbm"]["source_ref"] = "moved provenance"
    assert profile.hash_content() == same.hash_content()
    changed = DeviceProfile(**copy.deepcopy(kwargs)); changed.dependency_hashes["bandwidth_table"] = SHA_B
    assert profile.hash_content() != changed.hash_content()


def test_kernel_workload_serializes_reference_without_ir_codec():
    value = KernelWorkload(schema_version=SCHEMA_VERSION, case_id="case-1",
        semantic_hash=SHA_A, ir_ref=_artifact(), launch_plan=_launch(),
        argument_bindings={}, memory_views=[], resource_usage={},
        coverage=_coverage().to_dict())
    payload = value.to_dict()
    assert "ir" not in payload
    assert KernelWorkload.from_dict(payload).to_dict() == payload


def test_trace_preserves_source_predecessor_and_busy_time():
    event = {"event_id": "e0", "source_span": "x:1",
        "logical_program_id": [0, 0, 0], "physical_core_id": 0,
        "subblock_id": 0, "resource": "VEC", "op_class": "vadd",
        "op_kind": "cost", "dtype": "fp16", "shape": [16],
        "useful_work": 16, "issued_work": 16, "logical_bytes": 64,
        "transferred_bytes": 64, "predecessors": [], "service_us": 1.0,
        "start_us": 0.0, "end_us": 1.0, "wait_reasons": [],
        "model_key": "vec.vadd", "evidence_refs": ["cycles-v1"]}
    value = SimulationTrace(schema_version=SCHEMA_VERSION, case_id="case-1",
        profile_hash=SHA_A, events=[event], resource_busy_us={"VEC:0": 1.0},
        critical_path=["e0"], makespan_us=1.0)
    assert SimulationTrace.from_dict(value.to_dict()).to_dict() == value.to_dict()


def _calibration(selectors):
    values = {n: {"value": 1.0, "quantity": "service_cost_multiplier",
                  "selector": s, "applicability_domain": {"family": "synthetic"},
                  "transfer_evidence_refs": ["shared-implementation"]}
              for n, s in selectors.items()}
    return CalibrationArtifact(schema_version=SCHEMA_VERSION, calibration_id="cal-1",
        dataset_hash=SHA_A, source_profile_hash=SHA_B, split_manifest={},
        parameter_values=values,
        parameter_bounds={n: [.5, 2.] for n in values},
        parameter_transfer_policy={n: "shared_model" for n in values},
        frozen_parameters=[], identifiability_report={}, validation_metrics={},
        model_version="synthetic-v1", seed=950, provenance={})


def test_calibration_rejects_overlapping_selectors():
    _calibration({"vec": {"resource": "VEC"}, "cube": {"resource": "CUBE"}})
    with pytest.raises(ValueError, match="overlapping selectors"):
        _calibration({"vec": {"resource": "VEC"},
                      "vadd": {"resource": "VEC", "op_class": "vadd"}})


def _prediction(status="ok"):
    ok = status == "ok"
    estimate = {"source_body_us": 8. if ok else None,
        "source_overhead_us": 2. if ok else None, "source_total_us": 10. if ok else None,
        "target_body_us": 3. if ok else None, "target_overhead_us": 2. if ok else None,
        "target_total_us": 5. if ok else None, "eligibility": ok,
        "reasons": [] if ok else ["unsupported source op"]}
    return PredictionRecord(schema_version=SCHEMA_VERSION, case_id="case-1",
        workload_id="workload-1", mode="frozen_schedule", source_profile_hash=SHA_A,
        target_profile_hash=SHA_B, source_ir_hash=SHA_A, target_ir_hash=None,
        calibration_id=None, scenario_id="hbm_only_equal_efficiency", run_id="run-1",
        source_measured_us=10. if ok else None, estimates={"physics_raw": estimate},
        selected_method="physics_raw" if ok else None,
        selection_reason="selected raw" if ok else "unsupported source op",
        target_predicted_us=5. if ok else None,
        measured_source_over_target=2. if ok else None,
        model_source_over_target=2. if ok else None, execution_status=status,
        estimate_status="model_only", target_validation="unvalidated",
        unknown_reasons={"target_ir_hash": "source artifact reused"})


def test_prediction_roundtrip_failure_and_target_validation_gates():
    value = _prediction(); assert PredictionRecord.from_dict(value.to_dict()).to_dict() == value.to_dict()
    failed = _prediction("unsupported"); data = failed.to_dict(); data["target_predicted_us"] = 5.
    with pytest.raises(ValueError, match="failure cannot contain predictions"):
        PredictionRecord.from_dict(data)
    data = value.to_dict(); data["target_validation"] = "heldout_validated"
    with pytest.raises(ValueError, match="DT evidence"):
        PredictionRecord.from_dict(data)


def test_human_review_requires_record_bound_to_hash():
    IssueReview(schema_version=SCHEMA_VERSION, issue_id="C01",
                status="awaiting_human_review", human_review=None)
    with pytest.raises(ValueError, match="human_review"):
        IssueReview(schema_version=SCHEMA_VERSION, issue_id="C01",
                    status="reviewed_complete", human_review=None)
    done = IssueReview(schema_version=SCHEMA_VERSION, issue_id="C01",
        status="reviewed_complete", human_review={"reviewer": "human",
        "artifact_hash": SHA_A, "reviewed_at": "2026-09-15",
        "review_url": "https://example.invalid/review", "confirmed": True})
    assert done.status == "reviewed_complete"


def test_legacy_default_zeros_are_not_verified_split():
    value = adapt_operator_result(OperatorResult(latency=7.))
    assert value["body_us"] is value["overhead_us"] is None and value["reasons"]
    verified = OperatorResult(latency=7., kernel_body_latency=6., kernel_launch_overhead=1.)
    assert adapt_operator_result(verified, split_verified=True)["body_us"] == 6.
    with pytest.raises(ValueError, match="split disagrees"):
        adapt_operator_result(OperatorResult(latency=7.), split_verified=True)
