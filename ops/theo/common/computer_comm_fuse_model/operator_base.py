"""TileSim THEO adapter for new-Case inference with the frozen Computer-Comm-Fuse-Model model."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from core.arch.names import ArchFamily
from core.common import DType
from core.common.entity import MemLoc
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.core import ForOp, IfOp, MirOp, TaskOp
from core.frontend.ir.mir.verifier import verify_module
from core.pipeline.basic_operator import OperatorResult, StrictOperatorExtraParam
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

from .case_feature_adapter import build_computer_comm_fuse_model_case_features
from .dsl_feature_adapter import bind_case_to_mir
from .source_model import build_source_a5_dsl_context
from .hardware_calibration import (
    build_hardware_calibration,
    identity_hardware_calibration,
)
from .model.model import ComputerCommFuseModel
from .training_support import TRAINING_SUPPORT_SHA256

MODEL_RELEASE_VERSION = "1.0.0"
MODEL_VERSION = "computer_comm_fuse_model_nonnegative_stage2"
SOURCE_RELEASE_MODEL_SHA256 = "bd808d04f790264590f91f0cf61958a5407ac4697e80c6f270984309a3e41a2a"
MODEL_SHA256 = "d4ccfb171f9ba02b102951558e2b893ec04e107c11e432681a452e27804ccf15"
COEFFICIENTS_SHA256 = "925e7adfba7823231ab45289e7ef8905d88f1bce4cd3b52bd0b16e9d97855bc5"
SOURCE_RELEASE_RUNTIME_SHA256 = "3f4ab3e91335faf832dfb97f2fcf8fe9992dbc1b554d96658dddd4c608b2fa3b"
MODEL_RUNTIME_SHA256 = "8f3c4887b32a960d536cd3c2529ecb8073bca242e169e3695d53a1131292b10a"
HARDWARE_CALIBRATION_SHA256 = "8796fd39db8831581078393517b6fa8e1f50a7fa026fb032c68d4487b4eb64cc"
FEATURE_SCHEMA_SHA256 = "17d7fe823b46f9e2b202f727bd110906ff55daedd69dc8c3da96480cf685a7a3"
SUPPORTED_HARDWARE_SPEC = "950DT_9582"
TARGETS = ("mean", "persistent", "critical")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def load_computer_comm_fuse_model() -> ComputerCommFuseModel:
    """Load and hash-verify the one frozen Computer-Comm-Fuse-Model release shipped with TileSim."""
    model_dir = Path(__file__).resolve().parent / "model"
    model_path = model_dir / "fitted_model.json"
    schema_path = model_dir / "feature_schema.json"
    runtime_path = model_dir / "model.py"
    calibration_path = Path(__file__).resolve().parent / "hardware_calibration.py"
    expected = {
        model_path: MODEL_SHA256,
        schema_path: FEATURE_SCHEMA_SHA256,
        runtime_path: MODEL_RUNTIME_SHA256,
        calibration_path: HARDWARE_CALIBRATION_SHA256,
    }
    for path, digest in expected.items():
        if _sha256(path) != digest:
            raise RuntimeError(f"Bundled Computer-Comm-Fuse-Model artifact hash mismatch: {path.name}")
    model = ComputerCommFuseModel.load(model_path)
    if model.model.get("model_version") != MODEL_VERSION:
        raise RuntimeError(
            f"Unexpected Computer-Comm-Fuse-Model model version: {model.model.get('model_version')!r}"
        )
    coefficient_payload = json.dumps(
        {"stage1": model.model["stage1"], "stage2": model.model["stage2"]},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")
    coefficient_digest = hashlib.sha256(coefficient_payload).hexdigest()
    if coefficient_digest != COEFFICIENTS_SHA256:
        raise RuntimeError("Bundled Computer-Comm-Fuse-Model coefficient payload hash mismatch")
    return model


@dataclass
class ComputerCommFuseModelExtraParam(StrictOperatorExtraParam):
    """Only expose the fitted-model target selector on this backend."""

    computer_comm_fuse_model_latency_target: str = "critical"
    computer_comm_fuse_model_hardware_calibration: bool = True

    @classmethod
    def from_dict(cls, data: dict | None):
        data = {} if data is None else data
        if not isinstance(data, dict):
            raise ValueError("Computer-Comm-Fuse-Model extra_param must be an object")
        unknown = set(data) - {
            "computer_comm_fuse_model_latency_target",
            "computer_comm_fuse_model_hardware_calibration",
        }
        if unknown:
            raise ValueError(
                "Computer-Comm-Fuse-Model supports only its latency-target and hardware-calibration selectors; "
                f"unsupported generic options: {sorted(unknown)}"
            )
        calibration = data.get("computer_comm_fuse_model_hardware_calibration", True)
        if not isinstance(calibration, bool):
            raise ValueError("extra_param.computer_comm_fuse_model_hardware_calibration must be a boolean")
        return cls(
            computer_comm_fuse_model_latency_target=data.get("computer_comm_fuse_model_latency_target", "critical"),
            computer_comm_fuse_model_hardware_calibration=calibration,
        )


class ComputerCommFuseModelOperator(TheoreticalOperator):
    """Shared THEO registration adapter for the four Computer-Comm-Fuse-Model Fusion operators."""

    fusion_operator = ""
    fusion_family = "V2"

    def _input_check(self):
        # The complete Case/model contract is validated in run(), before inference.
        return None

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        return {}

    def _selected_target(self) -> str:
        target = (
            getattr(self.op_input.param, "computer_comm_fuse_model_latency_target", "critical")
            if self.op_input.param else "critical"
        )
        if target not in TARGETS:
            raise ValueError(
                "extra_param.computer_comm_fuse_model_latency_target must be mean, persistent, or critical"
            )
        return target

    def _hardware_calibration_enabled(self) -> bool:
        return bool(
            getattr(self.op_input.param, "computer_comm_fuse_model_hardware_calibration", True)
            if self.op_input.param else True
        )

    def _validate_hardware(self) -> None:
        hardware = self.op_input.hardware
        if hardware.family != ArchFamily.A5:
            raise ValueError("Computer-Comm-Fuse-Model Fusion Case query supports only Ascend A5 hardware")
        if hardware.config.spec_name != SUPPORTED_HARDWARE_SPEC:
            raise ValueError(
                f"Computer-Comm-Fuse-Model 1.0.0 is restricted to {SUPPORTED_HARDWARE_SPEC}; "
                f"got {hardware.config.spec_name!r}"
            )

    @staticmethod
    def _summarize_dsl_mir(module) -> dict[str, Any]:
        """Summarize source-stage MIR without turning MIR counts into RC6 features."""
        from collections import Counter

        operation_counts: Counter[str] = Counter()
        task_names: list[str] = []
        source_events: list[dict[str, Any]] = []
        remote_window_ops: list[dict[str, Any]] = []
        loop_count = 0

        def jsonable(value):
            if value is None or isinstance(value, (str, int, float, bool)):
                return value
            if hasattr(value, "name"):
                return str(value.name)
            return str(value)

        def visit(nodes):
            nonlocal loop_count
            for node in nodes:
                if isinstance(node, MirOp):
                    operation_counts[node.op] += 1
                    attrs = getattr(node, "attrs", {}) or {}
                    if node.op in {"ts.source_event", "source_event"}:
                        source_events.append({str(k): jsonable(v) for k, v in attrs.items()})
                    if attrs.get("transport") == "remote_window":
                        remote_window_ops.append({
                            "op": node.op,
                            "block_count": jsonable(attrs.get("block_count")),
                            "block_len": jsonable(attrs.get("block_len")),
                            "overload": jsonable(attrs.get("overload")),
                            "cost_status": "structural_unpriced_remote_window",
                        })
                elif isinstance(node, TaskOp):
                    task_names.append(node.name)
                    visit(node.body)
                elif isinstance(node, ForOp):
                    loop_count += 1
                    visit(node.body)
                elif isinstance(node, IfOp):
                    visit(node.then_body)
                    visit(node.else_body)

        for function in module.funcs:
            visit(function.body)
        return {
            "frontend": module.attrs.get("frontend"),
            "function_names": [function.name for function in module.funcs],
            "task_names": task_names,
            "task_count": len(task_names),
            "for_loop_count": loop_count,
            "mir_operation_counts": dict(sorted(operation_counts.items())),
            "source_event_count": len(source_events),
            "source_events": source_events,
            "remote_window_operation_count": len(remote_window_ops),
            "remote_window_operations": remote_window_ops,
            "remote_window_physical_bytes": None,
        }

    @staticmethod
    def _canonical_source_case(case: dict[str, Any], provenance: dict[str, Any]) -> dict[str, Any]:
        """Normalize already-validated RC6 aliases for the source and MIR adapters."""
        contract = provenance["case_contract"]
        shape_aliases = {"ep", "ep_size", "batch", "hidden", "hidden_size", "top_k", "topk",
                         "experts", "num_experts", "aiv", "aiv_num", "aiv_cores", "global_bs", "global_batch"}
        result = {key: value for key, value in case.items() if key not in shape_aliases}
        result.update({key: contract[key] for key in ("P", "B", "H", "K", "N", "G", "dtype")})
        result["E"] = contract["E_for_case_validation"]
        return result

    def _lower_source_dsl(
        self, case: dict[str, Any], metadata: dict[str, Any], provenance: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], Any | None]:
        """Lower the source-derived A5 StageDAG; never price remote Window as local GM."""
        try:
            case = self._canonical_source_case(case, provenance)
            local_mem = getattr(self.op_input.hardware.config, "local_mem", {}) or {}
            ub_size_bytes = int(local_mem.get(MemLoc.UB, local_mem.get("UB", 0)) or 0)
            context = build_source_a5_dsl_context(
                case,
                operator=self.fusion_operator,
                family=self.fusion_family,
                normalized=metadata,
                hardware_aiv_core_num=self.op_input.hardware.aiv_core_num,
                hardware_ub_size_bytes=ub_size_bytes,
            )
        except Exception as exc:
            source_model = {
                "status": "UNSUPPORTED_SOURCE_BRANCH",
                "error": f"{type(exc).__name__}: {exc}",
                "source_dsl_used_for_rc6_feature_generation": False,
                "source_dsl_used_for_rc6_latency": False,
                "native_dsl_feature_parity_certified": False,
            }
            return {
                "status": "NOT_LOWERED_UNSUPPORTED_SOURCE_BRANCH",
                "error": source_model["error"],
                "used_for_rc6_feature_generation": False,
                "used_for_rc6_latency": False,
            }, source_model, None

        source_model = context["source_model"]
        operator_dsl = context["dsl"]
        dynamic_shape = context["dynamic_shape"]
        if operator_dsl is None or dynamic_shape is None:
            return {
                "status": "NOT_LOWERED",
                "reason": source_model.get("reason"),
                "used_for_rc6_feature_generation": False,
                "used_for_rc6_latency": False,
            }, source_model, None

        try:
            module = dsl_to_mir(operator_dsl, dynamic_shape=dynamic_shape)
            verify_module(module)
            summary = self._summarize_dsl_mir(module)
            dsl_frontend = {
                "status": "SOURCE_STAGE_DAG_LOWERED_TO_TS_MIR",
                "mir_verification": "PASS",
                "dsl_contract_kind": "source_derived_a5_stage_dag",
                "dsl_function": getattr(operator_dsl, "__name__", type(operator_dsl).__name__),
                "dynamic_shape": {
                    key: (value.name if isinstance(value, DType) else value)
                    for key, value in dynamic_shape.items()
                },
                **summary,
                "source_fidelity": "SOURCE_DERIVED_SUPPORTED_BRANCH_WITH_EXPLICIT_GAPS",
                "used_for_rc6_feature_generation": True,
                "used_for_rc6_latency": False,
                "used_for_rc6_workload_extraction": False,
                "rc6_feature_path": "TS_MIR_signature_bound_case_to_unchanged_original_rc4_feature_formula_port",
                "feature_binding_mode": "TS_MIR_SIGNATURE_TO_RC6_CASE_ADAPTER",
                "native_dsl_feature_parity_certified": False,
            }
            source_model["dsl_lowering_status"] = "PASS"
            source_model["dsl_function"] = dsl_frontend["dsl_function"]
            source_model["dsl_source_event_count"] = summary["source_event_count"]
            source_model["remote_window_operation_count"] = summary["remote_window_operation_count"]
            return dsl_frontend, source_model, module
        except Exception as exc:
            source_model["status"] = "SOURCE_DSL_LOWERING_FAILED"
            source_model["dsl_lowering_status"] = "FAIL"
            source_model["dsl_lowering_error"] = f"{type(exc).__name__}: {exc}"
            return {
                "status": "SOURCE_DSL_LOWERING_FAILED",
                "dsl_function": getattr(operator_dsl, "__name__", type(operator_dsl).__name__),
                "error": source_model["dsl_lowering_error"],
                "used_for_rc6_feature_generation": False,
                "used_for_rc6_latency": False,
            }, source_model, None

    def run(self) -> OperatorResult:
        data = self.op_input.input_dict
        if not isinstance(data, dict) or set(data) != {"computer_comm_fuse_model"}:
            raise ValueError(
                "Computer-Comm-Fuse-Model requires input_dict.computer_comm_fuse_model; do not mix caller feature ledgers "
                "or a separate fusion_contract"
            )
        self._validate_hardware()

        param = self.op_input.param
        if param is not None and (param.enable_fit or param.fit_param):
            raise ValueError(
                "Computer-Comm-Fuse-Model is already a frozen fitted model; generic enable_fit/fit_param is not supported"
            )
        target = self._selected_target()
        query = data["computer_comm_fuse_model"]
        if not isinstance(query, dict):
            raise ValueError("input_dict.computer_comm_fuse_model must be an object")
        unknown = set(query) - {"case", "include_feature_ledger"}
        if unknown:
            raise ValueError(f"unsupported computer_comm_fuse_model fields: {sorted(unknown)}")
        if "case" not in query:
            raise ValueError(
                "computer_comm_fuse_model.case is required: this endpoint performs online inference for a supplied Case"
            )
        include_ledger = query.get("include_feature_ledger", False)
        if not isinstance(include_ledger, bool):
            raise ValueError("include_feature_ledger must be a boolean")
        case = query["case"]
        if not isinstance(case, dict):
            raise ValueError("computer_comm_fuse_model.case must be an object")

        model = load_computer_comm_fuse_model()
        metadata, rows, provenance = build_computer_comm_fuse_model_case_features(
            case,
            operator=self.fusion_operator,
            family=self.fusion_family,
            hardware_aiv_core_num=self.op_input.hardware.aiv_core_num,
        )
        dsl_frontend, source_model, mir_module = self._lower_source_dsl(case, metadata, provenance)
        dsl_feature_binding = {
            "status": "NOT_RUN_DSL_LOWERING_UNAVAILABLE",
            "feature_binding_mode": "CASE_METADATA_FALLBACK",
            "native_dsl_feature_parity_certified": False,
        }
        if mir_module is not None:
            # Case aliases have already been validated by the frozen adapter.
            # Supply the canonical fields for the source/MIR binder without
            # reinterpreting V2 missing-E metadata.
            binding_case = self._canonical_source_case(case, provenance)
            feature_case, dsl_feature_binding = bind_case_to_mir(
                binding_case,
                operator=self.fusion_operator,
                family=self.fusion_family,
                mir_module=mir_module,
                expected_dsl_aiv=source_model["aiv_count"],
            )
            mir_metadata, mir_rows, mir_provenance = build_computer_comm_fuse_model_case_features(
                feature_case,
                operator=self.fusion_operator,
                family=self.fusion_family,
                hardware_aiv_core_num=self.op_input.hardware.aiv_core_num,
            )
            if mir_metadata != metadata or mir_rows != rows:
                raise ValueError(
                    "TS-MIR-bound Case changed the frozen RC6 metadata/feature ledger; "
                    "refusing to silently run RC6 with a different feature contract"
                )
            metadata, rows, provenance = mir_metadata, mir_rows, mir_provenance
            source_model["feature_binding"] = dsl_feature_binding
            source_model["source_dsl_used_for_rc6_feature_generation"] = True
            source_model["rc6_feature_input_source"] = "TS_MIR_SIGNATURE_BOUND_CASE"
            source_model["rc6_feature_generation"] = (
                "MIR-bound Case through unchanged original 40+8 RC4 physical() formula port"
            )
            dsl_frontend["used_for_rc6_feature_generation"] = True
            dsl_frontend["feature_binding_mode"] = dsl_feature_binding["feature_binding_mode"]
            dsl_frontend["native_dsl_feature_parity_certified"] = False
        else:
            # An unsupported explicit source branch or failed lowering is not
            # a successful DSL prediction. Do not silently return a Case-only result.
            raise ValueError("Fusion DSL required: " + str(dsl_frontend.get("error", dsl_frontend.get("reason", dsl_frontend["status"]))))
        calibration_enabled = self._hardware_calibration_enabled()
        hardware_calibration = (
            build_hardware_calibration(self.op_input.hardware, rows)
            if calibration_enabled
            else identity_hardware_calibration(
                enabled=False,
                spec_name=self.op_input.hardware.config.spec_name,
            )
        )
        prediction = model.predict_case(
            metadata,
            rows,
            stage1_adjustment=hardware_calibration["factors"],
        )
        stage1 = prediction["stage1"][target]
        e2e = prediction["e2e"]
        latency = float(e2e[target])
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError(f"Computer-Comm-Fuse-Model returned invalid {target} E2E latency: {latency}")

        result = OperatorResult(
            latency=latency,
            aiv_mte2_time=float(stage1["mte2"]),
            aiv_mte3_time=float(stage1["mte3"]),
            aiv_vec_time=float(stage1["vec"]),
            kernel_body_latency=latency,
            kernel_launch_overhead=0.0,
        )
        # Computer-Comm-Fuse-Model Stage 2 already is the returned E2E duration. TileSim must not add
        # a generic launch term without a matching launch-overhead calibration.
        result._kernel_launch_finalized = True

        computer_comm_fuse_model = {
            "release": f"computer_comm_fuse_model-{MODEL_RELEASE_VERSION}",
            "model_version": MODEL_VERSION,
            "model_sha256": MODEL_SHA256,
            "original_release_model_sha256": SOURCE_RELEASE_MODEL_SHA256,
            "coefficient_payload_sha256": COEFFICIENTS_SHA256,
            "training_support_profile_sha256": TRAINING_SUPPORT_SHA256,
            "runtime_sha256": MODEL_RUNTIME_SHA256,
            "original_release_runtime_sha256": SOURCE_RELEASE_RUNTIME_SHA256,
            "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
            "evaluator": "frozen Computer-Comm-Fuse-Model two-stage predictor with TileSim hardware-parameter Stage1 adjustment",
            "query_mode": "new_case_online_inference",
            "case_id": metadata["case_id"],
            "operator": self.fusion_operator,
            "family": self.fusion_family,
            "domain": metadata["domain"],
            "node_scale": metadata["node_scale"],
            "selected_latency_target": target,
            "selected_duration_us": latency,
            "stage1_us": prediction["stage1"],
            "stage1_uncalibrated_us": prediction["stage1_uncalibrated"],
            "hardware_calibration": hardware_calibration,
            "e2e_us": e2e,
            "physical_feature_source": "fit_rc4_physical_formula_port",
            "integration_scope": "DSL_MIR_VERIFIED_SIGNATURE_BOUND_FROZEN_FIT_NOT_NATIVE_INSTRUCTION_PARITY",
            "native_instruction_workload_extraction": False,
            "dsl_frontend": dsl_frontend,
            "dsl_feature_binding": dsl_feature_binding,
            "source_a5_model": source_model,
            "feature_generation": provenance,
            "training_support": provenance["training_support"],
            "metadata_bindings": provenance["metadata_bindings"],
            "native_dsl_feature_parity_certified": False,
            "not_online_recomputed": False,
            "response_metric_availability": {
                "latency": "available_model_stage2_e2e",
                "component_latency.MTE2_AIV": "available_model_stage1",
                "component_latency.MTE3": "available_model_stage1",
                "component_latency.VEC": "available_model_stage1",
                "stage1_scalar": "available_under_tiling_info.computer_comm_fuse_model.stage1_us",
                "component_latency.CUBE_MTE1_MTE2_FIXPIPE": "not_provided_by_model_generic_api_default_zero_is_not_measured",
                "cube_utilization_rate": "not_provided_by_model_generic_api_ratio_is_not_measured_utilization",
                "vec_utilization_rate": "derived_pipeline_time_ratio_not_hardware_utilization",
                "l2_hit_rate": "not_provided_by_model_generic_api_default_is_not_measured",
                "compute_workload": "not_provided_by_model_generic_api_default_zero_is_not_measured",
                "gm_volume": "not_provided_by_model_generic_api_default_zero_is_not_measured",
                "mem_volume": "not_provided_by_model_generic_api_default_empty_is_not_measured",
                "aic_aiv_cycles": "not_provided_by_model",
            },
            "kernel_launch_overhead_added": False,
            "hardware": {
                "spec_name": self.op_input.hardware.config.spec_name,
                "arch_family": self.op_input.hardware.family.value,
                "aic_core_num": self.op_input.hardware.aic_core_num,
                "aiv_core_num": self.op_input.hardware.aiv_core_num,
                "aiv_clock_mhz": self.op_input.hardware.config.aiv_clock_freq,
            },
        }
        if self.fusion_family == "V2":
            computer_comm_fuse_model["input_warnings"] = [
                "Case E is used for topology/TopK validation but intentionally omitted from Computer-Comm-Fuse-Model metadata, matching all V2 training rows",
                "V2 Computer-Comm-Fuse-Model feature q is fixed to 1 for every trained category, including BF16/BF16",
            ]
        else:
            computer_comm_fuse_model["input_warnings"] = [
                "V3 Computer-Comm-Fuse-Model feature q is fixed to 0, matching all V3 training rows",
            ]
        if provenance["training_support"]["status"] == "MARGINAL_OOD":
            computer_comm_fuse_model["input_warnings"].append(
                "One or more model metadata fields are outside this domain's training "
                "marginal ranges/categories; prediction is returned as extrapolation "
                "and accuracy is not guaranteed."
            )
        if include_ledger:
            computer_comm_fuse_model["generated_feature_rows"] = rows
        computer_comm_fuse_model["generated_feature_row_count"] = len(rows)
        result.tuning_result["computer_comm_fuse_model"] = computer_comm_fuse_model
        return result
