"""TileSim THEO adapter for new-Case inference with the frozen RC6 model."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from core.arch.names import ArchFamily
from core.pipeline.basic_operator import OperatorResult, StrictOperatorExtraParam
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

from .case_feature_adapter import build_rc6_case_features
from .model.rc6_model import RC6Model
from .training_support import RC6_TRAINING_SUPPORT_SHA256

RC6_RELEASE_VERSION = "1.0.0"
RC6_MODEL_VERSION = "RC6_FINAL_NONNEG_STAGE2"
RC6_ORIGINAL_RELEASE_MODEL_SHA256 = "bd808d04f790264590f91f0cf61958a5407ac4697e80c6f270984309a3e41a2a"
RC6_MODEL_SHA256 = "7e9e3fcce0df9372895baa2d20f93f9c43820c04bbd4eafa550b72af11c13ce7"
RC6_COEFFICIENTS_SHA256 = "925e7adfba7823231ab45289e7ef8905d88f1bce4cd3b52bd0b16e9d97855bc5"
RC6_ORIGINAL_RELEASE_RUNTIME_SHA256 = "3f4ab3e91335faf832dfb97f2fcf8fe9992dbc1b554d96658dddd4c608b2fa3b"
RC6_RUNTIME_SHA256 = "2651ed59c2a517629398f9155a2a614ca58973ff14861d2aea7d70908ad460de"
RC6_SCHEMA_SHA256 = "5b17f37c96b751c6a3894b3aff823439914b5580c65b732fba20a592df7bfe75"
RC6_SUPPORTED_SPEC = "950DT_9582"
TARGETS = ("mean", "persistent", "critical")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def load_rc6_model() -> RC6Model:
    """Load and hash-verify the one frozen RC6 release shipped with TileSim."""
    model_dir = Path(__file__).resolve().parent / "model"
    model_path = model_dir / "rc6_fitted_model.json"
    schema_path = model_dir / "rc6_feature_schema.json"
    runtime_path = model_dir / "rc6_model.py"
    expected = {
        model_path: RC6_MODEL_SHA256,
        schema_path: RC6_SCHEMA_SHA256,
        runtime_path: RC6_RUNTIME_SHA256,
    }
    for path, digest in expected.items():
        if _sha256(path) != digest:
            raise RuntimeError(f"Bundled RC6 artifact hash mismatch: {path.name}")
    model = RC6Model.load(model_path)
    if model.model.get("model_version") != RC6_MODEL_VERSION:
        raise RuntimeError(
            f"Unexpected RC6 model version: {model.model.get('model_version')!r}"
        )
    coefficient_payload = json.dumps(
        {"stage1": model.model["stage1"], "stage2": model.model["stage2"]},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")
    coefficient_digest = hashlib.sha256(coefficient_payload).hexdigest()
    if coefficient_digest != RC6_COEFFICIENTS_SHA256:
        raise RuntimeError("Bundled RC6 coefficient payload hash mismatch")
    return model


@dataclass
class RC6ExtraParam(StrictOperatorExtraParam):
    """Only expose the fitted-model target selector on this backend."""

    rc6_latency_target: str = "critical"

    @classmethod
    def from_dict(cls, data: dict | None):
        data = {} if data is None else data
        if not isinstance(data, dict):
            raise ValueError("RC6 extra_param must be an object")
        unknown = set(data) - {"rc6_latency_target"}
        if unknown:
            raise ValueError(
                "RC6 supports only extra_param.rc6_latency_target; "
                f"unsupported generic options: {sorted(unknown)}"
            )
        return cls(rc6_latency_target=data.get("rc6_latency_target", "critical"))


class RC6TheoreticalOperator(TheoreticalOperator):
    """Shared THEO registration adapter for the four RC6 Fusion operators."""

    rc6_operator = ""
    fusion_family = "V2"

    def _input_check(self):
        # The complete Case/model contract is validated in run(), before inference.
        return None

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        return {}

    def _selected_target(self) -> str:
        target = (
            getattr(self.op_input.param, "rc6_latency_target", "critical")
            if self.op_input.param else "critical"
        )
        if target not in TARGETS:
            raise ValueError(
                "extra_param.rc6_latency_target must be mean, persistent, or critical"
            )
        return target

    def _validate_hardware(self) -> None:
        hardware = self.op_input.hardware
        if hardware.family != ArchFamily.A5:
            raise ValueError("RC6 Fusion Case query supports only Ascend A5 hardware")
        if hardware.config.spec_name != RC6_SUPPORTED_SPEC:
            raise ValueError(
                f"RC6 1.0.0 is restricted to {RC6_SUPPORTED_SPEC}; "
                f"got {hardware.config.spec_name!r}"
            )

    def run(self) -> OperatorResult:
        data = self.op_input.input_dict
        if not isinstance(data, dict) or set(data) != {"rc6_case_query"}:
            raise ValueError(
                "RC6 requires input_dict.rc6_case_query; do not mix caller feature ledgers "
                "or a separate fusion_contract"
            )
        self._validate_hardware()

        param = self.op_input.param
        if param is not None and (param.enable_fit or param.fit_param):
            raise ValueError(
                "RC6 is already a frozen fitted model; generic enable_fit/fit_param is not supported"
            )
        target = self._selected_target()
        query = data["rc6_case_query"]
        if not isinstance(query, dict):
            raise ValueError("input_dict.rc6_case_query must be an object")
        unknown = set(query) - {"case", "include_feature_ledger"}
        if unknown:
            raise ValueError(f"unsupported rc6_case_query fields: {sorted(unknown)}")
        if "case" not in query:
            raise ValueError(
                "rc6_case_query.case is required: this endpoint performs online inference for a supplied Case"
            )
        include_ledger = query.get("include_feature_ledger", False)
        if not isinstance(include_ledger, bool):
            raise ValueError("include_feature_ledger must be a boolean")
        case = query["case"]
        if not isinstance(case, dict):
            raise ValueError("rc6_case_query.case must be an object")

        model = load_rc6_model()
        metadata, rows, provenance = build_rc6_case_features(
            case,
            operator=self.rc6_operator,
            family=self.fusion_family,
            hardware_aiv_core_num=self.op_input.hardware.aiv_core_num,
        )
        prediction = model.predict_case(metadata, rows)
        stage1 = prediction["stage1"][target]
        e2e = prediction["e2e"]
        latency = float(e2e[target])
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError(f"RC6 returned invalid {target} E2E latency: {latency}")

        result = OperatorResult(
            latency=latency,
            aiv_mte2_time=float(stage1["mte2"]),
            aiv_mte3_time=float(stage1["mte3"]),
            aiv_vec_time=float(stage1["vec"]),
            kernel_body_latency=latency,
            kernel_launch_overhead=0.0,
        )
        # RC6 Stage 2 already is the returned E2E duration. TileSim must not add
        # a generic launch term without a matching launch-overhead calibration.
        result._kernel_launch_finalized = True

        rc6 = {
            "release": f"RC6_NONNEGATIVE_RELEASE_{RC6_RELEASE_VERSION}",
            "model_version": RC6_MODEL_VERSION,
            "model_sha256": RC6_MODEL_SHA256,
            "original_release_model_sha256": RC6_ORIGINAL_RELEASE_MODEL_SHA256,
            "coefficient_payload_sha256": RC6_COEFFICIENTS_SHA256,
            "training_support_profile_sha256": RC6_TRAINING_SUPPORT_SHA256,
            "runtime_sha256": RC6_RUNTIME_SHA256,
            "original_release_runtime_sha256": RC6_ORIGINAL_RELEASE_RUNTIME_SHA256,
            "feature_schema_sha256": RC6_SCHEMA_SHA256,
            "evaluator": "frozen RC6 two-stage nonnegative predictor",
            "query_mode": "new_case_online_inference",
            "case_id": metadata["case_id"],
            "operator": self.rc6_operator,
            "family": self.fusion_family,
            "domain": metadata["domain"],
            "node_scale": metadata["node_scale"],
            "selected_latency_target": target,
            "selected_duration_us": latency,
            "stage1_us": prediction["stage1"],
            "e2e_us": e2e,
            "physical_feature_source": "fit_rc4_physical_formula_port",
            "feature_generation": provenance,
            "training_support": provenance["training_support"],
            "metadata_bindings": provenance["metadata_bindings"],
            "native_dsl_feature_parity_certified": False,
            "not_online_recomputed": False,
            "response_metric_availability": {
                "latency": "available_rc6_stage2_e2e",
                "component_latency.MTE2_AIV": "available_rc6_stage1",
                "component_latency.MTE3": "available_rc6_stage1",
                "component_latency.VEC": "available_rc6_stage1",
                "stage1_scalar": "available_under_tiling_info.rc6.stage1_us",
                "component_latency.CUBE_MTE1_MTE2_FIXPIPE": "not_provided_by_rc6_generic_api_default_zero_is_not_measured",
                "compute_workload": "not_provided_by_rc6_generic_api_default_zero_is_not_measured",
                "gm_volume": "not_provided_by_rc6_generic_api_default_zero_is_not_measured",
                "mem_volume": "not_provided_by_rc6_generic_api_default_empty_is_not_measured",
                "aic_aiv_cycles": "not_provided_by_rc6",
            },
            "kernel_launch_overhead_added": False,
            "hardware": {
                "spec_name": self.op_input.hardware.config.spec_name,
                "arch_family": self.op_input.hardware.family.value,
                "aic_core_num": self.op_input.hardware.aic_core_num,
                "aiv_core_num": self.op_input.hardware.aiv_core_num,
            },
        }
        if self.fusion_family == "V2":
            rc6["input_warnings"] = [
                "Case E is used for topology/TopK validation but intentionally omitted from RC6 metadata, matching all V2 training rows",
                "V2 RC6 feature q is fixed to 1 for every trained category, including BF16/BF16",
            ]
        else:
            rc6["input_warnings"] = [
                "V3 RC6 feature q is fixed to 0, matching all V3 training rows",
            ]
        if provenance["training_support"]["status"] == "MARGINAL_OOD":
            rc6["input_warnings"].append(
                "One or more model metadata fields are outside this domain's training "
                "marginal ranges/categories; prediction is returned as extrapolation "
                "and accuracy is not guaranteed."
            )
        if include_ledger:
            rc6["generated_feature_rows"] = rows
        rc6["generated_feature_row_count"] = len(rows)
        result.tuning_result["rc6"] = rc6
        return result
