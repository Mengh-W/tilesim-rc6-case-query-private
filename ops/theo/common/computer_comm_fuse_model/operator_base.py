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
from core.pipeline.basic_operator import OperatorResult, StrictOperatorExtraParam
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

from .case_feature_adapter import build_computer_comm_fuse_model_case_features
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
