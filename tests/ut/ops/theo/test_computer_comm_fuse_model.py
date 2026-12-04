import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from api.operator_api.op_latency_predict import op_latency_predict
from ops.theo.common.computer_comm_fuse_model.operator_base import (
    COEFFICIENTS_SHA256,
    MODEL_SHA256,
    SOURCE_RELEASE_MODEL_SHA256,
    SOURCE_RELEASE_RUNTIME_SHA256,
    MODEL_RUNTIME_SHA256,
    HARDWARE_CALIBRATION_SHA256,
    FEATURE_SCHEMA_SHA256,
    load_computer_comm_fuse_model,
)
from ops.theo.common.computer_comm_fuse_model.training_support import TRAINING_SUPPORT_SHA256

ROOT = Path(__file__).resolve().parents[4]
EXAMPLES = ROOT / "examples" / "computer_comm_fuse_model"

DOMAIN_CASES = [
    ("MoeDistributeDispatchV2", "new_v2_dispatch_ep16_b8.json", "V2_D16_DISPATCH"),
    ("MoeDistributeDispatchV2", "new_v2_dispatch_ep32_b8.json", "V2_D32_DISPATCH"),
    ("MoeDistributeCombineV2", "new_v2_combine_ep32_b8.json", "V2_C32_COMBINE"),
    ("MoeDistributeDispatchV3", "new_v3_dispatch_ep2_b8.json", "V3_SINGLE_DISPATCH_EP2"),
    ("MoeDistributeDispatchV3", "new_v3_dispatch_ep4_b8.json", "V3_SINGLE_DISPATCH_EP4"),
    ("MoeDistributeCombineV3", "new_v3_combine_ep2_b8.json", "V3_SINGLE_COMBINE_EP2"),
    ("MoeDistributeCombineV3", "new_v3_combine_ep4_b8.json", "V3_SINGLE_COMBINE_EP4"),
]


def _request(op_name, case, target="critical", **query_options):
    query = {"case": case, **query_options}
    return {
        "op_name": op_name,
        "backend_type": "theo",
        "target": {"type": "builtin", "arch": "950DT_9582"},
        "input_dict": {"computer_comm_fuse_model": query},
        "extra_param": {"computer_comm_fuse_model_latency_target": target},
    }


@pytest.mark.parametrize("op_name,filename,domain", DOMAIN_CASES)
def test_new_case_online_inference_covers_all_seven_domains(op_name, filename, domain):
    case = json.loads((EXAMPLES / filename).read_text(encoding="utf-8"))
    result = op_latency_predict(_request(op_name, case))
    assert "error" not in result, result.get("error")
    computer_comm_fuse_model = result["tiling_info"]["computer_comm_fuse_model"]
    assert computer_comm_fuse_model["query_mode"] == "new_case_online_inference"
    assert computer_comm_fuse_model["domain"] == domain
    assert computer_comm_fuse_model["not_online_recomputed"] is False
    assert computer_comm_fuse_model["native_dsl_feature_parity_certified"] is False
    dsl = computer_comm_fuse_model["dsl_frontend"]
    assert dsl["status"] == "SOURCE_STAGE_DAG_LOWERED_TO_TS_MIR"
    assert dsl["frontend"] == "dsl"
    assert dsl["task_count"] == 1
    assert dsl["source_fidelity"] == "SOURCE_DERIVED_SUPPORTED_BRANCH_WITH_EXPLICIT_GAPS"
    assert dsl["used_for_rc6_feature_generation"] is True
    assert dsl["used_for_rc6_latency"] is False
    assert dsl["mir_operation_counts"]["ts.data_copy_pad"] >= 1
    assert dsl["mir_operation_counts"]["ts.source_event"] >= 1
    binding = computer_comm_fuse_model["dsl_feature_binding"]
    assert binding["status"] == "PASS_MIR_CASE_CONTRACT_BOUND"
    assert binding["native_dsl_feature_parity_certified"] is False
    assert binding["derived_from_mir"]["expand_rows_capacity"] == (
        binding["retained_case_topology"]["G"]
        * min(
            binding["retained_case_topology"]["E"] // binding["retained_case_topology"]["P"],
            binding["derived_from_mir"]["K"],
        )
    )
    source_model = computer_comm_fuse_model["source_a5_model"]
    assert source_model["source_dsl_used_for_rc6_feature_generation"] is True
    assert source_model["native_dsl_feature_parity_certified"] is False
    assert computer_comm_fuse_model["feature_generation"]["physical_feature_count"] == 40
    assert computer_comm_fuse_model["feature_generation"]["communication_feature_count"] == 8
    assert computer_comm_fuse_model["feature_generation"]["total_feature_count"] == 48
    assert len(computer_comm_fuse_model["stage1_us"]["critical"]) == 4
    assert set(computer_comm_fuse_model["e2e_us"]) == {"mean", "persistent", "critical"}
    assert result["latency"] == pytest.approx(computer_comm_fuse_model["e2e_us"]["critical"])
    assert result["kernel_launch_overhead"] == 0.0


def test_v2_missing_e_training_semantics_are_preserved():
    case = json.loads((EXAMPLES / "new_v2_dispatch_ep16_b8.json").read_text(encoding="utf-8"))
    result = op_latency_predict(_request("MoeDistributeDispatchV2", case))
    assert "error" not in result
    computer_comm_fuse_model = result["tiling_info"]["computer_comm_fuse_model"]
    contract = computer_comm_fuse_model["feature_generation"]["case_contract"]
    assert contract["E_for_case_validation"] == 64
    assert contract["E_in_model_metadata"] is None
    assert contract["q_in_model_metadata"] == 1
    assert "intentionally_missing" in computer_comm_fuse_model["metadata_bindings"]["E"]


def test_v2_combine_nondefault_quant_category_is_supported():
    case = json.loads((EXAMPLES / "new_v2_combine_ep32_bf16_mxfp8_b18.json").read_text(encoding="utf-8"))
    result = op_latency_predict(_request("MoeDistributeCombineV2", case))
    assert "error" not in result, result.get("error")
    computer_comm_fuse_model = result["tiling_info"]["computer_comm_fuse_model"]
    contract = computer_comm_fuse_model["feature_generation"]["case_contract"]
    assert contract["domain"] == "V2_C32_COMBINE"
    assert contract["E_in_model_metadata"] is None
    assert contract["q_in_model_metadata"] == 1
    assert computer_comm_fuse_model["feature_generation"]["metadata_bindings"]["quant_dtype_categories"] == "caller_supplied_exact_quantized_category"


def test_quantized_v2_dsl_contract_binds_frozen_payload_dtype():
    dispatch_case = json.loads((EXAMPLES / "new_v2_dispatch_ep16_int8_b8.json").read_text(encoding="utf-8"))
    dispatch = op_latency_predict(_request("MoeDistributeDispatchV2", dispatch_case))
    assert "error" not in dispatch, dispatch.get("error")
    dispatch_dsl = dispatch["tiling_info"]["computer_comm_fuse_model"]["dsl_frontend"]
    assert dispatch_dsl["dynamic_shape"]["DTYPE_X"] == "BF16"
    assert dispatch_dsl["dynamic_shape"]["DTYPE_PAYLOAD"] == "INT8"

    combine_case = json.loads((EXAMPLES / "new_v2_combine_ep32_bf16_mxfp8_b18.json").read_text(encoding="utf-8"))
    combine = op_latency_predict(_request("MoeDistributeCombineV2", combine_case))
    assert "error" not in combine, combine.get("error")
    combine_dsl = combine["tiling_info"]["computer_comm_fuse_model"]["dsl_frontend"]
    assert combine_dsl["dynamic_shape"]["DTYPE_X"] == "BF16"
    assert combine_dsl["dynamic_shape"]["DTYPE_PAYLOAD"] == "FP8"
    binding = combine["tiling_info"]["computer_comm_fuse_model"]["dsl_feature_binding"]
    assert binding["derived_from_mir"]["dtype"] == "BF16"
    assert binding["derived_from_mir"]["expanded_payload_dtype"] == "BF16"
    assert combine_dsl["dynamic_shape"]["DTYPE_PAYLOAD"] == "FP8"


def test_v3_keeps_real_expert_count_in_model_metadata():
    case = json.loads((EXAMPLES / "new_v3_dispatch_ep2_b8.json").read_text(encoding="utf-8"))
    result = op_latency_predict(_request("MoeDistributeDispatchV3", case))
    assert "error" not in result
    contract = result["tiling_info"]["computer_comm_fuse_model"]["feature_generation"]["case_contract"]
    assert contract["E_in_model_metadata"] == 8
    assert contract["q_in_model_metadata"] == 0


def test_quantized_v2_uses_exact_frozen_categories():
    case = json.loads((EXAMPLES / "new_v2_dispatch_ep16_int8_b8.json").read_text(encoding="utf-8"))
    result = op_latency_predict(_request("MoeDistributeDispatchV2", case))
    assert "error" not in result, result.get("error")
    computer_comm_fuse_model = result["tiling_info"]["computer_comm_fuse_model"]
    assert computer_comm_fuse_model["domain"] == "V2_D16_DISPATCH"
    assert computer_comm_fuse_model["feature_generation"]["case_contract"]["E_in_model_metadata"] is None


@pytest.mark.parametrize(
    "mutation,expected",
    [
        ({"N": 64}, "N=48 only"),
        ({"G": 999}, "must equal sum"),
        ({"tokens_per_rank": [8, 7] + [8] * 14}, "uniform tokens_per_rank"),
        ({"routing_mode": "exact"}, "expected uniform routes"),
        ({"gs": True}, "exclude Ps/shared_experts and GroupSend"),
        ({"Ps": 1}, "exclude Ps/shared_experts and GroupSend"),
        ({"shared_experts": 2}, "exclude Ps/shared_experts and GroupSend"),
        ({"P": 8}, "no trained V2 domain"),
    ],
)
def test_out_of_contract_case_fails_closed(mutation, expected):
    case = json.loads((EXAMPLES / "new_v2_dispatch_ep16_b8.json").read_text(encoding="utf-8"))
    case.update(mutation)
    result = op_latency_predict(_request("MoeDistributeDispatchV2", case))
    assert "error" in result
    assert expected in result["error"]


def test_measured_route_matrix_is_rejected_not_silently_used():
    case = json.loads((EXAMPLES / "new_v3_dispatch_ep2_b8.json").read_text(encoding="utf-8"))
    case["route_matrix"] = [[4, 4], [4, 4]]
    result = op_latency_predict(_request("MoeDistributeDispatchV3", case))
    assert "error" in result
    assert "expected uniform routes" in result["error"]


def test_quantized_v3_is_rejected():
    case = json.loads((EXAMPLES / "new_v3_dispatch_ep2_b8.json").read_text(encoding="utf-8"))
    case.update({"quantized": True, "model_metadata": {"quant": "x", "dtype": "y", "dx": 1, "do": 1}})
    result = op_latency_predict(_request("MoeDistributeDispatchV3", case))
    assert "error" in result
    assert "V3 domains require unknown quant/dtype categories" in result["error"]


def test_selected_target_changes_latency_but_returns_all_targets():
    case = json.loads((EXAMPLES / "new_v3_dispatch_ep2_b8.json").read_text(encoding="utf-8"))
    mean = op_latency_predict(_request("MoeDistributeDispatchV3", case, "mean"))
    persistent = op_latency_predict(_request("MoeDistributeDispatchV3", case, "persistent"))
    critical = op_latency_predict(_request("MoeDistributeDispatchV3", case, "critical"))
    assert mean["latency"] == pytest.approx(mean["tiling_info"]["computer_comm_fuse_model"]["e2e_us"]["mean"])
    assert persistent["latency"] == pytest.approx(persistent["tiling_info"]["computer_comm_fuse_model"]["e2e_us"]["persistent"])
    assert critical["latency"] == pytest.approx(critical["tiling_info"]["computer_comm_fuse_model"]["e2e_us"]["critical"])
    assert mean["tiling_info"]["computer_comm_fuse_model"]["e2e_us"] == persistent["tiling_info"]["computer_comm_fuse_model"]["e2e_us"]


def test_include_feature_ledger_returns_exactly_48_rows():
    case = json.loads((EXAMPLES / "new_v3_dispatch_ep2_b8.json").read_text(encoding="utf-8"))
    result = op_latency_predict(_request(
        "MoeDistributeDispatchV3", case, include_feature_ledger=True
    ))
    assert "error" not in result
    computer_comm_fuse_model = result["tiling_info"]["computer_comm_fuse_model"]
    assert computer_comm_fuse_model["generated_feature_row_count"] == 48
    assert len(computer_comm_fuse_model["generated_feature_rows"]) == 48


def test_computer_comm_fuse_model_bundled_artifact_hashes_match_manifest():
    model = load_computer_comm_fuse_model()
    assert model.model["model_version"] == "computer_comm_fuse_model_nonnegative_stage2"
    assert MODEL_SHA256 == "d4ccfb171f9ba02b102951558e2b893ec04e107c11e432681a452e27804ccf15"
    assert MODEL_RUNTIME_SHA256 == "8f3c4887b32a960d536cd3c2529ecb8073bca242e169e3695d53a1131292b10a"
    assert HARDWARE_CALIBRATION_SHA256 == "8796fd39db8831581078393517b6fa8e1f50a7fa026fb032c68d4487b4eb64cc"
    assert SOURCE_RELEASE_RUNTIME_SHA256 == "3f4ab3e91335faf832dfb97f2fcf8fe9992dbc1b554d96658dddd4c608b2fa3b"
    assert FEATURE_SCHEMA_SHA256 == "17d7fe823b46f9e2b202f727bd110906ff55daedd69dc8c3da96480cf685a7a3"
    assert TRAINING_SUPPORT_SHA256 == "f4a6dd366d94bf4b2ccf225df878bc0812835539b33e291687d0c8c46d9df0c4"


def test_training_support_flags_marginal_ood_without_blocking_prediction():
    case = json.loads((EXAMPLES / "new_v3_dispatch_ep4_b8.json").read_text(encoding="utf-8"))
    result = op_latency_predict(_request("MoeDistributeDispatchV3", case))
    assert "error" not in result, result.get("error")
    computer_comm_fuse_model = result["tiling_info"]["computer_comm_fuse_model"]
    support = computer_comm_fuse_model["training_support"]
    assert support["status"] == "MARGINAL_OOD"
    assert support["accuracy_guaranteed"] is False
    flagged = {item["feature"] for item in support["out_of_range_features"]}
    assert {"B", "H", "K", "G"}.issubset(flagged)
    assert result["latency"] > 0
    assert any("outside this domain's training" in warning for warning in computer_comm_fuse_model["input_warnings"])


def test_training_support_reports_in_range_without_claiming_accuracy():
    case = json.loads((EXAMPLES / "new_v3_dispatch_ep2_b48.json").read_text(encoding="utf-8"))
    result = op_latency_predict(_request("MoeDistributeDispatchV3", case))
    assert "error" not in result, result.get("error")
    support = result["tiling_info"]["computer_comm_fuse_model"]["training_support"]
    assert support["status"] == "MARGINAL_IN_RANGE"
    assert support["out_of_range_features"] == []
    assert support["accuracy_guaranteed"] is False


def test_v2_missing_e_is_not_misclassified_as_training_ood():
    case = json.loads((EXAMPLES / "new_v2_dispatch_ep16_b8.json").read_text(encoding="utf-8"))
    result = op_latency_predict(_request("MoeDistributeDispatchV2", case))
    assert "error" not in result, result.get("error")
    computer_comm_fuse_model = result["tiling_info"]["computer_comm_fuse_model"]
    support = computer_comm_fuse_model["training_support"]
    flagged = {item["feature"] for item in support["out_of_range_features"]}
    assert "E" not in flagged  # V2 E is intentionally missing from model metadata.
    assert "K" in flagged  # K=2 is outside the V2 D16 training range [8, 16].


def test_computer_comm_fuse_model_rejects_ignored_generic_extra_param_options():
    case = json.loads((EXAMPLES / "new_v3_dispatch_ep2_b48.json").read_text(encoding="utf-8"))
    request = _request("MoeDistributeDispatchV3", case)
    request["extra_param"]["fast_mode"] = True
    result = op_latency_predict(request)
    assert "error" in result
    assert "latency-target and hardware-calibration selectors" in result["error"]


def test_model_loading_has_no_stdout_side_effect(capsys):
    load_computer_comm_fuse_model.cache_clear()
    load_computer_comm_fuse_model()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_frozen_model_coefficient_payload_and_provenance_hashes():
    model = load_computer_comm_fuse_model()
    assert SOURCE_RELEASE_MODEL_SHA256 == "bd808d04f790264590f91f0cf61958a5407ac4697e80c6f270984309a3e41a2a"
    assert COEFFICIENTS_SHA256 == "925e7adfba7823231ab45289e7ef8905d88f1bce4cd3b52bd0b16e9d97855bc5"
    assert model.model["input_sha256"]
    assert all(not key.startswith("/") for key in model.model["input_sha256"])


def test_reference_hardware_calibration_is_identity_and_preserves_fitted_result():
    case = json.loads((EXAMPLES / "new_v3_dispatch_ep2_b48.json").read_text(encoding="utf-8"))
    result = op_latency_predict(_request("MoeDistributeDispatchV3", case))
    assert "error" not in result, result.get("error")
    model_info = result["tiling_info"]["computer_comm_fuse_model"]
    calibration = model_info["hardware_calibration"]
    assert calibration["enabled"] is True
    assert calibration["reference_spec"] == "950DT_9582"
    assert calibration["target_spec"] == "950DT_9582"
    assert calibration["factors"] == pytest.approx(
        {"mte2": 1.0, "mte3": 1.0, "scalar": 1.0, "vec": 1.0},
        rel=1e-12,
        abs=1e-12,
    )
    assert model_info["stage1_us"] == model_info["stage1_uncalibrated_us"]


def test_hardware_calibration_can_be_disabled_for_reference_comparison():
    case = json.loads((EXAMPLES / "new_v3_dispatch_ep2_b48.json").read_text(encoding="utf-8"))
    enabled = op_latency_predict(_request("MoeDistributeDispatchV3", case))
    disabled_request = _request("MoeDistributeDispatchV3", case)
    disabled_request["extra_param"]["computer_comm_fuse_model_hardware_calibration"] = False
    disabled = op_latency_predict(disabled_request)
    assert "error" not in enabled and "error" not in disabled
    enabled_info = enabled["tiling_info"]["computer_comm_fuse_model"]
    disabled_info = disabled["tiling_info"]["computer_comm_fuse_model"]
    assert disabled_info["hardware_calibration"]["enabled"] is False
    assert disabled_info["stage1_us"] == disabled_info["stage1_uncalibrated_us"]
    assert disabled["latency"] == pytest.approx(enabled["latency"], rel=1e-12, abs=1e-12)


def test_hardware_calibration_uses_tilesim_bandwidth_and_aiv_clock(monkeypatch):
    from types import SimpleNamespace
    from core.common.entity import MemLoc
    from ops.theo.common.computer_comm_fuse_model import hardware_calibration as calibration_module

    class FakePerformance:
        def __init__(self, gm_ub_latency, ub_gm_latency):
            self.latencies = {
                (MemLoc.GM, MemLoc.UB): gm_ub_latency,
                (MemLoc.UB, MemLoc.GM): ub_gm_latency,
            }

        def supports_bandwidth(self, src, dst):
            return (src, dst) in self.latencies

        def predict_bandwidth(self, request):
            return SimpleNamespace(latency=self.latencies[(request.src_mem, request.dst_mem)])

    reference = SimpleNamespace(
        spec_name="950DT_9582",
        aiv_clock_freq=1650.0,
        performance=FakePerformance(10.0, 20.0),
    )
    target = SimpleNamespace(
        spec_name="950DT_9582",
        aiv_clock_freq=1800.0,
        performance=FakePerformance(5.0, 40.0),
    )
    monkeypatch.setattr(calibration_module, "_reference_config", lambda: reference)
    hardware = SimpleNamespace(config=target, aiv_core_num=64)
    rows = [
        {"pipe": "mte2", "feature": "local_input_bytes", "value": 50.0},
        {"pipe": "mte2", "feature": "window_local_bytes", "value": 10.0},
        {"pipe": "mte2", "feature": "window_intra_bytes", "value": 20.0},
        {"pipe": "mte2", "feature": "window_inter_bytes", "value": 20.0},
        {"pipe": "mte3", "feature": "local_output_bytes", "value": 25.0},
        {"pipe": "mte3", "feature": "send_local_bytes", "value": 25.0},
        {"pipe": "mte3", "feature": "send_intra_bytes", "value": 25.0},
        {"pipe": "mte3", "feature": "send_inter_bytes", "value": 25.0},
    ]

    result = calibration_module.build_hardware_calibration(hardware, rows)
    assert result["factors"]["mte2"] == pytest.approx(0.75)
    assert result["factors"]["mte3"] == pytest.approx(1.25)
    assert result["factors"]["scalar"] == pytest.approx(1650.0 / 1800.0)
    assert result["factors"]["vec"] == pytest.approx(1650.0 / 1800.0)
    assert result["details"]["mte2_gm_to_ub"]["bytes_per_aiv"] == 50.0
    assert result["details"]["mte3_ub_to_gm"]["bytes_per_aiv"] == 25.0


def test_stage2_is_recomputed_after_pipeline_hardware_adjustment():
    from ops.theo.common.computer_comm_fuse_model.case_feature_adapter import (
        build_computer_comm_fuse_model_case_features,
    )

    case = json.loads((EXAMPLES / "new_v3_dispatch_ep2_b48.json").read_text(encoding="utf-8"))
    metadata, rows, _ = build_computer_comm_fuse_model_case_features(
        case,
        operator="dispatch",
        family="V3",
        hardware_aiv_core_num=64,
    )
    model = load_computer_comm_fuse_model()
    baseline = model.predict_case(metadata, rows)
    adjusted = model.predict_case(
        metadata,
        rows,
        stage1_adjustment={"mte2": 1.1, "mte3": 0.9, "scalar": 1.05, "vec": 0.95},
    )
    assert adjusted["stage1_uncalibrated"] == baseline["stage1"]
    for level in ("mean", "persistent", "critical"):
        assert adjusted["stage1"][level]["mte2"] == pytest.approx(
            baseline["stage1"][level]["mte2"] * 1.1
        )
        assert adjusted["stage1"][level]["mte3"] == pytest.approx(
            baseline["stage1"][level]["mte3"] * 0.9
        )
    assert adjusted["e2e"] != baseline["e2e"]


def test_custom_same_sku_tilesim_profile_changes_stage1_hardware_factors(tmp_path):
    import shutil
    import yaml

    source = ROOT / "core" / "config" / "arc_config" / "950DT_9582"
    custom_dir = tmp_path / "950DT_9582"
    custom_dir.mkdir()
    for filename in ("performance_950DT_9582.yaml", "cube_950DT_9582.yaml"):
        shutil.copy2(source / filename, custom_dir / filename)

    hardware_yaml = yaml.safe_load((source / "950DT_9582.yaml").read_text(encoding="utf-8"))
    hardware_yaml["aiv_clock_freq"] = 1800
    hardware_yaml["vec_intrinsics"] = str(
        (ROOT / "core" / "config" / "arc_config" / "910B1" / "vec_cycle_910B1.csv").resolve()
    )
    config_path = custom_dir / "950DT_9582.yaml"
    config_path.write_text(yaml.safe_dump(hardware_yaml, sort_keys=False), encoding="utf-8")

    performance_path = custom_dir / "performance_950DT_9582.yaml"
    performance = yaml.safe_load(performance_path.read_text(encoding="utf-8"))
    for row in performance["bandwidth"]["paths"]["GM->UB"]["per_core"].values():
        if "local_peak_GBs" in row:
            row["local_peak_GBs"] *= 0.8
        if "shared_peak_GBs" in row:
            row["shared_peak_GBs"] *= 0.8
    for row in performance["bandwidth"]["paths"]["UB->GM"]["per_core"].values():
        if "peak_gbps_per_core" in row:
            row["peak_gbps_per_core"] *= 1.2
    performance_path.write_text(yaml.safe_dump(performance, sort_keys=False), encoding="utf-8")

    case = json.loads((EXAMPLES / "new_v3_dispatch_ep2_b48.json").read_text(encoding="utf-8"))
    request = _request("MoeDistributeDispatchV3", case)
    request["target"] = {"type": "custom", "config_path": str(config_path)}
    result = op_latency_predict(request)
    assert "error" not in result, result.get("error")
    model_info = result["tiling_info"]["computer_comm_fuse_model"]
    factors = model_info["hardware_calibration"]["factors"]
    assert factors["mte2"] > 1.0
    assert factors["mte3"] < 1.0
    assert factors["scalar"] == pytest.approx(1650.0 / 1800.0)
    assert factors["vec"] == pytest.approx(1650.0 / 1800.0)
    assert model_info["stage1_us"] != model_info["stage1_uncalibrated_us"]
    assert result["latency"] > 0


@pytest.mark.parametrize("op_name,filename,domain", DOMAIN_CASES)
def test_source_mir_verification_and_aiv_contract(op_name, filename, domain):
    case = json.loads((EXAMPLES / filename).read_text(encoding="utf-8"))
    result = op_latency_predict(_request(op_name, case))
    assert "error" not in result, result.get("error")
    info = result["tiling_info"]["computer_comm_fuse_model"]
    assert info["dsl_frontend"]["mir_verification"] == "PASS"
    source = info["source_a5_model"]
    binding = info["dsl_feature_binding"]
    assert source["runtime_launch_aiv_verified"] is False
    assert binding["mir_task_grid"] == [[source["aiv_count"]]]
    assert source["rc6_feature_aiv_N"] == 48
    assert source["device_aiv_capacity"] == 64
    assert source["aiv_count"] == (48 if case["family"] == "V2" else 64)
    assert binding["dsl_rc6_aiv_match"] == (case["family"] == "V2")
    assert source["aiv_count_mismatch_vs_rc6_feature_contract"] == (case["family"] == "V3")
    assert info["native_instruction_workload_extraction"] is False
    assert info["native_dsl_feature_parity_certified"] is False


@pytest.mark.parametrize("op_name,filename,mutation,expected", [
    ("MoeDistributeDispatchV3", "new_v3_dispatch_ep2_b8.json", {"comm_alg": "fullmesh_v2"}, "fullmesh_v1"),
    ("MoeDistributeDispatchV3", "new_v3_dispatch_ep2_b8.json", {"expert_token_nums_type": 0}, "ExpertTokenNumsType=1"),
    ("MoeDistributeCombineV3", "new_v3_combine_ep2_b8.json", {"hasAddRmsNorm": True}, "AddRmsNorm"),
    ("MoeDistributeDispatchV2", "new_v2_dispatch_ep16_b8.json", {"quantMode": 2}, "quant_mode conflicts"),
    ("MoeDistributeCombineV2", "new_v2_combine_ep32_b8.json", {"commQuantMode": 3}, "comm_quant_mode conflicts"),
    ("MoeDistributeDispatchV2", "new_v2_dispatch_ep16_b8.json", {"enableGroupSend": True}, "unsupported_flags"),
    ("MoeDistributeDispatchV3", "new_v3_dispatch_ep2_b8.json", {"comm_alg": "", "commAlg": "fullmesh_v2"}, "conflicting source DSL aliases"),
])
def test_source_branch_errors_do_not_fall_back_to_case_only(op_name, filename, mutation, expected):
    case = json.loads((EXAMPLES / filename).read_text(encoding="utf-8"))
    case.update(mutation)
    result = op_latency_predict(_request(op_name, case))
    assert "Fusion DSL required" in result["error"]
    assert expected in result["error"]
    assert "latency" not in result


def test_alias_case_can_pass_source_binding_without_changing_frozen_features():
    case = json.loads((EXAMPLES / "new_v3_dispatch_ep2_b48.json").read_text(encoding="utf-8"))
    before = op_latency_predict(_request("MoeDistributeDispatchV3", case, include_feature_ledger=True))
    aliases = {"P": "ep", "B": "batch", "H": "hidden_size", "K": "top_k", "E": "experts", "N": "aiv", "G": "global_batch"}
    aliased = {aliases.get(key, key): value for key, value in case.items()}
    after = op_latency_predict(_request("MoeDistributeDispatchV3", aliased, include_feature_ledger=True))
    assert "error" not in after, after.get("error")
    assert after["latency"] == before["latency"]
    b = before["tiling_info"]["computer_comm_fuse_model"]
    a = after["tiling_info"]["computer_comm_fuse_model"]
    assert a["generated_feature_rows"] == b["generated_feature_rows"]
    assert a["e2e_us"] == b["e2e_us"]


def test_mir_verifier_failure_is_fatal(monkeypatch):
    from ops.theo.common.computer_comm_fuse_model import operator_base

    def fail(_module):
        raise ValueError("synthetic verifier rejection")

    monkeypatch.setattr(operator_base, "verify_module", fail)
    case = json.loads((EXAMPLES / "new_v3_dispatch_ep2_b8.json").read_text(encoding="utf-8"))
    result = op_latency_predict(_request("MoeDistributeDispatchV3", case))
    assert "Fusion DSL required" in result["error"]
    assert "synthetic verifier rejection" in result["error"]
    assert "latency" not in result


@pytest.mark.parametrize('op_name,filename,mutation,expected', [
    ('MoeDistributeDispatchV2', 'new_v2_dispatch_ep16_b8.json', {'comm_alg': 'bogus'}, 'V2 comm_alg'),
    ('MoeDistributeDispatchV2', 'new_v2_dispatch_ep16_b8.json', {'ccl_buffer_size': -1}, 'nonnegative integer'),
    ('MoeDistributeDispatchV3', 'new_v3_dispatch_ep2_b8.json', {'quant_mode': 0.9}, 'nonnegative integer'),
    ('MoeDistributeDispatchV3', 'new_v3_dispatch_ep2_b8.json', {'shared_expert_num': 1.9}, 'nonnegative integer'),
    ('MoeDistributeDispatchV3', 'new_v3_dispatch_ep2_b8.json', {'has_add_rms_norm': True}, 'unsupported attributes'),
    ('MoeDistributeCombineV3', 'new_v3_combine_ep2_b8.json', {'hasAddRmsNorm': 'bogus'}, 'boolean attribute'),
    ('MoeDistributeDispatchV3', 'new_v3_dispatch_ep2_b8.json', {'enableGroupSend': 'bogus'}, 'boolean attribute'),
    ('MoeDistributeDispatchV3', 'new_v3_dispatch_ep2_b8.json', {'quantMode': False}, 'nonnegative integer'),
    ('MoeDistributeDispatchV3', 'new_v3_dispatch_ep2_b8.json', {'quant_mode': 0, 'quantMode': False}, 'nonnegative integer'),
    ('MoeDistributeCombineV2', 'new_v2_combine_ep32_b8.json', {'commQuantMode': 0.5}, 'nonnegative integer'),
    ('MoeDistributeCombineV3', 'new_v3_combine_ep2_b8.json', {'quantMode': 0}, 'unsupported attributes'),
    ('MoeDistributeCombineV3', 'new_v3_combine_ep2_b8.json', {'expertTokenNumsType': 1}, 'unsupported attributes'),
    ('MoeDistributeDispatchV2', 'new_v2_dispatch_ep16_b8.json', {'epRankId': 16}, 'ep_rank_id'),
    ('MoeDistributeDispatchV2', 'new_v2_dispatch_ep16_b8.json', {'cclBufferSize': None}, 'nonnegative integer'),
    ('MoeDistributeDispatchV3', 'new_v3_dispatch_ep2_b8.json', {'commAlg': None}, 'must be a string'),
])
def test_review_invalid_dsl_attributes_fail_closed(op_name, filename, mutation, expected):
    case = json.loads((EXAMPLES / filename).read_text(encoding='utf-8'))
    case.update(mutation)
    result = op_latency_predict(_request(op_name, case))
    assert expected in result['error']
    assert 'latency' not in result


@pytest.mark.parametrize('op_name,filename,attrs', [
    ('MoeDistributeDispatchV2', 'new_v2_dispatch_ep16_b8.json', {'comm_alg': '', 'quantMode': '0', 'enableGroupSend': 'FALSE'}),
    ('MoeDistributeDispatchV3', 'new_v3_dispatch_ep2_b8.json', {'commAlg': ' FULLMESH_V1 ', 'quantMode': '0', 'sharedExpertNum': 1}),
    ('MoeDistributeCombineV3', 'new_v3_combine_ep2_b8.json', {'commQuantMode': 0, 'hasAddRmsNorm': 'off'}),
])
def test_review_valid_dsl_attrs_preserve_latency(op_name, filename, attrs):
    case = json.loads((EXAMPLES / filename).read_text(encoding='utf-8'))
    before = op_latency_predict(_request(op_name, case))
    case.update(attrs)
    after = op_latency_predict(_request(op_name, case))
    assert 'error' not in after, after.get('error')
    assert before['latency'] == after['latency']
