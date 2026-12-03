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
    assert MODEL_RUNTIME_SHA256 == "1fea94fd07ba66424a00980d08ba905dcac3cc2667675036f9962a25bf30b5a6"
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
    assert "only extra_param.computer_comm_fuse_model_latency_target" in result["error"]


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
