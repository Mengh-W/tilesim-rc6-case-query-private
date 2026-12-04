"""Strict Case-to-Computer-Comm-Fuse-Model adapter.

The public Case API deliberately accepts shape/topology metadata, not a
caller-built feature ledger. It normalizes that metadata into the exact
training-domain contract, then delegates the 40+8 feature calculation to the
single RC4 physical() port in feature_generator.py.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from core.common import DType

from .training_support import assess_training_support

from .feature_generator import (
    build_model_metadata_from_contract,
    generate_computer_comm_fuse_model_feature_rows,
)

UNSUPPORTED_FEATURES = (
    "shared_experts", "shared_expert_x", "special_experts", "token_mask",
    "expert_mask", "tp", "reduce_scatter", "group_send", "elastic", "quantized",
)

_ALLOWED_CASE_FIELDS = {
    "case_id", "id", "operator", "op", "family",
    "P", "ep", "ep_size", "B", "batch", "tokens_per_rank",
    "H", "hidden", "hidden_size", "K", "top_k", "topk",
    "E", "experts", "num_experts", "N", "aiv", "aiv_num", "aiv_cores",
    "dtype", "node_scale", "nodes", "node_count", "node_ids",
    "G", "global_bs", "global_batch", "routing_mode",
    "Ps", "shared_ranks", "shared_experts", "gs", "group_send",
    "quant", "quantized", "dx", "do", "q", "scale_bytes",
    "model_metadata",
    # DSL/Host-tiling attributes.  These are intentionally not RC6 model
    # features; they select and validate the source-derived A5 DSL branch.
    "comm_alg", "quant_mode", "comm_quant_mode", "expert_token_nums_type",
    "shared_expert_num", "shared_expert_rank_num", "ep_rank_id",
    "ccl_buffer_size", "has_add_rms_norm", "enable_group_send",
    "commAlg", "quantMode", "commQuantMode", "expertTokenNumsType",
    "sharedExpertNum", "sharedExpertRankNum", "epRankId", "cclBufferSize",
    "hasAddRmsNorm", "enableGroupSend",
}
_ROUTE_FIELDS = {
    "dispatch_route_counts", "route_matrix", "routing_matrix",
    "expert_ids", "route_counts", "exact_routes",
}


def _present(case: dict[str, Any], names: tuple[str, ...]) -> list[tuple[str, Any]]:
    return [(name, case[name]) for name in names if name in case and case[name] is not None]


def _one(case: dict[str, Any], names: tuple[str, ...], label: str, *, required: bool = True):
    values = _present(case, names)
    if not values:
        if required:
            raise ValueError(f"new Computer-Comm-Fuse-Model Case requires {label} ({'/'.join(names)})")
        return None
    first_name, first_value = values[0]
    for name, value in values[1:]:
        if value != first_value:
            raise ValueError(f"conflicting aliases for {label}: {first_name}={first_value!r}, {name}={value!r}")
    return first_value


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive integer")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a positive integer") from None
    if not math.isfinite(number) or number <= 0 or not number.is_integer():
        raise ValueError(f"{label} must be a positive integer")
    return int(number)


def _nonnegative_number(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite nonnegative number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a finite nonnegative number") from None
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be a finite nonnegative number")
    return number


def _bool(value: Any, label: str) -> bool:
    if isinstance(value, bool):
        return value
    if value in (0, 0.0, "0", "false", "False", "no", "off", "disabled"):
        return False
    if value in (1, 1.0, "1", "true", "True", "yes", "on", "enabled"):
        return True
    raise ValueError(f"{label} must be a boolean")


def _domain(operator: str, family: str, ep: int) -> tuple[str, int, str]:
    if family == "V2":
        if operator == "dispatch" and ep == 16:
            return "double", 2, "V2_D16_DISPATCH"
        if operator == "dispatch" and ep == 32:
            return "four", 4, "V2_D32_DISPATCH"
        if operator == "combine" and ep == 32:
            return "four", 4, "V2_C32_COMBINE"
        raise ValueError(f"Computer-Comm-Fuse-Model has no trained V2 domain for {operator}/EP{ep}")
    if family == "V3" and ep in (2, 4):
        return "single", 1, f"V3_SINGLE_{operator.upper()}_EP{ep}"
    raise ValueError(f"Computer-Comm-Fuse-Model has no trained V3 single-node domain for {operator}/EP{ep}")


def _node_ids(case: dict[str, Any], ep: int, nodes: int) -> tuple[list[int], bool]:
    supplied = _one(case, ("node_ids",), "node_ids", required=False)
    if supplied is None:
        per_node = ep // nodes
        return [rank // per_node for rank in range(ep)], True
    if not isinstance(supplied, (list, tuple)) or len(supplied) != ep:
        raise ValueError("node_ids must contain exactly P integer entries")
    values = []
    for index, value in enumerate(supplied):
        if type(value) is not int or value < 0:
            raise ValueError(f"node_ids[{index}] must be a nonnegative integer")
        values.append(value)
    unique = []
    for value in values:
        if value not in unique:
            unique.append(value)
    if len(unique) != nodes:
        raise ValueError(f"node_ids must describe exactly {nodes} nodes for this Computer-Comm-Fuse-Model domain")
    counts = [values.count(value) for value in unique]
    if len(set(counts)) != 1:
        raise ValueError("node_ids must have balanced rank counts across nodes")
    labels = [unique.index(value) for value in values]
    if labels != sorted(labels):
        raise ValueError("node_ids must use contiguous rank blocks, matching fit_rc4 topology assumptions")
    return values, False


def _balanced_routes(tokens: list[int], ep: int, top_k: int) -> list[list[int]]:
    routes = []
    for rank, batch in enumerate(tokens):
        quotient, remainder = divmod(batch * top_k, ep)
        routes.append([
            quotient + int((expert - rank) % ep < remainder)
            for expert in range(ep)
        ])
    return routes


def build_computer_comm_fuse_model_case_features(
    case: dict[str, Any],
    *,
    operator: str,
    family: str,
    hardware_aiv_core_num: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Normalize one unseen Case and generate the frozen Computer-Comm-Fuse-Model 40+8 feature rows.

    V2 ``E`` is used to validate the Case and route feasibility but is
    intentionally omitted from Computer-Comm-Fuse-Model model metadata, matching all 100 V2
    training metadata rows. V3 keeps the observed ``E`` value.
    """
    if not isinstance(case, dict):
        raise ValueError("computer_comm_fuse_model.case must be a JSON object")
    unknown = set(case) - _ALLOWED_CASE_FIELDS - _ROUTE_FIELDS
    if unknown:
        raise ValueError(f"unsupported new Computer-Comm-Fuse-Model Case fields: {sorted(unknown)}")
    if set(case) & _ROUTE_FIELDS:
        raise ValueError(
            "Computer-Comm-Fuse-Model uses expected uniform routes, not measured/exact route matrices; "
            "remove route fields and use routing_mode='balanced_scenario'"
        )

    supplied_operator = _one(case, ("operator", "op"), "operator", required=False)
    if supplied_operator is not None:
        normalized = str(supplied_operator).strip().lower().replace("_", "").replace("-", "")
        allowed = {
            operator,
            f"moe{operator}",
            f"moedistribute{operator}{family.lower()}",
        }
        if normalized not in allowed:
            raise ValueError(f"Case operator {supplied_operator!r} does not match registered {operator!r}")
    supplied_family = _one(case, ("family",), "family", required=False)
    if supplied_family is not None and str(supplied_family).strip().upper() != family:
        raise ValueError(f"Case family {supplied_family!r} does not match registered {family!r}")

    routing_mode = _one(case, ("routing_mode",), "routing_mode", required=False)
    if routing_mode is not None and str(routing_mode).strip().lower() not in {
        "balanced_scenario", "balanced", "uniform_expected",
    }:
        raise ValueError(
            "Computer-Comm-Fuse-Model fit_rc4 feature generation uses expected uniform routes; "
            "exact/measured routing is not consumed. Use balanced_scenario."
        )

    ep = _positive_int(_one(case, ("P", "ep", "ep_size"), "P/ep"), "P/ep")
    batch_raw = _one(case, ("B", "batch"), "B/batch", required=False)
    token_raw = _one(case, ("tokens_per_rank",), "tokens_per_rank", required=False)
    if token_raw is not None:
        if not isinstance(token_raw, (list, tuple)) or len(token_raw) != ep:
            raise ValueError("tokens_per_rank must contain exactly P entries")
        tokens = [_positive_int(value, "tokens_per_rank entry") for value in token_raw]
        if len(set(tokens)) != 1:
            raise ValueError("Computer-Comm-Fuse-Model Case-level inference requires uniform tokens_per_rank")
        if batch_raw is not None and _positive_int(batch_raw, "B/batch") != tokens[0]:
            raise ValueError("B/batch conflicts with tokens_per_rank")
        batch = tokens[0]
    else:
        batch = _positive_int(batch_raw, "B/batch")
        tokens = [batch] * ep

    hidden = _positive_int(_one(case, ("H", "hidden", "hidden_size"), "H/hidden"), "H/hidden")
    top_k = _positive_int(_one(case, ("K", "top_k", "topk"), "K/top_k"), "K/top_k")
    experts = _positive_int(_one(case, ("E", "experts", "num_experts"), "E/experts"), "E/experts")
    if top_k > experts or experts % ep:
        raise ValueError("Computer-Comm-Fuse-Model Case requires K <= E and E divisible by P")

    aiv = _positive_int(_one(case, ("N", "aiv", "aiv_num", "aiv_cores"), "N/aiv"), "N/aiv")
    if aiv != 48:
        raise ValueError(f"Frozen Computer-Comm-Fuse-Model training metadata uses AIV N=48 only; got N={aiv}")
    if aiv > hardware_aiv_core_num:
        raise ValueError(f"Case AIV N={aiv} exceeds selected hardware capacity {hardware_aiv_core_num}")

    dtype_name = str(_one(case, ("dtype",), "dtype")).strip().upper()
    if dtype_name not in {"BF16", "FP16"}:
        raise ValueError("Computer-Comm-Fuse-Model Case dtype must be BF16 or FP16")
    dtype = DType.from_str(dtype_name)
    if family == "V2" and dtype_name != "BF16":
        raise ValueError("Automatic V2 Computer-Comm-Fuse-Model feature generation currently supports BF16 only")

    node_scale, expected_nodes, expected_domain = _domain(operator, family, ep)
    supplied_scale = _one(case, ("node_scale",), "node_scale", required=False)
    if supplied_scale is not None and str(supplied_scale).strip().lower() != node_scale:
        raise ValueError(f"node_scale conflicts with trained Computer-Comm-Fuse-Model domain {expected_domain}")
    supplied_nodes = _one(case, ("nodes", "node_count"), "nodes", required=False)
    if supplied_nodes is not None and _positive_int(supplied_nodes, "nodes") != expected_nodes:
        raise ValueError(f"nodes conflicts with trained Computer-Comm-Fuse-Model domain {expected_domain}; expected {expected_nodes}")
    node_ids, node_ids_assumed = _node_ids(case, ep, expected_nodes)

    global_batch_raw = _one(case, ("G", "global_bs", "global_batch"), "G/global_batch", required=False)
    global_batch = sum(tokens)
    if global_batch_raw is not None and _positive_int(global_batch_raw, "G/global_batch") != global_batch:
        raise ValueError(
            f"G/global_batch={global_batch_raw!r} must equal sum(tokens_per_rank)={global_batch}; "
            "Computer-Comm-Fuse-Model training contract does not support an independently overridden global batch"
        )

    ps_raw = _one(case, ("Ps", "shared_ranks"), "Ps/shared_ranks", required=False)
    ps = 0.0 if ps_raw is None else _nonnegative_number(ps_raw, "Ps/shared_ranks")
    shared_raw = _one(case, ("shared_experts",), "shared_experts", required=False)
    shared_experts = 0.0 if shared_raw is None else _nonnegative_number(shared_raw, "shared_experts")
    gs_raw = _one(case, ("gs", "group_send"), "gs/group_send", required=False)
    group_send = False if gs_raw is None else _bool(gs_raw, "gs/group_send")
    if ps != 0 or shared_experts != 0 or group_send:
        raise ValueError("Current frozen Computer-Comm-Fuse-Model Case domains exclude Ps/shared_experts and GroupSend; these must be zero/false")

    quantized_raw = _one(case, ("quantized",), "quantized", required=False)
    quantized_requested = None if quantized_raw is None else _bool(quantized_raw, "quantized")
    model_metadata = _one(case, ("model_metadata",), "model_metadata", required=False)
    metadata_override = None
    quantized = False
    if model_metadata is not None:
        if family != "V2":
            raise ValueError("The frozen Computer-Comm-Fuse-Model V3 domains require unknown quant/dtype categories and reject model_metadata")
        if dtype_name != "BF16":
            raise ValueError("V2 Computer-Comm-Fuse-Model category overrides require BF16 activation dtype")
        if not isinstance(model_metadata, dict):
            raise ValueError("model_metadata must be an object")
        allowed_metadata = {"quant", "dtype", "dx", "do", "scale_bytes", "q"}
        if set(model_metadata) - allowed_metadata:
            raise ValueError(f"unsupported model_metadata fields: {sorted(set(model_metadata) - allowed_metadata)}")
        missing = {"quant", "dtype", "dx", "do"} - set(model_metadata)
        if missing:
            raise ValueError(f"model_metadata missing fields: {sorted(missing)}")
        if not isinstance(model_metadata["quant"], str) or not isinstance(model_metadata["dtype"], str):
            raise ValueError("model_metadata.quant and dtype must be exact frozen category strings")
        try:
            import ast
            quant_tuple = ast.literal_eval(model_metadata["quant"])
        except (ValueError, SyntaxError):
            raise ValueError("model_metadata.quant must be an exact frozen two-element tuple string") from None
        if not isinstance(quant_tuple, (tuple, list)) or len(quant_tuple) != 2:
            raise ValueError("model_metadata.quant must be an exact frozen two-element tuple string")
        quant_side = str(quant_tuple[0 if operator == "dispatch" else 1]).strip().lower()
        quantized = quant_side not in {"bf16", "fp16", "float16", "bfloat16", "none"}
        if quantized_requested is not None and quantized_requested != quantized:
            raise ValueError("quantized flag conflicts with the frozen Computer-Comm-Fuse-Model quant category")
        if quantized and "q" in model_metadata and _nonnegative_number(model_metadata["q"], "model_metadata.q") != 1:
            raise ValueError("quantized Computer-Comm-Fuse-Model category requires q=1")
        for name in ("dx", "do"):
            if _nonnegative_number(model_metadata[name], f"model_metadata.{name}") not in (0.5, 1, 2, 4, 8):
                raise ValueError(f"model_metadata.{name} must be a supported element byte width")
        if "scale_bytes" in model_metadata:
            _nonnegative_number(model_metadata["scale_bytes"], "model_metadata.scale_bytes")
        metadata_override = dict(model_metadata)
    else:
        if quantized_requested:
            raise ValueError("quantized V2 Case requires exact model_metadata category strings and dx/do")
        quantized = False
        quant_label = _one(case, ("quant",), "quant", required=False)
        if quant_label is not None and str(quant_label).strip().lower() not in {
            "bf16", "fp16", "float16", "bfloat16", "none", "no_quant", "unquantized",
        }:
            raise ValueError("non-default V2 quant categories require exact model_metadata")

    # Numeric aliases, when present, are assertions, never silent overrides.
    expected_dx = float(dtype.size) if not quantized else float(metadata_override["dx"])
    expected_do = float(dtype.size) if not quantized else float(metadata_override["do"])
    expected_q = 1.0 if family == "V2" else 0.0
    expected_scale_bytes = float(metadata_override.get("scale_bytes", 0.0)) if quantized else 0.0
    for names, expected, label in (
        (("dx",), expected_dx, "dx"),
        (("do",), expected_do, "do"),
        (("q",), expected_q, "q"),
        (("scale_bytes",), expected_scale_bytes, "scale_bytes"),
    ):
        supplied = _one(case, names, label, required=False)
        if supplied is not None and not math.isclose(
            _nonnegative_number(supplied, label), expected, rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError(f"Case {label} conflicts with the frozen Computer-Comm-Fuse-Model metadata contract")

    # Build the normalized contract consumed by the original RC4 metadata binder.
    case_id = _one(case, ("case_id", "id"), "case_id", required=False)
    if case_id is None or not str(case_id).strip():
        stable_payload = {key: value for key, value in case.items() if key not in {"case_id", "id"}}
        digest = hashlib.sha256(
            json.dumps(stable_payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest()[:16]
        case_id = f"new-case-{digest}"
    else:
        case_id = str(case_id).strip()

    contract = {
        "case_id": case_id,
        "operator": operator,
        "family": family,
        "ep": ep,
        "hidden": hidden,
        "top_k": top_k,
        "experts": experts,
        "aiv": aiv,
        "tokens_per_rank": tokens,
        "node_ids": node_ids,
        "dtype": dtype_name,
        "routing_mode": "balanced_scenario",
        "unsupported_features": {
            name: (True if name == "quantized" and quantized else False)
            for name in UNSUPPORTED_FEATURES
        },
    }

    # The Computer-Comm-Fuse-Model metadata binder requires the validated-contract tuple used by
    # validate_contract(); route_matrix is only a balanced feasibility check,
    # never passed into the fitted feature generator.
    routes = _balanced_routes(tokens, ep, top_k)
    max_routes_per_expert = [tokens[rank] * min(top_k, experts // ep) for rank in range(ep)]
    if any(value > max_routes_per_expert[rank] for rank, row in enumerate(routes) for value in row):
        raise ValueError("balanced expected route counts exceed the available distinct local experts")
    validated_contract = (
        ep, hidden, top_k, aiv, tokens, node_ids, dtype, routes, None,
    )
    metadata, metadata_bindings = build_model_metadata_from_contract(
        contract,
        operator=operator,
        family=family,
        validated_contract=validated_contract,
        metadata_override=metadata_override,
        legacy_ledger_compatibility=False,
    )
    rows, feature_diagnostics = generate_computer_comm_fuse_model_feature_rows(metadata)
    training_support = assess_training_support(metadata)
    ledger_sha256 = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    provenance = {
        **feature_diagnostics,
        "feature_ledger_sha256": ledger_sha256,
        "training_support": training_support,
        "metadata_bindings": metadata_bindings,
        "case_contract": {
            "case_id": case_id,
            "operator": operator,
            "family": family,
            "domain": expected_domain,
            "node_scale": node_scale,
            "nodes": expected_nodes,
            "P": ep,
            "B": batch,
            "G": global_batch,
            "H": hidden,
            "K": top_k,
            "E_for_case_validation": experts,
            "E_in_model_metadata": metadata.get("E"),
            "q_in_model_metadata": metadata.get("q"),
            "N": aiv,
            "dtype": dtype_name,
            "routing_mode": "balanced_scenario",
        },
        "assumptions": {
            "route_semantics": "expected_uniform_routes_not_measured_runtime_routes",
            "topology_semantics": "balanced_contiguous_rank_blocks",
            "node_ids_assumed": node_ids_assumed,
            "global_batch": "sum(tokens_per_rank)",
            "aiv": "must_equal_48",
            "v2_experts": "used_for_case_validation_but_intentionally_missing_in_model_metadata",
            "native_dsl_feature_parity_certified": False,
        },
    }
    return metadata, rows, provenance
