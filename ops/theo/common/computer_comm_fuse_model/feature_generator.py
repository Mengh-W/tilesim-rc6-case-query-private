"""Generate the frozen Computer-Comm-Fuse-Model 40+8 input ledger from a fusion Case.

The physical formulas are a direct port of ``fit_rc4.py::physical``.  This is
an analytical, case-level legacy feature generator: it intentionally preserves
the RC4 training assumptions (expected uniform routes and balanced contiguous
rank placement).  It does not claim to recover measured per-rank traffic or to
replace source/MIR/VF workload accounting.

The Computer-Comm-Fuse-Model model's own ``_manual_hybrid_features`` remains authoritative for the
additional source-derived hybrid terms.  This module only constructs the
40 legacy physical ledger fields plus the 8 communication fields consumed by
the frozen Computer-Comm-Fuse-Model inference runtime.
"""
from __future__ import annotations

import math
from typing import Any

from .feature_schema import COMMUNICATION_FEATURES, LEGACY_PHYSICAL_FEATURES

GENERATOR_VERSION = "computer_comm_fuse_model_rc4_physical_port_1.0.0"
RC4_SOURCE_SHA256 = "53fdf9d40c4595f8daf76ce6762c16aaeee8f8c3e994296eb7a569b4dcbed124"
PIPES = ("mte2", "mte3", "scalar", "vec")


def _value(metadata: dict[str, Any], name: str, *, default: Any = None) -> Any:
    value = metadata.get(name, default)
    if value is None:
        return default
    if isinstance(value, str) and value.strip().lower() in {
        "", "none", "nan", "na", "n/a", "unknown",
    }:
        return default
    return value


def _number(metadata: dict[str, Any], name: str, *, default: float | None = None) -> float | None:
    value = _value(metadata, name, default=default)
    if value is None:
        return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _integer(metadata: dict[str, Any], name: str, *, minimum: int = 1) -> int:
    value = _number(metadata, name)
    if value is None or not value.is_integer() or value < minimum:
        raise ValueError(f"Computer-Comm-Fuse-Model feature generation requires integer metadata.{name} >= {minimum}; got {value!r}")
    return int(value)


def _boolean(value: Any, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "1.0", "true", "yes", "enabled"}:
        return True
    if text in {"0", "0.0", "false", "no", "disabled"}:
        return False
    return default


def _normalized_case(metadata: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        raise ValueError("Computer-Comm-Fuse-Model feature generator metadata must be a dictionary")

    operator = str(_value(metadata, "operator", default=_value(metadata, "op", default=""))).lower()
    if operator not in {"dispatch", "combine"}:
        raise ValueError(f"Computer-Comm-Fuse-Model feature generator does not support operator={operator!r}")

    b = _integer(metadata, "B")
    h = _integer(metadata, "H")
    k = _integer(metadata, "K")
    p = _integer(metadata, "P")
    n = _integer(metadata, "N")

    e = _number(metadata, "E")
    if e is not None and (e <= 0 or not e.is_integer()):
        e = None
    ps = _number(metadata, "Ps", default=0.0) or 0.0
    shared_experts = _number(metadata, "shared_experts", default=0.0) or 0.0
    g = _number(metadata, "G", default=float(b * p))
    if g is None or g <= 0:
        g = float(b * p)

    dx = _number(metadata, "dx")
    do = _number(metadata, "do")
    if dx not in (0.5, 1.0, 2.0, 4.0, 8.0):
        raise ValueError(f"Computer-Comm-Fuse-Model feature generation requires supported metadata.dx; got {dx!r}")
    if do not in (0.5, 1.0, 2.0, 4.0, 8.0):
        raise ValueError(f"Computer-Comm-Fuse-Model feature generation requires supported metadata.do; got {do!r}")

    q = _number(metadata, "q")
    if q is None:
        q = 0.0
        quant = _value(metadata, "quant")
        if quant is not None:
            try:
                import ast
                parsed = ast.literal_eval(str(quant))
                if isinstance(parsed, (tuple, list)):
                    q_mode = parsed[0 if operator == "dispatch" else 1]
                    q = float(str(q_mode).lower() not in {
                        "bf16", "fp16", "float16", "bfloat16", "none",
                    })
            except (ValueError, SyntaxError, IndexError, TypeError):
                q = 0.0
    if q not in (0.0, 1.0):
        raise ValueError(f"Computer-Comm-Fuse-Model feature generation requires binary metadata.q; got {q!r}")

    scale_bytes = _number(metadata, "scale_bytes", default=0.0)
    if scale_bytes is None or scale_bytes < 0:
        scale_bytes = 0.0

    nodes = _integer(metadata, "nodes")
    if p % nodes:
        raise ValueError(f"Computer-Comm-Fuse-Model legacy topology assumes balanced rank placement; P={p} is not divisible by nodes={nodes}")

    if ps < 0 or shared_experts < 0:
        raise ValueError("Computer-Comm-Fuse-Model feature generation requires nonnegative Ps/shared_experts")

    return {
        "operator": operator,
        "B": float(b), "H": float(h), "K": float(k),
        "P": float(p), "N": float(n), "E": e,
        "Ps": float(ps), "shared_experts": float(shared_experts),
        "G": float(g), "gs": _boolean(_value(metadata, "gs")),
        "dx": float(dx), "do": float(do), "q": float(q),
        "scale_bytes": float(scale_bytes), "nodes": int(nodes),
    }


def _physical(c: dict[str, Any], comm: bool) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Verbatim mathematical port of fit_rc4.py::physical(c, comm)."""
    B, H, K = c["B"], c["H"], c["K"]
    P, N = c["P"], c["N"]
    E, Ps = c["E"], c["Ps"]
    dx, do, q = c["dx"], c["do"], c["q"]
    G = c["G"]

    S = B * K
    R = G * K / P

    # Expected route count, not measured post-execution count.
    W = P * E / max(P - Ps, 1) if E is not None else 0.0
    w = W / N

    phi = 2 * (P / 4) - 3 if c["gs"] and P > 8 else 1.0

    # Local / intra-node / inter-node domain fractions.
    # Assume balanced contiguous rank placement.
    local_size = P / c["nodes"]

    peers_local = 1.0
    peers_intra = max(local_size - 1, 0.0)
    peers_inter = max(P - local_size, 0.0)

    frac = {
        "local": peers_local / P,
        "intra": peers_intra / P,
        "inter": peers_inter / P,
    }
    assert abs(sum(frac.values()) - 1.0) < 1e-10

    out: dict[str, dict[str, float]] = {}

    if c["operator"] == "dispatch":
        Nc = min(max((E + Ps) / 16, 1), 8, N / 2) if E is not None else 1.0
        Nall = min(N - Nc, 40)
        shared_used = (
            max(1.0, Nall * c["shared_experts"] / max(K + c["shared_experts"], 1))
            if Ps > 0 and c["shared_experts"] > 0 else 0.0
        )
        Ns = max(Nall - shared_used, 1.0)

        s = S / Ns
        r = R / N
        e = B * K / N

        out["mte3"] = {
            "payload_bytes": H * do * (s + r),
            "copy_ops": s + w,
            "group_phases": phi,
            "peer_count": P,
            "quant_scale_bytes": S * c["scale_bytes"],
        }
        out["mte2"] = {
            "payload_bytes": (B * H * dx + R * H * do) / N,
            "copy_ops": e + w,
            "quant_work": B * H * q / N,
        }
        out["vec"] = {
            "route_reduction_work": S * s,
            "phase_scan_work": phi * S,
            "quant_work": B * H * q / N,
            "state_work": w,
            "gather_work": e,
        }
        out["scalar"] = {
            "route_work": s,
            "group_phases": phi,
            "state_work": w,
            "index_work": e,
        }

        if comm:
            m3 = out["mte3"]
            m3.pop("payload_bytes")
            m3["local_output_bytes"] = H * do * r
            for dom, fraction in frac.items():
                m3[f"send_{dom}_bytes"] = H * do * s * fraction
            m3.pop("peer_count")
            m3["intra_peers"] = peers_intra
            m3["inter_peers"] = peers_inter
            m3["self_peer"] = 1.0

            m2 = out["mte2"]
            m2.pop("payload_bytes")
            m2["local_input_bytes"] = B * H * dx / N
            for dom, fraction in frac.items():
                m2[f"window_{dom}_bytes"] = R * H * do * fraction / N

            sc = out["scalar"]
            sc.pop("route_work")
            for dom, fraction in frac.items():
                sc[f"route_{dom}_work"] = s * fraction
            sc["remote_peer_control"] = peers_inter

    else:
        Nr = max(min(G / P, min(32, N / 2)), 1.0)
        Ns = max(N - Nr, 1.0)

        s = R / Ns
        t = B / Nr
        u = B * K / Nr

        out["mte3"] = {
            "payload_bytes": H * do * (s + t),
            "copy_ops": s,
            "group_phases": phi,
            "peer_count": P,
            "state_work": w,
        }
        out["mte2"] = {
            "payload_bytes": H * (dx * s + do * u),
            "copy_ops": s + u,
            "state_work": w,
            "peer_count": P,
            "quant_work": B * K * q / Nr,
        }
        out["vec"] = {
            "reduce_work": H * (s + u),
            "row_work": s + u,
            "quant_work": B * K * q / Nr,
            "state_work": w,
        }
        out["scalar"] = {
            "route_work": s,
            "phase_scan_work": (phi - 1) * s,
            "receive_work": u,
            "state_work": w,
            "peer_count": P,
        }

        if comm:
            m3 = out["mte3"]
            m3.pop("payload_bytes")
            m3["local_output_bytes"] = H * do * t
            for dom, fraction in frac.items():
                m3[f"send_{dom}_bytes"] = H * do * s * fraction
            m3.pop("peer_count")
            m3["intra_peers"] = peers_intra
            m3["inter_peers"] = peers_inter
            m3["self_peer"] = 1.0

            m2 = out["mte2"]
            m2.pop("payload_bytes")
            m2["local_input_bytes"] = H * dx * s
            for dom, fraction in frac.items():
                m2[f"window_{dom}_bytes"] = H * do * u * fraction

            sc = out["scalar"]
            sc.pop("route_work")
            for dom, fraction in frac.items():
                sc[f"route_{dom}_work"] = s * fraction
            sc["remote_peer_control"] = peers_inter

    # Additional topology work for Duration calibration.
    # These are logical traffic proxies, not measured traffic.
    topo = {
        "intra_route_count": S * frac["intra"],
        "inter_route_count": S * frac["inter"],
        "intra_payload_bytes": S * H * do * frac["intra"],
        "inter_payload_bytes": S * H * do * frac["inter"],
        "node_injection_bytes": S * H * do * frac["inter"] * local_size,
        "remote_nodes": float(c["nodes"] - 1),
        "inter_peers": peers_inter,
    }
    return out, topo


def generate_computer_comm_fuse_model_feature_rows(metadata: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return exactly 40 physical + 8 communication rows for frozen Computer-Comm-Fuse-Model.

    The source writes ``physical(c, False)`` and then ``physical(c, True)``.
    Computer-Comm-Fuse-Model's fitting reducer is last-write-wins for duplicate physical keys, so
    this function merges the two maps in that same order.  Fields absent from
    the operator-specific RC4 branch are emitted as explicit structural zeros;
    the frozen inference runtime would otherwise read those absent keys as 0.
    """
    c = _normalized_case(metadata)
    merged: dict[str, dict[str, float]] = {pipe: {} for pipe in PIPES}
    topo_false = None
    topo_true = None
    for comm in (False, True):
        features, topo = _physical(c, comm)
        for pipe, values in features.items():
            merged[pipe].update(values)
        if comm:
            topo_true = topo
        else:
            topo_false = topo

    if topo_false != topo_true:
        raise RuntimeError("RC4 topology features unexpectedly depend on communication flag")
    assert topo_true is not None

    rows: list[dict[str, Any]] = []
    structural_zeros: list[str] = []
    for pipe in PIPES:
        for feature in LEGACY_PHYSICAL_FEATURES[pipe]:
            if feature in merged[pipe]:
                value = float(merged[pipe][feature])
            else:
                value = 0.0
                structural_zeros.append(f"{pipe}/{feature}")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid generated Computer-Comm-Fuse-Model feature {pipe}/{feature}={value!r}")
            rows.append({"pipe": pipe, "feature": feature, "value": value})

    communication = {
        "inter_payload_bytes": topo_true["inter_payload_bytes"],
        "intra_payload_bytes": topo_true["intra_payload_bytes"],
        "node_injection_bytes": topo_true["node_injection_bytes"],
        "inter_peers": topo_true["inter_peers"],
        "intra_peers": merged["mte3"].get("intra_peers"),
        "inter_route_count": topo_true["inter_route_count"],
        "intra_route_count": topo_true["intra_route_count"],
        "remote_nodes": topo_true["remote_nodes"],
    }
    if communication["intra_peers"] is None:
        raise RuntimeError("RC4 physical(c, True) did not emit MTE3 intra_peers")

    for feature in COMMUNICATION_FEATURES:
        value = float(communication[feature])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid generated Computer-Comm-Fuse-Model communication feature {feature}={value!r}")
        rows.append({
            "pipe": "communication",
            "feature": feature,
            "value": value,
            "communication_enabled": True,
        })

    if len(rows) != 48:
        raise RuntimeError(f"Computer-Comm-Fuse-Model feature generator emitted {len(rows)} rows, expected 48")

    diagnostics = {
        "generator": GENERATOR_VERSION,
        "source": "fit_rc4.py::physical(c, False) then physical(c, True)",
        "source_sha256": RC4_SOURCE_SHA256,
        "physical_feature_count": 40,
        "communication_feature_count": 8,
        "total_feature_count": 48,
        "structural_zero_features": structural_zeros,
        "structural_zero_count": len(structural_zeros),
        "physical_duplicate_reducer": "last_write_wins; False pass followed by True pass",
        "communication_reducer": "single enabled case-level row per feature; intra_peers duplicated in MTE3 for consistency check",
        "route_semantics": "expected_uniform_routes_not_measured_route_matrix",
        "topology_semantics": "balanced_contiguous_rank_placement_assumption_from_fit_rc4.py",
        "native_mir_counts_used_as_computer_comm_fuse_model_features": False,
        "hardware_or_compiler_claim": "none_source_formula_reconstruction_only",
    }
    return rows, diagnostics


V2_DISPATCH_BF16_DTYPE_CATEGORY = (
    "('DT_BF16;INT32;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED', "
    "'DT_BF16;FLOAT;INT32;INT64;INT32;INT32')"
)
V2_COMBINE_BF16_DTYPE_CATEGORY = (
    "('DT_BF16;INT32;INT32;INT32;FLOAT;INT32;DT_UNDEFINED;DT_UNDEFINED;"
    "DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;"
    "DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED', 'DT_BF16;DT_UNDEFINED')"
)
V2_DISPATCH_DTYPE_CATEGORY_BY_QUANT = {
    "('bf16', 'bf16')": V2_DISPATCH_BF16_DTYPE_CATEGORY,
    "('mx_fp8', 'bf16')": (
        "('DT_BF16;INT32;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED', "
        "'DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0;INT32;INT64;INT32;INT32')"
    ),
    "('fp8', 'bf16')": (
        "('DT_BF16;INT32;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED', "
        "'DT_FLOAT8_E4M3FN;FLOAT;INT32;INT64;INT32;INT32')"
    ),
    "('int8', 'bf16')": (
        "('DT_BF16;INT32;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED', "
        "'INT8;FLOAT;INT32;INT64;INT32;INT32')"
    ),
}
V2_COMBINE_DTYPE_CATEGORY_BY_QUANT = {
    "('bf16', 'bf16')": V2_COMBINE_BF16_DTYPE_CATEGORY,
    "('bf16', 'mx_fp8')": V2_COMBINE_BF16_DTYPE_CATEGORY,
}


def build_model_metadata_from_contract(
    contract: dict[str, Any],
    *,
    operator: str,
    family: str,
    validated_contract: tuple,
    metadata_override: dict[str, Any] | None = None,
    legacy_ledger_compatibility: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bind a validated TileSim fusion Case to the frozen Computer-Comm-Fuse-Model metadata contract.

    The public Case supplies shape, EP, AIV, experts, topology and payload dtype.
    Optional ``model_metadata`` carries exact historical categorical provenance
    and, for quantized V2, the input/output byte widths. It never carries the
    40+8 physical feature ledger.
    """
    if not isinstance(contract, dict):
        raise ValueError("fusion_contract must be a dictionary")
    if operator not in {"dispatch", "combine"} or family not in {"V2", "V3"}:
        raise ValueError(f"Unsupported Computer-Comm-Fuse-Model contract family/operator: {family}/{operator}")
    p, h, k, n, tokens, node_ids, dtype, _route_matrix, _link_capacity = validated_contract
    if len(set(tokens)) != 1 or tokens[0] <= 0:
        raise ValueError("Computer-Comm-Fuse-Model case-level feature generation requires uniform positive tokens_per_rank")

    node_values = sorted(set(node_ids))
    nodes = len(node_values)
    scale = {1: "single", 2: "double", 4: "four"}.get(nodes)
    if scale is None:
        raise ValueError(f"Computer-Comm-Fuse-Model trained model does not support {nodes} nodes")
    node_counts = {node: node_ids.count(node) for node in node_values}
    if p % nodes or len(set(node_counts.values())) != 1:
        raise ValueError(
            "Computer-Comm-Fuse-Model legacy topology formula assumes the same number of ranks per node; "
            f"observed node rank counts={node_counts}"
        )
    ranks_per_node = p // nodes
    contiguous_groups: list[tuple[int, int]] = []
    for node in node_ids:
        if not contiguous_groups or contiguous_groups[-1][0] != node:
            contiguous_groups.append((node, 1))
        else:
            previous_node, count = contiguous_groups[-1]
            contiguous_groups[-1] = (previous_node, count + 1)
    if (len(contiguous_groups) != nodes
            or len({node for node, _ in contiguous_groups}) != nodes
            or any(count != ranks_per_node for _, count in contiguous_groups)):
        raise ValueError(
            "Computer-Comm-Fuse-Model legacy topology formula requires each node to occupy one balanced "
            f"contiguous rank block of {ranks_per_node}; got node_ids={node_ids}"
        )

    if family == "V2":
        expected = {
            ("dispatch", "double", 16): "V2_D16_DISPATCH",
            ("dispatch", "four", 32): "V2_D32_DISPATCH",
            ("combine", "four", 32): "V2_C32_COMBINE",
        }.get((operator, scale, p))
    else:
        expected = (
            f"V3_SINGLE_{operator.upper()}_EP{p}"
            if scale == "single" and p in (2, 4) else None
        )
    if expected is None:
        raise ValueError(
            f"Unsupported frozen Computer-Comm-Fuse-Model domain: family={family}, operator={operator}, "
            f"EP={p}, node_scale={scale}"
        )

    dtype_name = getattr(dtype, "name", str(dtype)).upper()
    if n != 48:
        raise ValueError(
            f"The frozen Computer-Comm-Fuse-Model training metadata uses N=48 for all 278 cases; got AIV={n}. "
            "AIV extrapolation is not enabled in the automatic Case path."
        )
    quantized = contract.get("unsupported_features", {}).get("quantized", False) is True
    override = metadata_override or {}
    if not isinstance(override, dict):
        raise ValueError("model_metadata must be a dictionary when supplied")

    if quantized:
        if family != "V2":
            raise ValueError("The frozen Computer-Comm-Fuse-Model V3 domains do not contain a quantized training category")
        if dtype_name != "BF16":
            raise ValueError("Quantized V2 Computer-Comm-Fuse-Model DSL input currently requires the trained BF16 activation dtype")
        required_quant_meta = ("quant", "dtype", "dx", "do")
        missing = [name for name in required_quant_meta if override.get(name) in (None, "")]
        if missing:
            raise ValueError(
                "Quantized Computer-Comm-Fuse-Model DSL requires model_metadata fields " + ", ".join(missing)
                + "; physical feature rows are still generated automatically"
            )
        quant_text = override["quant"]
        if not isinstance(quant_text, str):
            raise ValueError("model_metadata.quant must be the exact frozen category string")
        try:
            import ast
            quant_tuple = ast.literal_eval(quant_text)
        except (ValueError, SyntaxError):
            raise ValueError("model_metadata.quant must be a frozen two-element tuple string") from None
        if not isinstance(quant_tuple, (tuple, list)) or len(quant_tuple) != 2:
            raise ValueError("model_metadata.quant must be a frozen two-element tuple string")
        quant_mode = str(quant_tuple[0 if operator == "dispatch" else 1]).lower()
        expected_q = float(quant_mode not in {
            "bf16", "fp16", "float16", "bfloat16", "none",
        })
        if expected_q != 1.0:
            raise ValueError("unsupported_features.quantized=true conflicts with an unquantized Computer-Comm-Fuse-Model category")
        dx = _number(override, "dx")
        do = _number(override, "do")
        if dx not in (0.5, 1.0, 2.0, 4.0, 8.0) or do not in (0.5, 1.0, 2.0, 4.0, 8.0):
            raise ValueError("Quantized Computer-Comm-Fuse-Model metadata.dx/do must be supported element byte widths")
        q = 1
        scale_bytes = _number(override, "scale_bytes", default=0.0)
        if scale_bytes is None or scale_bytes < 0:
            raise ValueError("Quantized Computer-Comm-Fuse-Model metadata.scale_bytes must be nonnegative")
        quant_category = quant_text
        dtype_category = override["dtype"]
        if not isinstance(dtype_category, str):
            raise ValueError("model_metadata.dtype must be the exact frozen category string")
    else:
        if family == "V2" and dtype_name != "BF16":
            raise ValueError(
                "Automatic V2 DSL feature generation currently supports the trained BF16 input category only; "
                f"got {dtype_name}. Supply an explicitly reviewed Computer-Comm-Fuse-Model category mapping before extending it."
            )
        dx = float(dtype.size)
        do = float(dtype.size)
        # The fitted Computer-Comm-Fuse-Model input metadata records q=1 for every V2 training
        # row (including the BF16/BF16 category), while all V3 rows use q=0.
        # q is therefore a trained physical feature, not a boolean alias for
        # unsupported_features.quantized.
        q = 1 if family == "V2" else 0
        scale_bytes = 0
        if family == "V2":
            quant_category = "('bf16', 'bf16')"
            dtype_category = (
                V2_DISPATCH_BF16_DTYPE_CATEGORY
                if operator == "dispatch" else V2_COMBINE_BF16_DTYPE_CATEGORY
            )
        else:
            # Computer-Comm-Fuse-Model training metadata for V3 used explicit unknown categories.
            quant_category = "unknown"
            dtype_category = "unknown"

    base: dict[str, Any] = {
        "operator": operator,
        "domain": expected,
        "path": f"{family}_{operator}",
        "node_scale": scale,
        "case_id": str(contract.get("case_id", "")),
        "B": int(tokens[0]),
        "H": int(h),
        "K": int(k),
        "P": int(p),
        "N": int(n),
        # fit_rc4 input_metadata has E missing for every V2 Case. Preserve
        # that training-time Missing-E fallback in the auto path; the DSL
        # contract's experts value is still used for route validation.
        "E": (
            int(contract["experts"])
            if family == "V3" or legacy_ledger_compatibility else None
        ),
        "Ps": 0,
        "shared_experts": 0,
        "G": int(sum(tokens)),
        "gs": False,
        "dx": float(dx),
        "do": float(do),
        "q": int(q),
        "scale_bytes": float(scale_bytes),
        "nodes": nodes,
        "quant": quant_category,
        "dtype": dtype_category,
    }

    # Numeric/structural values are bound by the Case. The optional metadata
    # object may carry the same values for compatibility, but cannot override
    # the Case. V2 q is a frozen family-specific feature value (1 for every
    # V2 training category); V3 q is 0. Quantized V2 dx/do/scale_bytes are
    # consumed from the exact trained category metadata.
    for name, expected_value in base.items():
        if name not in override or name in {"quant", "dtype", "case_id"}:
            continue
        supplied = override[name]
        if supplied in (None, "", "unknown"):
            continue
        if isinstance(expected_value, bool):
            matches = _boolean(supplied, default=not expected_value) == expected_value
        elif isinstance(expected_value, (int, float)):
            try:
                matches = math.isclose(float(supplied), float(expected_value), rel_tol=0.0, abs_tol=1e-9)
            except (TypeError, ValueError):
                matches = False
        else:
            matches = str(supplied) == str(expected_value)
        if not matches:
            raise ValueError(f"calibrated_dsl metadata mismatch: {name}")

    if override.get("quant") not in (None, ""):
        if not isinstance(override["quant"], str):
            raise ValueError("model_metadata.quant must be the exact frozen category string")
        base["quant"] = override["quant"]
    if override.get("dtype") not in (None, ""):
        if not isinstance(override["dtype"], str):
            raise ValueError("model_metadata.dtype must be the exact frozen category string")
        base["dtype"] = override["dtype"]
    if override.get("case_id") not in (None, ""):
        base["case_id"] = str(override["case_id"])

    if family == "V2":
        category_map = (
            V2_DISPATCH_DTYPE_CATEGORY_BY_QUANT
            if operator == "dispatch" else V2_COMBINE_DTYPE_CATEGORY_BY_QUANT
        )
        expected_dtype_category = category_map.get(base["quant"])
        if expected_dtype_category is None:
            raise ValueError(
                f"V2 Computer-Comm-Fuse-Model quant category {base['quant']!r} is not present in the trained {operator} domain"
            )
        if base["dtype"] != expected_dtype_category:
            raise ValueError(
                "V2 Computer-Comm-Fuse-Model quant/dtype category pair does not match the frozen training metadata"
            )
    elif not legacy_ledger_compatibility and (base["quant"] != "unknown" or base["dtype"] != "unknown"):
        raise ValueError(
            "Automatic V3 Computer-Comm-Fuse-Model generation must preserve the trained unknown quant/dtype categories; "
            "explicit V3 categories are accepted only through the legacy ledger compatibility path"
        )

    bindings = {
        "domain": "derived_from_operator_family_ep_and_node_scale",
        "path": "derived_from_operator_family",
        "node_scale": "derived_from_node_ids",
        "B": "derived_from_uniform_tokens_per_rank",
        "G": "sum(tokens_per_rank)",
        "E": (
            "fusion_contract.experts_v3" if family == "V3" else
            "fusion_contract.experts_legacy_ledger_compatibility" if legacy_ledger_compatibility else
            "intentionally_missing_to_match_all_v2_training_metadata"
        ),
        "experts_for_route_validation": "fusion_contract.experts",
        "N": "fusion_contract.aiv",
        "dx_do": "fusion_contract.dtype.size" if not quantized else "model_metadata.dx_do",
        "q": "frozen_training_metadata_family_value_V2_1_V3_0",
        "scale_bytes": (
            "model_metadata.scale_bytes" if quantized and override.get("scale_bytes") not in (None, "")
            else "zero_default_from_rc4_metadata_contract"
        ),
        "quant_dtype_categories": (
            "caller_supplied_exact_quantized_category" if quantized else
            "caller_supplied_exact_category" if metadata_override and
            any(metadata_override.get(k) not in (None, "") for k in ("quant", "dtype"))
            else "frozen_domain_default"
        ),
        "topology": "balanced_ranks_per_node_required",
        "quantized": quantized,
    }
    return base, bindings
