"""Bind TileSim TS-MIR tensor contracts to the frozen RC6 Case feature path.

This adapter deliberately does not replace the RC4 physical-feature formula
port with raw TileOp counts.  It validates that the source-derived DSL/MIR
contract resolves to the same shape/dtype/topology Case, then passes that
MIR-bound Case through the unchanged RC6 feature generator.
"""
from __future__ import annotations

from typing import Any


def _int_dim(value: Any, label: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"MIR dimension {label} is not a resolved integer: {value!r}") from None
    if result < 0:
        raise ValueError(f"MIR dimension {label} must be nonnegative, got {result}")
    return result


def _dtype_name(value: Any) -> str:
    name = getattr(value, "name", None)
    if name:
        text = str(name)
    else:
        text = str(value).rsplit(".", 1)[-1]
    text = text.upper().replace("BFLOAT", "BF").replace("FLOAT", "FP")
    aliases = {"BF16": "BF16", "FP16": "FP16", "FP32": "FP32", "INT8": "INT8", "UINT8": "UINT8"}
    return aliases.get(text, text)


def _tensor_args(mir_module: Any) -> tuple[str, dict[str, dict[str, Any]], list[dict[str, Any]]]:
    funcs = getattr(mir_module, "funcs", None) or []
    if len(funcs) != 1:
        raise ValueError(f"expected one lowered DSL function, got {len(funcs)}")
    func = funcs[0]
    args: dict[str, dict[str, Any]] = {}
    for arg in getattr(func, "args", ()):
        attrs = getattr(arg, "attrs", {}) or {}
        shape = tuple(_int_dim(dim, f"{getattr(arg, 'name', '?')}[{i}]") for i, dim in enumerate(attrs.get("shape", ())))
        args[str(arg.name)] = {"shape": shape, "dtype": _dtype_name(attrs.get("dtype", ""))}
    tasks = []
    for task in getattr(func, "body", ()):
        attrs = getattr(task, "attrs", {}) or {}
        ranges = getattr(task, "ranges", ()) or ()
        tasks.append({
            "core_type": attrs.get("core_type"),
            "grid": [_int_dim(dim, "task_grid") for dim in ranges],
        })
    return str(getattr(func, "name", "")), args, tasks


def bind_case_to_mir(
    case: dict[str, Any],
    *,
    operator: str,
    family: str,
    mir_module: Any,
    expected_dsl_aiv: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a MIR-bound Case and a machine-readable binding report."""
    func_name, args, tasks = _tensor_args(mir_module)
    operator = str(operator).lower()
    family = str(family).upper()

    def require(name: str) -> dict[str, Any]:
        if name not in args:
            raise ValueError(f"lowered {func_name} is missing required tensor argument {name!r}")
        return args[name]

    if operator == "dispatch":
        input_tensor = require("x")
        route_tensor = require("expert_ids")
        expanded_tensor = require("expand_x_out")
        expected_dtype = input_tensor["dtype"]
        b, h = input_tensor["shape"]
        if len(route_tensor["shape"]) != 2:
            raise ValueError(f"MIR expert_ids must be rank-2 [B,K], got {route_tensor['shape']}")
        route_b, k = route_tensor["shape"]
        if route_b != b:
            raise ValueError(f"MIR x/expert_ids batch mismatch: {b} vs {route_b}")
        if len(expanded_tensor["shape"]) != 2 or expanded_tensor["shape"][1] != h:
            raise ValueError(f"MIR expand_x_out must be [A,H={h}], got {expanded_tensor['shape']}")
        expand_rows = expanded_tensor["shape"][0]
        if require("assist_info_out")["shape"] != (expand_rows * 3,):
            raise ValueError(f"MIR assist_info_out must be flat [A*3]={expand_rows * 3}")
        expanded_payload_dtype = expanded_tensor["dtype"]
        if family == "V3" and expanded_payload_dtype != expected_dtype:
            raise ValueError(
                f"V3 unquantized Dispatch payload dtype must match x dtype: {expanded_payload_dtype} vs {expected_dtype}"
            )
    elif operator == "combine":
        expanded_tensor = require("expand_x")
        route_tensor = require("expert_ids")
        output_name = "x_out" if "x_out" in args else "output"
        output_tensor = require(output_name)
        scale_tensor = require("expert_scales")
        expected_dtype = output_tensor["dtype"]
        if len(output_tensor["shape"]) != 2:
            raise ValueError(f"MIR combine output must be rank-2 [B,H], got {output_tensor['shape']}")
        b, h = output_tensor["shape"]
        if len(route_tensor["shape"]) != 2 or route_tensor["shape"][0] != b:
            raise ValueError(f"MIR expert_ids must be [B,K] with B={b}, got {route_tensor['shape']}")
        k = route_tensor["shape"][1]
        if scale_tensor["shape"] != (b, k):
            raise ValueError(f"MIR expert_scales must be [B,K]=[{b},{k}], got {scale_tensor['shape']}")
        if len(expanded_tensor["shape"]) != 2 or expanded_tensor["shape"][1] != h:
            raise ValueError(f"MIR expand_x must be [A,H={h}], got {expanded_tensor['shape']}")
        expand_rows = expanded_tensor["shape"][0]
        if require("expand_idx")["shape"] != (expand_rows * 3,):
            raise ValueError(f"MIR expand_idx must be flat [A*3]={expand_rows * 3}")
        expanded_payload_dtype = expanded_tensor["dtype"]
        if expanded_payload_dtype != expected_dtype:
            raise ValueError(
                f"MIR expand_x/output dtype mismatch: {expanded_tensor['dtype']} vs {expected_dtype}"
            )
    else:
        raise ValueError(f"unsupported fusion operator {operator!r}")

    def first_int(*names: str, default: int | None = None) -> int:
        for name in names:
            if name in case and case[name] is not None:
                return _int_dim(case[name], name)
        if default is not None:
            return default
        raise ValueError(f"Case must supply one of {names}")

    p = first_int("P", "ep", "ep_size")
    e = first_int("E", "experts", "num_experts")
    n = first_int("N", "aiv", "aiv_num", "aiv_cores")
    global_bs = first_int("G", "global_bs", "global_batch", default=p * b)
    if e % p:
        raise ValueError(f"E={e} must be divisible by P={p} for the source-derived DSL contract")
    expected_expand_rows = global_bs * min(e // p, k)
    if expand_rows != expected_expand_rows:
        raise ValueError(
            "MIR expand capacity does not match the CANN infer-shape contract: "
            f"MIR={expand_rows}, expected={expected_expand_rows} from G={global_bs}, E/P={e // p}, K={k}"
        )

    if family == "V2" and operator == "dispatch":
        if require("ep_send_counts_out")["shape"] != (e,):
            raise ValueError(f"V2 Dispatch ep_send_counts_out must have shape [{e}]")
    elif family == "V2" and operator == "combine":
        if require("ep_send_count")["shape"] != (e,):
            raise ValueError(f"V2 Combine ep_send_count must have shape [{e}]")
    elif family == "V3" and operator == "dispatch":
        if require("ep_recv_count_out")["shape"] != (e,):
            raise ValueError(f"V3 Dispatch ep_recv_count_out must have shape [{e}]")
    elif family == "V3" and operator == "combine":
        if require("ep_send_counts")["shape"] != (e,):
            raise ValueError(f"V3 Combine ep_send_counts must have shape [{e}]")

    mir_dtype = expected_dtype
    supplied_dtype = case.get("dtype")
    if supplied_dtype is not None:
        normalized_supplied = _dtype_name(supplied_dtype)
        if normalized_supplied != mir_dtype:
            raise ValueError(f"MIR dtype {mir_dtype} conflicts with Case dtype {supplied_dtype!r}")

    feature_case = dict(case)
    feature_case.update({
        "P": p,
        "B": b,
        "H": h,
        "K": k,
        "E": e,
        "N": n,
        "G": global_bs,
        "dtype": mir_dtype,
    })

    task_grid = [task["grid"] for task in tasks]
    if task_grid != [[expected_dsl_aiv]]:
        raise ValueError(f"MIR task grid {task_grid} conflicts with selected DSL AIV count {expected_dsl_aiv}")
    task_core_types = [task["core_type"] for task in tasks]
    report = {
        "status": "PASS_MIR_CASE_CONTRACT_BOUND",
        "mir_function": func_name,
        "mir_tensor_arguments": {
            name: {"shape": list(value["shape"]), "dtype": value["dtype"]}
            for name, value in args.items()
        },
        "mir_task_grid": task_grid,
        "dsl_aiv_count": expected_dsl_aiv,
        "rc6_aiv_count": n,
        "dsl_rc6_aiv_match": expected_dsl_aiv == n,
        "mir_task_core_types": task_core_types,
        "derived_from_mir": {
            "B": b,
            "H": h,
            "K": k,
            "dtype": mir_dtype,
            "expanded_payload_dtype": expanded_payload_dtype,
            "expanded_tensor_dtype": expanded_payload_dtype,
            "expand_rows_capacity": expand_rows,
        },
        "retained_case_topology": {
            "P": p,
            "E": e,
            "N": n,
            "G": global_bs,
        },
        "expected_expand_rows_capacity": expected_expand_rows,
        "feature_generator": "unchanged RC4 physical() formula port (40 physical + 8 communication ledger entries)",
        "feature_binding_mode": "TS-MIR signature -> normalized RC6 Case -> original feature generator",
        "native_instruction_workload_extraction": False,
        "native_dsl_feature_parity_certified": False,
        "limitations": [
            "MIR shape/dtype binding is certified for the selected DSL branch; the RC6 40+8 feature values still come from the original Case-level physical() formulas.",
            "No TileOp instruction-count or runtime route-matrix values are substituted into frozen RC6 coefficients.",
        ],
    }
    return feature_case, report


__all__ = ["bind_case_to_mir"]
