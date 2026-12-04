"""Source-derived A5 StageDAG selection and workload bindings for the frozen RC6 backend.

This module deliberately separates:
  * RC6's frozen 48-feature generation/prediction (unchanged), and
  * source-derived DSL StageDAG diagnostics (not used as latency or feature inputs).

Remote Window transport is represented by DataCopy/DataCopyPad with
transport="remote_window"; MIR retains request semantics. The timing handler
rejects this unpriced operation instead of inventing a physical-link service rate.
"""
from __future__ import annotations

import ast
import math
from typing import Any

from core.common.entity import DType
from ops.eng.moe_distribute_dispatch.a5.dsl import v2_low_latency_dispatch_a5
from ops.eng.moe_distribute_combine.a5.dsl import v2_low_latency_combine_a5
from ops.eng.moe_distribute_dispatch_v3.a5.dsl import cann_v3_dispatch_a5_mte
from ops.eng.moe_distribute_combine_v3.a5.dsl import cann_v3_combine_a5_mte


SOURCE_BUNDLES = {
    "V2": {
        "archive": "V2(20261203-085738).zip",
        "sha256": "3c5799867945d094d66932f327c7c9a79f601b0f1f7ec5c333b372e10b66ddac",
        "implementation": "V2 LowLatency A5 device entry/kernel; Host tiling not included",
    },
    "V3": {
        "archive": "V3(20261203-085729).zip",
        "sha256": "0480f456c06a8335d9cfd3ab9ab78bb7335858d89c4a38274829b8824e3b51d4",
        "implementation": "CANN V3 Host + CANN V2 A5 MTE device implementation",
    },
}

SOURCE_EVIDENCE = {
    ("V2", "dispatch"): {
        "entry": "V2/moe_low_latency_dispatch_v2.cpp: A5 TILING_KEY_IS(50000/50002/50003/50004/50005)",
        "kernel": "V2/moe_distribute_dispatch_v2_a5.h: Process/AlltoAllDispatch/SetStatus/WaitDispatch/LocalWindowCopy",
        "route": "V2/moe_distribute_dispatch_v2_a5.h:676-698",
        "record": "V2/moe_distribute_dispatch_v2_a5.h:624-652",
        "quant": "V2/moe_distribute_dispatch_v2_a5.h:1156-1207",
        "host_tiling": "NOT_INCLUDED_IN_UPLOADED_V2_BUNDLE",
    },
    ("V2", "combine"): {
        "entry": "V2/moe_low_latency_combine_v2.cpp: A5 TILING_KEY_IS(50000/50030)",
        "kernel": "V2/moe_distribute_combine_v2_a5.h: Process/InitRankMajorSendRange/ProcessSendRange/LocalWindowCopyAsync",
        "rank_major": "V2/moe_distribute_combine_v2_a5.h:994-1115",
        "async": "V2/moe_distribute_combine_v2_a5.h:120-123,1571-1815",
        "host_tiling": "NOT_INCLUDED_IN_UPLOADED_V2_BUNDLE",
    },
    ("V3", "dispatch"): {
        "host": "dispatch_v3/op_host/moe_distribute_dispatch_v3_tiling.cpp; dispatch_v3/op_host/moe_distribute_dispatch_v3_tiling_a5.cpp",
        "entry": "dispatch_v3/op_kernel/moe_distribute_dispatch_v3_apt.cpp",
        "delegated_host": "dispatch_v2/op_host/moe_distribute_dispatch_v2_tiling_arch35.cpp",
        "kernel": "dispatch_v2/op_kernel/moe_distribute_dispatch_v2.h:715-838,1010-1090,1680-1725",
        "quant": "dispatch_v2/op_kernel/moe_distribute_dispatch_v2_quant.h:63-280",
    },
    ("V3", "combine"): {
        "host": "combine_v3/op_host/moe_distribute_combine_v3_tiling.cpp; combine_v3/op_host/moe_distribute_combine_v3_tiling_a5.cpp",
        "entry": "combine_v3/op_kernel/moe_distribute_combine_v3_apt.cpp",
        "delegated_host": "combine_v2/op_host/moe_distribute_combine_v2_tiling.cpp:MoeDistributeCombineV2TilingFuncNew",
        "kernel": "combine_v2/op_kernel/arch35/moe_distribute_combine_v2_a5_mte.h:769-800,1027-1237,1476-1515,1803-1933",
    },
}

_DTYPE_NAMES = {
    "bf16": "BF16",
    "bfloat16": "BF16",
    "fp16": "FP16",
    "float16": "FP16",
    "int8": "INT8",
    "fp8": "FP8",
    "mx_fp8": "FP8",
    "fp4": "FP4",
    "mx_fp4": "FP4",
}


def _align_up(value: int, alignment: int) -> int:
    return ((int(value) + int(alignment) - 1) // int(alignment)) * int(alignment)


def _ceildiv(value: int, divisor: int) -> int:
    if int(divisor) <= 0:
        raise ValueError(f"ceildiv divisor must be positive, got {divisor}")
    return (int(value) + int(divisor) - 1) // int(divisor)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        key = value.strip().lower()
        if key in {"1", "true", "yes", "on", "enabled"}:
            return True
        if key in {"0", "false", "no", "off", "disabled"}:
            return False
    elif type(value) in (int, float) and value in (0, 1):
        return bool(value)
    raise ValueError(f"source DSL boolean attribute must be true/false, got {value!r}")


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a nonnegative integer")
    if isinstance(value, str):
        value = value.strip()
        if not value.isascii() or not value.isdecimal():
            raise ValueError(f"{name} must be a nonnegative integer")
        return int(value)
    if type(value) is int and value >= 0:
        return value
    if type(value) is float and math.isfinite(value) and value >= 0 and value.is_integer():
        return int(value)
    raise ValueError(f"{name} must be a nonnegative integer")


def _dtype_from_name(name: str) -> DType:
    key = str(name).strip().lower()
    if key not in _DTYPE_NAMES:
        raise ValueError(f"Unsupported A5 fusion DSL dtype {name!r}")
    return DType.from_str(_DTYPE_NAMES[key])


def _quant_tuple(normalized: dict[str, Any]) -> tuple[str, str]:
    raw = normalized.get("quant", "unknown")
    if raw in (None, "", "unknown"):
        return ("bf16", "bf16")
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return (str(raw[0]).lower(), str(raw[1]).lower())
    if isinstance(raw, str):
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            parsed = None
        if isinstance(parsed, (list, tuple)) and len(parsed) == 2:
            return (str(parsed[0]).lower(), str(parsed[1]).lower())
    raise ValueError(f"Invalid RC6 quant contract {raw!r}")


def _quant_mode(operator: str, family: str, normalized: dict[str, Any]) -> tuple[int, str, int | None]:
    if family == "V3":
        return 0, "none", None
    qtuple = _quant_tuple(normalized)
    side = qtuple[0] if operator == "dispatch" else qtuple[1]
    mode_map = {"bf16": 0, "fp16": 0, "int8": 1, "fp8": 2, "mx_fp8": 3, "mx_fp4": 4}
    if side not in mode_map:
        raise ValueError(f"Unsupported {family} {operator} quant branch {side!r}")
    mode = mode_map[side]
    if operator == "dispatch":
        key_map = {"bf16": 50000, "fp16": 50000, "int8": 50002, "fp8": 50005, "mx_fp8": 50003, "mx_fp4": 50004}
    else:
        key_map = {"bf16": 50000, "fp16": 50000, "mx_fp8": 50030}
    if side not in key_map:
        raise ValueError(f"No V2 LowLatency A5 {operator} device entry for quant mode {side!r}")
    return mode, side, key_map[side]


def _dispatch_record_bytes(family: str, quant_mode: int, h: int, dx_bytes: float, dp_bytes: float) -> int:
    if family == "V3":
        return _align_up(_align_up(math.ceil(h * dx_bytes), 32), 32) + 12
    # V2 LowLatency QuantVariableInit, source lines 624-652.
    if quant_mode == 0:
        h_out_align = _align_up(math.ceil(h * dp_bytes), 32)
    elif quant_mode in (1, 2):
        h_out_align = _align_up(math.ceil(h * dp_bytes), 32) + 32
    elif quant_mode == 3:
        scale_bytes = _align_up(math.ceil(h / 32), 2)
        h_out_align = _align_up(h, 256) + scale_bytes
    elif quant_mode == 4:
        scale_bytes = _align_up(math.ceil(h / 32), 2)
        h_out_align = _align_up(math.ceil(h / 2), 256) + scale_bytes
    else:
        raise ValueError(f"Unsupported dispatch quant mode {quant_mode}")
    return _align_up(h_out_align, 32) + 12


def _cann_v3_combine_buffer_num(
    *,
    batch: int,
    hidden: int,
    topk: int,
    dtype_bytes: float,
    ub_size_bytes: int,
    aiv_count: int,
    shared_expert_num: int = 1,
) -> tuple[int, dict[str, int]]:
    """Port the CANN V2 A5 Combine Host ``UbUsedCal`` default-MTE branch.

    Scope is deliberately narrow: unquantized payload, no token/expert mask,
    no performance output, no shared-expert rank, and the mandatory
    ``expert_scales`` input.  The dispatch queue count is runtime-data
    dependent and is not part of this calculation.
    """
    if ub_size_bytes <= 0:
        return 1, {"ub_size_bytes": 0, "host_buffer_num_certified": 0}

    h_payload = _align_up(int(math.ceil(hidden * dtype_bytes)), 32)
    h_float_32 = _align_up(hidden * 4, 32)
    h_float_256 = _align_up(hidden * 4, 256)
    bk_float_32 = _align_up(batch * topk * 4, 32)
    max_size_token = h_payload
    max_size_row_tmp = h_float_32
    mul_buffer = max(h_float_256, bk_float_32)

    block_count = max(1, _ceildiv(int(math.ceil(hidden * dtype_bytes)), 480))
    moe_queue_bytes = max(block_count * 480, h_payload)
    flag_count = (topk + shared_expert_num) * block_count * 8
    clear_flag_bytes = _align_up(flag_count * 4, 32)
    comm_buffer_bytes = clear_flag_bytes

    # ``GetReceiveBufferSize`` reserves the per-AIV expert-scale staging
    # buffer even on the unquantized MTE path.  The required V3 Combine
    # contract always supplies expert_scales.
    recv_aiv_num = max(1, min(batch, min(32, max(1, aiv_count // 2))))
    token_per_recv_aiv = _ceildiv(batch, recv_aiv_num)
    receive_buffer_bytes = _align_up(token_per_recv_aiv * topk * 4, 32)

    # GetDispatchBufferSize is a separate Host UB allocation check; it is not
    # included in the bufferNum comparison in UbUsedCal.
    dispatch_buffer_bytes = 4 * 32 + moe_queue_bytes + block_count * 512

    # Host first tests the two-buffer allocation; if it exceeds UB, it falls
    # back to one.  This is the exact source formula for the certified branch.
    compute_without_queue = max_size_token + max_size_row_tmp + mul_buffer + 32
    two_buffer_total = (
        compute_without_queue + h_float_32 * 2 + comm_buffer_bytes
        + receive_buffer_bytes + moe_queue_bytes * 2
    )
    one_buffer_total = (
        compute_without_queue + h_float_32 + comm_buffer_bytes
        + receive_buffer_bytes + moe_queue_bytes
    )
    if two_buffer_total <= ub_size_bytes:
        selected = 2
        used = two_buffer_total
    elif one_buffer_total <= ub_size_bytes:
        selected = 1
        used = one_buffer_total
    else:
        raise ValueError(
            "CANN V3 Combine A5 Host UB budget cannot fit the single-buffer path "
            f"(UB={ub_size_bytes}, single-buffer={one_buffer_total})"
        )
    if dispatch_buffer_bytes > ub_size_bytes:
        raise ValueError(
            "CANN V3 Combine A5 Host dispatch-buffer UB usage exceeds target UB "
            f"(UB={ub_size_bytes}, dispatch-buffer={dispatch_buffer_bytes})"
        )
    return selected, {
        "ub_size_bytes": int(ub_size_bytes),
        "max_size_token_bytes": int(max_size_token),
        "max_size_row_tmp_float_bytes": int(max_size_row_tmp),
        "mul_buffer_bytes": int(mul_buffer),
        "moe_queue_bytes": int(moe_queue_bytes),
        "clear_flag_buffer_bytes": int(comm_buffer_bytes),
        "receive_buffer_bytes": int(receive_buffer_bytes),
        "dispatch_buffer_bytes": int(dispatch_buffer_bytes),
        "one_buffer_total_bytes": int(one_buffer_total),
        "two_buffer_total_bytes": int(two_buffer_total),
        "selected_total_bytes": int(used),
        "host_buffer_num_certified": 1,
    }


def build_source_a5_dsl_context(
    case: dict[str, Any],
    *,
    operator: str,
    family: str,
    normalized: dict[str, Any],
    hardware_aiv_core_num: int,
    hardware_ub_size_bytes: int = 0,
) -> dict[str, Any]:
    """Build source-branch selection, concrete DSL bindings and provenance."""
    operator = str(operator).lower()
    family = str(family).upper()
    if operator not in {"dispatch", "combine"} or family not in {"V2", "V3"}:
        raise ValueError(f"Unsupported source DSL target {family}/{operator}")

    aliases = {
        "p": "P", "b": "B", "h": "H", "k": "K", "e": "E", "n": "N",
        "commalg": "comm_alg", "quantmode": "quant_mode",
        "commquantmode": "comm_quant_mode", "experttokennumstype": "expert_token_nums_type",
        "sharedexpertnum": "shared_expert_num", "sharedexpertranknum": "shared_expert_rank_num",
        "globalbs": "global_bs", "eprankid": "ep_rank_id", "cclbuffersize": "ccl_buffer_size",
        "hasaddrmsnorm": "has_add_rms_norm", "enablegroupsend": "enable_group_send",
        "experts": "E", "num_experts": "E", "g": "global_bs", "global_batch": "global_bs",
    }
    integer_attrs = {"quant_mode", "comm_quant_mode", "expert_token_nums_type",
                     "shared_expert_num", "shared_expert_rank_num", "ep_rank_id", "ccl_buffer_size", "global_bs"}
    boolean_attrs = {"has_add_rms_norm", "enable_group_send", "is_token_mask", "is_expert_mask",
                     "has_elastic_info", "is_elastic", "is_scaling_down", "is_performance_flag",
                     "has_shared_expert", "is_shared_expert", "use_shared_expert", "is_reduce_scatter"}
    canonical_case = {}
    for key, value in case.items():
        key_lower = str(key).lower()
        canonical_key = aliases.get(key_lower, key_lower)
        if canonical_key in integer_attrs:
            value = _nonnegative_int(value, canonical_key)
        elif canonical_key in boolean_attrs:
            value = _as_bool(value)
        elif canonical_key == "comm_alg":
            if not isinstance(value, str):
                raise ValueError("comm_alg must be a string")
            value = value.strip().lower()
        if canonical_key in canonical_case and canonical_case[canonical_key] != value:
            raise ValueError(f"conflicting source DSL aliases for {canonical_key}")
        canonical_case[canonical_key] = value
    case = canonical_case
    irrelevant = ({"comm_quant_mode", "has_add_rms_norm"} if operator == "dispatch"
                  else {"quant_mode", "expert_token_nums_type"}) & case.keys()
    if irrelevant:
        raise ValueError(f"unsupported attributes for {operator}: {sorted(irrelevant)}")
    if family == "V2" and case.get("comm_alg", "") != "":
        raise ValueError("V2 comm_alg must be omitted or empty: Host branch selection is not certified")

    p = int(normalized["P"])
    b = int(normalized["B"])
    h = int(normalized["H"])
    k = int(normalized["K"])
    n_rc6 = int(normalized["N"])
    e_raw = case.get("E", case.get("num_experts"))
    if e_raw is None:
        return {
            "dsl": None,
            "dynamic_shape": None,
            "source_model": {
                "status": "NOT_LOWERED_MISSING_EXPERT_COUNT",
                "reason": "A5 source DSL requires the operator's total expert count E; the RC6 feature contract does not infer E for V2.",
                "source_bundle": SOURCE_BUNDLES[family],
                "source_evidence": SOURCE_EVIDENCE[(family, operator)],
                "rc6_prediction_uses_source_dsl": False,
            },
        }
    e = int(e_raw)
    if min(p, b, h, k, e, n_rc6) <= 0:
        raise ValueError("P/B/H/K/E/N must be positive for A5 source DSL lowering")
    if e < p:
        raise ValueError(f"Expert count E={e} must be at least EP size P={p}")

    dtype_x_name = str(case.get("dtype", "BF16")).lower()
    dtype_x = _dtype_from_name(dtype_x_name)
    dx_bytes = float(dtype_x.size)
    quant_mode, quant_name, tiling_key = _quant_mode(operator, family, normalized)
    if e % p != 0:
        raise ValueError(f"E={e} must be divisible by EP size P={p} for the source A5 Window layout")
    e_per_rank = e // p
    shared_expert_num = int(case.get("shared_expert_num", 1 if family == "V3" else 0) or 0)
    shared_expert_rank_num = int(case.get("shared_expert_rank_num", 0) or 0)
    unsupported_flags = [
        name for name in (
            "is_token_mask", "is_expert_mask", "has_elastic_info", "is_elastic",
            "is_scaling_down", "is_performance_flag", "has_shared_expert",
            "is_shared_expert", "use_shared_expert", "is_reduce_scatter",
            "enable_group_send", "enableGroupSend",
        ) if _as_bool(case.get(name, False))
    ]
    shared_default = family == "V3" and shared_expert_num == 1 and shared_expert_rank_num == 0
    if (shared_expert_num != 0 and not shared_default) or shared_expert_rank_num != 0 or unsupported_flags:
        raise ValueError(
            "The current source-derived A5 DSL certifies the no-shared-expert, "
            f"no-mask, non-elastic contract; shared_expert_num={shared_expert_num}, "
            f"shared_expert_rank_num={shared_expert_rank_num}, "
            f"unsupported_flags={unsupported_flags}"
        )
    if operator == "dispatch" and int(case.get("expert_token_nums_type", 1)) != 1:
        raise ValueError("source DSL currently supports ExpertTokenNumsType=1 only")
    if operator == "combine" and _as_bool(case.get("has_add_rms_norm", False)):
        raise ValueError("source DSL does not support AddRmsNorm")
    global_bs_attr = int(case.get("global_bs", 0) or 0)
    global_bs = global_bs_attr if global_bs_attr > 0 else p * b
    expand_rows = global_bs * min(e_per_rank, k)
    ep_rank_id = int(case.get("ep_rank_id", 0) or 0)
    ccl_buffer_size = int(case.get("ccl_buffer_size", 0) or 0)
    if not 0 <= ep_rank_id < p:
        raise ValueError(f"ep_rank_id={ep_rank_id} must be in [0, {p})")
    if family == "V2":
        payload_name = quant_name
        dtype_payload = _dtype_from_name(payload_name)
        dp_bytes = float(dtype_payload.size)
        assist_offset_bytes = _align_up(int(math.ceil(h * dp_bytes)), 32)
        # V2 Host is absent: use the explicit Case launch assumption, not device capacity.
        aiv_count = n_rc6
        if hardware_aiv_core_num and aiv_count > hardware_aiv_core_num:
            raise ValueError("V2 Case AIV count exceeds hardware capacity")
        if operator == "dispatch" and "quant_mode" in case and int(case["quant_mode"]) != tiling_key % 10:
            raise ValueError("V2 quant_mode conflicts with selected device-entry key")
        if operator == "combine" and "comm_quant_mode" in case and int(case["comm_quant_mode"]) != (tiling_key // 10) % 10:
            raise ValueError("V2 comm_quant_mode conflicts with selected device-entry key")
        if aiv_count <= 0:
            raise ValueError("V2 A5 DSL requires a positive target AIV core count")
        aiv_source = (
            "Case-declared N; V2 Host tiling source is absent, "
            "so actual launch count is not certified"
        )
        host_tiling_status = "MISSING_IN_UPLOADED_SOURCE_BUNDLE"
        helper_gaps = [
            "V2 Host tiling implementation and its reachable-branch contract",
            "SyncFunc<HardEvent> helper definition",
            "quantize_functions.h (MX quant/dequant helper bodies)",
            "common Window/helper headers used by the A5 device headers",
        ]
        if operator == "dispatch":
            record_bytes = _dispatch_record_bytes("V2", quant_mode, h, dx_bytes, dp_bytes)
            if quant_mode in (1, 2):
                assist_offset_bytes = _align_up(_align_up(int(math.ceil(h * dp_bytes)), 32) + 4, 32)
            elif quant_mode in (3, 4):
                quant_payload_bytes = _align_up(int(math.ceil(h * dp_bytes)), 256)
                scale_bytes = _align_up(_ceildiv(h, 32), 2)
                assist_offset_bytes = _align_up(quant_payload_bytes + scale_bytes, 32)
            branch = f"V2 LowLatency A5 device entry key {tiling_key}"
            if quant_mode in (3, 4):
                helper_gaps.append("MXFP8/MXFP4 helper expansion")
            if quant_mode in (1, 2):
                helper_gaps.append("dynamic quant scalar GetValue/scale instruction expansion")
            if quant_mode != 0:
                helper_gaps.append("quantized Dispatch bufferNum_/UB-budget selection")
        else:
            record_bytes = 0
            branch = f"V2 LowLatency A5 device entry key {tiling_key}; AsyncCombine runtime branch"
            if quant_mode == 3:
                helper_gaps.append("MXFP8 mxPacketBytes and DequantizeE4M3AndAccumulate helper expansion")
            if quant_mode != 0:
                helper_gaps.append("quantized Combine queue/UB-budget selection")
        max_send_per_aiv = _ceildiv(expand_rows, aiv_count) if operator == "combine" else _ceildiv(b * k, aiv_count)
        # The receiver compacts all peer/expert blocks into B*K output slots.
        # Each (source rank, local expert) Window segment has B-token capacity.
        max_recv_per_rank = b * k
        max_recv_per_expert = b
        max_recv_per_aiv = _ceildiv(b * k, aiv_count) if operator == "combine" else b
        max_experts_per_aiv = _ceildiv(e, aiv_count)
        comm_blocks = 1
        comm_payload_bytes = 480
        comm_packet_bytes = 512
        comm_flag_bytes = 32
        source_bundle = "V2 LowLatency A5 device source bundle"
    else:
        # CANN V3 host calls its CANN V2 A5 tiling implementation.
        dtype_payload = dtype_x
        dp_bytes = dx_bytes
        assist_offset_bytes = _align_up(int(math.ceil(h * dp_bytes)), 32)
        aiv_count = int(hardware_aiv_core_num)
        if aiv_count <= 0:
            raise ValueError("Target A5 hardware must expose a positive AIV core count")
        aiv_source = "CANN Host PlatformAscendC::GetCoreNumAiv"
        host_tiling_status = "VERIFIED_FOR_DEFAULT_MTE_BRANCH"
        helper_gaps = [
            "SyncFunc<HardEvent> helper definition (callsite exists; helper body is outside supplied operator source bundle)",
            "Remote Window physical-link/visibility service model (not supplied by TileSim target hardware parameters)",
            "runtime route matrix and exact data-dependent poll iteration counts",
            "runtime dispatchBufferNum depends on epSendCount values and the kernel UB allocator state",
            "ExpertTokenNumsType=0/useCumSum branch is not certified; current DSL scope is the API default type 1",
            "CCL context buffer allocation is represented structurally because ccl_buffer_size is not part of the RC6 Case contract",
        ]
        expert_token_nums_type = int(case.get("expert_token_nums_type", 1))
        if operator == "dispatch":
            comm_alg = str(case.get("comm_alg", "")).lower()
            if comm_alg not in {"", "fullmesh_v1"}:
                raise ValueError(
                    f"CANN V3 Dispatch RC6 DSL only certifies default/fullmesh_v1 normal MTE; got comm_alg={comm_alg!r}"
                )
            if int(case.get("quant_mode", 0)) != 0:
                raise ValueError("CANN V3 Dispatch source DSL currently certifies QuantMode=UNQUANT only")
            if expert_token_nums_type != 1:
                raise ValueError("CANN V3 Dispatch source DSL currently certifies ExpertTokenNumsType=1 only")
            record_bytes = _dispatch_record_bytes("V3", 0, h, dx_bytes, dp_bytes)
            branch = "CANN V3 Host -> CANN V2 A5 MTE; fullmesh_v1/default; FullMesh=false; QuantMode=UNQUANT"
            buffer_num = 1  # unquantized TQueBind<..., 1> in the A5 device source
            recv_aiv_num = max(1, min(b, min(32, aiv_count // 2)))
            send_aiv_num = max(1, aiv_count - recv_aiv_num)
            early_token_num = b
            use_cumsum = 0
        else:
            comm_alg = str(case.get("comm_alg", "")).lower()
            if comm_alg != "":
                raise ValueError(
                    f"CANN V3 Combine RC6 DSL only certifies the default A5 MTE branch (comm_alg=''); got {comm_alg!r}"
                )
            comm_quant_mode = int(case.get("comm_quant_mode", 0))
            if comm_quant_mode != 0:
                raise ValueError("CANN V3 Combine source DSL currently certifies QuantMode=UNQUANT only")
            if _as_bool(case.get("has_add_rms_norm", False)):
                raise ValueError("CANN V3 Combine source DSL currently certifies HasAddRmsNorm=false only")
            record_bytes = 0
            branch = "CANN V3 Host -> CANN V2 A5 MTE; QuantMode=UNQUANT; HasAddRmsNorm=false"
            recv_aiv_num = max(1, min(b, min(32, aiv_count // 2)))
            send_aiv_num = max(1, aiv_count - recv_aiv_num)
            if b > recv_aiv_num:
                numerator = b * aiv_count * recv_aiv_num
                denominator = aiv_count * recv_aiv_num + send_aiv_num * send_aiv_num
                early_token_num = min(b, _ceildiv(numerator, denominator))
                early_token_num = min(b, _ceildiv(early_token_num, recv_aiv_num) * recv_aiv_num)
            else:
                early_token_num = b
            buffer_num, ub_buffer_report = _cann_v3_combine_buffer_num(
                batch=b,
                hidden=h,
                topk=k,
                dtype_bytes=dx_bytes,
                ub_size_bytes=int(hardware_ub_size_bytes),
                aiv_count=aiv_count,
                shared_expert_num=shared_expert_num,
            )
            use_cumsum = 0
            if not hardware_ub_size_bytes:
                helper_gaps.append("CANN V3 Combine Host BufferNum requires target UB size; fallback BufferNum=1 is not host-certified")
        if operator == "dispatch":
            max_send_per_aiv = _ceildiv(b * k, aiv_count)
            max_recv_per_aiv = b
        else:
            max_send_per_aiv = _ceildiv(expand_rows, send_aiv_num)
            max_recv_per_aiv = _ceildiv(b, recv_aiv_num)
        max_recv_per_rank = b * k
        max_recv_per_expert = b
        max_experts_per_aiv = _ceildiv(e, aiv_count)
        if operator == "combine":
            comm_blocks = max(1, math.ceil(math.ceil(h * dx_bytes) / 480))
            comm_payload_bytes = comm_blocks * 480
            comm_packet_bytes = comm_blocks * 512
            comm_flag_bytes = comm_blocks * 32
        else:
            comm_blocks = 1
            comm_payload_bytes = 480
            comm_packet_bytes = 512
            comm_flag_bytes = 32
        source_bundle = "CANN V3 Host/Tiling + CANN V2 A5 Kernel source bundle"

    payload_bytes = max(1, math.ceil(h * dp_bytes))
    expected_routes_per_peer_expert = max(1, _ceildiv(b * k, e))
    if family == "V2":
        # The low-latency A5 device source fixes unquantized Dispatch to a
        # single TQueBind slot and unquantized Combine to two queue buffers.
        buffer_num = 1 if operator == "dispatch" else 2
        expert_token_nums_type = int(case.get("expert_token_nums_type", 1))
        recv_aiv_num = 0
        send_aiv_num = aiv_count
        early_token_num = 0
        use_cumsum = 0
        comm_quant_mode = 0
        ub_buffer_report = {"host_buffer_num_certified": 0, "reason": "V2 low-latency Host tiling source absent"}
    elif operator == "dispatch":
        comm_quant_mode = 0
        expert_token_nums_type = 1
        ub_buffer_report = {"host_buffer_num_certified": 1, "reason": "unquantized A5 TQueBind<...,1>"}
    else:
        expert_token_nums_type = 1
        ub_buffer_report = locals().get("ub_buffer_report", {})

    dynamic_shape = {
        "P": p,
        "B": b,
        "H": h,
        "K": k,
        "E": e,
        "AIV_COUNT": aiv_count,
        "RC6_AIV_COUNT": n_rc6,
        "BK": b * k,
        "GLOBAL_BS": global_bs,
        "EXPAND_ROWS": expand_rows,
        "DX_BYTES": int(dx_bytes),
        "DP_BYTES": dp_bytes,
        "PAYLOAD_BYTES": payload_bytes,
        "PAYLOAD_ALIGN_BYTES": _align_up(payload_bytes, 32),
        "ASSIST_OFFSET_BYTES": int(assist_offset_bytes),
        "W_RECORD_BYTES": int(record_bytes),
        "PACKET_ELEMENTS": _align_up(int(record_bytes), 32) if record_bytes else 0,
        "WINDOW_SLOT_STRIDE_BYTES": (
            _align_up(int(record_bytes), 512) if record_bytes
            else _align_up(int(payload_bytes), 512)
        ),
        "WINDOW_SLOT_STRIDE_ELEMENTS": max(1, int(math.ceil(
            (_align_up(int(record_bytes), 512) if record_bytes else _align_up(int(payload_bytes), 512))
            / max(float(dp_bytes), 1.0)
        ))),
        "MAX_SEND_PER_AIV": max(1, int(max_send_per_aiv)),
        "MAX_RECV_PER_RANK": max(1, int(max_recv_per_rank)),
        "MAX_RECV_PER_EXPERT": max(1, int(max_recv_per_expert)),
        "MAX_RECV_PER_AIV": max(1, int(max_recv_per_aiv)),
        "MAX_EXPERTS_PER_AIV": max(1, int(max_experts_per_aiv)),
        "E_PER_RANK": max(1, int(e_per_rank)),
        "COMM_BLOCKS": max(1, int(comm_blocks)),
        "COMM_PAYLOAD_BYTES": max(1, int(comm_payload_bytes)),
        "COMM_PACKET_BYTES": max(1, int(comm_packet_bytes)),
        "COMM_FLAG_BYTES": max(1, int(comm_flag_bytes)),
        "QUANT_MODE": int(quant_mode),
        "DTYPE_X": dtype_x,
        "DTYPE_PAYLOAD": dtype_payload,
        "BUFFER_NUM": max(1, int(buffer_num)),
        "USE_CUMSUM": int(use_cumsum),
        "EXPERT_TOKEN_NUMS_TYPE": int(expert_token_nums_type),
        "MAX_STATUS_PER_AIV": max(1, int(max_experts_per_aiv)),
        "ACTIVE_AIV_COUNT": max(1, min(e, aiv_count)),
        "BATCH_SRC_INFO_CNT": 128 if (family == "V2" and operator == "combine") else 1,
        "RECV_AIV_NUM": int(recv_aiv_num),
        "SEND_AIV_NUM": int(send_aiv_num),
        "EARLY_TOKEN_NUM": int(early_token_num),
        "DISPATCH_BUFFER_NUM": 1,
        "CCL_BUFFER_SIZE": int(ccl_buffer_size),
        "EP_RANK_ID": int(ep_rank_id),
        "SHARED_EXPERT_NUM": int(shared_expert_num),
        "SHARED_EXPERT_RANK_NUM": int(shared_expert_rank_num),
        "COMM_QUANT_MODE": int(comm_quant_mode),
        "DYNAMIC_SCALES_ROWS": int(expand_rows if family == "V2" and quant_mode != 0 else 0),
    }


    if family == "V2" and operator == "dispatch":
        dsl = v2_low_latency_dispatch_a5
    elif family == "V2" and operator == "combine":
        dsl = v2_low_latency_combine_a5
    elif family == "V3" and operator == "dispatch":
        dsl = cann_v3_dispatch_a5_mte
    else:
        dsl = cann_v3_combine_a5_mte

    aiv_mismatch = aiv_count != n_rc6
    source_model = {
        "status": "SOURCE_DSL_READY_FOR_LOWERING",
        "operator": operator,
        "family": family,
        "branch": branch,
        "tiling_key": tiling_key,
        "host_tiling_status": host_tiling_status,
        "device_entry_status": "SOURCE_VERIFIED",
        "aiv_count": aiv_count,
        "device_aiv_capacity": int(hardware_aiv_core_num),
        "runtime_launch_aiv_verified": False,
        "aiv_count_source": aiv_source,
        "rc6_feature_aiv_N": n_rc6,
        "aiv_count_mismatch_vs_rc6_feature_contract": bool(aiv_mismatch),
        "route_distribution": "uniform_expected_from_RC6_case_contract; exact runtime route matrix unavailable",
        "per_rank_scope": "one representative local EP rank; P is peer count; RC6 predicts group-level latency",
        "window_record_bytes": int(record_bytes) if operator == "dispatch" else None,
        "window_slot_stride_bytes": int(dynamic_shape["WINDOW_SLOT_STRIDE_BYTES"]) if operator == "dispatch" else None,
        "window_receive_capacity_per_rank": int(max_recv_per_rank),
        "window_receive_capacity_per_peer_expert": int(max_recv_per_expert),
        "expected_routes_per_peer_expert": int(expected_routes_per_peer_expert),
        "global_batch": int(global_bs),
        "expand_rows_capacity": int(expand_rows),
        "expected_receive_partition": (
            "per-peer expert-block quotient/remainder over E status records; runtime counts are data-dependent"
            if operator == "dispatch" else
            "CANN Combine early/late token split across recv/send AIV groups; exact epSendCount controls send rows"
        ),
        "payload_bytes_per_route": payload_bytes,
        "cann_combine_blocks_480B": comm_blocks if family == "V3" and operator == "combine" else None,
        "cann_combine_payload_read_bytes": comm_payload_bytes if family == "V3" and operator == "combine" else None,
        "cann_combine_flag_bytes": comm_flag_bytes if family == "V3" and operator == "combine" else None,
        "cann_combine_packet_write_bytes": comm_packet_bytes if family == "V3" and operator == "combine" else None,
        "runtime_tiling_assumptions": {
            "buffer_num": int(dynamic_shape["BUFFER_NUM"]),
            "buffer_num_source": ub_buffer_report,
            "use_cumsum": bool(dynamic_shape["USE_CUMSUM"]),
            "use_cumsum_source": "ExpertTokenNumsType=1 default; cumsum branch not certified for type 0",
            "expert_token_nums_type": int(dynamic_shape["EXPERT_TOKEN_NUMS_TYPE"]),
            "expert_token_nums_type_source": "operator API default 1 unless explicitly overridden",
            "recv_aiv_num": int(dynamic_shape["RECV_AIV_NUM"]),
            "send_aiv_num": int(dynamic_shape["SEND_AIV_NUM"]),
            "early_token_num": int(dynamic_shape["EARLY_TOKEN_NUM"]),
            "ccl_buffer_size": int(dynamic_shape["CCL_BUFFER_SIZE"]),
            "ccl_buffer_size_status": "provided" if ccl_buffer_size > 0 else "not supplied; context allocation remains a structural assumption",
            "ep_rank_id": int(dynamic_shape["EP_RANK_ID"]),
            "ep_rank_id_status": "provided" if "ep_rank_id" in case else "representative rank 0 assumption",
        },
        "polling": {
            "minimum_checks_represented": 1,
            "actual_poll_count": "runtime_data_dependent_unknown",
            "remote_visibility_latency": "unmodeled",
        },
        "physical_link_bytes": None,
        "remote_window_cost": "unpriced_structural_event; no local-GM proxy charged",
        "source_helpers_not_expanded": helper_gaps,
        "source_bundle": SOURCE_BUNDLES[family],
        "source_evidence": SOURCE_EVIDENCE[(family, operator)],
        "rc6_feature_generation": "unchanged_original_40_physical_plus_8_communication_feature_port",
        "source_dsl_used_for_rc6_feature_generation": False,
        "source_dsl_used_for_rc6_latency": False,
        "native_dsl_feature_parity_certified": False,
    }
    if aiv_mismatch:
        source_model["warnings"] = [
            f"CANN Host Tiling resolves AIV_COUNT={aiv_count}, while frozen RC6 case metadata N={n_rc6}. "
            "The source DSL uses the Host-derived target count; RC6 features remain unchanged. "
            "This is a model-contract mismatch requiring runtime Tiling evidence before claiming feature equivalence."
        ]
    else:
        source_model["warnings"] = []
    if helper_gaps:
        source_model["status"] = "SOURCE_DSL_READY_WITH_EXPLICIT_UNPRICED_OR_MISSING_HELPERS"
    return {"dsl": dsl, "dynamic_shape": dynamic_shape, "source_model": source_model}
