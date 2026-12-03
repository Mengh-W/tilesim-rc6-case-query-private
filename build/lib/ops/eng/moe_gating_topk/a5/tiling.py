# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Replay the reachable MoeGatingTopK host tiling for A5/Arch35."""

from __future__ import annotations

from dataclasses import dataclass


TILING_KEY_TOPK = 10000
TILING_KEY_I32_I64 = 10001
TILING_KEY_I32_I32 = 10002
TILING_KEY_I64_I64 = 10003
TILING_KEY_I64_I32 = 10004

MAX_EXPERT_COUNT = 2048
MAX_HASH_K = 64
VL_FP32 = 64
MRGSORT_SIZE = 4
WORKSPACE_BYTES = 16 * 1024 * 1024

_SUPPORTED_DTYPES = {"FP16", "BF16", "FP32"}
_HASH_KEYS = {
    ("INT32", "INT64"): TILING_KEY_I32_I64,
    ("INT32", "INT32"): TILING_KEY_I32_I32,
    ("INT64", "INT64"): TILING_KEY_I64_I64,
    ("INT64", "INT32"): TILING_KEY_I64_I32,
}


def _ceil_div(value: int, divisor: int) -> int:
    if divisor <= 0:
        raise ValueError(f"divisor must be positive, got {divisor}")
    return (value + divisor - 1) // divisor


def _align_up(value: int, alignment: int) -> int:
    return _ceil_div(value, alignment) * alignment


@dataclass(frozen=True)
class MoeGatingTopKA5Tiling:
    rowCount: int
    expertCount: int
    k: int
    kGroup: int
    groupCount: int
    perGroupExpertCount: int
    perGroupExpertCountAlign: int
    groupSelectMode: int
    renorm: int
    normType: int
    outFlag: int
    routedScalingFactor: float
    eps: float
    addBias: int
    hashFlag: int
    inputDtype: str
    inputIdsDtype: str
    tid2eidDtype: str
    tiling_key: int
    needCoreNum: int
    perCoreRowCount: int
    lastCoreRowCount: int
    vmsCount: int
    workspaceBytes: int = WORKSPACE_BYTES

    @property
    def needNorm(self) -> int:
        return int(not (self.normType == 0 and self.renorm == 0))

    @property
    def mergeRemainder(self) -> int:
        remainder = self.kGroup % MRGSORT_SIZE
        return remainder or MRGSORT_SIZE

    @property
    def primary_branch(self) -> str:
        size = "SMALL" if self.k <= VL_FP32 else "LARGE"
        if self.hashFlag:
            return f"HASH_{'I32' if self.inputIdsDtype == 'INT32' else 'I64'}_" \
                f"{'I32' if self.tid2eidDtype == 'INT32' else 'I64'}"
        if self.groupCount == 1:
            return f"TOPK_{size}"
        merge = "MULTI" if self.kGroup > MRGSORT_SIZE else "SINGLE"
        return f"GROUP_{merge}_{size}"

    @property
    def norm_branch(self) -> str:
        if self.normType == 0:
            return "SOFTMAX_RENORM" if self.renorm else "SOFTMAX_RAW"
        return "SIGMOID_RENORM" if self.normType == 1 else "SOFTPLUS_RENORM"

    @property
    def alignment_branch(self) -> str:
        if self.groupCount == 1:
            return "EA" if self.expertCount % 32 == 0 else "EP"
        if self.perGroupExpertCountAlign == 32:
            return "SORT32"
        return (
            "SORT_GENERAL_A"
            if self.perGroupExpertCount == self.perGroupExpertCountAlign
            else "SORT_GENERAL_P"
        )

    @property
    def branch_id(self) -> str:
        bias = "BIAS" if self.addBias else "NOBIAS"
        out = "OUT" if self.outFlag else "NOOUT"
        return "_".join(
            (
                self.primary_branch,
                self.inputDtype,
                self.norm_branch,
                bias,
                out,
                self.alignment_branch,
            )
        )


def replay_moe_gating_topk_a5_tiling(
    *,
    row_count: int,
    expert_count: int,
    k: int,
    k_group: int = 1,
    group_count: int = 1,
    group_select_mode: int = 0,
    renorm: int = 0,
    norm_type: int = 0,
    out_flag: bool = False,
    routed_scaling_factor: float = 1.0,
    eps: float = 1e-20,
    add_bias: bool = False,
    input_dtype: str = "FP16",
    input_ids_dtype: str | None = None,
    tid2eid_dtype: str | None = None,
    total_core_num: int = 56,
) -> MoeGatingTopKA5Tiling:
    """Replay validation, path normalization, launch split, and tiling key."""

    input_dtype = input_dtype.upper()
    if input_dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"MoeGatingTopK A5 input dtype is unsupported: {input_dtype}")
    if row_count <= 0:
        raise ValueError(f"row_count must be positive, got {row_count}")
    if not 1 <= expert_count <= MAX_EXPERT_COUNT:
        raise ValueError(f"expert_count must be in [1, {MAX_EXPERT_COUNT}]")
    if not 1 <= k <= expert_count:
        raise ValueError("k must be positive and no greater than expert_count")
    if k_group <= 0:
        raise ValueError("k_group must be greater than 0")
    if group_count <= 0:
        raise ValueError("group_count must be greater than 0")
    if expert_count % group_count:
        raise ValueError("expert_count must be divisible by group_count")
    if k_group > group_count:
        raise ValueError("k_group must be no greater than group_count")
    if group_count == expert_count and k_group < k:
        raise ValueError("k_group * group_expert_count must be no less than k")
    if group_select_mode not in (0, 1):
        raise ValueError("group_select_mode must be 0 or 1")
    if renorm not in (0, 1):
        raise ValueError("renorm must be 0 or 1")
    if norm_type not in (0, 1, 2):
        raise ValueError("norm_type must be 0, 1, or 2")
    if total_core_num <= 0:
        raise ValueError("AIV core capacity must be positive")

    has_input_ids = input_ids_dtype is not None
    has_tid2eid = tid2eid_dtype is not None
    hash_flag = has_input_ids and has_tid2eid
    simplified = k_group == group_count or group_count == expert_count
    if hash_flag and not simplified:
        raise ValueError("hash mode only supports the simplified path")
    if simplified:
        k_group = 1
        group_count = 1

    per_group = expert_count // group_count
    per_group_align = _align_up(per_group, 32)
    if group_count * per_group_align > MAX_EXPERT_COUNT:
        raise ValueError("group_count * aligned group experts must be <= 2048")
    if k_group * per_group < k:
        raise ValueError("k_group * group experts must be no less than k")
    if group_select_mode == 1 and per_group < 2:
        raise ValueError("sum group selection requires at least two experts per group")

    input_ids_dtype_value = (input_ids_dtype or "INT32").upper()
    tid2eid_dtype_value = (tid2eid_dtype or "INT32").upper()
    if hash_flag:
        pair = (input_ids_dtype_value, tid2eid_dtype_value)
        if pair not in _HASH_KEYS:
            raise ValueError("hash input dtypes must each be INT32 or INT64")
        if k > MAX_HASH_K:
            raise ValueError("hash mode requires k <= 64")
        tiling_key = _HASH_KEYS[pair]
    else:
        tiling_key = TILING_KEY_TOPK

    per_core_rows = _ceil_div(row_count, total_core_num)
    need_core_num = _ceil_div(row_count, per_core_rows)
    last_core_rows = row_count % per_core_rows or per_core_rows
    vms_count = 0
    if k_group > MRGSORT_SIZE:
        merge_width = MRGSORT_SIZE
        while merge_width < k_group:
            merge_width *= MRGSORT_SIZE
            vms_count += 1

    return MoeGatingTopKA5Tiling(
        rowCount=row_count,
        expertCount=expert_count,
        k=k,
        kGroup=k_group,
        groupCount=group_count,
        perGroupExpertCount=per_group,
        perGroupExpertCountAlign=per_group_align,
        groupSelectMode=group_select_mode,
        renorm=renorm,
        normType=norm_type,
        outFlag=int(bool(out_flag)),
        routedScalingFactor=float(routed_scaling_factor),
        eps=float(eps),
        addBias=int(bool(add_bias)),
        hashFlag=int(hash_flag),
        inputDtype=input_dtype,
        inputIdsDtype=input_ids_dtype_value,
        tid2eidDtype=tid2eid_dtype_value,
        tiling_key=tiling_key,
        needCoreNum=need_core_num,
        perCoreRowCount=per_core_rows,
        lastCoreRowCount=last_core_rows,
        vmsCount=vms_count,
    )
