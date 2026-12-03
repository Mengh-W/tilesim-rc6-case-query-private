# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""FlashAttentionAscendC task-level pipe-sync invariants (c2 case).

Covers the phase-2/3 pipe refactors:
- consumer never starts before the producer's workspace writes complete
  (bmm2_read_workspace_2 vs vec1_write_workspace_2; vec2_read_workspace_3 vs
  bmm2_write_workspace_3);
- no over-sync: bmm2_pv(kb=last) does NOT wait for vec1_last's softmaxMax
  writeback (push-boundary ready marker);
- chunk-local SSA correctness: vec2_write_output starts only after the SAME
  chunk's cast (not a previous chunk's);
- vec2_read_workspace_3 count/bytes stable.

This is the canonical pytest regression for these invariants.
"""
from __future__ import annotations

import warnings
from collections import defaultdict

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.eng.flash_attention.a2a3_ascend_c import EngFlashAttentionAscendC

ARC = BuiltinHardwareTarget(ArchName.N910B3)
B, N, S1, S2, D = 1, 8, 1024, 2048, 128
KV_TILE, BLOCK_M = 1024, 128
Q_TILES, KV_TILES = S1 // BLOCK_M, S2 // KV_TILE
VEC2_S1_BLOCK = min(1024 // D * 8, BLOCK_M)


@pytest.fixture(scope="module")
def c2_trace():
    oi = OperatorInput(
        target=BuiltinHardwareTarget(ARC.arch, aic_core_num=20, aiv_core_num=40),
        input_dict={"b": B, "n": N, "s1": S1, "s2": S2, "d": D, "dtype": "fp16",
                    "kv_tile": KV_TILE, "pipe_cap": 2},
        param=OperatorExtraParam())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = EngFlashAttentionAscendC(oi).run()
    by_subtask = defaultdict(list)
    for e in res.trace:
        by_subtask[e["subtask_id"]].append(e)
    return res, by_subtask


def _has_path(event, path):
    return path in (event.get("data_transfer") or {})


def _workspace_copies(cells, workspace, path):
    return [
        e for e in cells
        if e["op"] in {"data_copy", "data_copy_pad", "fixpipe"} and e.get("workspace") == workspace and _has_path(e, path)
    ]


def _label(event):
    if event["op"] in {"data_copy", "data_copy_pad", "fixpipe"} and event.get("workspace") == "fa_vec2" and _has_path(event, "GM_2_UB"):
        return "vec2_read_state_workspace"
    if event["op"] in {"data_copy", "data_copy_pad", "fixpipe"} and event.get("workspace") == "fa_mm2" and _has_path(event, "GM_2_UB"):
        return "vec2_read_workspace_3"
    if event["op"] in {"data_copy", "data_copy_pad", "fixpipe"} and event.get("workspace") is None and _has_path(event, "UB_2_GM"):
        return "vec2_write_output"
    return event["op"]


def test_bmm2_read_after_full_vec1_write(c2_trace):
    _, by_subtask = c2_trace
    for b in range(B):
        for n in range(N):
            for qb in range(Q_TILES):
                for kb in range(KV_TILES):
                    vtask = "vec1_first" if kb == 0 else "vec1_last"
                    writes = _workspace_copies(by_subtask[f"{vtask}({b}, {n}, {qb})"], "fa_mm1_stage1", "UB_2_GM")
                    reads = _workspace_copies(by_subtask[f"bmm2_pv({b}, {n}, {qb}, {kb})"], "fa_mm1_stage1", "GM_2_L1")
                    assert writes and reads
                    assert min(e["start"] for e in reads) >= max(e["end"] for e in writes) - 1e-9


def test_vec2_read_after_full_bmm2_write(c2_trace):
    _, by_subtask = c2_trace
    for b in range(B):
        for n in range(N):
            for qb in range(Q_TILES):
                for kb in range(KV_TILES):
                    vtask = "vec2_first" if kb == 0 else "vec2_last"
                    writes = _workspace_copies(by_subtask[f"bmm2_pv({b}, {n}, {qb}, {kb})"], "fa_mm2", "L0C_2_GM")
                    reads = _workspace_copies(by_subtask[f"{vtask}({b}, {n}, {qb})"], "fa_mm2", "GM_2_UB")
                    assert writes and reads
                    assert min(e["start"] for e in reads) >= max(e["end"] for e in writes) - 1e-9


def test_bmm2_last_not_blocked_by_softmax_max_writeback(c2_trace):
    """push-boundary marker: bmm2 must chain to the last vec1_write_workspace_2,
    not to vec1_last's trailing softmaxMax writeback."""
    _, by_subtask = c2_trace
    for b in range(B):
        for n in range(N):
            for qb in range(Q_TILES):
                v1 = by_subtask[f"vec1_last({b}, {n}, {qb})"]
                m2 = sorted(by_subtask[f"bmm2_pv({b}, {n}, {qb}, {KV_TILES - 1})"], key=lambda e: e["event_id"])
                smm_end = max((e["end"] for e in v1 if e["op"] in {"data_copy", "data_copy_pad", "fixpipe"} and e.get("workspace") is None), default=None)
                ws2_end = max(e["end"] for e in _workspace_copies(v1, "fa_mm1_stage1", "UB_2_GM"))
                first_read = next(e for e in _workspace_copies(m2, "fa_mm1_stage1", "GM_2_L1"))
                # still correct: not earlier than all ws2 writes
                assert first_read["start"] >= ws2_end - 1e-9
                # but not over-synced to the softmaxMax writeback
                if smm_end is not None and smm_end > ws2_end + 1e-9:
                    assert first_read["start"] < smm_end - 1e-9


def _chunks(evs):
    evs = sorted(evs, key=lambda e: e["event_id"])
    chunks, cur = [], []
    for e in evs:
        if _label(e) == "vec2_read_state_workspace" and cur:
            chunks.append(cur)
            cur = []
        cur.append(e)
    if cur:
        chunks.append(cur)
    return chunks


def test_vec2_write_output_after_same_chunk_cast(c2_trace):
    _, by_subtask = c2_trace
    n_chunks = 0
    for sid, evs in by_subtask.items():
        if not sid.startswith("vec2_last"):
            continue
        for ch in _chunks(evs):
            roles = [_label(e) for e in ch]
            assert roles[:7] == [
                "vec2_read_state_workspace",
                "vec2_read_workspace_3",
                "mul",
                "add",
                "div",
                "cast",
                "vec2_write_output",
            ]
            n_chunks += 1
            cast_end = max(e["end"] for e in ch if e["op"] == "cast")
            wr = next(e for e in ch if _label(e) == "vec2_write_output")
            assert wr["start"] >= cast_end - 1e-9
    assert n_chunks == B * N * Q_TILES * (BLOCK_M // VEC2_S1_BLOCK)


def test_vec2_read_workspace_3_count_and_bytes_stable(c2_trace):
    res, _ = c2_trace
    reads = [
        e for e in res.trace
        if e["op"] in {"data_copy", "data_copy_pad", "fixpipe"} and e.get("workspace") == "fa_mm2" and _has_path(e, "GM_2_UB")
    ]
    total = sum(sum((e.get("data_transfer") or {}).values()) for e in reads)
    assert len(reads) == B * N * Q_TILES * KV_TILES * (BLOCK_M // VEC2_S1_BLOCK)
    assert total == B * N * Q_TILES * KV_TILES * BLOCK_M * D * 4  # fp32


def test_vec2_first_read_has_channel_sync_predecessor(c2_trace):
    _, by_subtask = c2_trace
    for sid, evs in by_subtask.items():
        if not sid.startswith("vec2_"):
            continue
        first = min(evs, key=lambda e: e["event_id"])
        if _label(first) != "vec2_read_state_workspace":
            continue
        assert any(p["kind"] == "sync" and "bmm2_pv" in p["reason"] for p in first["predecessors"])
