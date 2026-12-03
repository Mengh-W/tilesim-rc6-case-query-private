"""Collect small-packet evidence during event evaluation."""
from collections import defaultdict

from core.backend.evaluation.event_builder import STATE_SYNC_OPCODES
from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode

LIMIT = 1024
UNKNOWN_ANCESTOR = 1
FENCES = STATE_SYNC_OPCODES | {TileOpCode.BARRIER, TileOpCode.SYNC_ALL,
                               TileOpCode.SET_FLAG, TileOpCode.WAIT_FLAG}


def _region(region):
    return {
        "storage": region.storage_key, "memory": region.mem_loc.value,
        "offsets": list(region.offsets), "sizes": list(region.sizes),
    }


def _overlap(evaluator, a, b):
    if a.mem_loc != b.mem_loc:
        return False
    # Foreign GM pointer SSA names are not proof of distinct allocations.
    if a.storage_key != b.storage_key:
        if a.mem_loc == MemLoc.GM:
            return True
        return False
    return evaluator._may_overlap_same_storage(a, b)


def record(evaluator, event, timing):
    state = getattr(evaluator, "_small_packet_state", None)
    if state is None:
        state = evaluator._small_packet_state = {
            "records": [], "ancestry": {}, "by_id": {}, "groups": [],
            "epochs": defaultdict(int), "dropped": 0, "events_examined": 0,
        }
    state["events_examined"] += 1
    if state["events_examined"] > 100000 or len(state["records"]) >= LIMIT:
        reports = (event.attrs.get("_costmodel") or {}).get("small_packet_transfers", [])
        state["dropped"] += any(r.get("is_small_packet") for r in reports)
        return
    # Scheduling on the same engine alone is not a data dependence.
    # Bit zero marks an unresolved dependency. The remaining bits represent
    # only retained small-packet events, independent of the event ID range.
    ancestry = state["ancestry"]
    ancestors = 0
    for pred in event.predecessors:
        if pred.kind.value in {"resource", "issue"}:
            continue
        ancestors |= ancestry.get(pred.event_id, UNKNOWN_ANCESTOR)
    ancestry[event.id] = ancestors
    if event.op_code in FENCES:
        state["epochs"][event.subtask_id] += 1
    reports = (event.attrs.get("_costmodel") or {}).get("small_packet_transfers", [])
    reports = [dict(r) for r in reports if r.get("is_small_packet")]
    if not reports:
        return
    row = {
        "event_id": event.id, "subtask_id": event.subtask_id,
        "source": event.attrs.get("source"),
        "transfers": reports, "reads": [_region(r) for r in event.reads],
        "writes": [_region(r) for r in event.writes],
        "is_copy": event.op_code == TileOpCode.COPY,
    }
    state["records"].append(row)
    event_bit = 1 << len(state["records"])
    ancestry[event.id] |= event_bit
    state["by_id"][event.id] = row
    if not row["is_copy"] or not event.writes or not event.reads or ancestors & UNKNOWN_ANCESTOR:
        return
    # One group is a runtime opportunity, not an unconditional MIR rewrite.
    bucket = (event.subtask_id, str(event.resource),
              state["epochs"][event.subtask_id],
              tuple((r["src_mem"], r["dst_mem"]) for r in reports))
    for group in state["groups"]:
        if group["bucket"] != bucket or len(group["events"]) >= 16:
            continue
        safe = True
        if ancestors & group["members"]:
            continue
        for earlier in group["events"]:
            if any(_overlap(evaluator, a, b)
                   for left, right in ((earlier.writes, event.writes),
                                       (earlier.writes, event.reads),
                                       (earlier.reads, event.writes))
                   for a in left for b in right):
                safe = False
                break
        if safe:
            group["events"].append(event)
            group["members"] |= event_bit
            return
    state["groups"].append({"bucket": bucket, "events": [event], "members": event_bit})


def build_report(evaluator):
    state = getattr(evaluator, "_small_packet_state", None)
    if not state:
        return {"threshold": 0.9, "records": [], "batch_candidates": []}
    groups = []
    for group in state["groups"]:
        if len(group["events"]) < 2:
            continue
        ids = [e.id for e in group["events"]]
        groups.append({
            "event_ids": ids,
            "sources": [state["by_id"][i]["source"] for i in ids],
            "write_regions_disjoint": True,
            "read_overlap_allowed": True,
            "no_data_or_sync_dependency": True,
            "strategy": "先检查两端物理连续性；连续时合并COPY。读取重叠时可只加载一次并复用；"
                        "布局分散时需显式打包/拆包并计入空间和搬运成本。",
            "status": "opportunity_requires_layout_and_buffer_validation",
        })
    return {
        "status": "partial" if state["dropped"] or state["events_examined"] > 100000 else "completed",
        "threshold": 0.9, "reference": "same path/cores/instruction/cache, contiguous 1 MiB by default",
        "records": state["records"], "batch_candidates": groups,
        "truncated_events": state["dropped"],
        "dependency_budget_exceeded": state["events_examined"] > 100000,
        "dependency_scope": "same subtask and synchronization epoch; engine/issue serialization excluded",
        "execution": "full" if not evaluator.fast_mode else "sampled_fast_mode",
    }


