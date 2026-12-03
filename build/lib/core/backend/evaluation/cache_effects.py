"""提供当前模块的相关实现。"""

from __future__ import annotations

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.backend.evaluation.cache_tracker import CacheCapacityDeadlock, CacheEffect, CacheId, CacheMode
from core.frontend.ir.mir.effects import TensorRegion
from core.frontend.ir.mir.event_view import Event


def cache_effect_from_event(evaluator, event: Event) -> CacheEffect:
    """处理 `cache_effect_from_event` 的职责。"""
    effect = CacheEffect()
    if event.op_code not in {TileOpCode.COPY, TileOpCode.DATA_COPY, TileOpCode.DATA_COPY_PAD,
                             TileOpCode.FIXPIPE, TileOpCode.LOAD_DATA}:
        return effect
    reads = event.attrs.get("_input_regions") or event.reads
    writes = event.attrs.get("_output_regions") or event.writes
    if not reads or not writes:
        return effect
    src, dst = reads[0], writes[0]
    if dst.mem_loc == src.mem_loc and is_inplace_copy(src, dst):
        return effect
    cv_group = event.attrs.get("cv_group")
    lane = event.attrs.get("aiv_lane")
    physical_core = event.attrs.get("physical_core")
    effect.dst_reserve.append((
        CacheId.from_event_region(dst.mem_loc, cv_group, lane, physical_core),
        cache_key(dst),
        region_bytes(dst),
    ))
    effect.src_release.append((
        CacheId.from_event_region(src.mem_loc, cv_group, lane, physical_core),
        cache_key(src),
        region_bytes(src),
    ))
    return effect


def cache_effect_from_vec(evaluator, event: Event) -> CacheEffect:
    """处理 `cache_effect_from_vec` 的职责。"""
    effect = CacheEffect()
    outputs = event.attrs.get("_output_regions") or event.writes
    if not outputs:
        return effect
    inputs = event.attrs.get("_input_regions") or event.reads
    cv_group = event.attrs.get("cv_group")
    lane = event.attrs.get("aiv_lane")
    physical_core = event.attrs.get("physical_core")
    input_keys = {inp.storage_key for inp in inputs}
    for out in outputs:
        if out.mem_loc != MemLoc.UB or out.storage_key in input_keys:
            continue
        size = region_bytes(out)
        if size <= 0:
            continue
        cid = CacheId.from_event_region(MemLoc.UB, cv_group, lane, physical_core)
        effect.dst_reserve.append((cid, cache_key(out), size))
    return effect


def cache_effect_from_mmad(evaluator, event: Event) -> CacheEffect:
    """处理 `cache_effect_from_mmad` 的职责。"""
    effect = CacheEffect()
    tracker = evaluator._cache_tracker
    if tracker is None:
        return effect
    inputs = event.attrs.get("_input_regions") or event.reads
    outputs = event.attrs.get("_output_regions") or event.writes
    if not outputs or outputs[0].mem_loc != MemLoc.L0C:
        return effect
    l0c_out = outputs[0]
    cv_group = event.attrs.get("cv_group")
    lane = event.attrs.get("aiv_lane")
    physical_core = event.attrs.get("physical_core")
    l0c_cid = CacheId.from_event_region(MemLoc.L0C, cv_group, lane, physical_core)
    l0c_key = cache_key(l0c_out)
    effect.l0c_key = l0c_key
    l0c_bytes = region_bytes(l0c_out)
    live = tracker.is_live(l0c_key)
    seen = l0c_key in tracker.seen_l0c_keys
    accumulate = bool(event.attrs.get("accumulate", False))
    if not live:
        if seen and accumulate:
            tracker.record_overflow()
            if evaluator.cache_mode == CacheMode.ENFORCE:
                raise CacheCapacityDeadlock(
                    f"MMAD accumulates into a released L0C tile at event {event.id} "
                    f"(subtask {event.subtask_id}): l0c_key={l0c_key}",
                    event_id=event.id,
                    subtask_id=event.subtask_id,
                    cache_id=l0c_cid,
                    required=l0c_bytes,
                    used=tracker.occupancy_at(l0c_cid, 0.0),
                    reserved=0,
                    capacity=tracker.capacity_for(l0c_cid),
                    live_keys=[l0c_key],
                )
        effect.dst_reserve.append((l0c_cid, l0c_key, l0c_bytes))
    for inp in inputs:
        if inp.mem_loc in (MemLoc.L0A, MemLoc.L0B, MemLoc.L1):
            cid = CacheId.from_event_region(inp.mem_loc, cv_group, lane, physical_core)
            effect.src_release.append((cid, cache_key(inp), region_bytes(inp)))
    return effect


def cache_key(region: TensorRegion) -> tuple:
    """处理 `cache_key` 的职责。"""
    return (region.mem_loc.value, region.storage_key, tuple(region.offsets), tuple(region.sizes))


def is_inplace_copy(src: TensorRegion, dst: TensorRegion) -> bool:
    """判断inplace copy相关内容。"""
    return (
        src.storage_key == dst.storage_key
        and tuple(src.offsets) == tuple(dst.offsets)
        and tuple(src.sizes) == tuple(dst.sizes)
    )


def region_bytes(region: TensorRegion) -> int:
    """处理 `region_bytes` 的职责。"""
    element_bytes = dtype_bytes(region.dtype)
    if element_bytes <= 0:
        return 0
    total = 1
    for dim in region.sizes:
        if not isinstance(dim, int) or dim <= 0:
            return 0
        total *= dim
    return total * element_bytes


def dtype_bytes(dtype) -> int:
    """处理 `dtype_bytes` 的职责。"""
    if isinstance(dtype, DType):
        return int(dtype.size)
    try:
        return int(DType.from_str(str(dtype).upper()).size)
    except Exception:
        return 0
