# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from core.common.entity import MemLoc


# Caches that are capacity-constrained per core in v1.
_CONSTRAINED_MEM_LOCS: frozenset[MemLoc] = frozenset({
    MemLoc.L1, MemLoc.UB, MemLoc.L0A, MemLoc.L0B, MemLoc.L0C,
})


class CacheMode(str, Enum):
    """处理 `CacheMode` 的职责。"""

    OFF = "off"
    RECORD = "record"
    ENFORCE = "enforce"


@dataclass(frozen=True)
class CacheId:
    """处理 `CacheId` 的职责。"""

    mem_loc: MemLoc
    cv_group: int | None = None
    lane: int | None = None
    physical_core: int | None = None

    @classmethod
    def from_event_region(
        cls,
        mem_loc: MemLoc,
        cv_group: int | None,
        lane: int | None,
        physical_core: int | None,
    ) -> "CacheId":
        """处理 `from_event_region` 的职责。"""
        return cls(mem_loc=mem_loc, cv_group=cv_group, lane=lane, physical_core=physical_core)


@dataclass
class CacheEntry:
    """处理 `CacheEntry` 的职责。"""

    key: tuple
    cache_id: CacheId
    bytes: int
    produced_by_event: int | None = None
    consumers: set[str] = field(default_factory=set)
    # reserved -> live (committed) -> draining (release scheduled at release_time).
    state: str = "reserved"
    release_time: float | None = None


@dataclass
class CacheEffect:
    """处理 `CacheEffect` 的职责。"""

    dst_reserve: list[tuple[CacheId, tuple, int]] = field(default_factory=list)
    src_release: list[tuple[CacheId, tuple, int]] = field(default_factory=list)
    l0c_key: tuple | None = None


class CacheCapacityDeadlock(Exception):
    """处理 `CacheCapacityDeadlock` 的职责。"""

    def __init__(
        self,
        message: str,
        *,
        event_id: int | None,
        subtask_id: str | None,
        cache_id: CacheId,
        required: int,
        used: int,
        reserved: int,
        capacity: float,
        live_keys: list[tuple],
    ):
        """初始化实例。"""
        super().__init__(message)
        self.event_id = event_id
        self.subtask_id = subtask_id
        self.cache_id = cache_id
        self.required = required
        self.used = used
        self.reserved = reserved
        self.capacity = capacity
        self.live_keys = live_keys


class CacheTracker:
    """处理 `CacheTracker` 的职责。"""

    def __init__(self, capacities: dict[MemLoc, int] | None = None, *, mode: CacheMode = CacheMode.RECORD):
        """初始化实例。"""
        self.capacities: dict[MemLoc, int] = dict(capacities or {})
        self.mode = mode
        self.entries: dict[tuple, CacheEntry] = {}
        self.actions: list[dict[str, Any]] = []
        # Phase 2: remember every L0C tile we have ever seen (for accumulate checks).
        self.seen_l0c_keys: set[tuple] = set()
        # statistics
        self.peak_used_by_cache: dict[CacheId, int] = defaultdict(int)
        self.wait_time_by_cache: dict[CacheId, float] = defaultdict(float)
        self.capacity_by_cache: dict[CacheId, float] = {}
        self.overflow_count = 0
        self.reserve_count = 0
        self.commit_count = 0
        self.release_count = 0

    # ------------------------------------------------------------------ #
    # capacity
    # ------------------------------------------------------------------ #
    def capacity_for(self, cache_id: CacheId) -> float:
        """处理 `capacity_for` 的职责。"""
        if cache_id.mem_loc == MemLoc.GM:
            return float("inf")
        if cache_id.mem_loc == MemLoc.L2:
            # Shared cache: record-only in v1, treat as unbounded for enforce.
            return float("inf")
        if cache_id.mem_loc in self.capacities:
            cap = float(self.capacities[cache_id.mem_loc])
            self.capacity_by_cache.setdefault(cache_id, cap)
            return cap
        # Unknown cache: do not block.
        return float("inf")

    def _is_constrained(self, cache_id: CacheId) -> bool:
        """判断constrained相关内容。"""
        return cache_id.mem_loc in _CONSTRAINED_MEM_LOCS

    # ------------------------------------------------------------------ #
    # occupancy (time-aware)
    # ------------------------------------------------------------------ #
    def occupancy_at(self, cache_id: CacheId, at: float) -> int:
        """处理 `occupancy_at` 的职责。"""
        total = 0
        for entry in self.entries.values():
            if entry.cache_id != cache_id:
                continue
            if entry.release_time is not None and entry.release_time <= at:
                continue
            total += entry.bytes
        return total

    def can_reserve(self, cache_id: CacheId, size: int, at: float) -> bool:
        """处理 `can_reserve` 的职责。"""
        if not self._is_constrained(cache_id):
            return True
        capacity = self.capacity_for(cache_id)
        if capacity == float("inf"):
            return True
        return self.occupancy_at(cache_id, at) + size <= capacity + 1e-9

    def is_live(self, key: tuple) -> bool:
        """判断live相关内容。"""
        entry = self.entries.get(key)
        return entry is not None and entry.release_time is None

    def live_footprint(self, cache_id: CacheId) -> int:
        """处理 `live_footprint` 的职责。"""
        return sum(
            entry.bytes for entry in self.entries.values()
            if entry.cache_id == cache_id and entry.release_time is None
        )

    def next_release_time(self, cache_id: CacheId, after: float) -> float | None:
        """处理 `next_release_time` 的职责。"""
        candidate: float | None = None
        for entry in self.entries.values():
            if entry.cache_id != cache_id:
                continue
            rt = entry.release_time
            if rt is None or rt <= after:
                continue
            if candidate is None or rt < candidate:
                candidate = rt
        return candidate

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    def reserve(self, key: tuple, cache_id: CacheId, size: int, event_id: int | None, at: float) -> None:
        """处理 `reserve` 的职责。"""
        if not self._is_constrained(cache_id):
            return
        self.entries[key] = CacheEntry(
            key=key,
            cache_id=cache_id,
            bytes=size,
            produced_by_event=event_id,
            state="reserved",
        )
        self.reserve_count += 1
        self._update_peak(cache_id, at)
        self._log("reserve", cache_id, key, size, at, event_id)

    def commit(self, key: tuple, at: float) -> None:
        """处理 `commit` 的职责。"""
        entry = self.entries.get(key)
        if entry is None:
            return
        entry.state = "live"
        self.commit_count += 1
        self._log("commit", entry.cache_id, key, entry.bytes, at, entry.produced_by_event)

    def release(self, key: tuple, at: float, event_id: int | None = None) -> None:
        """处理 `release` 的职责。"""
        entry = self.entries.get(key)
        if entry is None:
            return
        entry.state = "draining"
        entry.release_time = at
        self.release_count += 1
        self._log("release", entry.cache_id, key, entry.bytes, at, event_id)

    def record_wait(self, cache_id: CacheId, waited: float) -> None:
        """记录wait相关内容。"""
        if waited > 0:
            self.wait_time_by_cache[cache_id] += waited

    def record_overflow(self) -> None:
        """记录overflow相关内容。"""
        self.overflow_count += 1

    # ------------------------------------------------------------------ #
    # internal helpers
    # ------------------------------------------------------------------ #
    def _update_peak(self, cache_id: CacheId, at: float) -> None:
        """更新peak相关内容。"""
        used_now = self.occupancy_at(cache_id, at)
        if used_now > self.peak_used_by_cache.get(cache_id, 0):
            self.peak_used_by_cache[cache_id] = used_now

    def _log(self, action: str, cache_id: CacheId, key: tuple, size: int, at: float, event_id: int | None) -> None:
        """处理 `_log` 的职责。"""
        self.actions.append({
            "time": at,
            "action": action,
            "cache_id": self._cache_id_str(cache_id),
            "mem_loc": cache_id.mem_loc.value,
            "bytes": size,
            "used": self.occupancy_at(cache_id, at),
            "capacity": self.capacity_for(cache_id),
            "event_id": event_id,
            "key": list(key),
        })

    @staticmethod
    def _cache_id_str(cache_id: CacheId) -> str:
        """处理 `_cache_id_str` 的职责。"""
        parts = [cache_id.mem_loc.value]
        if cache_id.cv_group is not None:
            parts.append(f"cv{cache_id.cv_group}")
        if cache_id.lane is not None:
            parts.append(f"lane{cache_id.lane}")
        if cache_id.physical_core is not None:
            parts.append(f"core{cache_id.physical_core}")
        return ":".join(parts)

    # ------------------------------------------------------------------ #
    # output
    # ------------------------------------------------------------------ #
    def summary(self) -> dict[str, Any]:
        """处理 `summary` 的职责。"""
        peak: dict[str, int] = {}
        for cache_id, value in self.peak_used_by_cache.items():
            if value > 0:
                peak[self._cache_id_str(cache_id)] = value
        capacity: dict[str, float] = {
            self._cache_id_str(cache_id): cap for cache_id, cap in self.capacity_by_cache.items()
        }
        wait: dict[str, float] = {
            self._cache_id_str(cache_id): value for cache_id, value in self.wait_time_by_cache.items() if value > 0
        }
        return {
            "mode": self.mode.value,
            "peak_used_by_cache": peak,
            "capacity_by_cache": capacity,
            "wait_time_by_cache": wait,
            "overflow_count": self.overflow_count,
            "reserve_count": self.reserve_count,
            "commit_count": self.commit_count,
            "release_count": self.release_count,
        }

    def timeline(self) -> list[dict[str, Any]]:
        """处理 `timeline` 的职责。"""
        return list(self.actions)


__all__ = [
    "CacheCapacityDeadlock",
    "CacheEffect",
    "CacheEntry",
    "CacheId",
    "CacheMode",
    "CacheTracker",
    "cache_capacities_from_arc",
]


def cache_capacities_from_arc(arc_config: Any) -> dict[MemLoc, int]:
    """处理 `cache_capacities_from_arc` 的职责。"""
    capacities: dict[MemLoc, int] = {}
    for mem_loc in _CONSTRAINED_MEM_LOCS:
        try:
            _mem_type, size = arc_config.lookup_cache_size(mem_loc)
        except KeyError:
            continue
        capacities[mem_loc] = int(size)
    return capacities
