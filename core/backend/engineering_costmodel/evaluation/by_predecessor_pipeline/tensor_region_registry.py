# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.backend.backend_entity.backend_entity import TensorEntity
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.scheduled_op import ScheduledOp


class DimIntervalIndex:
    """Per-dimension sorted interval index for fast overlap queries.

    Producer slices are non-overlapping by construction (each SubTask covers a
    unique index range).  After all inserts, call ``finalize()`` once to sort.
    """

    def __init__(self):
        self._intervals: list[tuple[int, int, ScheduledOp]] = []
        self._sorted: bool = False

    def insert(self, start: int, end: int, sop: ScheduledOp):
        self._intervals.append((start, end, sop))
        self._sorted = False

    def finalize(self):
        self._intervals.sort(key=lambda x: x[0])
        self._sorted = True

    def query(self, q_start: int, q_end: int) -> list[ScheduledOp]:
        """Return all stored intervals that overlap [q_start, q_end)."""
        if not self._sorted:
            self.finalize()

        result: list[ScheduledOp] = []
        # Binary search: find first interval whose end > q_start
        lo, hi = 0, len(self._intervals)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._intervals[mid][1] <= q_start:
                lo = mid + 1
            else:
                hi = mid

        # Sequential scan until start >= q_end
        for i in range(lo, len(self._intervals)):
            s, e, sop = self._intervals[i]
            if s >= q_end:
                break
            result.append(sop)

        return result


def _make_key(tensor: TensorEntity) -> tuple[str, tuple]:
    name = tensor.raw_name or tensor.name
    return (name, tuple(tensor.offset))


class TensorRegionRegistry:
    """Three-layer tensor region lookup (per design doc Section 4).

    * Layer 1: Hash exact match  (raw_name, tuple(offset)) -> ScheduledOp   O(1)
    * Layer 2: DimIntervalIndex  per-dimension sorted intervals + binary search
    * Layer 3: TensorEntity.overlaps_with() geometric check on Layer-2 candidates
    """

    def __init__(self):
        # Layer 1 exact-match indices
        self._exact_producers: dict[tuple, ScheduledOp] = {}
        self._exact_consumers: dict[tuple, ScheduledOp] = {}

        # Layer 2 interval indices: (raw_name, dim_index) -> DimIntervalIndex
        self._interval_producers: dict[tuple, DimIntervalIndex] = {}
        self._interval_consumers: dict[tuple, DimIntervalIndex] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_producer(self, tensor: TensorEntity, sop: ScheduledOp):
        key = _make_key(tensor)
        self._exact_producers[key] = sop

        name = tensor.raw_name or tensor.name
        for d in range(len(tensor.shape)):
            idx_key = (name, d)
            if idx_key not in self._interval_producers:
                self._interval_producers[idx_key] = DimIntervalIndex()
            start = tensor.offset[d]
            end = start + tensor.shape[d]
            self._interval_producers[idx_key].insert(start, end, sop)

    def register_consumer(self, tensor: TensorEntity, sop: ScheduledOp):
        key = _make_key(tensor)
        self._exact_consumers[key] = sop

        name = tensor.raw_name or tensor.name
        for d in range(len(tensor.shape)):
            idx_key = (name, d)
            if idx_key not in self._interval_consumers:
                self._interval_consumers[idx_key] = DimIntervalIndex()
            start = tensor.offset[d]
            end = start + tensor.shape[d]
            self._interval_consumers[idx_key].insert(start, end, sop)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def find_producers(self, tensor: TensorEntity) -> list[ScheduledOp]:
        """Find all ops whose output overlaps *tensor*'s region (RAW)."""
        # Layer 1: exact match
        key = _make_key(tensor)
        exact = self._exact_producers.get(key)
        if exact is not None:
            return [exact]

        # Layer 2 + Layer 3
        return self._interval_find(tensor, self._interval_producers)

    def find_consumers(self, tensor: TensorEntity) -> list[ScheduledOp]:
        """Find all ops whose input overlaps *tensor*'s region (WAR)."""
        # Layer 1: exact match
        key = _make_key(tensor)
        exact = self._exact_consumers.get(key)
        if exact is not None:
            return [exact]

        # Layer 2 + Layer 3
        return self._interval_find(tensor, self._interval_consumers)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _interval_find(self, tensor: TensorEntity,
                       interval_map: dict[tuple, DimIntervalIndex]) -> list[ScheduledOp]:
        """Multi-dimension interval lookup with geometric overlap (Layer 2+3)."""
        name = tensor.raw_name or tensor.name
        ndim = len(tensor.shape)
        if ndim == 0:
            return []

        # Per-dimension candidate dicts (id -> sop) for intersection
        dim_results: list[dict[int, ScheduledOp]] = []
        for d in range(ndim):
            idx_key = (name, d)
            idx = interval_map.get(idx_key)
            if idx is None:
                return []
            q_start = tensor.offset[d]
            q_end = q_start + tensor.shape[d]
            candidates = idx.query(q_start, q_end)
            dim_results.append({id(sop): sop for sop in candidates})

        # Intersection across all dimensions (by id)
        result_ids = set(dim_results[0].keys())
        for d in dim_results[1:]:
            result_ids &= set(d.keys())

        result = [dim_results[0][k] for k in result_ids]

        # Layer 3: geometric overlap check (handles irregular partial overlaps)
        return [sop for sop in result
                if _tensor_in_sop_overlaps(tensor, sop, interval_map is self._interval_producers)]


def _tensor_in_sop_overlaps(query_tensor: TensorEntity, sop: ScheduledOp,
                             check_outputs: bool) -> bool:
    """Layer 3 geometric overlap: check if query_tensor overlaps any tensor in sop."""
    tensors = sop.op.outputs if check_outputs else sop.op.inputs
    for t in tensors:
        if isinstance(t, TensorEntity) and (t.raw_name is not None or t.name is not None) and t.offset is not None:
            if query_tensor.overlaps_with(t):
                return True
    return False
