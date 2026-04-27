import pytest

from core.backend.backend_entity.backend_entity import TensorEntity
from core.backend.engineering_costmodel.cache_simulator.cache_simulator import (
    FIFOCache,
    LRUCache,
    PseudoLRUCache,
    create_cache,
)
from core.backend.engineering_costmodel.cache_simulator.replacement_policy import ReplacementPolicyType
from core.common.entity import DType, MemLoc


def _tensor(name: str, shape: list[int], dtype: DType = DType.BF16, offset=None, raw_name=None):
    if offset is None:
        offset = [0 for _ in shape]
    return TensorEntity(
        name=name,
        shape=shape,
        dtype=dtype,
        mem_loc=MemLoc.UB,
        raw_name=raw_name,
        raw_shape=shape,
        offset=offset,
    )


def test_create_cache_factory_and_invalid_policy():
    assert isinstance(create_cache(128, ReplacementPolicyType.FIFO), FIFOCache)
    assert isinstance(create_cache(128, ReplacementPolicyType.LRU), LRUCache)
    assert isinstance(create_cache(128, ReplacementPolicyType.P_LRU), PseudoLRUCache)

    with pytest.raises(ValueError, match="不支持的策略类型"):
        create_cache(128, "NOT_EXISTS")


def test_access_miss_then_hit_updates_stats_and_bytes():
    cache = FIFOCache(capacity_bytes=64)
    t = _tensor("a", [8], dtype=DType.INT8)

    hit, miss = cache.access(t)
    assert (hit, miss) == (0, 8)

    hit, miss = cache.access(t)
    assert (hit, miss) == (8, 0)

    stats = cache.get_stats()
    assert stats["total_accesses"] == 2
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["total_hit_bytes"] == 8
    assert stats["total_miss_bytes"] == 8
    assert stats["hit_rate"] == 0.5
    assert stats["byte_hit_rate"] == 0.5


def test_partial_overlap_counts_hit_bytes():
    cache = FIFOCache(capacity_bytes=64)
    base = _tensor("a", [8], dtype=DType.INT8, offset=[0], raw_name="raw")
    partial = _tensor("a", [4], dtype=DType.INT8, offset=[2], raw_name="raw")

    cache.access(base)
    hit, miss = cache.access(partial)

    assert (hit, miss) == (4, 0)


def test_fifo_eviction_when_capacity_exceeded():
    cache = FIFOCache(capacity_bytes=20)
    a = _tensor("a", [10], dtype=DType.INT8)
    b = _tensor("b", [10], dtype=DType.INT8)
    c = _tensor("c", [10], dtype=DType.INT8)

    cache.access(a)
    cache.access(b)
    cache.access(c)

    cached = set(cache.get_cached_tensors())
    assert cached == {"b", "c"}
    assert cache.get_stats()["evictions"] == 1


def test_lru_eviction_prefers_least_recently_used():
    cache = LRUCache(capacity_bytes=20)
    a = _tensor("a", [10], dtype=DType.INT8)
    b = _tensor("b", [10], dtype=DType.INT8)
    c = _tensor("c", [10], dtype=DType.INT8)

    cache.access(a)
    cache.access(b)
    cache.access(a)  # refresh a, now b is LRU
    cache.access(c)

    cached = set(cache.get_cached_tensors())
    assert cached == {"a", "c"}
    assert cache.get_stats()["evictions"] == 1


def test_tensor_larger_than_capacity_is_not_cached():
    cache = PseudoLRUCache(capacity_bytes=16)
    big = _tensor("big", [32], dtype=DType.INT8)

    hit, miss = cache.access(big)
    assert (hit, miss) == (0, 32)
    assert cache.get_cached_tensors() == []
    assert cache.current_size == 0


def test_reset_clears_state_and_stats():
    cache = FIFOCache(capacity_bytes=32)
    cache.access(_tensor("x", [8], dtype=DType.INT8))
    assert cache.get_cached_tensors() == ["x"]

    cache.reset()

    assert cache.get_cached_tensors() == []
    assert cache.current_size == 0
    stats = cache.get_stats()
    assert stats["total_accesses"] == 0
    assert stats["hits"] == 0
    assert stats["misses"] == 0
    assert stats["hit_rate"] == 0.0
