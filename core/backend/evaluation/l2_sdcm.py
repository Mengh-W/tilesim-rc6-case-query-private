# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""SDCM gcd-v1, ported from dev_wzb/L2_SDCM 6f08e7e3.

The probability function deliberately retains the source approximation boundaries.
Access groups are atomic: all their keys query the previous state before updates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Hashable
from core.common.l2_cache import L2Statistics


@dataclass(frozen=True)
class CacheAccess:
    key: Hashable
    size: int


@dataclass(frozen=True)
class AccessGroup:
    key: Hashable
    kind: str
    accesses: tuple[CacheAccess, ...]
    weight: float = 1.0


@dataclass(frozen=True)
class AccessResult:
    bytes: int
    hit_bytes: float
    probability: float


@dataclass
class SDCMResult:
    accesses: dict[Hashable, AccessResult] = field(default_factory=dict)
    statistics: L2Statistics = field(default_factory=L2Statistics)
    unit_bytes: int = 0


class _FenwickTree:
    def __init__(self, size: int):
        self._tree = [0] * (size + 1)

    def add(self, index: int, delta: int):
        while index < len(self._tree):
            self._tree[index] += delta
            index += index & -index

    def prefix_sum(self, index: int) -> int:
        total = 0
        while index > 0:
            total += self._tree[index]
            index -= index & -index
        return total


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def sdcm_hit_probability(reuse_distance: int, associativity: int, capacity_tiles: float) -> float:
    """Estimate an LRU-like set-associative hit probability from tile reuse distance."""
    if reuse_distance < 0:
        raise ValueError("reuse_distance must be non-negative")
    if associativity <= 0 or capacity_tiles < 1:
        return 0.0
    effective_associativity = min(associativity, max(int(capacity_tiles), 1))
    if reuse_distance < effective_associativity:
        return 1.0

    same_set_prob = min(effective_associativity / capacity_tiles, 1.0)
    if same_set_prob >= 1.0:
        return 0.0

    if reuse_distance < 64:
        hit_probability = sum(
            math.comb(reuse_distance, conflicts)
            * same_set_prob ** conflicts
            * (1.0 - same_set_prob) ** (reuse_distance - conflicts)
            for conflicts in range(effective_associativity)
        )
    else:
        mean = reuse_distance * same_set_prob
        variance = reuse_distance * same_set_prob * (1.0 - same_set_prob)
        if variance == 0:
            return float(mean <= effective_associativity - 1)
        z_score = (effective_associativity - 0.5 - mean) / math.sqrt(variance)
        hit_probability = _normal_cdf(z_score)

    return min(max(hit_probability, 0.0), 1.0)


class OnlineSDCM:
    """One kernel's shared history; groups are prepared, but visited in issue order.

    A group is queried atomically before any of its ranges update the history.
    This preserves gcd-v1's start-time/write-allocate approximation (no fills).
    """

    def __init__(self, groups: list[AccessGroup], capacity_bytes: float, associativity: int):
        if not math.isfinite(capacity_bytes) or capacity_bytes <= 0:
            raise ValueError("SDCM capacity must be positive and finite")
        if type(associativity) is not int or associativity <= 0:
            raise ValueError("SDCM associativity must be a positive integer")
        result = SDCMResult()
        sizes = {}
        group_keys = set()
        for group in groups:
            if group.key in group_keys:
                raise ValueError(f"duplicate SDCM group {group.key}")
            group_keys.add(group.key)
            if group.kind not in {"read", "write"} or not math.isfinite(group.weight) or group.weight < 0:
                raise ValueError(f"invalid SDCM access group {group.key}")
            seen = set()
            for access in group.accesses:
                if type(access.size) is not int or access.size < 0:
                    raise ValueError("SDCM access size must be a non-negative integer")
                if access.key in seen or sizes.get(access.key, access.size) != access.size:
                    raise ValueError("SDCM keys must be unique within a group and have constant size")
                seen.add(access.key)
                sizes[access.key] = access.size
                result.unit_bytes = math.gcd(result.unit_bytes, access.size)
        self.result = result
        self.associativity = associativity
        self.capacity_units = capacity_bytes / result.unit_bytes if result.unit_bytes else 0
        self.group_count = len(groups)
        self.groups = {g.key: g for g in groups}
        self.latest = {}
        self.tree = _FenwickTree(len(groups))
        self.position = 0
        self.visited = set()

    def visit(self, group: AccessGroup) -> AccessResult:
        if group.key in self.visited or self.groups.get(group.key) is not group:
            raise ValueError(f"SDCM group must be prepared and visited once: {group.key}")
        self.visited.add(group.key)
        self.position += 1
        result, latest, tree = self.result, self.latest, self.tree
        position, associativity, capacity_units = self.position, self.associativity, self.capacity_units
        if not result.unit_bytes:
            value = AccessResult(0, 0.0, 0.0)
            result.accesses[group.key] = value
            return value
        hit_bytes = 0.0
        byte_count = 0
        # The tree stays fixed while an atomic group queries its previous positions.
        total_units = None
        probabilities = {}
        moved_bytes = {}
        for access in group.accesses:
            old = latest.get(access.key)
            probability = 0.0
            if old is not None and access.size > 0:
                if old not in probabilities:
                    if total_units is None:
                        total_units = tree.prefix_sum(self.group_count)
                    distance = total_units - tree.prefix_sum(old)
                    probabilities[old] = sdcm_hit_probability(distance, associativity, capacity_units)
                probability = probabilities[old]
                moved_bytes[old] = moved_bytes.get(old, 0) + access.size
            byte_count += access.size
            hit_bytes += access.size * probability
        result.accesses[group.key] = AccessResult(
            byte_count, hit_bytes, hit_bytes / byte_count if byte_count else 0.0)
        stats = result.statistics
        name = group.kind + "_access_bytes"
        setattr(stats, name, getattr(stats, name) + byte_count * group.weight)
        name = group.kind + "_hit_bytes"
        setattr(stats, name, getattr(stats, name) + hit_bytes * group.weight)
        for old, size in moved_bytes.items():
            tree.add(old, -(size // result.unit_bytes))
        if byte_count:
            tree.add(position, byte_count // result.unit_bytes)
        for access in group.accesses:
            latest[access.key] = position
        return result.accesses[group.key]


def calculate_sdcm(groups: list[AccessGroup], capacity_bytes: float, associativity: int) -> SDCMResult:
    """Batch compatibility entry; online and batch share the same equations."""
    model = OnlineSDCM(groups, capacity_bytes, associativity)
    for group in groups:
        model.visit(group)
    return model.result


class _HistoryNode:
    __slots__ = ('key', 'priority', 'weight', 'total', 'left', 'right')

    def __init__(self, key, weight):
        self.key, self.weight, self.total = key, weight, weight
        # Stable splitmix64 priorities avoid both hash randomization and sorted trees.
        value = (key + 0x9e3779b97f4a7c15) & ((1 << 64) - 1)
        value = ((value ^ (value >> 30)) * 0xbf58476d1ce4e5b9) & ((1 << 64) - 1)
        value = ((value ^ (value >> 27)) * 0x94d049bb133111eb) & ((1 << 64) - 1)
        self.priority = value ^ (value >> 31)
        self.left = self.right = None


def _total(node):
    return node.total if node is not None else 0


def _pull(node):
    node.total = node.weight + _total(node.left) + _total(node.right)
    return node


def _merge(left, right):
    if left is None:
        return right
    if right is None:
        return left
    if left.priority < right.priority:
        left.right = _merge(left.right, right)
        return _pull(left)
    right.left = _merge(left, right.left)
    return _pull(right)


def _subtract(node, key, weight):
    if node.key == key:
        node.weight -= weight
        if node.weight == 0:
            return _merge(node.left, node.right)
    elif key < node.key:
        node.left = _subtract(node.left, key, weight)
    else:
        node.right = _subtract(node.right, key, weight)
    return _pull(node)


def _prefix(node, key):
    result = 0
    while node is not None:
        if node.key <= key:
            result += _total(node.left) + node.weight
            node = node.right
        else:
            node = node.left
    return result


class StreamingSDCM:
    """Same atomic gcd-v1 equations with O(unique atoms) live history.

    Partitions and unit_bytes must be prepared before visiting. A timestamp node
    is deleted when its last atom moves; no dynamic groups/results are retained.
    The producer owns unique visit IDs and validates immutable geometry.
    """
    def __init__(self, capacity_bytes, associativity, unit_bytes):
        if not math.isfinite(capacity_bytes) or capacity_bytes <= 0:
            raise ValueError('SDCM capacity must be positive and finite')
        if type(associativity) is not int or associativity <= 0:
            raise ValueError('SDCM associativity must be positive')
        if type(unit_bytes) is not int or unit_bytes <= 0:
            raise ValueError('SDCM unit_bytes must be positive')
        self.result = SDCMResult(unit_bytes=unit_bytes)
        self.associativity = associativity
        self.capacity_units = capacity_bytes / unit_bytes
        self.latest = {}
        self.tree = None
        self.position = 0

    def visit(self, group):
        self.position += 1
        hit = 0.0
        size = 0
        old_weights = {}
        total = _total(self.tree)
        for access in group.accesses:
            old = self.latest.get(access.key)
            if old is not None and access.size:
                distance = total - _prefix(self.tree, old)
                hit += access.size * sdcm_hit_probability(distance, self.associativity, self.capacity_units)
                old_weights[old] = old_weights.get(old, 0) + access.size // self.result.unit_bytes
            size += access.size
        for old, weight in old_weights.items():
            self.tree = _subtract(self.tree, old, weight)
        if size:
            self.tree = _merge(self.tree, _HistoryNode(self.position, size // self.result.unit_bytes))
        for access in group.accesses:
            if access.size:
                self.latest[access.key] = self.position
        stats = self.result.statistics
        for suffix, amount in (('access_bytes', size), ('hit_bytes', hit)):
            name = group.kind + '_' + suffix
            setattr(stats, name, getattr(stats, name) + amount * group.weight)
        return AccessResult(size, hit, hit / size if size else 0.0)
