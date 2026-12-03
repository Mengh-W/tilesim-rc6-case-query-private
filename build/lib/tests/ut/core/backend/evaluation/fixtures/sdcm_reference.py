# Test-only oracle from 6f08e7e3; algorithm unchanged. Never imported by runtime.
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import math
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
import heapq

Tile = object  # Legacy annotation only; reference tests supply duck-typed tiles.


@dataclass(frozen=True)
class CacheTileAccess:
    """A canonical cache tile touched by one compute tile."""

    key: str
    size: int


def _dependency_source_bias(source):
    if isinstance(source, str):
        return int(source.split("_", 1)[0])
    return source


def _cache_region(tile, transpose=False):
    if transpose:
        return tile.col_start, tile.row_start, tile.cols, tile.rows
    return tile.row_start, tile.col_start, tile.rows, tile.cols


def _canonical_accesses(
        tile, tensor_id, row_bounds, col_bounds, bytes_per_element,
        transpose=False,
):
    tile_row_start, tile_col_start, tile_rows, tile_cols = _cache_region(
        tile, transpose
    )
    row_end = tile_row_start + tile_rows
    col_end = tile_col_start + tile_cols
    accesses = []
    row_begin_idx = bisect_left(row_bounds, tile_row_start)
    row_end_idx = bisect_left(row_bounds, row_end)
    col_begin_idx = bisect_left(col_bounds, tile_col_start)
    col_end_idx = bisect_left(col_bounds, col_end)
    for row_idx in range(row_begin_idx, row_end_idx):
        row_start, next_row = row_bounds[row_idx:row_idx + 2]
        for col_idx in range(col_begin_idx, col_end_idx):
            col_start, next_col = col_bounds[col_idx:col_idx + 2]
            accesses.append(CacheTileAccess(
                key=(
                    f"{tensor_id}_r{row_start}_{next_row}"
                    f"_c{col_start}_{next_col}"
                ),
                size=(next_row - row_start) * (next_col - col_start) * bytes_per_element,
            ))
    return accesses


def _consumer_tiles_for_dependency(section, input_bias):
    consumer_tiles = [
        tile for tile in section.input_tiles if tile.input_bias == input_bias
    ]
    if consumer_tiles:
        return consumer_tiles

    # Catlass historically labels a single AIV input as 1 while operator
    # dependencies label the only logical input as 0. Resolve that mismatch
    # here without changing the compute pipeline's input numbering.
    actual_biases = {tile.input_bias for tile in section.input_tiles}
    if len(actual_biases) == 1 and len(section.input_dependency) == 1:
        return list(section.input_tiles)
    return []


def assign_canonical_cache_tiles(sections):
    """Map compute tiles onto a common tile grid for each section dependency."""
    all_tiles = [
        tile
        for section in sections
        for tile in section.input_tiles + section.output_tiles
    ]
    for tile in all_tiles:
        tile.cache_accesses = [CacheTileAccess(
            key=getattr(tile, "cache_key", None) or tile.tile_name,
            size=tile.size * tile.precision.size,
        )]

    sections_by_bias = {section.bias: section for section in sections}
    consumers_by_producer = {}
    for consumer_section in sections:
        for input_bias, source in consumer_section.input_dependency.items():
            producer_bias = _dependency_source_bias(source)
            consumer_tiles = _consumer_tiles_for_dependency(
                consumer_section, input_bias
            )
            if consumer_tiles:
                transpose_inputs = consumer_section.transpose or set()
                transpose = input_bias in transpose_inputs
                consumers_by_producer.setdefault(producer_bias, []).extend(
                    (tile, transpose) for tile in consumer_tiles
                )

    for producer_bias, consumer_entries in consumers_by_producer.items():
        producer_section = sections_by_bias.get(producer_bias)
        if producer_section is None or not producer_section.output_tiles:
            continue
        producer_tiles = producer_section.output_tiles
        related_entries = (
            [(tile, False) for tile in producer_tiles] + consumer_entries
        )
        row_bounds = sorted({
            bound
            for tile, transpose in related_entries
            for bound in (
                _cache_region(tile, transpose)[0],
                _cache_region(tile, transpose)[0] + _cache_region(tile, transpose)[2],
            )
        })
        col_bounds = sorted({
            bound
            for tile, transpose in related_entries
            for bound in (
                _cache_region(tile, transpose)[1],
                _cache_region(tile, transpose)[1] + _cache_region(tile, transpose)[3],
            )
        })
        bytes_per_element = producer_tiles[0].precision.size
        tensor_id = f"section_output_{producer_bias}"
        for tile, transpose in related_entries:
            tile.cache_accesses = _canonical_accesses(
                tile, tensor_id, row_bounds, col_bounds, bytes_per_element,
                transpose=transpose,
            )


def _tile_cache_accesses(tile):
    accesses = getattr(tile, "cache_accesses", None)
    if accesses:
        return accesses
    return [CacheTileAccess(
        key=getattr(tile, "cache_key", None) or tile.tile_name,
        size=tile.size * tile.precision.size,
    )]


def order_tiles_by_dependencies(tiles: list[Tile]) -> list[Tile]:
    """Return a stable tile order that respects compute and section dependencies."""
    if len(tiles) < 2:
        return list(tiles)

    node_by_tile_id = {id(tile): index for index, tile in enumerate(tiles)}
    successors = [[] for _ in tiles]
    indegree = [0] * len(tiles)
    edges = set()

    def add_edge(source, target):
        if source == target or (source, target) in edges:
            return
        edges.add((source, target))
        successors[source].append(target)
        indegree[target] += 1

    compute_events = defaultdict(lambda: {"inputs": [], "outputs": []})
    producers_by_key = defaultdict(list)
    for tile in tiles:
        node = node_by_tile_id[id(tile)]
        event_key = (tile.section.bias, tile.core, tile.idx_in_section)
        event_kind = "outputs" if tile.input_bias == -1 else "inputs"
        compute_events[event_key][event_kind].append(node)
        if tile.input_bias == -1:
            for access in _tile_cache_accesses(tile):
                producers_by_key[access.key].append(node)

    for event in compute_events.values():
        for input_node in event["inputs"]:
            for output_node in event["outputs"]:
                add_edge(input_node, output_node)

    for tile in tiles:
        if tile.input_bias == -1:
            continue
        consumer_node = node_by_tile_id[id(tile)]
        for access in _tile_cache_accesses(tile):
            if not access.key.startswith("section_output_"):
                continue
            for producer_node in producers_by_key.get(access.key, []):
                add_edge(producer_node, consumer_node)

    ready = [node for node, degree in enumerate(indegree) if degree == 0]
    heapq.heapify(ready)
    ordered_nodes = []
    while ready:
        node = heapq.heappop(ready)
        ordered_nodes.append(node)
        for successor in successors[node]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                heapq.heappush(ready, successor)

    if len(ordered_nodes) != len(tiles):
        raise ValueError("tile dependency graph contains a cycle")
    return [tiles[node] for node in ordered_nodes]


def canonical_access_unit_size(tiles: list[Tile]) -> int:
    """Greatest common byte size shared by all canonical accesses."""
    unit_size = 0
    for tile in tiles:
        for access in _tile_cache_accesses(tile):
            if access.size > 0:
                unit_size = math.gcd(unit_size, access.size)
    return unit_size


class Node:
    __slots__ = ("value", "size", "prev", "next")

    def __init__(self, value, size):
        self.value = value
        self.size = size
        self.prev = None
        self.next = None


class FixedFIFOQueue:
    def __init__(self, max_capacity):
        self.max_capacity = max_capacity
        self.capacity = 0
        self.length = 0
        self.head = None
        self.tail = None
        self.node_map = {}

    def _dequeue(self):
        """
        移除队首元素
        """
        if self.length == 0:
            return

        # 移除队首
        old_head = self.head
        del self.node_map[old_head.value]

        # 更新链表
        if self.length == 1:
            self.head = self.tail = None
        else:
            self.head = old_head.next
            self.head.prev = None
        self.length -= 1
        self.capacity -= old_head.size

    def enqueue(self, value, size):
        """
        加入一个新的元素
        """
        if size > self.max_capacity:
            return

        # 如果队列已满，持续移除队首元素直到容量足够
        while self.capacity + size > self.max_capacity and self.length > 0:
            self._dequeue()

        self._append(value, size)

    def enqueue_classical(self, value, size):
        """Preserve the single-eviction behavior of the master L2 model."""
        if self.capacity + size > self.max_capacity:
            self._dequeue()
        self._append(value, size)

    def _append(self, value, size):
        # 创建新节点
        new_node = Node(value, size)
        self.node_map[value] = new_node

        # 新节点成为新的队尾
        if self.length == 0:
            self.head = self.tail = new_node
        else:
            self.tail.next = new_node
            new_node.prev = self.tail
            self.tail = new_node
        self.length += 1
        self.capacity += size

    def move_to_end(self, value):
        if value not in self.node_map:
            raise ValueError(f"{value} not in queue")

        # 如果本身就在队尾，无需更新
        node = self.node_map[value]
        if node is self.tail:
            return

        # 如果不在队尾，则先移除该节点
        if node is self.head:
            self.head = node.next
            self.head.prev = None
        else:
            # 前序连接到当前节点的next
            node.prev.next = node.next
            node.next.prev = node.prev

        # 将该节点加到队尾
        node.prev = self.tail
        node.next = None
        self.tail.next = node
        self.tail = node

    def __contains__(self, value):
        return value in self.node_map

    def __len__(self):
        return self.length


def calculate_l2_hit_rate(
        tiles: list[Tile], l2_cache_size: float,
        include_write_in_stats: bool = False,
):
    """
    计算l2 cache的命中率
    Args:
        tiles:          经过排序后的tile列表
        l2_cache_size:  l2的容量，单位B
    """
    queue = FixedFIFOQueue(l2_cache_size)

    hit_cnt = 0
    miss_cnt = 0
    for tile in tiles:
        accesses = _tile_cache_accesses(tile)
        access_hits = [(access, access.key in queue) for access in accesses]
        tile_hit_bytes = sum(access.size for access, hit in access_hits if hit)
        tile_bytes = sum(access.size for access in accesses)
        tile.l2_hit_prob = tile_hit_bytes / tile_bytes if tile_bytes > 0 else 0.0
        tile.l2_hit = tile.l2_hit_prob
        if include_write_in_stats or tile.input_bias != -1:
            stat_weight = getattr(tile, "cache_stat_weight", 1.0)
            hit_cnt += tile_hit_bytes * stat_weight
            miss_cnt += (tile_bytes - tile_hit_bytes) * stat_weight

        # All accesses belonging to one compute tile observe the pre-group state.
        # Update the cache only after their hit decisions have been made.
        for access, hit in access_hits:
            if hit:
                queue.move_to_end(access.key)
        for access, hit in access_hits:
            if not hit:
                queue.enqueue(access.key, access.size)

    hit_rate = hit_cnt / (hit_cnt + miss_cnt) if hit_cnt + miss_cnt > 0 else 0.0
    return hit_rate


def calculate_classical_l2_hit_rate(tiles: list[Tile], l2_cache_size: float) -> float:
    """Run the unmodified master L2 model for non-SDCM architectures."""
    queue = FixedFIFOQueue(l2_cache_size)
    hit_cnt = 0
    miss_cnt = 0
    for tile in tiles:
        if tile.tile_name in queue:
            tile.l2_hit = 1
            tile.l2_hit_prob = 1.0
            hit_cnt += tile.size
            queue.move_to_end(tile.tile_name)
        else:
            tile.l2_hit = 0
            tile.l2_hit_prob = 0.0
            miss_cnt += tile.size
            queue.enqueue_classical(
                tile.tile_name, tile.size * tile.precision.size
            )
    return hit_cnt / (hit_cnt + miss_cnt)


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


def calculate_l2_hit_probability(
        tiles: list[Tile], effective_capacity_bytes: float, associativity: int,
        include_write_in_stats: bool = False,
) -> float:
    """Assign per-tile SDCM hit probabilities and return byte-weighted hit rate."""
    if len(tiles) == 0:
        return 0.0

    access_unit_size = canonical_access_unit_size(tiles)
    if access_unit_size <= 0:
        return 0.0
    capacity_units = effective_capacity_bytes / access_unit_size
    latest_position = {}
    latest_positions = _FenwickTree(len(tiles))
    hit_bytes = 0.0
    total_bytes = 0.0

    for position, tile in enumerate(tiles, start=1):
        accesses = _tile_cache_accesses(tile)
        probabilities = []
        for access in accesses:
            previous_position = latest_position.get(access.key)
            if previous_position is None or access.size <= 0:
                hit_probability = 0.0
            else:
                reuse_distance_units = (
                    latest_positions.prefix_sum(len(tiles))
                    - latest_positions.prefix_sum(previous_position)
                )
                hit_probability = sdcm_hit_probability(
                    reuse_distance_units, associativity, capacity_units
                )
            probabilities.append((access, hit_probability, previous_position))

        tile_bytes = sum(access.size for access in accesses)
        tile_hit_bytes = sum(
            access.size * probability for access, probability, _ in probabilities
        )
        tile.l2_hit_prob = tile_hit_bytes / tile_bytes if tile_bytes > 0 else 0.0
        tile.l2_hit = tile.l2_hit_prob
        if include_write_in_stats or tile.input_bias != -1:
            stat_weight = getattr(tile, "cache_stat_weight", 1.0)
            hit_bytes += tile_hit_bytes * stat_weight
            total_bytes += tile_bytes * stat_weight

        # Treat all canonical tiles of one compute tile as one access event.
        for access, _, previous_position in probabilities:
            if previous_position is not None:
                latest_positions.add(
                    previous_position, -(access.size // access_unit_size)
                )
        for access, _, _ in probabilities:
            latest_positions.add(position, access.size // access_unit_size)
            latest_position[access.key] = position

    return hit_bytes / total_bytes if total_bytes > 0 else 0.0


def calculate_l1_hit(tiles: list[Tile], l1_cache_size: float):
    """
    计算l1 cache的命中率
    Args:
        tiles:          经过排序后的tile列表
        l1_cache_size:  l1的容量，单位B
    """
    if len(tiles) == 0:
        return 0
    queue = FixedFIFOQueue(l1_cache_size)

    hit_cnt = 0
    miss_cnt = 0
    for tile in tiles:
        if queue.__contains__(tile.tile_name):
            tile.l1_hit = 1
            hit_cnt += 1
            queue.move_to_end(tile.tile_name)
        else:
            queue.enqueue_classical(
                tile.tile_name, tile.size * tile.precision.size
            )
            miss_cnt += 1
    hit_rate = hit_cnt / (hit_cnt + miss_cnt)
    return hit_rate
