"""Source branch's 20 cases; SDCM calls compare the port against the oracle.

Legacy Section/L1/FIFO helpers remain confined to the test fixture.
"""
from types import SimpleNamespace

import pytest

from .test_l2_sdcm import load_reference
_reference = load_reference()
CacheTileAccess = _reference.CacheTileAccess
FixedFIFOQueue = _reference.FixedFIFOQueue
assign_canonical_cache_tiles = _reference.assign_canonical_cache_tiles
canonical_access_unit_size = _reference.canonical_access_unit_size
calculate_l1_hit = _reference.calculate_l1_hit
calculate_l2_hit_rate = _reference.calculate_l2_hit_rate
order_tiles_by_dependencies = _reference.order_tiles_by_dependencies
from core.backend.evaluation.l2_sdcm import AccessGroup, CacheAccess, calculate_sdcm, sdcm_hit_probability
from core.common.entity import DType


def calculate_l2_hit_probability(tiles, effective_capacity_bytes, associativity):
    expected_rate = _reference.calculate_l2_hit_probability(tiles, effective_capacity_bytes, associativity)
    groups = [AccessGroup(i, "write" if tile.input_bias == -1 else "read",
                         tuple(CacheAccess(a.key, a.size) for a in _reference._tile_cache_accesses(tile)),
                         getattr(tile, "cache_stat_weight", 1.0))
              for i, tile in enumerate(tiles)]
    result = calculate_sdcm(groups, effective_capacity_bytes, associativity)
    assert result.statistics.hit_rate == pytest.approx(expected_rate, abs=1e-12, rel=0)
    for i, tile in enumerate(tiles):
        assert result.accesses[i].probability == pytest.approx(tile.l2_hit_prob, abs=1e-12, rel=0)
        tile.l2_hit_prob = result.accesses[i].probability
    return result.statistics.hit_rate


def _tile(
        key: str, input_bias: int = 0, size: int = 1,
        cache_stat_weight: float = 1.0,
):
    return SimpleNamespace(
        cache_key=key,
        tile_name=key,
        size=size,
        precision=DType.INT8,
        input_bias=input_bias,
        l2_hit=0,
        l2_hit_prob=0.0,
        cache_stat_weight=cache_stat_weight,
    )


def test_sdcm_probability_boundaries_and_monotonicity():
    assert sdcm_hit_probability(0, associativity=4, capacity_tiles=0.5) == 0.0
    assert sdcm_hit_probability(0, associativity=4, capacity_tiles=16) == 1.0
    assert sdcm_hit_probability(3, associativity=4, capacity_tiles=16) == 1.0

    near = sdcm_hit_probability(4, associativity=4, capacity_tiles=16)
    far = sdcm_hit_probability(20, associativity=4, capacity_tiles=16)
    assert 0.0 <= far < near <= 1.0


def test_reuse_distance_counts_distinct_keys_not_accesses():
    # The final A sees the distinct keys {B, C, D}; repeated B is counted once.
    tiles = [_tile(key) for key in ["A", "B", "C", "B", "D", "A"]]

    hit_rate = calculate_l2_hit_probability(
        tiles, effective_capacity_bytes=4, associativity=2
    )

    assert tiles[0].l2_hit_prob == 0.0
    assert tiles[3].l2_hit_prob == 1.0
    assert tiles[-1].l2_hit_prob == pytest.approx(0.5)
    assert 0.0 < hit_rate < 1.0


def test_write_access_ages_cache_but_is_excluded_from_reported_hit_rate():
    tiles = [_tile("A"), _tile("O", input_bias=-1), _tile("A")]

    hit_rate = calculate_l2_hit_probability(
        tiles, effective_capacity_bytes=4, associativity=2
    )

    assert tiles[1].l2_hit_prob == 0.0
    assert hit_rate == pytest.approx(0.5)


def test_legacy_write_access_ages_cache_but_is_excluded_from_reported_hit_rate():
    tiles = [_tile("A"), _tile("O", input_bias=-1), _tile("A")]

    read_hit_rate = calculate_l2_hit_rate(tiles, l2_cache_size=4)
    all_access_hit_rate = calculate_l2_hit_rate(
        tiles, l2_cache_size=4, include_write_in_stats=True
    )

    assert read_hit_rate == pytest.approx(0.5)
    assert all_access_hit_rate == pytest.approx(1 / 3)


def test_sdcm_reuse_distance_uses_gcd_sized_units():
    tiles = [_tile("A", size=2), _tile("B", size=4), _tile("A", size=2)]

    calculate_l2_hit_probability(
        tiles, effective_capacity_bytes=8, associativity=2
    )

    assert canonical_access_unit_size(tiles) == 2
    assert tiles[-1].l2_hit_prob == pytest.approx(0.75)


@pytest.mark.parametrize("model", ["legacy", "sdcm"])
def test_reported_hit_rate_is_byte_weighted(model):
    # One hit byte out of five accessed bytes. A request-count metric would be
    # 1/3 instead, so this test fixes the public statistic to one convention.
    tiles = [_tile("A", size=1), _tile("B", size=3), _tile("A", size=1)]

    if model == "legacy":
        hit_rate = calculate_l2_hit_rate(tiles, l2_cache_size=10)
    else:
        hit_rate = calculate_l2_hit_probability(
            tiles, effective_capacity_bytes=10, associativity=4
        )

    assert hit_rate == pytest.approx(1 / 5)


@pytest.mark.parametrize("model", ["legacy", "sdcm"])
def test_sample_weight_scales_byte_statistics_without_replaying_state(model):
    tiles = [
        _tile("A"),
        _tile("A", cache_stat_weight=3.0),
    ]

    if model == "legacy":
        hit_rate = calculate_l2_hit_rate(tiles, l2_cache_size=10)
    else:
        hit_rate = calculate_l2_hit_probability(
            tiles, effective_capacity_bytes=10, associativity=4
        )

    assert hit_rate == pytest.approx(3 / 4)


def test_legacy_queue_never_exceeds_capacity():
    queue = FixedFIFOQueue(max_capacity=10)
    queue.enqueue("a", 6)
    queue.enqueue("b", 6)
    assert queue.capacity == 6
    assert "a" not in queue
    assert "b" in queue
    queue.enqueue("too-large", 11)
    assert queue.capacity == 6
    assert "too-large" not in queue


def test_l1_keeps_master_single_eviction_behavior():
    tiles = [
        _tile("A", size=4), _tile("B", size=4),
        _tile("C", size=7), _tile("B", size=4),
    ]

    calculate_l1_hit(tiles, l1_cache_size=10)

    assert tiles[-1].l1_hit == 1

def _compute_tile(
        section, key, row, col, rows, cols, input_bias,
        precision=DType.INT8, core=0, idx_in_section=0,
):
    return SimpleNamespace(
        section=section,
        cache_key=key,
        tile_name=key,
        row_start=row,
        col_start=col,
        rows=rows,
        cols=cols,
        size=rows * cols,
        precision=precision,
        input_bias=input_bias,
        core=core,
        idx_in_section=idx_in_section,
        l2_hit=0,
        l2_hit_prob=0.0,
    )


def test_dependency_order_places_producer_before_consumer():
    producer = SimpleNamespace(bias=0, input_dependency={}, input_tiles=[], output_tiles=[], transpose=None)
    consumer = SimpleNamespace(bias=1, input_dependency={0: 0}, input_tiles=[], output_tiles=[], transpose=None)
    producer.output_tiles = [
        _compute_tile(producer, "producer", 0, 0, 8, 128, -1)
    ]
    consumer.input_tiles = [
        _compute_tile(consumer, "consumer", 0, 0, 8, 128, 0)
    ]
    assign_canonical_cache_tiles([producer, consumer])

    ordered = order_tiles_by_dependencies(
        [consumer.input_tiles[0], producer.output_tiles[0]]
    )

    assert ordered == [producer.output_tiles[0], consumer.input_tiles[0]]


def test_canonical_tiles_recognize_cross_section_retile():
    producer = SimpleNamespace(bias=0, input_dependency={}, input_tiles=[], output_tiles=[], transpose=None)
    consumer = SimpleNamespace(bias=1, input_dependency={0: 0}, input_tiles=[], output_tiles=[], transpose=None)
    producer.output_tiles = [
        _compute_tile(producer, "producer", 0, 0, 8, 256, -1)
    ]
    consumer.input_tiles = [
        _compute_tile(consumer, "consumer", 0, 0, 8, 128, 0),
        _compute_tile(consumer, "consumer_2", 0, 128, 8, 128, 0),
    ]

    assign_canonical_cache_tiles([producer, consumer])

    producer_accesses = producer.output_tiles[0].cache_accesses
    assert len(producer_accesses) == 2
    assert set(producer_accesses) == {
        CacheTileAccess("section_output_0_r0_8_c0_128", 1024),
        CacheTileAccess("section_output_0_r0_8_c128_256", 1024),
    }
    assert consumer.input_tiles[0].cache_accesses == [producer_accesses[0]]
    assert consumer.input_tiles[1].cache_accesses == [producer_accesses[1]]


def test_single_input_dependency_resolves_historical_aiv_input_bias():
    producer = SimpleNamespace(bias=0, input_dependency={}, input_tiles=[], output_tiles=[], transpose=None)
    consumer = SimpleNamespace(bias=1, input_dependency={0: 0}, input_tiles=[], output_tiles=[], transpose=None)
    producer.output_tiles = [
        _compute_tile(producer, "producer", 0, 0, 8, 128, -1)
    ]
    consumer.input_tiles = [
        _compute_tile(consumer, "consumer", 0, 0, 8, 128, 1)
    ]

    assign_canonical_cache_tiles([producer, consumer])

    assert consumer.input_tiles[0].cache_accesses == producer.output_tiles[0].cache_accesses


def test_dependency_fallback_does_not_guess_among_multiple_input_streams():
    producer = SimpleNamespace(bias=0, input_dependency={}, input_tiles=[], output_tiles=[], transpose=None)
    consumer = SimpleNamespace(bias=1, input_dependency={2: 0}, input_tiles=[], output_tiles=[], transpose=None)
    producer.output_tiles = [
        _compute_tile(producer, "producer", 0, 0, 8, 128, -1)
    ]
    consumer.input_tiles = [
        _compute_tile(consumer, "consumer_0", 0, 0, 8, 128, 0),
        _compute_tile(consumer, "consumer_1", 0, 0, 8, 128, 1),
    ]

    assign_canonical_cache_tiles([producer, consumer])

    assert consumer.input_tiles[0].cache_accesses[0].key == "consumer_0"
    assert consumer.input_tiles[1].cache_accesses[0].key == "consumer_1"


def test_transposed_dependency_maps_back_to_producer_coordinates():
    producer = SimpleNamespace(bias=0, input_dependency={}, input_tiles=[], output_tiles=[], transpose=None)
    consumer = SimpleNamespace(bias=1, input_dependency={0: 0}, input_tiles=[], output_tiles=[], transpose={0})
    producer.output_tiles = [
        _compute_tile(producer, "producer", 0, 0, 8, 128, -1)
    ]
    consumer.input_tiles = [
        _compute_tile(consumer, "consumer", 0, 0, 128, 8, 0)
    ]

    assign_canonical_cache_tiles([producer, consumer])

    assert consumer.input_tiles[0].cache_accesses == producer.output_tiles[0].cache_accesses


@pytest.mark.parametrize("model", ["legacy", "sdcm"])
def test_cross_section_retile_hits_in_both_l2_models(model):
    producer = SimpleNamespace(bias=0, input_dependency={}, input_tiles=[], output_tiles=[], transpose=None)
    consumer = SimpleNamespace(bias=1, input_dependency={0: 0}, input_tiles=[], output_tiles=[], transpose=None)
    producer.output_tiles = [
        _compute_tile(producer, "producer", 0, 0, 8, 256, -1)
    ]
    consumer.input_tiles = [
        _compute_tile(consumer, "consumer", 0, 0, 8, 128, 0)
    ]
    assign_canonical_cache_tiles([producer, consumer])
    accesses = producer.output_tiles + consumer.input_tiles

    if model == "legacy":
        calculate_l2_hit_rate(accesses, l2_cache_size=4096)
    else:
        calculate_l2_hit_probability(
            accesses, effective_capacity_bytes=4096, associativity=4
        )

    assert consumer.input_tiles[0].l2_hit_prob == 1.0


@pytest.mark.parametrize("model", ["legacy", "sdcm"])
def test_compute_tile_aggregates_partial_canonical_tile_hits(model):
    producer = SimpleNamespace(bias=0, input_dependency={}, input_tiles=[], output_tiles=[], transpose=None)
    consumer = SimpleNamespace(bias=1, input_dependency={0: 0}, input_tiles=[], output_tiles=[], transpose=None)
    producer.output_tiles = [
        _compute_tile(producer, "producer", 0, 0, 8, 128, -1)
    ]
    consumer.input_tiles = [
        _compute_tile(consumer, "consumer", 0, 0, 8, 256, 0)
    ]
    # This second producer tile creates the common 128-column grid, but is not
    # part of the access stream below. The consumer therefore hits one of its
    # two equally sized canonical cache tiles.
    producer.output_tiles.append(
        _compute_tile(producer, "unaccessed_producer", 0, 128, 8, 128, -1)
    )
    assign_canonical_cache_tiles([producer, consumer])
    accesses = [producer.output_tiles[0], consumer.input_tiles[0]]

    if model == "legacy":
        calculate_l2_hit_rate(accesses, l2_cache_size=4096)
    else:
        calculate_l2_hit_probability(
            accesses, effective_capacity_bytes=4096, associativity=4
        )

    assert consumer.input_tiles[0].l2_hit_prob == 0.5
