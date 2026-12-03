"""Explicit sparse-input identity; no fitted timing or benchmark-specific values."""

import pytest

import core.backend.evaluation.l2_evaluation as l2
from core.backend.evaluation.l2_access import canonical_groups
from core.backend.evaluation.l2_sdcm import calculate_sdcm
from core.common.entity import DType
from core.pipeline.basic_operator import OperatorInput, OperatorExtraParam

from core.common.backend_config import L2CachePolicy
from core.backend.evaluation.l2_access import UnsupportedL2Access
from ops.eng.sparse_flash_attention.a5 import EngSparseFlashAttention
from ops.eng.sparse_flash_attention.a5.access_identity import sparse_physical_rows
from tests.ut.ops.engineering_model.test_sparse_flash_attention_functional import (
    _op_input,
)
from tests.ut.ops.engineering_model.test_a5_sparse_attention_sdcm import make_operator
from tests.ut.ops.engineering_model.test_kv_quant_sparse_attn_sharedkv_functional import (
    vf_cost_stub,
)


def rows(overrides, indices, table=None):
    op = EngSparseFlashAttention(_op_input(**overrides))
    values = dict(sparse_indices_values=indices)
    if table is not None:
        values["block_table_values"] = table
    return sparse_physical_rows(op._shape_values(), values)


def test_page_reorder_duplicates_and_query_overlap():
    assert rows(
        {"s1": 2, "valid_sparse_count": 3, "actual_kv_len": 512},
        [[257, 1, 1], [1, 257, 258]],
        [[3, 0]],
    ) == ((1, 769, 769), (769, 1, 2))


def test_contiguous_batch_allocations_are_distinct():
    assert rows(
        {
            "b": 2,
            "s1": 1,
            "layout_kv": "BSND",
            "s2": 512,
            "actual_kv_lengths": [512, 512],
            "valid_sparse_count": 2,
        },
        [[0, 3], [0, 3]],
    ) == ((0, 3), (512, 515))


def test_packed_variable_lengths_and_empty_batch():
    assert rows(
        {
            "b": 3,
            "layout_query": "TND",
            "layout_kv": "TND",
            "t1": 3,
            "t2": 32,
            "actual_q_lengths": [1, 1, 3],
            "actual_kv_lengths": [8, 12, 32],
            "valid_sparse_count": 2,
        },
        [[1, 2], [1, 2], [3, 4]],
    ) == ((1, 2), (13, 14), (15, 16))


@pytest.mark.parametrize(
    "indices,table",
    [
        ([[-1, 0]], [[0]]),
        ([[256, 0]], [[0]]),
        ([[0, 1]], [[8]]),
        ([[0, 1]], [[]]),
        ([[True, 1]], [[0]]),
        ([[0]], [[0]]),
        ([], [[0]]),
    ],
)
def test_invalid_data_is_rejected(indices, table):
    with pytest.raises(ValueError):
        rows({"s1": 1, "valid_sparse_count": 2}, indices, table)


def test_missing_identity_is_explicitly_unsupported(vf_cost_stub):
    inp = make_operator("sfa", dict(s1=1, valid_sparse_count=3)).op_input
    inp.input_dict.pop("sparse_indices_values")
    inp.param.l2_cache = L2CachePolicy("sdcm", on_unsupported="error")
    with pytest.raises(UnsupportedL2Access, match="unresolved or invalid GM offset"):
        EngSparseFlashAttention(inp).run()
    inp.param.l2_cache = L2CachePolicy("sdcm", on_unsupported="off")
    result = EngSparseFlashAttention(inp).run()
    assert result.tuning_result["l2_cache"]["status"] == "unsupported"
    assert "unresolved or invalid GM offset" in result.tuning_result["l2_cache"]["reason"]


@pytest.mark.parametrize("n1", [16, 128])
@pytest.mark.parametrize("tokens", [1, 3, 33, 129])
def test_trace_rows_page_mapping_split_and_tail(monkeypatch, vf_cost_stub, n1, tokens):
    """Two queries; nonmonotonic/repeated rows, two-row COPY and one-row tails.

    VF duration is stubbed; actual COPY lowering, byte accounting, shared SDCM
    and all C/V lanes execute. Split-G must cover every candidate exactly once.
    """

    collected = {}
    original = l2.extract_l2_transfers

    def collect(event, metadata, attrs):
        transfers = original(event, metadata, attrs)
        for t in transfers:
            if t.storage[0] in {"key_cache", "key_rope_cache"}:
                collected[t.key] = t
        return transfers

    monkeypatch.setattr(l2, "extract_l2_transfers", collect)
    op = make_operator(
        "sfa", dict(s1=2, n1=n1, valid_sparse_count=tokens, actual_kv_len=512)
    )
    indices = [[(i // 2 * 17 + q * 5) % 512 for i in range(tokens)] for q in range(2)]
    table = [[3, 0]]
    op.op_input.input_dict.update(
        sparse_indices_values=indices, block_table_values=table
    )
    result = op.run()
    assert result.tuning_result["l2_cache"]["status"] == "modeled"
    physical = [[table[0][i // 256] * 256 + i % 256 for i in row] for row in indices]
    for name, width in [("key_cache", 1024), ("key_rope_cache", 128)]:
        transfers = [t for t in collected.values() if t.storage[0] == name]
        expected = sorted((i * width, (i + 1) * width) for row in physical for i in row)
        assert sorted(span for t in transfers for span in t.spans) == expected
        assert sum(t.bytes for t in transfers) == 2 * tokens * width
        assert all(len(t.spans) <= 2 for t in transfers)


def test_identity_changes_only_cache_path_when_sdcm_disabled(vf_cost_stub):
    times = []
    for indices in ([[0, 16, 127], [1, 30, 254]], [[1, 17, 128], [2, 31, 255]]):
        op = make_operator("sfa", dict(s1=2, valid_sparse_count=3))
        op.op_input.input_dict["sparse_indices_values"] = indices
        op.op_input.param.l2_cache = L2CachePolicy("off")
        r = op.run()
        times.append(
            (
                r.latency,
                (
                    r.data_transfer_statistics.to_dict()
                    if hasattr(r, "data_transfer_statistics")
                    else None
                ),
            )
        )
    assert times[0] == times[1]


def test_distinct_rows_remove_false_reuse(monkeypatch, vf_cost_stub):

    original = l2.extract_l2_transfers
    collected = {}

    def collect(event, metadata, attrs):
        ts = original(event, metadata, attrs)
        collected.update({t.key: t for t in ts if t.storage[0] == "key_cache"})
        return ts

    monkeypatch.setattr(l2, "extract_l2_transfers", collect)
    hits = []
    for indices in ([[0, 1, 2], [0, 1, 2]], [[0, 1, 2], [3, 4, 5]]):
        collected.clear()
        op = make_operator("sfa", dict(s1=2, valid_sparse_count=3))
        op.op_input.input_dict["sparse_indices_values"] = indices
        op.run()
        groups = canonical_groups(list(collected.values()), 128 * 1024 * 1024)
        stats = calculate_sdcm(groups, 128 * 1024 * 1024, 24).statistics
        assert stats.read_access_bytes == 6 * 1024
        hits.append(stats.read_hit_bytes)
    assert hits == [3 * 1024, 0]


def test_missing_page_table_does_not_invent_mapping():
    op = EngSparseFlashAttention(_op_input(s1=1, valid_sparse_count=2))
    assert (
        sparse_physical_rows(op._shape_values(), {"sparse_indices_values": [[0, 1]]})
        is None
    )


def test_formal_packed_metadata_resolves_batch_offsets():

    inp = OperatorInput(
        target=_op_input().target,
        input_shapes=[
            [3, 8, 512],
            [32, 1, 512],
            [32, 1, 512],
            [3, 1, 2],
            [0],
            [2],
            [2],
            [3, 8, 64],
            [32, 1, 64],
        ],
        output_shapes=[[3, 8, 512]],
        input_dtypes=[DType.BF16] * 3 + [DType.INT32] * 4 + [DType.BF16] * 2,
        output_dtypes=[DType.BF16],
        param=OperatorExtraParam(
            tuning_candidates=[
                dict(
                    layout_query="TND",
                    layout_kv="TND",
                    valid_sparse_count=2,
                    actual_q_lengths=[1, 3],
                    actual_kv_lengths=[8, 32],
                    sparse_indices_values=[[1, 2], [1, 2], [3, 4]],
                )
            ]
        ),
    )
    assert EngSparseFlashAttention(inp)._dynamic_shape_assign()[
        "SPARSE_PHYSICAL_ROWS"
    ] == ((1, 2), (9, 10), (11, 12))


@pytest.mark.parametrize("pair,event_count", [
    ([7, 19], 1), ([19, 7], 1), ([7, 7], 2),
    ([0, 2097152], 1), ([2097152, 0], 1),
    ([0, 2097153], 2), ([2097153, 0], 2),
])
def test_sparse_pair_uses_native_burst_geometry(monkeypatch, vf_cost_stub, pair, event_count):
    """Four candidates put one pair on each AIV; no compute timing is fitted."""
    collected = []
    original = l2.extract_l2_transfers

    def collect(event, metadata, attrs):
        transfers = original(event, metadata, attrs)
        collected.extend(t for t in transfers if t.storage[0] in {"key_cache", "key_rope_cache"})
        return transfers

    monkeypatch.setattr(l2, "extract_l2_transfers", collect)
    op = make_operator("sfa", dict(s1=1, layout_kv="BSND", s2=max(pair) + 1,
                                   actual_kv_lengths=[max(pair) + 1], valid_sparse_count=4))
    op.op_input.input_dict["sparse_indices_values"] = [pair * 2]
    op.run()
    # The offline L2 pass may replay an event; compare unique transfer keys.
    transfers = list({t.key: t for t in collected}.values())
    for storage, row_bytes in (("key_cache", 1024), ("key_rope_cache", 128)):
        selected = [t for t in transfers if t.storage[0] == storage]
        assert len(selected) == 2 * event_count
        assert sum(t.bytes for t in selected) == 4 * row_bytes
        assert sorted(span for t in selected for span in t.spans) == sorted(
            (row * row_bytes, (row + 1) * row_bytes) for row in pair * 2
        )
    assert all("ALIGN" in dict(t.geometry)["instruction"].upper() for t in transfers)


@pytest.mark.parametrize("lengths,active,padding", [([1, 1], (0, 2), (1, 3)),
                                                     ([1, 0, 1], (0, 4), (1, 2, 3, 5))])
def test_bsnd_padding_uses_physical_query_rows(monkeypatch, vf_cost_stub, lengths, active, padding):
    collected = []
    original = l2.extract_l2_transfers

    def collect(event, metadata, attrs):
        transfers = original(event, metadata, attrs)
        collected.extend(transfers)
        return transfers

    monkeypatch.setattr(l2, "extract_l2_transfers", collect)
    op = make_operator("sfa", dict(b=len(lengths), s1=2, n1=16, layout_kv="BSND",
                                   s2=8, actual_kv_lengths=[8] * len(lengths),
                                   actual_q_lengths=lengths, valid_sparse_count=1))
    op.op_input.input_dict["sparse_indices_values"] = [[q] for q in range(2 * len(lengths))]
    params = op._dynamic_shape_assign()
    assert params["ACTIVE_QUERY_ROWS"] == active
    assert params["PADDING_QUERY_ROWS"] == padding
    op.run()
    ts = list({t.key: t for t in collected}.values())
    queries = [t for t in ts if t.storage[0] == "query"]
    assert sorted(t.spans[0][0] // (16 * 512 * 2) for t in queries) == list(active)
    keys = [t for t in ts if t.storage[0] == "key_cache"]
    assert sorted(t.spans[0][0] // 1024 for t in keys) == [q // 2 * 8 + q for q in active]


def test_inactive_query_does_not_parse_sparse_padding(vf_cost_stub):
    inp = make_operator("sfa", dict(b=2, s1=1, layout_kv="BSND", s2=8,
                    actual_q_lengths=[1, 0], actual_kv_lengths=[8, 0], valid_sparse_count=2,
                    sparse_indices_values=[[0, 1], [0, 0]])).op_input
    op = EngSparseFlashAttention(inp)
    assert op._dynamic_shape_assign()["SPARSE_PHYSICAL_ROWS"] == ((0, 1),)
    for policy in [L2CachePolicy("off"), L2CachePolicy("sdcm")]:
        inp.param.l2_cache = policy
        op.run()


def test_formal_bsnd_rejects_cross_batch_length():
    attrs = dict(layout_query="BSND", layout_kv="BSND", actual_q_lengths=[1, 1],
                 actual_kv_lengths=[9, 8], valid_sparse_count=1,
                 sparse_indices_values=[[8], [0]])
    inp = OperatorInput(
        target=_op_input().target,
        input_shapes=[[2, 1, 8, 512], [2, 8, 1, 512], [2, 8, 1, 512],
                      [2, 1, 1, 1], [0], [2], [2], [2, 1, 8, 64], [2, 8, 1, 64]],
        output_shapes=[[2, 1, 8, 512]],
        input_dtypes=[DType.BF16] * 3 + [DType.INT32] * 4 + [DType.BF16] * 2,
        output_dtypes=[DType.BF16],
        param=OperatorExtraParam(tuning_candidates=[attrs]),
    )
    with pytest.raises(ValueError, match="actual_kv_lengths"):
        EngSparseFlashAttention(inp)._dynamic_shape_assign()
    attrs.update(actual_kv_lengths=[8, 8], sparse_indices_values=[[7], [0]])
    assert EngSparseFlashAttention(inp)._dynamic_shape_assign()["SPARSE_PHYSICAL_ROWS"] == ((7,), (8,))



def test_formal_and_dictionary_selected_count_match_actual_kv():
    attrs = dict(layout_query="BSND", layout_kv="BSND", actual_q_lengths=[1],
                 actual_kv_lengths=[2], valid_sparse_count=4,
                 sparse_indices_values=[[0, 1, 0, 1]])
    formal = OperatorInput(
        target=_op_input().target,
        input_shapes=[[1, 1, 8, 512], [1, 8, 1, 512], [1, 8, 1, 512],
                      [1, 1, 1, 4], [0], [1], [1], [1, 1, 8, 64], [1, 8, 1, 64]],
        output_shapes=[[1, 1, 8, 512]],
        input_dtypes=[DType.BF16] * 3 + [DType.INT32] * 4 + [DType.BF16] * 2,
        output_dtypes=[DType.BF16],
        param=OperatorExtraParam(tuning_candidates=[attrs]),
    )
    dictionary = _op_input(b=1, s1=1, n1=8, s2=8, sparse_size=4, **attrs)
    a, b = [EngSparseFlashAttention(inp)._dynamic_shape_assign() for inp in (formal, dictionary)]
    for key in ("Q_ITEMS", "ACTIVE_QUERY_ROWS", "PADDING_QUERY_ROWS", "SELECTED_K", "SPARSE_PHYSICAL_ROWS"):
        assert a[key] == b[key]
    assert a["SELECTED_K"] == 2


@pytest.mark.parametrize("lengths", [{}, {"actual_kv_lengths": [128, 256]},
    {"actual_q_lengths": [1, 3], "actual_kv_lengths": [128, 256]}])
def test_formal_tnd_requires_batch_boundaries(lengths):
    attrs = dict(layout_query="TND", layout_kv="TND", valid_sparse_count=128, **lengths)
    inp = OperatorInput(
        target=_op_input().target,
        input_shapes=[[3, 8, 512], [256, 1, 512], [256, 1, 512],
                      [3, 1, 128], [0], [2], [2], [3, 8, 64], [256, 1, 64]],
        output_shapes=[[3, 8, 512]],
        input_dtypes=[DType.BF16] * 3 + [DType.INT32] * 4 + [DType.BF16] * 2,
        output_dtypes=[DType.BF16],
        param=OperatorExtraParam(tuning_candidates=[attrs]),
    )
    op = EngSparseFlashAttention(inp)
    if "actual_q_lengths" not in lengths:
        with pytest.raises(ValueError, match="actual_q_lengths.*required"):
            op._input_check()
    else:
        op._input_check()
        params = op._dynamic_shape_assign()
        assert params["Q_ITEMS"] == 3
        assert params["SELECTED_K"] == 128
        assert params["HAS_KV"] == 1


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("explicit_indices", [False, True])
@pytest.mark.parametrize("length", [None, 256, 257])
def test_paged_actual_lengths_are_required_in_both_inputs(batch, explicit_indices, length):
    """Keep pool/table/shape fixed; vary only actual lengths and address values."""
    attrs = dict(layout_query="BSND", layout_kv="PA_BSND", valid_sparse_count=4)
    if length is not None:
        attrs["actual_kv_lengths"] = [length] * batch
    if explicit_indices:
        attrs["sparse_indices_values"] = [[0, 1, 2, 3]] * batch
    formal = OperatorInput(
        target=_op_input().target,
        input_shapes=[[batch, 1, 8, 512], [8, 256, 1, 512], [8, 256, 1, 512],
                      [batch, 1, 1, 4], [batch, 1], [batch], [batch],
                      [batch, 1, 8, 64], [8, 256, 1, 64]],
        output_shapes=[[batch, 1, 8, 512]],
        input_dtypes=[DType.BF16] * 3 + [DType.INT32] * 4 + [DType.BF16] * 2,
        output_dtypes=[DType.BF16],
        param=OperatorExtraParam(tuning_candidates=[attrs]),
    )
    dictionary = _op_input(b=batch, s1=1, n1=8, block_num=8, block_size=256,
                           max_blocks=1, sparse_size=4, **attrs)
    dictionary.input_dict.pop("actual_kv_len")
    for inp in (formal, dictionary):
        op = EngSparseFlashAttention(inp)
        if length is None:
            with pytest.raises(ValueError, match="actual_kv_lengths.*required"):
                op._input_check()
        elif length == 257:
            with pytest.raises(ValueError, match="actual_kv_lengths.*capacity"):
                op._input_check()
        else:
            op._input_check()
            params = op._dynamic_shape_assign()
            assert params["SELECTED_K"] == 4
            # Actual lengths are known; the page-table values are still absent.
            assert params["SPARSE_ROWS_KNOWN"] == 0


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("missing", ["actual_q_lengths", "actual_kv_lengths"])
@pytest.mark.parametrize("explicit_indices", [False, True])
def test_packed_length_defaults_match_between_inputs(batch, missing, explicit_indices):
    attrs = dict(layout_query="TND", layout_kv="TND", valid_sparse_count=4,
                 actual_q_lengths=list(range(1, batch + 1)),
                 actual_kv_lengths=[8 * (i + 1) for i in range(batch)])
    attrs.pop(missing)
    if explicit_indices:
        attrs["sparse_indices_values"] = [[0, 1, 2, 3]] * batch
    formal = OperatorInput(
        target=_op_input().target,
        input_shapes=[[batch, 8, 512], [batch * 8, 1, 512], [batch * 8, 1, 512],
                      [batch, 1, 4], [0], [batch], [batch],
                      [batch, 8, 64], [batch * 8, 1, 64]],
        output_shapes=[[batch, 8, 512]],
        input_dtypes=[DType.BF16] * 3 + [DType.INT32] * 4 + [DType.BF16] * 2,
        output_dtypes=[DType.BF16],
        param=OperatorExtraParam(tuning_candidates=[attrs]),
    )
    dictionary = _op_input(b=batch, t1=batch, t2=batch * 8, n1=8, sparse_size=4, **attrs)
    results = []
    for inp in (formal, dictionary):
        op = EngSparseFlashAttention(inp)
        if batch > 1:
            with pytest.raises(ValueError, match=missing + ".*required"):
                op._input_check()
        else:
            op._input_check()
            results.append(op._dynamic_shape_assign())
    if results:
        for key in ("Q_ITEMS", "SELECTED_K", "ACTIVE_QUERY_ROWS", "SPARSE_PHYSICAL_ROWS"):
            assert results[0][key] == results[1][key]
