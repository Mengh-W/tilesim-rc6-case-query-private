"""Real VFSim + SDCM regressions on the bundled 950PR_9579 configuration."""
from dataclasses import replace
import ast

import pytest

import core.backend.evaluation.l2_evaluation as l2
from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import L2CachePolicy
from ops.eng.kv_quant_sparse_attn_sharedkv.a5 import EngKvQuantSparseAttnSharedkv
from ops.eng.sparse_flash_attention.a5 import EngSparseFlashAttention
from tests.ut.ops.engineering_model.test_kv_quant_sparse_attn_sharedkv_functional import _input as kv_input
from tests.ut.ops.engineering_model.test_kv_quant_sparse_attn_sharedkv_functional import vf_cost_stub
from tests.ut.ops.engineering_model.test_sparse_flash_attention_functional import _op_input as sfa_input


CASES = [
    ("sfa_paged", "sfa", {"s1": 1, "valid_sparse_count": 128}),
    ("sfa_split_tail", "sfa", {"s1": 1, "n1": 128, "valid_sparse_count": 33, "dtype": "float16"}),
    ("sfa_bsnd_multi", "sfa", {"s1": 1, "n1": 8, "layout_kv": "BSND", "s2": 512,
                                "sparse_size": 384, "valid_sparse_count": 384, "actual_kv_lengths": [512]}),
    ("sfa_tnd_lse", "sfa", {"layout_query": "TND", "layout_kv": "TND", "t1": 2, "t2": 256,
                             "actual_q_lengths": [2], "actual_kv_lengths": [256], "n1": 8,
                             "valid_sparse_count": 128, "return_softmax_lse": True}),
    ("sfa_reused_core", "sfa", {"s1": 3, "n1": 8, "valid_sparse_count": 128}),
    ("sfa_split_multi_reuse", "sfa", {"s1": 4, "n1": 128, "sparse_size": 385,
                                      "valid_sparse_count": 385, "s2": 512,
                                      "actual_kv_lengths": [512]}),
    ("kv_swa", "kv", {}),
    ("kv_swa_split", "kv", {"n1": 128}),
    ("kv_hif8", "kv", {"kv_quant_mode": 10, "kv_dtype": "HIFLOAT8"}),
    ("kv_cfa", "kv", {"has_cmp": True, "cmp_ratio": 4, "cmp_selected_tokens": 128}),
    ("kv_scfa_split", "kv", {"has_cmp": True, "has_sparse": True, "cmp_ratio": 4,
                              "sparse_count": 128, "cmp_selected_tokens": 128, "n1": 128}),
    ("kv_scfa_multi", "kv", {"has_cmp": True, "has_sparse": True, "cmp_ratio": 4,
                              "sparse_count": 512, "cmp_selected_tokens": 512}),
    ("kv_reused_core", "kv", {"s1": 3}),
    ("kv_swa_tail", "kv", {"ori_selected_tokens": 33}),
    ("kv_actual_length_tail", "kv", {"actual_kv_lengths": [33]}),
    ("kv_swa_split_tail", "kv", {"ori_selected_tokens": 33, "n1": 128}),
    ("kv_scfa_tail", "kv", {"has_cmp": True, "has_sparse": True, "cmp_ratio": 4,
                             "sparse_count": 129, "cmp_selected_tokens": 129}),
    ("kv_scfa_split_tail", "kv", {"has_cmp": True, "has_sparse": True, "cmp_ratio": 4,
                                   "sparse_count": 129, "cmp_selected_tokens": 129, "n1": 128}),
    ("kv_split_slot_reuse", "kv", {"s1": 4, "n1": 128, "ori_selected_tokens": 33}),
    ("kv_split_multi_reuse", "kv", {"s1": 2, "n1": 128, "has_cmp": True,
                                    "cmp_ratio": 4, "cmp_selected_tokens": 385}),
]


def make_operator(kind, overrides, *, target=None, on_unsupported="error", copy_overlap=True):
    target = target or BuiltinHardwareTarget(ArchName.N950PR_9579, aic_core_num=2, aiv_core_num=4)
    factory, cls = (sfa_input, EngSparseFlashAttention) if kind == "sfa" else (kv_input, EngKvQuantSparseAttnSharedkv)
    inp = replace(factory(**overrides), target=target)
    inp.param.l2_cache = L2CachePolicy("sdcm", on_unsupported=on_unsupported)
    inp.param.copy_overlap = copy_overlap
    inp.param.allow_vf_fallback = False
    op = cls(inp)
    if kind == "sfa":
        # The access-identity rework consumes explicit sparse indices and page
        # tables; provide the same identity inputs the production caller does.
        shape = op._shape_values()
        inp.input_dict["sparse_indices_values"] = [
            list(range(shape["selected_k"])) for _ in range(shape["q_total"])
        ]
        if shape["page_attention"]:
            inp.input_dict["block_table_values"] = [
                list(range(shape["max_blocks"])) for _ in range(shape["b"])
            ]
    return op


@pytest.mark.parametrize("name,kind,overrides", CASES, ids=[case[0] for case in CASES])
def test_9579_uses_sdcm_without_fallback(name, kind, overrides):
    result = make_operator(kind, overrides).run()
    cache = result.tuning_result["l2_cache"]
    assert cache["model"] == "sdcm_gcd_v1"
    assert cache["status"] == "modeled"
    assert cache["transfer_count"] > 0
    assert "effective_model" not in cache and "reason" not in cache
    assert result.l2_statistics.read_access_bytes > 0
    assert result.l2_statistics.read_hit_bytes > 0


def _assert_kv_loads(reads, timings, parts, size):
    """Each participating AIC loads one complete, possibly split, KV tile."""
    by_aic = {}
    for transfer in reads:
        row = timings[transfer.key[0]]
        assert row["task_id"] == "kvqsa_load_qk"
        by_aic.setdefault(row["cv_group"], []).extend(transfer.spans)
    assert len(by_aic) == parts
    for spans in by_aic.values():
        cursor = 0
        for start, end in sorted(spans):
            assert start == cursor and end > start
            cursor = end
        assert cursor == size


@pytest.mark.parametrize("kind", ["sfa", "kv", "kv_split"])
@pytest.mark.parametrize("copy_overlap", [False, True])
def test_workspace_read_matches_producer_physical_addresses(monkeypatch, kind, copy_overlap):
    collected = {}
    original = l2.extract_l2_transfers

    def collect(event, *args, **kwargs):
        transfers = original(event, *args, **kwargs)
        collected[event.id] = transfers
        return transfers

    monkeypatch.setattr(l2, "extract_l2_transfers", collect)
    overrides = {"s1": 1, "valid_sparse_count": 128} if kind == "sfa" else {"n1": 128 if kind == "kv_split" else 64}
    # Also exercise the production compatibility policy: success must be modeled,
    # even when fallback would have been permitted.
    op = make_operator("sfa" if kind == "sfa" else "kv", overrides,
                       on_unsupported="off", copy_overlap=copy_overlap)
    if not copy_overlap:
        # The baseline scheduler has no shared-HBM service layer.
        op.op_input.hardware.config.performance_models["bandwidth"].pop("shared_hbm")
    result = op.run()
    assert result.tuning_result["l2_cache"]["status"] == "modeled"
    workspace = "sfa_v0_res_workspace" if kind == "sfa" else "kvqsa_v0_workspace"
    transfers = [t for group in collected.values() for t in group if t.storage[0] == workspace]
    writes = [t for t in transfers if t.kind == "write"]
    reads = [t for t in transfers if t.kind == "read"]
    workers = 4 if kind == "kv_split" else 2
    timings = {row["event_id"]: row for row in result.trace}
    assert len({t.storage for t in transfers}) == 1
    size = 128 * (576 if kind == "sfa" else 512) * 2
    if kind == "sfa":
        assert len(writes) == workers
        assert len(reads) == 1
        assert sorted(t.spans for t in writes) == [((i * size // workers, (i + 1) * size // workers),) for i in range(workers)]
        assert all(t.spans == ((0, size),) for t in reads)
    else:
        assert len(writes) == 8  # 128 rows, copied in chunks of 16
        spans = sorted(span for t in writes for span in t.spans)
        assert spans[0][0] == 0 and spans[-1][1] == size
        assert all(left[1] == right[0] for left, right in zip(spans, spans[1:]))
        _assert_kv_loads(reads, timings, workers // 2, size)
    last_write = max(timings[t.key[0]]["end"] for t in writes)
    assert all(timings[t.key[0]]["start"] >= last_write - 1e-12 for t in reads)


@pytest.mark.parametrize("n1", [64, 128])
@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 16, 17, 32, 33, 127, 128, 129])
@pytest.mark.parametrize("compressed", [False, True])
def test_kv_tail_and_split_workspace_address_contract(monkeypatch, vf_cost_stub, n1, tokens, compressed):
    """Isolate addresses with a VF duration stub; DMA and SDCM execute normally."""
    collected = {}
    original = l2.extract_l2_transfers

    def collect(event, *args, **kwargs):
        transfers = original(event, *args, **kwargs)
        index = ast.literal_eval(event.subtask_id[event.subtask_id.index("("):])
        collected[event.id] = (event.task_id, index, transfers)
        return transfers

    monkeypatch.setattr(l2, "extract_l2_transfers", collect)
    overrides = {"s1": 3, "n1": n1}
    if compressed:
        overrides.update(has_cmp=True, has_sparse=True, cmp_ratio=4,
                         cmp_selected_tokens=tokens, sparse_count=tokens)
    else:
        overrides["ori_selected_tokens"] = tokens
    # Two independent workspace groups, with both Split-G pairing and reuse.
    target = BuiltinHardwareTarget(ArchName.N950PR_9579, aic_core_num=4, aiv_core_num=8)
    op = make_operator("kv", overrides, target=target)
    result = op.run()
    assert result.tuning_result["l2_cache"]["status"] == "modeled"
    tiling = op.tiling
    groups = 4 // tiling.g_parts
    by_tile = {}
    for task, index, transfers in collected.values():
        q, gp, kb = index[:3]
        if task == "kvqsa_dequant_cmp":
            kb += tiling.ori_tiles
        for transfer in transfers:
            if transfer.storage[0] == "kvqsa_v0_workspace":
                by_tile.setdefault((q, kb), []).append(transfer)
    assert len(by_tile) == 3 * tiling.total_tiles
    timings = {row["event_id"]: row for row in result.trace}
    for (q, kb), transfers in by_tile.items():
        writes = sorted(span for t in transfers if t.kind == "write" for span in t.spans)
        reads = [t for t in transfers if t.kind == "read"]
        # Physical group is shared by paired AICs; only three stages per group
        # exist, including when later queries reuse this group.
        slot = (q % groups) * 3 + ((q // groups) * tiling.total_tiles + kb) % 3
        cv = q % groups if tiling.g_parts == 1 else None
        assert {t.storage for t in transfers} == {("kvqsa_v0_workspace", cv, slot)}
        tile_tokens = min(128, (tiling.ori_tokens - kb * 128) if kb < tiling.ori_tiles
                          else (tiling.cmp_tokens - (kb - tiling.ori_tiles) * 128))
        aligned_rows = (tile_tokens + 15) // 16 * 16
        # Native NZ layout: 32 feature blocks of 16 bf16 elements per row.
        # Only valid rows are written; each feature block has its own padding.
        merged = []
        for start, end in writes:
            assert end > start
            if merged and start == merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
            else:
                assert not merged or start > merged[-1][1]  # no overlapping writers
                merged.append((start, end))
        size = aligned_rows * 512 * 2
        expected = ([(0, size)] if tile_tokens == aligned_rows else
                    [(feature * aligned_rows * 32, (feature * aligned_rows + tile_tokens) * 32)
                     for feature in range(32)])
        assert merged == expected
        assert sum(end - start for start, end in writes) == tile_tokens * 512 * 2
        _assert_kv_loads(reads, timings, tiling.g_parts, size)
        last_write = max(timings[t.key[0]]["end"] for t in transfers if t.kind == "write")
        assert all(timings[t.key[0]]["start"] >= last_write - 1e-12 for t in reads)


@pytest.mark.parametrize("kind,n1", [("sfa", 8), ("sfa", 128), ("kv", 64), ("kv", 128)])
@pytest.mark.parametrize("tokens", [33, 128, 385])
def test_workspace_slot_reuse_waits_for_previous_readers(monkeypatch, vf_cost_stub, kind, n1, tokens):
    """Check byte coverage and inter-tile lifetimes with real DMA/SDCM costs."""
    workspace = "sfa_v0_res_workspace" if kind == "sfa" else "kvqsa_v0_workspace"
    collected = {}
    original = l2.extract_l2_transfers

    def collect(event, *args, **kwargs):
        transfers = original(event, *args, **kwargs)
        selected = [t for t in transfers if t.storage[0] == workspace]
        if selected:
            q, gp, kb = ast.literal_eval(event.subtask_id[event.subtask_id.index("("):])[:3]
            if event.task_id == "kvqsa_dequant_cmp":
                kb += op.tiling.ori_tiles
            collected[event.id] = (q, kb, selected)
            assert all("cache_parent_bounds" not in region.attrs
                       for region in event.reads + event.writes)
        return transfers

    monkeypatch.setattr(l2, "extract_l2_transfers", collect)
    overrides = {"s1": 13, "n1": n1}
    if kind == "sfa":
        overrides.update(sparse_size=max(128, tokens), valid_sparse_count=tokens,
                         s2=512, actual_kv_lengths=[512])
    elif tokens <= 128:
        overrides["ori_selected_tokens"] = tokens
    else:
        overrides.update(has_cmp=True, cmp_ratio=4, cmp_selected_tokens=tokens)
    # Four independent groups, including four Split-G pairs; 13 queries wrap
    # every three-stage ring even when each query has only a single tile.
    parts = 2 if n1 == 128 else 1
    target = BuiltinHardwareTarget(ArchName.N950PR_9579,
                                  aic_core_num=4 * parts, aiv_core_num=8 * parts)
    op = make_operator(kind, overrides, target=target)
    op.output_options.retain_analysis_inputs = True
    result = op.run()
    assert result.tuning_result["l2_cache"]["status"] == "modeled"
    pipe = next(ch for ch in result.mir_inputs[0].module.funcs[0].channels
                if ch.attrs["workspace"] == workspace)
    per_cv = kind == "kv" and parts == 1
    assert (pipe.bind, pipe.capacity) == (("same_cv_group", 3) if per_cv else ("global", 4 * 3))
    assert (pipe.producers, pipe.fanout, pipe.attrs["fixed_slots"]) == (2 * parts, parts, True)
    timings = {row["event_id"]: row for row in result.trace}
    by_tile = {}
    for q, kb, transfers in collected.values():
        by_tile.setdefault((q, kb), []).extend(transfers)
    tile_count = (tokens + 127) // 128 if kind == "sfa" else op.tiling.total_tiles
    assert len(by_tile) == 13 * tile_count
    lifetimes = {}
    for (q, kb), transfers in by_tile.items():
        slot = (q % 4) * 3 + ((q // 4) * tile_count + kb) % 3
        cv = q % 4 if per_cv else None
        assert {t.storage for t in transfers} == {(workspace, cv, slot)}
        reads = [t for t in transfers if t.kind == "read"]
        writes = [t for t in transfers if t.kind == "write"]
        assert reads and writes
        first_write = min(timings[t.key[0]]["start"] for t in writes)
        last_write = max(timings[t.key[0]]["end"] for t in writes)
        assert min(timings[t.key[0]]["start"] for t in reads) >= last_write - 1e-12
        last_read = max(timings[t.key[0]]["end"] for t in reads)
        lifetimes.setdefault(slot, []).append((first_write, last_read))
        if kind == "sfa":
            size = min(128, tokens - kb * 128) * 576 * 2
            spans = sorted(span for t in writes for span in t.spans)
            assert spans[0][0] == 0 and spans[-1][1] == size
            assert all(left[1] == right[0] for left, right in zip(spans, spans[1:]))
            assert len(reads) == parts
            assert all(t.spans == ((0, size),) for t in reads)
        else:
            count = (min(128, op.tiling.ori_tokens - kb * 128) if kb < op.tiling.ori_tiles
                     else min(128, op.tiling.cmp_tokens - (kb - op.tiling.ori_tiles) * 128))
            size = ((count + 15) // 16 * 16) * 512 * 2
            assert sum(end - start for t in writes for start, end in t.spans) == count * 512 * 2
            assert all(0 <= start < end <= size for t in writes for start, end in t.spans)
            _assert_kv_loads(reads, timings, parts, size)
    _assert_slot_reuse(lifetimes)


def _assert_slot_reuse(lifetimes):
    assert any(len(uses) > 1 for uses in lifetimes.values())
    for uses in lifetimes.values():
        by_start = sorted(uses)
        for (_, last_read), (next_write, _) in zip(by_start, by_start[1:]):
            assert next_write >= last_read - 1e-12


@pytest.mark.parametrize("n1", [64, 128])
def test_kv_bmms_reuse_loaded_l1_tile(monkeypatch, vf_cost_stub, n1):
    """Trace physical L1 views and reject reuse while either BMM still reads."""
    accesses = {}
    original = l2.extract_l2_transfers
    slot_elems = 128 * 512

    def collect(event, *args, **kwargs):
        for regions, direction in ((event.writes, "write"), (event.reads, "read")):
            for region in regions:
                if region.attrs.get("workspace") == "kvqsa_l1_kv":
                    assert region.mem_loc.value == "L1" and region.dtype == "bfloat16"
                    assert region.attrs["raw_shape"] == (slot_elems,)
                    slot = region.attrs["workspace_slot"]
                    start, = region.offsets
                    q, gp, kb = ast.literal_eval(event.subtask_id[event.subtask_id.index("("):])[:3]
                    assert event.attrs["cv_group"] == (q % groups) * parts + gp
                    accesses[event.id] = (event.attrs["cv_group"], q, kb, slot, event.task_id,
                                          direction, start, start + region.sizes[0])
        return original(event, *args, **kwargs)

    parts = n1 // 64
    groups = 2 // parts
    monkeypatch.setattr(l2, "extract_l2_transfers", collect)
    op = make_operator("kv", {"s1": 4, "n1": n1, "has_cmp": True, "cmp_ratio": 4,
                              "cmp_selected_tokens": 257})
    op.output_options.retain_analysis_inputs = True
    result = op.run()
    l1_pipe = next(ch for ch in result.mir_inputs[0].module.funcs[0].channels if ch.name == "kv_l1_pipe")
    assert (l1_pipe.capacity, l1_pipe.fanout, l1_pipe.bind) == (3, 2, "same_cv_group")
    assert l1_pipe.capacity * slot_elems * 2 == 384 * 1024
    by_tile = {}
    for event_id, (cv, q, kb, slot, stage, direction, start, end) in accesses.items():
        ordinal = (q // groups) * op.tiling.total_tiles + kb
        assert slot == ordinal % 3
        assert direction == ("write" if stage == "kvqsa_load_qk" else "read")
        by_tile.setdefault((cv, q, kb), {}).setdefault(stage, []).append((start, end, event_id))
    assert len(by_tile) == 4 * op.tiling.total_tiles * parts
    timings = {row["event_id"]: row for row in result.trace}
    lifetimes = {}
    for (cv, q, kb), stages in by_tile.items():
        assert set(stages) == {"kvqsa_load_qk", "kvqsa_bmm1", "kvqsa_bmm2"}
        tokens = (op.tiling.ori_tokens - kb * 128 if kb < op.tiling.ori_tiles
                  else op.tiling.cmp_tokens - (kb - op.tiling.ori_tiles) * 128)
        active_elems = (min(tokens, 128) + 15) // 16 * 16 * 512
        for spans in stages.values():
            cursor = 0
            for start, end, event_id in sorted(spans):
                assert start == cursor and end > start
                cursor = end
            assert cursor == active_elems
        loads = [timings[event_id] for _, _, event_id in stages["kvqsa_load_qk"]]
        reads = [timings[event_id] for stage in ("kvqsa_bmm1", "kvqsa_bmm2")
                 for _, _, event_id in stages[stage]]
        slot = ((q // groups) * op.tiling.total_tiles + kb) % 3
        assert min(t["start"] for t in reads) >= max(t["end"] for t in loads) - 1e-12
        first_write = min(t["start"] for t in loads)
        last_read = max(t["end"] for t in reads)
        lifetimes.setdefault((cv, slot), []).append((first_write, last_read))
    _assert_slot_reuse(lifetimes)
