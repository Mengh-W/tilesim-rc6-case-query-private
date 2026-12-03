"""Algorithm, physical-address and end-to-end SDCM regressions."""
from dataclasses import replace
import importlib.util
import inspect
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest

import core.backend.evaluation.l2_evaluation as l2_evaluation
from core.arch import ArchName, BuiltinHardwareTarget
from core.arch.config import L2SDCMConfig
from core.arch.performance import BandwidthRequest
from core.backend.evaluation.l2_access import L2Transfer, canonical_groups, extract_l2_transfers, UnsupportedL2Access
from core.backend.evaluation.l2_sdcm import AccessGroup, CacheAccess, calculate_sdcm, sdcm_hit_probability
from core.backend.evaluation.l2_evaluation import SDCMDurationProvider, ordered_transfers
from core.backend.evaluation.engine import evaluate
from core.backend.evaluation.request import EvalOptions, EvaluationRequest
from core.backend.planning import DefaultExecutionPlanner
from core.common.backend_config import BackendConfig, EvalConfig, CostModelSelection, L2CachePolicy, resolve_backend
from core.common.entity import CoreType, CoreUnit, DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.dsl import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.effects import TensorRegion
from core.frontend.ir.mir.event_view import Event, EventTiming, ResourceId
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput


def backend(suite="plain", enabled=True):
    return resolve_backend(BackendConfig(
        target=BuiltinHardwareTarget(ArchName.N910B3),
        costmodel=CostModelSelection(suite=suite, fallback_suite=None),
        eval_config=EvalConfig(l2_cache=L2CachePolicy("sdcm" if enabled else "off"))))


def load_reference():
    name = "_sdcm_source_reference"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / "fixtures" / "sdcm_reference.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def test_random_grouped_stream_matches_source_to_1e12():
    reference = load_reference()
    rng = random.Random(9031)
    for case in range(80):
        sizes = {key: rng.choice([1, 2, 4, 8, 12]) for key in range(15)}
        groups, tiles = [], []
        for i in range(rng.randrange(0, 160)):
            keys = rng.sample(list(sizes), rng.randrange(1, 5))
            kind = rng.choice(["read", "write"])
            weight = rng.choice([1, 1, 3])
            accesses = tuple(CacheAccess(k, sizes[k]) for k in keys)
            groups.append(AccessGroup(i, kind, accesses, weight))
            tiles.append(SimpleNamespace(cache_accesses=[reference.CacheTileAccess(k, sizes[k]) for k in keys],
                                         input_bias=0 if kind == "read" else -1, cache_stat_weight=weight))
        capacity = rng.choice([8, 16, 64, 128])
        ways = rng.choice([1, 2, 4, 24])
        old_rate = reference.calculate_l2_hit_probability(tiles, capacity, ways)
        actual = calculate_sdcm(groups, capacity, ways)
        assert actual.statistics.hit_rate == pytest.approx(old_rate, abs=1e-12, rel=0)
        for i, tile in enumerate(tiles):
            assert actual.accesses[i].probability == pytest.approx(tile.l2_hit_prob, abs=1e-12, rel=0)


def test_empty_stream_and_empty_group():
    assert calculate_sdcm([], 64, 4).statistics.hit_rate == 0
    result = calculate_sdcm([AccessGroup("empty", "read", ())], 64, 4)
    assert result.accesses["empty"].probability == 0
    assert result.statistics.read_access_bytes == 0


def test_reuse_from_interleaved_previous_groups_preserves_hit_byte_order():
    a, b, c = CacheAccess("a", 1), CacheAccess("b", 1), CacheAccess("c", 2)
    d, empty = CacheAccess("d", 3), CacheAccess("empty", 0)
    groups = [
        AccessGroup(0, "write", (a, c, empty)),
        AccessGroup(1, "write", (b,)),
        AccessGroup(2, "write", (d,)),
        AccessGroup(3, "read", (a, b, c, empty), weight=0.5),
        AccessGroup(4, "read", (d,)),
    ]
    result = calculate_sdcm(groups, capacity_bytes=11, associativity=2)
    # a and c share a previous position; b falls between them in the byte sum.
    prob_ac = sdcm_hit_probability(4, 2, 11)
    prob_b = sdcm_hit_probability(3, 2, 11)
    hit_bytes = prob_ac + prob_b + 2 * prob_ac
    assert result.accesses[3].hit_bytes == hit_bytes
    assert result.accesses[4].hit_bytes == 3 * prob_ac
    assert result.statistics.read_hit_bytes == hit_bytes * 0.5 + 3 * prob_ac


def copy_event(event_id=0, *, offset=0, size=64, memory=MemLoc.UB):
    return Event(event_id, TileOpCode.COPY, ResourceId(CoreUnit.AIV_MTE2, 0, 0),
                 reads=[TensorRegion("A", (offset,), (size,), MemLoc.GM, DType.FP16)],
                 writes=[TensorRegion("local", (0,), (size,), memory, DType.FP16)],
                 duration_model_key="COPY")


def test_partial_retile_cross_core_and_write_pollution():
    stream = [L2Transfer((0,0), "write", ("A",), ((0,64),), ()),
              L2Transfer((1,0), "read", ("A",), ((0,128),), ()),
              L2Transfer((2,0), "read", ("different",), ((0,128),), ())]
    result = calculate_sdcm(canonical_groups(stream, 1024), 1024, 4)
    assert result.accesses[(1,0)].probability == .5
    assert result.accesses[(2,0)].probability == 0
    assert result.statistics.read_access_bytes == 256
    assert result.statistics.hit_rate == .25


def test_oversized_canonical_block_rejected():
    stream = [L2Transfer((7,0), "read", ("A",), ((0,65),), ())]
    with pytest.raises(UnsupportedL2Access, match="event 7.*capacity"):
        canonical_groups(stream, 64)


def test_workspace_physical_identity_ignores_token_with_explicit_slot():
    p = SDCMDurationProvider(backend())
    for i in range(2):
        e = copy_event(i)
        e.reads[0] = replace(e.reads[0], alias_set=f"workspace:token={i}", attrs={
            "workspace": "workspace", "workspace_slot": 1, "token": i, "cache_cv_group": 0})
        p.estimate(e)
    assert p.transfers[0][0].storage == p.transfers[1][0].storage
    e = copy_event(2)
    e.reads[0] = replace(e.reads[0], attrs={"workspace": "workspace", "token": 2})
    with pytest.raises(UnsupportedL2Access, match="physical slot"):
        p.estimate(e)


def test_transposed_physical_view_matches_original_storage():
    p = SDCMDurationProvider(backend())
    e = copy_event()
    e.reads[0] = TensorRegion("view", (0,1), (4,1), MemLoc.GM, DType.FP16,
                             alias_set="A", attrs={"byte_strides": (2,8)})
    e.writes[0] = replace(e.writes[0], sizes=(4,1), offsets=(0,0))
    p.estimate(e)
    assert p.transfers[0][0].spans == ((8,16),)


def test_scalar_gm_address_and_valid_extent():
    p = SDCMDurationProvider(backend())
    scalar = copy_event(size=64)
    scalar.reads[0] = replace(scalar.reads[0], offsets=(8,), sizes=(1,))
    p.estimate(scalar)
    assert p.transfers[0][0].spans == ((16,144),)
    tail = copy_event(1, size=64)
    tail.attrs["valid_shape"] = (13,)
    p.estimate(tail)
    assert p.transfers[1][0].spans == ((0,26),)


@pytest.mark.parametrize("h", [0, .5, 1])
def test_bandwidth_blends_full_geometry(h):
    arc = backend().hardware.config
    request = BandwidthRequest(4,256,MemLoc.GM,MemLoc.L1,CoreType.AIC,4)
    miss = arc.performance.predict_bandwidth(request).latency
    hit = arc.performance.predict_bandwidth(replace(request,src_mem=MemLoc.L2)).latency
    actual = arc.performance.predict_bandwidth(replace(request,l2_hit_probability=h)).latency
    assert actual == pytest.approx(h*hit+(1-h)*miss)
    assert arc.performance.l2_hit_rate is None


def test_duration_memo_distinguishes_probabilities_and_replay_geometry():
    p = SDCMDurationProvider(backend())
    cold = copy_event()
    p.estimate(cold)
    original = p.transfers
    from core.backend.evaluation.l2_sdcm import AccessResult
    results = []
    for h in [0,1,.5]:
        replay = SDCMDurationProvider(backend(),expected=original, probabilities={(0,0):AccessResult(128,128*h,h)})
        results.append(replay.estimate(copy_event()).latency)
        with pytest.raises(ValueError, match="geometry changed"):
            changed = SDCMDurationProvider(backend(),expected=original,probabilities={(0,0):AccessResult(128,128*h,h)})
            changed.estimate(copy_event(offset=128))
    assert results[0] != results[1]
    assert results[2] == pytest.approx(sum(results[:2])/2)
    inner = p.inner
    for h in [1,0,1]:
        e = copy_event()
        e.attrs["_l2_probabilities"] = (h,)
        assert inner.estimate(e).latency == pytest.approx(results[h])


def test_baseline_order_uses_time_not_generation_order():
    p = SDCMDurationProvider(backend())
    for i in range(3):
        p.estimate(copy_event(i))
    timings = {0:EventTiming(0,0,100,100),1:EventTiming(1,100,101,1),2:EventTiming(2,0,1,1)}
    assert [t.key for t in ordered_transfers(p,timings)] == [(0,0),(2,0),(1,0)]


@T.prim_func
def repeated_copy(A:T.Tensor((256,),"float16"), O:T.Tensor((256,),"float16")):
    with T.task("read",grid=(2,),core_type="AIV") as core:
        local = T.alloc.ub((64,),"float16")
        for i in T.serial(2):
            T.copy(A[0:64],local)
        T.copy(local,O[core*64:core*64+64])


def run_dsl(dsl=repeated_copy, *, suite="plain", trace=True, fast=False, enabled=True, dynamic_shape=None):
    b = backend(suite,enabled)
    module = dsl_to_mir(dsl, dynamic_shape)
    plan = DefaultExecutionPlanner(cv_group_num=b.cv_group_num,aiv_lanes_per_group=b.aiv_lanes_per_group).build_func(module.funcs[0])
    return evaluate(module, EvaluationRequest(backend=b,execution=plan,options=EvalOptions(
        retain_trace=trace,fast_mode=fast,critical_core_only=fast,collect_debug_timeline=trace)))


@T.prim_func
def fixed_slot_copies(A: T.Tensor((16,), "float16")):
    pipe = T.BroadcastPipe("tiles", shape=(16,), dtype="float16", mem_loc="GM",
                           capacity=3, fanout=2, bind="same_cv_group", fixed_slots=True)
    with T.task("writer", grid=(4,), core_type="AIV") as tile:
        ub = T.alloc.ub((16,), "float16")
        T.copy(A[0:16], ub)
        T.copy(ub, pipe[0:16])
        pipe.push(token=tile, slot=tile % 3)
    with T.task("slice_reader", grid=(4,), core_type="AIV") as tile:
        ub = T.alloc.ub((16,), "float16")
        pipe.pop(token=tile, consumer=0)
        T.copy(pipe[0:16], ub)
    with T.task("second_reader", grid=(4,), core_type="AIV") as tile:
        ub = T.alloc.ub((16,), "float16")
        pipe.pop(token=tile, consumer=1)
        T.copy(pipe[0:16], ub)


def test_fixed_slot_transfers_use_push_slot_and_wait_for_both_readers(monkeypatch):
    copies = {}

    def collect(event, *args, **kwargs):
        transfers = extract_l2_transfers(event, *args, **kwargs)
        for transfer in transfers:
            if transfer.storage[0] == "tiles":
                regions = event.writes if transfer.kind == "write" else event.reads
                gm = next(r for r in regions if r.attrs.get("workspace") == "tiles")
                assert gm.attrs["workspace_slot"] == transfer.storage[2]
                copies[event.subtask_id] = transfer
        return transfers

    monkeypatch.setattr(l2_evaluation, "extract_l2_transfers", collect)
    module = dsl_to_mir(fixed_slot_copies)
    b = resolve_backend(BackendConfig(
        target=BuiltinHardwareTarget(ArchName.N910B3, aic_core_num=1, aiv_core_num=2),
        costmodel=CostModelSelection(suite="plain", fallback_suite=None),
        eval_config=EvalConfig(l2_cache=L2CachePolicy("sdcm", on_unsupported="error"))))
    plan = DefaultExecutionPlanner(cv_group_num=b.cv_group_num, aiv_lanes_per_group=b.aiv_lanes_per_group)
    result = evaluate(module, EvaluationRequest(backend=b, execution=plan.build_func(module.funcs[0])))
    assert result.tuning_result["l2_cache"]["status"] == "modeled"
    timings = {row["event_id"]: row for row in result.trace}
    for tile, slot in enumerate((0, 1, 2, 0)):
        for task, kind in (("writer", "write"), ("slice_reader", "read"), ("second_reader", "read")):
            transfer = copies[f"{task}({tile},)"]
            assert transfer.kind == kind
            assert transfer.storage == ("tiles", 0, slot)
            assert transfer.spans == ((0, 32),)
    first, second = sorted((0, 3), key=lambda tile: timings[copies[f"writer({tile},)"].key[0]]["start"])
    next_write = timings[copies[f"writer({second},)"].key[0]]["start"]
    for reader in ("slice_reader", "second_reader"):
        assert timings[copies[f"{reader}({first},)"].key[0]]["end"] <= next_write


@T.prim_func
def fixed_ub_to_gm(A: T.Tensor((16,), "float16")):
    ub_pipe = T.QueuePipe("local_tiles", shape=(16,), dtype="float16", mem_loc="UB",
                          capacity=1, fixed_slots=True)
    gm_pipe = T.QueuePipe("gm_tiles", shape=(16,), dtype="float16", mem_loc="GM",
                          capacity=3, fixed_slots=True)
    with T.task("load", grid=(1,), core_type="AIV") as tile:
        T.copy(A[0:16], ub_pipe[0:16])
        ub_pipe.push(token=tile, slot=0)
    with T.task("store", grid=(1,), core_type="AIV") as tile:
        ub_pipe.pop(token=tile)
        T.copy(ub_pipe[0:16], gm_pipe[0:16])
        gm_pipe.push(token=tile, slot=2)
    with T.task("reload", grid=(1,), core_type="AIV") as tile:
        gm_pipe.pop(token=tile)
        ub = T.alloc.ub((16,), "float16")
        T.copy(gm_pipe[0:16], ub)


def test_fixed_ub_to_gm_uses_destination_slot_for_cache():
    result = run_dsl(fixed_ub_to_gm)
    assert result.l2_statistics.read_access_bytes == 64
    # Reading A is cold. Reloading the 32 bytes just written to GM slot 2 hits.
    assert result.l2_statistics.read_hit_bytes == 32


@T.prim_func
def pipe_copy_roundtrip():
    p = T.QueuePipe("gm_tiles", shape=(16,), capacity=3, fixed_slots=True)
    with T.task("writer", grid=(1,), core_type="AIV") as tile:
        ub = T.alloc.ub((16,), "float16")
        T.copy(ub, p[0:16])
        p.push(token=tile, slot=2)
    with T.task("reader", grid=(1,), core_type="AIV") as tile:
        p.pop(token=tile)
        ub = T.alloc.ub((16,), "float16")
        rows = p[0:16]
        T.copy(rows, ub)


def test_pipe_copy_roundtrip_inherits_the_published_slot():
    result = run_dsl(pipe_copy_roundtrip)
    assert result.l2_statistics.read_access_bytes == result.l2_statistics.read_hit_bytes == 32


@T.prim_func
def pipe_view_to_smaller_tile():
    p = T.QueuePipe("tile", shape=(2, 8), dtype="float32", fixed_slots=True)
    with T.task("writer", grid=(1,), core_type="AIV") as t:
        src = T.alloc.ub((2, 8), "float32")
        T.copy(src, p[0:2, 0:8])
        p.push(token=t, slot=0)
    with T.task("reader", grid=(1,), core_type="AIV") as t:
        p.pop(token=t)
        source = p.view(dtype="float16", strides=(12, 1))
        dst = T.alloc.ub((2, 4), "float16")
        T.copy(source[0:2, 0:4], dst)


@pytest.fixture
def pipe_transfer_spans(monkeypatch):
    spans = {}

    def collect(event, *args, **kwargs):
        transfers = extract_l2_transfers(event, *args, **kwargs)
        for transfer in transfers:
            spans[event.task_id, transfer.kind] = transfer.spans
        return transfers

    monkeypatch.setattr(l2_evaluation, "extract_l2_transfers", collect)
    return spans


def test_l2_pipe_view_slice_preserves_source_strides(pipe_transfer_spans):
    result = run_dsl(pipe_view_to_smaller_tile)
    assert pipe_transfer_spans["reader", "read"] == ((0, 8), (24, 32))
    assert result.l2_statistics.read_access_bytes == 16


@T.prim_func
def oversized_pipe_write():
    p = T.QueuePipe("tile", shape=(32,), dtype="float16", fixed_slots=True)
    with T.task("writer", grid=(1,), core_type="AIV") as t:
        ub = T.alloc.ub((32,), "float16")
        T.compute.data_copy(ub, dst=p[8:16], overload="count", count=32)
        p.push(token=t, slot=0)
    with T.task("reader", grid=(1,), core_type="AIV") as t:
        p.pop(token=t)
        ub = T.alloc.ub((16,), "float16")
        T.compute.data_copy(p[8:16], dst=ub, overload="count", count=16)


@pytest.mark.parametrize("cache_enabled", [False, True])
def test_pipe_dma_can_extend_beyond_declared_shape(cache_enabled, pipe_transfer_spans):
    result = run_dsl(oversized_pipe_write, suite="ascend_c_api", enabled=cache_enabled)
    if cache_enabled:
        assert pipe_transfer_spans["writer", "write"] == ((16, 80),)
        assert result.l2_statistics.write_access_bytes == 64


@pytest.mark.parametrize("address", ["slot=1", "gm_slot=2", "workspace_slot=2", 'gm_allocation="another_alloc"'])
@pytest.mark.parametrize("call", ["T.copy(ub, p[0:16])", "T.copy(rows, ub)"])
def test_dsl_pipe_copy_rejects_address_overrides(monkeypatch, address, call):
    source = inspect.getsource(pipe_copy_roundtrip).replace(call, f"{call[:-1]}, {address})")
    monkeypatch.setattr("core.frontend.dsl.ast_to_mir.inspect.getsource", lambda _: source)
    with pytest.raises(ValueError, match=f"cannot override {address.split('=')[0]}"):
        run_dsl(pipe_copy_roundtrip)


@pytest.mark.parametrize("override", ["gm_slot", "workspace_slot"])
def test_fixed_gm_slot_rejects_conflicting_copy_override(override):
    module = dsl_to_mir(fixed_ub_to_gm)
    store = next(task for task in module.funcs[0].body if getattr(task, "name", None) == "store")
    copy = next(op for op in store.body if op.op == "ts.copy")
    copy.attrs[override] = 1
    b = backend()
    plan = DefaultExecutionPlanner(cv_group_num=b.cv_group_num, aiv_lanes_per_group=b.aiv_lanes_per_group)
    with pytest.raises(ValueError, match=rf"{override}=1 conflicts with fixed slot 2"):
        evaluate(module, EvaluationRequest(backend=b, execution=plan.build_func(module.funcs[0])))


READ_START = T.define_symbol(1)


@T.prim_func
def fixed_ub_readback(A: T.Tensor((16,), "float16"), B: T.Tensor((16,), "float16")):
    p = T.QueuePipe("stage", shape=(32,), mem_loc="UB", fixed_slots=True)
    with T.task("writer", grid=(1,), core_type="AIV") as tile:
        T.copy(A[0:16], p[0:16])
        T.copy(p[READ_START:READ_START + 16], B[0:16])
        p.push(token=tile, slot=0)
    with T.task("consumer", grid=(1,), core_type="AIV") as tile:
        p.pop(token=tile)
        ub = T.alloc.ub((16,), "float16")
        T.copy(p[0:16], ub)


@pytest.mark.parametrize("read_start", [0, 16], ids=["overlapping", "disjoint"])
def test_producer_readback_obeys_range_dependencies_within_fixed_slot(monkeypatch, read_start):
    regions = {}

    def collect(event, *args, **kwargs):
        if event.task_id == "writer":
            for region in (*event.reads, *event.writes):
                if region.attrs.get("workspace") == "stage":
                    regions[event.id] = region
        return extract_l2_transfers(event, *args, **kwargs)

    monkeypatch.setattr(l2_evaluation, "extract_l2_transfers", collect)
    result = run_dsl(fixed_ub_readback, dynamic_shape={"READ_START": read_start})
    writer, readback = [row for row in result.trace if row["event_id"] in regions]
    first, second = regions[writer["event_id"]], regions[readback["event_id"]]
    assert first.storage_key == second.storage_key
    assert first.attrs["workspace_slot"] == second.attrs["workspace_slot"] == 0
    assert first.offsets == (0,)
    assert second.offsets == (read_start,)
    assert first.sizes == second.sizes == (16,)
    if read_start == 0:
        assert writer["end"] <= readback["start"]
    else:
        assert writer["resource_id"] != readback["resource_id"]
        assert max(writer["start"], readback["start"]) < min(writer["end"], readback["end"])


@T.prim_func
def add_captured_slots(A: T.Tensor((16,), "float16")):
    p = T.QueuePipe("stage", shape=(16,), mem_loc="UB", capacity=2, fixed_slots=True, bind="global")
    with T.task("writer", grid=(2,), core_type="AIV") as tile:
        T.copy(A[0:16], p[0:16])
        p.push(token=tile, slot=1 - tile)
    with T.task("combine", grid=(1,), core_type="AIV") as tile:
        p.pop(token=0)
        first = p.view(dtype="float16")
        p.pop(token=1)
        second = p.view(dtype="float16")
        combined = T.compute.add(first, second, shape=(16,))


def test_two_popped_views_keep_their_own_fixed_slots_and_dependencies(monkeypatch):
    events = {}

    def collect(event, *args, **kwargs):
        events[event.subtask_id] = event
        return extract_l2_transfers(event, *args, **kwargs)

    monkeypatch.setattr(l2_evaluation, "extract_l2_transfers", collect)
    run_dsl(add_captured_slots)
    add = events["combine(0,)"]
    assert [(r.attrs["token"], r.attrs["workspace_slot"]) for r in add.reads] == [(0, 1), (1, 0)]
    predecessors = {pred.event_id for pred in add.predecessors}
    assert {events["writer(0,)"].id, events["writer(1,)"].id} <= predecessors


def test_online_repeatability_fast_and_trace_independence():
    exact = run_dsl()
    hidden = run_dsl(trace=False,fast=True)
    repeated = run_dsl()
    assert exact.latency == hidden.latency == repeated.latency
    assert exact.l2_access_rate == hidden.l2_access_rate == .75
    assert exact.data_transfer == hidden.data_transfer
    assert not hidden.trace
    assert len([r for r in exact.trace if "l2_cache" in r]) == 6
    assert exact.tuning_result["l2_cache"]["passes"] == 1
    off = run_dsl(enabled=False)
    assert off.l2_statistics is None
    assert off.data_transfer == exact.data_transfer
    assert "l2_cache" not in off.tuning_result
    for resource, busy in exact.resource_busy_time.items():
        assert busy == pytest.approx(sum(row.get("copy_pipeline", {}).get("service_us", row["duration"]) for row in exact.trace if row["resource_id"] == resource))
    for row in exact.trace:
        assert row.get("copy_pipeline", {}).get("service_us", row["duration"]) == pytest.approx(sum(row["unit_latency"].values()))
        assert row["cycles"] == pytest.approx(row.get("copy_pipeline", {}).get("service_us", row["duration"]) * 1800)


@pytest.mark.parametrize("layout", ["BSND", "BNSD"])
def test_flash_attention_existing_api_path_has_sdcm_statistics(layout):
    from ops.eng.flash_attention.a2a3_ascend_c import EngFlashAttentionAscendC
    op = EngFlashAttentionAscendC(OperatorInput(
        target=BuiltinHardwareTarget(ArchName.N910B3),
        input_dict=dict(b=1,n=2,s1=4,s2=1104,d=64,dtype="fp16",layout=layout),
        param=OperatorExtraParam(l2_cache=L2CachePolicy("sdcm"))))
    result = op.run()
    assert 0 < result.l2_access_rate < 1
    assert result.l2_statistics.read_access_bytes > 0
    assert all("l2_cache" in row for row in result.trace
               if row["op"] in {"data_copy","data_copy_pad","fixpipe"}
               and any("GM" in path for path in row["data_transfer"]))


@pytest.mark.parametrize("capacity,ways", [(0,1),(float("inf"),1),(1,0),(1,True)])
def test_invalid_hardware_parameters(capacity,ways):
    with pytest.raises(ValueError):
        L2SDCMConfig(capacity,ways)


def test_composition_uses_byte_weighted_counters():
    first, second = run_dsl(), run_dsl()
    first.append_result(second)
    assert first.l2_access_rate == .75
    assert first.l2_statistics.read_access_bytes == 1024
    assert len(first.tuning_result["l2_cache"]["runs"]) == 2


def api_event(op=TileOpCode.DATA_COPY, *, attrs=None, src=MemLoc.GM, dst=MemLoc.UB, size=64):
    e = copy_event(size=size)
    e.op_code = op
    e.duration_model_key = op.name
    e.attrs = attrs or {}
    e.reads[0] = replace(e.reads[0],mem_loc=src)
    e.writes[0] = replace(e.writes[0],mem_loc=dst)
    return e


@pytest.mark.parametrize("op,attrs,expected", [
    (TileOpCode.DATA_COPY, {"block_count":2,"block_len":1,"src_stride":1}, ((0,32),(64,96))),
    (TileOpCode.DATA_COPY_PAD, {"block_count":2,"block_len":18,"src_stride":14,
        "is_pad":True,"left_padding":3,"right_padding":5}, ((0,18),(32,50))),
])
def test_api_strides_and_padding_count_only_actual_gm_bytes(op,attrs,expected):
    p = SDCMDurationProvider(backend("ascend_c_api"))
    e = api_event(op,attrs=attrs)
    p.estimate(e)
    assert p.transfers[0][0].spans == expected
    assert p.transfers[0][0].bytes == sum(b-a for a,b in expected)


def test_multiple_nd2nz_transfers_have_distinct_physical_addresses_and_probabilities():
    p = SDCMDurationProvider(backend("ascend_c_api"))
    e = api_event(attrs={"overload":"nd2nz","nd_num":1,"n_value":2,"d_value":32,
                         "src_d_value":48,"dst_nz_n_stride":1,"dst_nz_c0_stride":16})
    p.estimate(e)
    transfers = p.transfers[0]
    assert len(transfers) == 2
    assert transfers[0].spans == ((0,32),(96,128))
    assert transfers[1].spans == ((32,64),(128,160))
    from core.backend.evaluation.l2_sdcm import AccessResult
    mixed = {t.key:AccessResult(t.bytes,t.bytes*i,float(i)) for i,t in enumerate(transfers)}
    replay = SDCMDurationProvider(backend("ascend_c_api"),expected=p.transfers,probabilities=mixed)
    result = replay.estimate(e)
    all_miss = SDCMDurationProvider(backend("ascend_c_api"),expected=p.transfers,
        probabilities={t.key:AccessResult(t.bytes,0,0) for t in transfers}).estimate(e)
    all_hit = SDCMDurationProvider(backend("ascend_c_api"),expected=p.transfers,
        probabilities={t.key:AccessResult(t.bytes,t.bytes,1) for t in transfers}).estimate(e)
    assert result.latency == pytest.approx((all_miss.latency+all_hit.latency)/2)


def test_unlocated_hidden_gm_transfer_rejected():
    p = SDCMDurationProvider(backend("ascend_c_api"))
    e = api_event(src=MemLoc.UB,dst=MemLoc.L1,attrs={"block_count":1,"block_len":2})
    with pytest.raises(UnsupportedL2Access,match="hidden or ambiguous"):
        p.estimate(e)


@pytest.mark.parametrize("read", [False, True])
@pytest.mark.parametrize("explicit_pitch", [False, True])
def test_align_dma_uses_explicit_byte_pitch_when_present(read, explicit_pitch):
    gm = TensorRegion("A", (0,), (128,), MemLoc.GM, DType.FP16)
    ub = TensorRegion("U", (0,), (32,), MemLoc.UB, DType.FP16)
    event = Event(0, TileOpCode.DATA_COPY, reads=[gm if read else ub], writes=[ub if read else gm])
    descriptor = {"instruction": "COPY_GM_TO_UBUF_ALIGN_B16" if read else "COPY_UBUF_TO_GM_ALIGN_B16",
                  "src_mem": "GM" if read else "UB", "dst_mem": "UB" if read else "GM",
                  "blockCount": 2, "bytes": 64,
                  "srcStride": 2 if explicit_pitch else 64,
                  "dstStride": 2 if explicit_pitch else 64}
    if explicit_pitch:
        descriptor.update(srcStrideBytes=96, dstStrideBytes=96)
    transfer, = extract_l2_transfers(event, {"transfer_instructions": [descriptor]})
    assert transfer.spans == ((0, 32), (96, 128))


@pytest.mark.parametrize("opcode", [TileOpCode.SET_L2_CACHE_HINT,TileOpCode.DATA_CACHE_CLEAN_AND_INVALID,
                                     TileOpCode.SET_ATOMIC_ADD])
def test_cache_controls_rejected_before_costing(opcode):
    with pytest.raises(UnsupportedL2Access,match="control"):
        SDCMDurationProvider(backend()).estimate(Event(0,opcode))


@pytest.mark.parametrize("h", [-1,1.1,float("nan"),float("inf")])
def test_bandwidth_probability_validation(h):
    with pytest.raises(ValueError,match="probability"):
        BandwidthRequest(1,64,MemLoc.GM,MemLoc.L1,CoreType.AIC,l2_hit_probability=h)


@pytest.mark.parametrize("conflict", ["global","role","missing"])
def test_request_level_sdcm_conflicts(conflict):
    b = backend()
    if conflict == "global":
        b.hardware.config.set_l2_hit_rate(.5)
    elif conflict == "role":
        b.eval_config.l2_hit_pipeline_roles.add("workspace")
    else:
        b.hardware.config.l2_model_sdcm = None
    module = dsl_to_mir(repeated_copy)
    plan = DefaultExecutionPlanner(cv_group_num=b.cv_group_num,aiv_lanes_per_group=b.aiv_lanes_per_group).build_func(module.funcs[0])
    with pytest.raises(ValueError,match="conflicts|no l2_model"):
        evaluate(module,EvaluationRequest(backend=b,execution=plan))


def test_missing_hit_curve_is_located_at_event():
    b = backend()
    del b.hardware.config.performance._bandwidth._config["paths"]["L2->UB"]
    with pytest.raises(UnsupportedL2Access, match="event 7.*bandwidth curve"):
        SDCMDurationProvider(b).estimate(copy_event(7))


def test_different_byte_counts_aggregate_correctly():
    from core.pipeline.basic_operator import OperatorResult
    from core.common.l2_cache import L2Statistics
    first = OperatorResult(l2_statistics=L2Statistics(read_access_bytes=100,read_hit_bytes=90),l2_access_rate=.9)
    second = OperatorResult(l2_statistics=L2Statistics(read_access_bytes=900,read_hit_bytes=90),l2_access_rate=.1)
    first.append_result(second)
    assert first.l2_access_rate == .18
    assert second.l2_access_rate == .1


def test_explicit_gemm_sdcm_keeps_local_loads_out_of_cache_stream():
    from tests.ut.core.pipeline.tilesim_eng.test_dsl_to_mir_eng_sim import matmul_l0
    result = run_dsl(matmul_l0)
    assert result.l2_statistics.read_access_bytes == 1024
    assert result.l2_statistics.read_hit_bytes == 0
    assert result.l2_statistics.write_access_bytes > 0
    assert result.aic_cube_time > 0
    assert result.tuning_result["l2_cache"]["transfer_count"] == 3


def test_compact_fa_workspace_tail_addresses_match_between_producer_and_consumer():
    from ops.eng.flash_attention.a2a3_ascend_c import EngFlashAttentionAscendC
    from core.backend.evaluation.engine import _evaluate_once
    op = EngFlashAttentionAscendC(OperatorInput(target=BuiltinHardwareTarget(ArchName.N910B3),
        input_dict=dict(b=1,n=1,s1=68,s2=1104,d=64,dtype="fp16"),param=OperatorExtraParam()))
    b = backend("ascend_c_api")
    module = dsl_to_mir(op.operator_dsl,op._dynamic_shape_assign())
    plan = DefaultExecutionPlanner(cv_group_num=b.cv_group_num,aiv_lanes_per_group=b.aiv_lanes_per_group,
                                   core_mapping=op.core_mapping).build_func(module.funcs[0])
    p = SDCMDurationProvider(b)
    evaluated = _evaluate_once(module.funcs[0],EvaluationRequest(backend=b,execution=plan),p)
    stream = ordered_transfers(p,evaluated.timings)
    # Every compact workspace read must address bytes that a producer writes.
    # In particular, tail rows use k_count=80, not the allocated width of 1024.
    rows = {row["event_id"]: row for row in evaluated.operator_result.trace}
    written = {}
    tail_qk = []
    for transfer in stream:
        if transfer.storage[0] != "fa_mm1_stage1":
            continue
        ranges = written.setdefault(transfer.storage, [])
        if transfer.kind == "write":
            ranges.extend(transfer.spans)
        else:
            for lo, hi in transfer.spans:
                cursor = lo
                for start, end in sorted(ranges):
                    if start <= cursor:
                        cursor = max(cursor, end)
                assert cursor >= hi
            row = rows[transfer.key[0]]
            if row["subtask_id"] == "vec1_last(0, 0, 0)":
                tail_qk.extend(transfer.spans)
    assert sorted(tail_qk) == [(i*2560, (i+1)*2560) for i in range(8)]
    # Paired q-blocks occupy different AIV allocations; each has ping/pong slots.
    assert {t.storage[2] for t in stream if t.storage[0] == "fa_mm1_stage1"} == {0,1,2,3}


def test_api_request_has_no_l2_model_switch():
    from dataclasses import fields
    from api.operator_api.models.operator_api_models import OperatorPredictRequest
    assert 'use_l2_sdcm' not in {f.name for f in fields(OperatorPredictRequest)}


def test_service_request_has_statistics_and_one_launch_overhead():
    from api.operator_api.op_latency_predict import op_latency_predict
    result = op_latency_predict({"op_name":"FlashAttentionAscendC", "backend_type":"eng",
        "target":{"type":"builtin","arch":"910B3"},
        "input_dict":dict(b=1,n=1,s1=4,s2=1104,d=64,dtype="fp16")})
    assert "error" not in result, result.get("error")
    assert 0 < result["l2_hit_rate"] < 1
    assert result["latency"] == pytest.approx(result["kernel_body_latency"] + result["kernel_launch_overhead"])
