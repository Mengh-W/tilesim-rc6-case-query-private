"""Algorithm, physical-address and end-to-end SDCM regressions."""
from dataclasses import replace
import importlib.util
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.arch.config import L2SDCMConfig
from core.arch.performance import BandwidthRequest
from core.backend.evaluation.l2_access import L2Transfer, canonical_groups, extract_l2_transfers, UnsupportedL2Access
from core.backend.evaluation.l2_sdcm import AccessGroup, CacheAccess, calculate_sdcm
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


def run_dsl(dsl=repeated_copy, *, suite="plain", trace=True, fast=False, enabled=True):
    b = backend(suite,enabled)
    module = dsl_to_mir(dsl)
    plan = DefaultExecutionPlanner(cv_group_num=b.cv_group_num,aiv_lanes_per_group=b.aiv_lanes_per_group).build_func(module.funcs[0])
    return evaluate(module, EvaluationRequest(backend=b,execution=plan,options=EvalOptions(
        retain_trace=trace,fast_mode=fast,critical_core_only=fast,collect_debug_timeline=trace)))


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
