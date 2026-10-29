import math

import pytest

from core.arch.loader import load_arc_config
from core.arch.performance import BandwidthRequest, CubeRequest, VectorRequest
from core.arch.performance.bandwidth import ConfiguredBandwidthPredictor
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import reset_tile_op_cache, tile_op_dispatch
from core.backend.tile_op_costmodel.plain_ops.copy_op import _copy_request
from core.backend.tile_op_costmodel.plain_ops.cube_op import _calculate_best_k0
from core.common.entity import CoreType, CoreUnit, CycleType, DType, MemLoc, VecOpType
from core.common.tile_op_enum import TileOpCode, TileOpType


@pytest.fixture(scope="module")
def arc():
    return load_arc_config("910B3")


def test_910b3_loads_independent_performance_profile(arc):
    assert arc.clock_freq == 1800
    assert arc.aiv_clock_freq == arc.clock_freq
    assert arc.performance is not None
    assert set(arc.performance_models) == {"bandwidth", "cube", "vector"}
    assert arc.performance_models["bandwidth"]["model"] == "percore_three_stage_v1"
    assert arc.performance_models["cube"]["model"] == "periodic_tail_pipeline_v1"
    assert "VADD" in arc.performance_models["vector"]["intrinsics"]
    assert len(arc.performance_models["bandwidth"]["paths"]) == 18


def test_bandwidth_predicts_physical_gm_and_l2_paths(arc):
    gm = arc.performance.predict_bandwidth(
        BandwidthRequest(16, 512, MemLoc.GM, MemLoc.UB, CoreType.AIV, 40)
    )
    l2 = arc.performance.predict_bandwidth(
        BandwidthRequest(16, 512, MemLoc.L2, MemLoc.UB, CoreType.AIV, 40)
    )
    assert gm.total_bytes == 16 * 512 * 40
    assert gm.bandwidth > 0
    assert gm.latency > 0
    assert l2.latency < gm.latency


def test_910b3_bandwidth_uses_three_stage_params(arc):
    gm_path = arc.performance_models["bandwidth"]["paths"]["GM->UB"]
    l2_path = arc.performance_models["bandwidth"]["paths"]["L2->UB"]
    assert gm_path["model"] == "percore_three_stage_v1"
    assert l2_path["model"] == "percore_three_stage_v1"
    assert {
        "vmax_gbps",
        "k_bytes",
        "hill_n",
        "linear_slope",
        "stage1_q",
        "t1_bytes",
        "t2_knee_bytes",
    } <= set(
        gm_path["per_core"]["40"]
    )

    l2 = arc.performance.predict_bandwidth(
        BandwidthRequest(1, 131072, MemLoc.L2, MemLoc.UB, CoreType.AIV, 40)
    )
    gm = arc.performance.predict_bandwidth(
        BandwidthRequest(1, 131072, MemLoc.GM, MemLoc.UB, CoreType.AIV, 40)
    )
    assert gm.bandwidth > 0
    assert l2.bandwidth > gm.bandwidth
    assert gm.bandwidth / 1000 == pytest.approx(1535.0)
    assert l2.bandwidth / 1000 == pytest.approx(4815.0)


def test_bandwidth_multi_request_is_sequential(arc):
    request = BandwidthRequest(8, 256, MemLoc.L1, MemLoc.L0A, CoreType.AIC, core_count=20)
    one = arc.performance.predict_bandwidth(request)
    two = arc.performance.predict_bandwidth_many([request, request])
    assert two.total_bytes == 2 * one.total_bytes
    assert two.latency == pytest.approx(2 * one.latency)
    assert two.bandwidth == pytest.approx(one.bandwidth)


def test_910b3_mte1_uses_new_l1_to_l0_microbench_peak(arc):
    l0a = arc.performance.predict_bandwidth(
        BandwidthRequest(1, 65536, MemLoc.L1, MemLoc.L0A, CoreType.AIC, core_count=1)
    )
    l0b = arc.performance.predict_bandwidth(
        BandwidthRequest(1, 65536, MemLoc.L1, MemLoc.L0B, CoreType.AIC, core_count=1)
    )
    assert l0a.bandwidth / 1000 == pytest.approx(400.98104732131594)
    assert l0b.bandwidth / 1000 == pytest.approx(215.19249872759318)


def test_bandwidth_scale_applies_to_configured_predictor(arc):
    request = BandwidthRequest(8, 256, MemLoc.L1, MemLoc.L0A, CoreType.AIC)
    arc.set_bw_coeff(1.0)
    baseline = arc.performance.predict_bandwidth(request)
    arc.set_bw_coeff(0.5)
    scaled = arc.performance.predict_bandwidth(request)
    arc.set_bw_coeff(1.0)
    assert scaled.bandwidth == pytest.approx(baseline.bandwidth * 0.5)
    assert scaled.latency == pytest.approx(baseline.latency * 2)


def test_inverse_power_saturation_bandwidth_returns_aggregate_gbps():
    predictor = ConfiguredBandwidthPredictor(
        {
            "paths": {
                "GM->UB": {
                    "model": "percore_inverse_power_saturation_v1",
                    "b0_gbps_per_core": 100.0,
                    "core_alpha": 0.5,
                    "d0_bytes": 1024.0,
                    "data_beta": 1.0,
                }
            }
        }
    )

    result = predictor.predict(
        BandwidthRequest(1, 1024, MemLoc.GM, MemLoc.UB, CoreType.AIV, core_count=4)
    )

    assert result.total_bytes == 4096
    assert result.bandwidth == pytest.approx(100.0 * 4 / (4 ** 0.5 * 2.0) * 1000.0)
    assert result.latency == pytest.approx(result.total_bytes / result.bandwidth)


def test_bandwidth_scale_invalidates_tileop_cache_key(arc):
    src = TileEntity("cache_src", DType.FP16, MemLoc.GM, [16, 128])
    dst = TileEntity("cache_dst", DType.FP16, MemLoc.UB, [16, 128])
    context = TileOpContext(arc, core_num=40, barrier=False, enable_small_pkt_bw=False)
    tile_op = TileOpEntity("cache_copy", TileOpCode.COPY, [src], [dst], context)
    reset_tile_op_cache()
    arc.set_bw_coeff(1.0)
    baseline = tile_op_dispatch(tile_op, TileOpType.PLAIN, version=0)
    arc.set_bw_coeff(0.5)
    scaled = tile_op_dispatch(tile_op, TileOpType.PLAIN, version=0)
    arc.set_bw_coeff(1.0)
    reset_tile_op_cache()
    assert scaled.latency == pytest.approx(baseline.latency * 2)


def test_cube_uses_physical_fractal_and_periodic_tail_model(arc):
    result = arc.performance.predict_cube(CubeRequest(128, 128, 128, DType.FP16))
    assert result.work_units == 512
    assert result.cycles == pytest.approx(561)


def test_fp32_effective_work_is_model_internal(arc):
    result = arc.performance.predict_cube(CubeRequest(16, 8, 16, DType.FP32))
    assert result.work_units == 2
    assert result.cycles == pytest.approx(51)


def test_compute_scale_updates_cube_predictor_clock(arc):
    arc.set_comp_coeff(1.0)
    baseline = arc.performance.predict_cube(CubeRequest(128, 128, 128, DType.FP16))
    arc.set_comp_coeff(0.5)
    scaled = arc.performance.predict_cube(CubeRequest(128, 128, 128, DType.FP16))
    arc.set_comp_coeff(1.0)
    assert scaled.cycles == baseline.cycles
    assert scaled.latency == pytest.approx(baseline.latency * 2)


def test_vector_predictor_returns_cycles_and_latency(arc):
    arc.set_comp_coeff(1.0)
    result = arc.performance.predict_vector(
        VectorRequest(VecOpType.VADD, DType.FP16, CycleType.COMPUTING_CYCLES)
    )
    assert result.cycles > 0
    assert result.latency == pytest.approx(result.cycles / arc.aiv_clock_freq)

    no_conflict = arc.performance.predict_vector(
        VectorRequest(VecOpType.VADD.value, DType.FP16, no_bank_conflict=True)
    )
    assert no_conflict.cycles > 0


def test_vector_predictor_uses_repeat_aware_910b3_model(arc):
    one = arc.performance.predict_vector(
        VectorRequest(VecOpType.VADD, DType.FP16, CycleType.COMPUTING_CYCLES, repeat=1)
    )
    four = arc.performance.predict_vector(
        VectorRequest(VecOpType.VADD, DType.FP16, CycleType.COMPUTING_CYCLES, repeat=4)
    )
    assert one.cycles == pytest.approx(34.2009 + 2.071734)
    assert four.cycles == pytest.approx(34.2009 + 4 * 2.071734)
    assert four.cycles < one.cycles * 4


def test_vector_predictor_uses_measured_sort_models(arc):
    sort = arc.performance.predict_vector(
        VectorRequest(VecOpType.VBS32, DType.FP16, CycleType.COMPUTING_CYCLES, repeat=4)
    )
    merge_one = arc.performance.predict_vector(
        VectorRequest(VecOpType.VMS4V2, DType.FP32, CycleType.COMPUTING_CYCLES, repeat=1)
    )
    merge_many = arc.performance.predict_vector(
        VectorRequest(VecOpType.VMS4V2, DType.FP32, CycleType.COMPUTING_CYCLES, repeat=4)
    )
    assert sort.cycles == pytest.approx(31.7543 + 4 * 15.999958)
    assert merge_one.cycles == pytest.approx(58.0504)
    assert merge_many.cycles == pytest.approx(58.0504)


def test_vector_predictor_falls_back_for_unmeasured_intrinsics(arc):
    result = arc.performance.predict_vector(
        VectorRequest(VecOpType.VSEL, DType.FP32, CycleType.COMPUTING_CYCLES, repeat=4)
    )
    assert result.cycles > 0


def test_hf32_remains_supported(arc):
    result = arc.performance.predict_cube(CubeRequest(16, 8, 16, DType.HF32))
    assert result.work_units == 1
    assert result.cycles == pytest.approx(51)


def test_existing_ub_to_ub_path_has_configured_model(arc):
    result = arc.performance.predict_bandwidth(
        BandwidthRequest(1, 4096, MemLoc.UB, MemLoc.UB, CoreType.AIV, core_count=2)
    )
    assert result.bandwidth > 0
    assert result.latency == pytest.approx(result.total_bytes / result.bandwidth)


def test_unknown_physical_path_fails_explicitly(arc):
    with pytest.raises(KeyError, match="physical path L1->UB"):
        arc.performance.predict_bandwidth(
            BandwidthRequest(1, 4096, MemLoc.L1, MemLoc.UB, CoreType.AIC)
        )


def test_plain_copy_delegates_to_microarchitecture_predictor(arc):
    src = TileEntity("src", DType.FP16, MemLoc.GM, [16, 128])
    dst = TileEntity("dst", DType.FP16, MemLoc.UB, [16, 128])
    context = TileOpContext(arc, core_num=40, barrier=False, enable_small_pkt_bw=False)
    result = tile_op_dispatch(
        TileOpEntity("copy", TileOpCode.COPY, [src], [dst], context), TileOpType.PLAIN, version=0
    )
    expected = arc.performance.predict_bandwidth(
        BandwidthRequest(16, 256, MemLoc.GM, MemLoc.UB, CoreType.AIV, 40)
    )
    assert result.latency == pytest.approx(expected.latency)
    assert result.cycles == pytest.approx(expected.latency * arc.aiv_clock_freq)


def test_copy_extent_only_expands_scalar_shared_memory_region():
    global_scalar = TileEntity("global", DType.FP16, MemLoc.GM, [1])
    local_tile = TileEntity("local", DType.FP16, MemLoc.UB, [16, 128])
    request = _copy_request(global_scalar, local_tile, 1)
    assert request.bytes_per_core == 16 * 128 * DType.FP16.size

    local_mismatch = TileEntity("other", DType.FP16, MemLoc.L1, [32, 128])
    request = _copy_request(local_mismatch, local_tile, 1)
    assert request.bytes_per_core == 16 * 128 * DType.FP16.size


def test_plain_mmad_delegates_to_cube_predictor(arc):
    lhs = TileEntity("lhs", DType.FP16, MemLoc.L0A, [128, 128])
    rhs = TileEntity("rhs", DType.FP16, MemLoc.L0B, [128, 128])
    out = TileEntity("out", DType.FP32, MemLoc.L0C, [128, 128])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    result = tile_op_dispatch(
        TileOpEntity("mmad", TileOpCode.MMAD, [lhs, rhs], [out], context), TileOpType.PLAIN, version=1
    )
    expected = arc.performance.predict_cube(CubeRequest(128, 128, 128, DType.FP16))
    assert result.cycles == pytest.approx(expected.cycles)
    assert result.latency == pytest.approx(expected.latency)
    assert math.isfinite(result.latency)


def test_reduce_min_uses_vcgmin(arc, monkeypatch):
    seen = []
    original = arc.performance.predict_vector

    def capture(request):
        seen.append(request.intrinsic)
        return original(request)

    monkeypatch.setattr(arc.performance, "predict_vector", capture)
    src = TileEntity("reduce_src", DType.FP16, MemLoc.UB, [128])
    dst = TileEntity("reduce_dst", DType.FP16, MemLoc.UB, [1])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    reset_tile_op_cache()
    tile_op_dispatch(
        TileOpEntity("reduce_min", TileOpCode.REDUCE_MIN, [src], [dst], context),
        TileOpType.PLAIN,
        version=0,
    )
    assert VecOpType.VCGMIN in seen
    assert VecOpType.VCGMAX not in seen


def test_same_width_cast_is_not_skipped(arc):
    src = TileEntity("cast_src", DType.FP16, MemLoc.UB, [128])
    dst = TileEntity("cast_dst", DType.BF16, MemLoc.UB, [128])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    reset_tile_op_cache()
    result = tile_op_dispatch(
        TileOpEntity("cast", TileOpCode.CAST, [src], [dst], context), TileOpType.PLAIN, version=0
    )
    assert result.cycles > 0


def test_vector_costmodel_uses_aiv_clock():
    local_arc = load_arc_config("910B3")
    local_arc.aiv_clock_freq = 900
    local_arc.performance.set_compute_clocks(local_arc.clock_freq, local_arc.aiv_clock_freq)
    src = TileEntity("vec_clock_src", DType.FP16, MemLoc.UB, [128])
    dst = TileEntity("vec_clock_dst", DType.FP16, MemLoc.UB, [128])
    context = TileOpContext(local_arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    reset_tile_op_cache()
    result = tile_op_dispatch(
        TileOpEntity("vec_clock", TileOpCode.ADD, [src, src], [dst], context),
        TileOpType.PLAIN,
        version=0,
    )
    assert result.latency == pytest.approx(result.cycles / local_arc.aiv_clock_freq)


def test_plain_add_broadcast_uses_materialized_output_shape(arc):
    small = TileEntity("add_small", DType.FP32, MemLoc.UB, [1, 1])
    full = TileEntity("add_full", DType.FP32, MemLoc.UB, [1, 4096])
    out = TileEntity("add_out", DType.FP32, MemLoc.UB, [1, 4096])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)

    reset_tile_op_cache()
    broadcast = tile_op_dispatch(
        TileOpEntity("add_broadcast", TileOpCode.ADD, [small, full], [out], context),
        TileOpType.PLAIN,
        version=0,
    )
    reset_tile_op_cache()
    full_shape = tile_op_dispatch(
        TileOpEntity("add_full_shape", TileOpCode.ADD, [full, full], [out], context),
        TileOpType.PLAIN,
        version=0,
    )
    assert broadcast.cycles == pytest.approx(full_shape.cycles)


def test_plain_div_broadcast_uses_materialized_output_shape(arc):
    small = TileEntity("div_small", DType.FP32, MemLoc.UB, [1, 1])
    full = TileEntity("div_full", DType.FP32, MemLoc.UB, [1, 4096])
    out = TileEntity("div_out", DType.FP32, MemLoc.UB, [1, 4096])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)

    reset_tile_op_cache()
    broadcast = tile_op_dispatch(
        TileOpEntity("div_broadcast", TileOpCode.DIV, [small, full], [out], context),
        TileOpType.PLAIN,
        version=0,
    )
    reset_tile_op_cache()
    full_shape = tile_op_dispatch(
        TileOpEntity("div_full_shape", TileOpCode.DIV, [full, full], [out], context),
        TileOpType.PLAIN,
        version=0,
    )
    assert broadcast.cycles == pytest.approx(full_shape.cycles)


def test_plain_mul_broadcast_uses_materialized_output_shape(arc):
    small = TileEntity("mul_small", DType.FP32, MemLoc.UB, [1, 1])
    full = TileEntity("mul_full", DType.FP32, MemLoc.UB, [1, 4096])
    out = TileEntity("mul_out", DType.FP32, MemLoc.UB, [1, 4096])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)

    reset_tile_op_cache()
    broadcast = tile_op_dispatch(
        TileOpEntity("mul_broadcast", TileOpCode.MUL, [small, full], [out], context),
        TileOpType.PLAIN,
        version=0,
    )
    reset_tile_op_cache()
    full_shape = tile_op_dispatch(
        TileOpEntity("mul_full_shape", TileOpCode.MUL, [full, full], [out], context),
        TileOpType.PLAIN,
        version=0,
    )
    assert broadcast.cycles == pytest.approx(full_shape.cycles)


def test_plain_integer_floor_division_has_explicit_profile_proxies(arc):
    src = TileEntity("positions", DType.INT64, MemLoc.UB, [128])
    quotient = TileEntity("quotient", DType.INT64, MemLoc.UB, [128])
    dst = TileEntity("blocks", DType.INT64, MemLoc.UB, [128])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)

    reset_tile_op_cache()
    div_result = tile_op_dispatch(
        TileOpEntity("divs", TileOpCode.DIVS, [src], [quotient], context),
        TileOpType.PLAIN,
        version=0,
    )
    reset_tile_op_cache()
    floor_result = tile_op_dispatch(
        TileOpEntity("floor", TileOpCode.FLOOR, [quotient], [dst], context),
        TileOpType.PLAIN,
        version=0,
    )
    assert div_result.cycles > 0
    assert floor_result.cycles > 0
    assert "uncalibrated INT64" in div_result.metadata["profile_proxy"]
    assert "uncalibrated INT64" in floor_result.metadata["profile_proxy"]


def test_plain_bitwise_and_preserves_opcode_and_uses_output_workload(arc):
    lhs = TileEntity("and_lhs", DType.BOOL, MemLoc.UB, [1, 1])
    rhs = TileEntity("and_rhs", DType.BOOL, MemLoc.UB, [1, 4096])
    out = TileEntity("and_out", DType.BOOL, MemLoc.UB, [1, 4096])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)

    reset_tile_op_cache()
    broadcast = tile_op_dispatch(
        TileOpEntity("and_broadcast", TileOpCode.BITWISE_AND, [lhs, rhs], [out], context),
        TileOpType.PLAIN,
        version=0,
    )
    reset_tile_op_cache()
    full_shape = tile_op_dispatch(
        TileOpEntity("and_full_shape", TileOpCode.BITWISE_AND, [rhs, rhs], [out], context),
        TileOpType.PLAIN,
        version=0,
    )
    assert broadcast.cycles == pytest.approx(full_shape.cycles)


def test_plain_bitwise_not_has_vector_latency(arc):
    src = TileEntity("not_src", DType.BOOL, MemLoc.UB, [3, 1, 12])
    dst = TileEntity("not_dst", DType.BOOL, MemLoc.UB, [3, 1, 12])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)

    reset_tile_op_cache()
    result = tile_op_dispatch(
        TileOpEntity("bitwise_not", TileOpCode.BITWISE_NOT, [src], [dst], context),
        TileOpType.PLAIN,
        version=0,
    )
    assert result.cycles > 0
    assert set(result.unit_latency) == {CoreUnit.VEC}


def test_plain_bitwise_or_preserves_opcode_and_uses_output_workload(arc):
    lhs = TileEntity("or_lhs", DType.BOOL, MemLoc.UB, [1, 1])
    rhs = TileEntity("or_rhs", DType.BOOL, MemLoc.UB, [7, 9])
    out = TileEntity("or_out", DType.BOOL, MemLoc.UB, [7, 9])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)

    reset_tile_op_cache()
    broadcast = tile_op_dispatch(
        TileOpEntity("or_broadcast", TileOpCode.BITWISE_OR, [lhs, rhs], [out], context),
        TileOpType.PLAIN,
        version=0,
    )
    reset_tile_op_cache()
    full_shape = tile_op_dispatch(
        TileOpEntity("or_full_shape", TileOpCode.BITWISE_OR, [rhs, rhs], [out], context),
        TileOpType.PLAIN,
        version=0,
    )
    assert broadcast.cycles == pytest.approx(full_shape.cycles)


def test_plain_cos_costs_more_than_old_single_exp_proxy(arc):
    src = TileEntity("cos_src", DType.FP32, MemLoc.UB, [1, 1, 32])
    dst = TileEntity("cos_dst", DType.FP32, MemLoc.UB, [1, 1, 32])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)

    reset_tile_op_cache()
    cos_result = tile_op_dispatch(
        TileOpEntity("cos", TileOpCode.COS, [src], [dst], context),
        TileOpType.PLAIN,
        version=0,
    )
    reset_tile_op_cache()
    old_proxy = tile_op_dispatch(
        TileOpEntity("old_cos_exp_proxy", TileOpCode.EXP, [src], [dst], context),
        TileOpType.PLAIN,
        version=0,
    )
    assert cos_result.cycles > old_proxy.cycles
    assert set(cos_result.unit_latency) == {CoreUnit.VEC}


def test_gemm_first_k_tile_is_bounded_by_k_and_dtype():
    assert _calculate_best_k0(16, 16, DType.FP16.size, 8) == 8
    assert _calculate_best_k0(128, 128, DType.FP32.size, 256) == 64


def test_transposed_gemm_preserves_physical_burst_shape(arc, monkeypatch):
    requests = []
    original = arc.performance.predict_bandwidth

    def capture(request):
        requests.append(request)
        return original(request)

    monkeypatch.setattr(arc.performance, "predict_bandwidth", capture)
    lhs = TileEntity("gemm_a", DType.FP16, MemLoc.L1, [16, 8])
    rhs = TileEntity("gemm_bt", DType.FP16, MemLoc.L1, [32, 8])
    out = TileEntity("gemm_c", DType.FP32, MemLoc.L0C, [16, 32])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    reset_tile_op_cache()
    result = tile_op_dispatch(
        TileOpEntity("gemm_transposed", TileOpCode.GEMM, [lhs, rhs], [out], context),
        TileOpType.PLAIN,
        version=1,
    )
    assert result.latency > 0
    b_full, b_first = requests[1], requests[3]
    assert (b_full.burst, b_full.burst_len) == (32, 8 * DType.FP16.size)
    assert (b_first.burst, b_first.burst_len) == (32, 8 * DType.FP16.size)
