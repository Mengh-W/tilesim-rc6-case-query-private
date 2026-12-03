import pytest

from core.arch import ArchName
from core.arch.loader import load_arc_config
from core.arch.performance import VectorRequest
from core.backend.tile_op_costmodel.ascend_c_api import predict_cce_cycles
from core.backend.tile_op_costmodel.entity import CceInst, TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce
from core.common.entity import CoreType, CoreUnit, CycleType, DType, MemLoc, VecOpType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import CceHardEvent, CcePipe, VInst
from core.backend.tile_op_costmodel import (
    TileOpModelSelection,
    TileOpModelType,
    TileOpRequest,
    predict_tileop,
    predict_tileop_with_selection,
)


@pytest.fixture(scope="module")
def arc():
    return load_arc_config("910B3")


def _tile_op(arc, opcode, input_shape, output_shape, dtype=DType.FP32):
    src = TileEntity("src", dtype, MemLoc.UB, list(input_shape))
    dst = TileEntity("dst", dtype, MemLoc.UB, list(output_shape))
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    return TileOpEntity("op", opcode, [src], [dst], context)


def _control_op(arc, opcode, **attrs):
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    return TileOpEntity("control", opcode, [], [], context, attrs=attrs)


def _basic_vector_op(arc, opcode, *, input_count=1, attrs=None, dtype=DType.FP16):
    inputs = [TileEntity(f"src{index}", dtype, MemLoc.UB, [256]) for index in range(input_count)]
    output = TileEntity("dst", dtype, MemLoc.UB, [256])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    return TileOpEntity("basic_vector", opcode, inputs, [output], context, attrs=attrs or {})


def _910b1_set_cmp_mask_op(*, barrier):
    arc = load_arc_config("910B1")
    cmp_mask = TileEntity("cmp_mask", DType.UINT8, MemLoc.UB, [32])
    context = TileOpContext(arc, core_num=1, barrier=barrier, enable_small_pkt_bw=False)
    return TileOpEntity("set_cmp_mask", TileOpCode.SET_CMP_MASK, [cmp_mask], [], context)


@pytest.mark.parametrize("dst_mem", [MemLoc.L0A, MemLoc.L0B])
def test_910b1_load_data_uses_plain_copy_timing(dst_mem):
    arc = load_arc_config("910B1")
    src = TileEntity("src", DType.FP16, MemLoc.L1, [1024, 16])
    dst = TileEntity("dst", DType.FP16, dst_mem, [1024, 16])
    context = TileOpContext(arc, core_num=1, barrier=True, enable_small_pkt_bw=False)
    op = TileOpEntity(
        "load2d", TileOpCode.LOAD_DATA, [src], [dst], context,
        attrs={"overload": "2d", "repeat_time": 64},
    )

    result = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    copy = TileOpEntity("copy", TileOpCode.COPY, [src], [dst], context)
    expected = tile_op_dispatch(copy, TileOpType.PLAIN)
    assert result.cycles == pytest.approx(expected.cycles)
    assert result.metadata["model_status"] == "steady_state_bandwidth"
    assert "excludes LOAD2D/3D/transpose startup" in result.metadata["unmodeled_boundary"]


def test_910b1_set_cmp_mask_profile_comes_from_vector_csv():
    arc = load_arc_config("910B1")
    profile = arc.vec_intrinsics_dict[(VecOpType.SET_CMP_MASK, DType.UINT8)]

    assert profile.computing_cycles == 1
    assert profile.head_cycles == 2
    assert profile.completion_cycles == 17


@pytest.mark.parametrize(
    "intrinsic",
    [VecOpType.VADD, VecOpType.VSUB, VecOpType.VMUL, VecOpType.VMAX, VecOpType.VMIN, VecOpType.VDIV],
)
@pytest.mark.parametrize("dtype", [DType.FP16, DType.FP32])
def test_910b1_binary_vector_profile_has_count_mask_tail_model(intrinsic, dtype):
    arc = load_arc_config("910B1")

    params = arc.performance_models['vector']['intrinsics'][intrinsic.name][dtype.desc]
    assert params['tail_cycles']['model'] == 'aligned_repeat_tail_v1'


@pytest.mark.parametrize(
    ("intrinsic", "dtype", "repeat", "issue", "completion"),
    [
        (VecOpType.VCMPV_GT, DType.FP16, 1, 7.0, 10.0),
        (VecOpType.VCMPV_GT, DType.FP16, 2, 2.0, 5.0),
        (VecOpType.VCMPVS_EQ, DType.FP32, 2, 8.0, 11.0),
        (VecOpType.VCMPVS_EQ, DType.FP32, 4, 4.0, 7.0),
        (VecOpType.VCMPVS_EQ, DType.FP32, 253, 259.0, 262.0),
    ],
)
def test_910b1_compare_uses_mask_pack_pipeline(intrinsic, dtype, repeat, issue, completion):
    arc = load_arc_config("910B1")
    state = arc.vec_state(intrinsic, dtype, "PREDICATE_BLOCK")

    issued = arc.performance.predict_vector(VectorRequest(
        intrinsic, dtype, cycle_type=CycleType.COMPUTING_CYCLES, repeat=repeat,
    ))
    completed = arc.performance.predict_vector(VectorRequest(
        intrinsic, dtype, cycle_type=CycleType.COMPLETION_CYCLES, repeat=repeat,
    ))

    assert issued.cycles == pytest.approx(issue)
    assert completed.cycles == pytest.approx(completion)
    assert state is not None and state.block_bytes == 32


def test_910b1_performance_yaml_has_only_physical_intrinsic_fits():
    arc = load_arc_config("910B1")

    assert set(arc.performance_models["vector"]) == {
        "intrinsics", "unsupported_intrinsics", "pipe_barrier_cycles",
        "mask_protocol_cycles", "completion_boundary_cycles",
    }
    assert "scalar" not in arc.performance_models
    prediction = arc.performance.predict_vector(VectorRequest(VecOpType.VMULS, DType.FP16))
    assert prediction.pipe_barrier_cycles == 16


def test_910b1_set_cmp_mask_uses_issue_ready_completion_timeline():
    arc = load_arc_config("910B1")
    issued = tile_op_dispatch(_910b1_set_cmp_mask_op(barrier=False), TileOpType.ASCEND_C_API)
    op = _910b1_set_cmp_mask_op(barrier=True)

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in lowered.cce_list] == [VInst.SET_CMP_MASK]
    assert lowered.cce_list[0].dtype is DType.UINT8
    assert lowered.cycles == lowered.latency == 0
    assert issued.cycles == pytest.approx(1.0)
    assert evaluated.cycles == pytest.approx(17.0)
    assert evaluated.unit_latency[CoreUnit.VEC] * arc.aiv_clock_freq == pytest.approx(17.0)
    assert evaluated.metadata["state_instructions"] == [{
        "inst": "SET_CMP_MASK",
        "issue_interval_cycles": 1.0,
        "ready_cycles": 2.0,
        "completion_cycles": 17.0,
        "writes_state": "CMPMASK",
    }]


def test_910b1_32_consecutive_set_cmp_mask_instructions_are_pipelined():
    arc = load_arc_config("910B1")
    instructions = [CceInst(VInst.SET_CMP_MASK, dtype=DType.UINT8)] * 32

    result = predict_cce_cycles(arc, instructions, barrier=True)

    # 32 one-cycle issues plus 16 cycles from the last issue to completion.
    assert result.cycles == pytest.approx(48.0)


def test_910b1_get_cmp_mask_waits_only_for_state_ready():
    arc = load_arc_config("910B1")
    consumer = [CceInst(VInst.GET_CMP_MASK)]
    target = [CceInst(VInst.SET_CMP_MASK, dtype=DType.UINT8), *consumer]

    with_dependency = predict_cce_cycles(arc, target, barrier=True)
    consumer_only = predict_cce_cycles(arc, consumer, barrier=True)

    assert with_dependency.cycles - consumer_only.cycles == pytest.approx(2.0)


def test_910b1_vsel_waits_only_for_cmpmask_state_ready():
    arc = load_arc_config("910B1")
    consumer = [
        CceInst(VInst.VSEL, dtype=DType.FP16, repeat=1, args={"selMode": "VSEL_CMPMASK_SPR"}),
    ]
    target = [CceInst(VInst.SET_CMP_MASK, dtype=DType.UINT8), *consumer]

    with_dependency = predict_cce_cycles(arc, target, barrier=True)
    consumer_only = predict_cce_cycles(arc, consumer, barrier=True)

    assert with_dependency.cycles - consumer_only.cycles == pytest.approx(2.0)


def test_910b1_set_cmp_mask_reproduces_serialized_context_delta():
    arc = load_arc_config("910B1")
    barrier = CceInst(VInst.PIPE_BARRIER, args={"cce_args": [CcePipe.PIPE_V.value]})
    control = [barrier, barrier, CceInst(VInst.GET_CMP_MASK), barrier]
    target = [
        barrier,
        CceInst(VInst.SET_CMP_MASK, dtype=DType.UINT8),
        barrier,
        CceInst(VInst.GET_CMP_MASK),
        barrier,
    ]

    target_cycles = predict_cce_cycles(arc, target).cycles
    control_cycles = predict_cce_cycles(arc, control).cycles

    assert target_cycles - control_cycles == pytest.approx(17.0)


def test_910b1_real_select_lowering_consumes_cmpmask_at_ready_time():
    arc = load_arc_config("910B1")
    set_cmp_mask = tile_op_dispatch_cce(_910b1_set_cmp_mask_op(barrier=False), TileOpType.ASCEND_C_API)
    select = _basic_vector_op(
        arc,
        TileOpCode.SELECT,
        input_count=3,
        attrs={"repeat_time": 1, "sel_mode": "VSEL_CMPMASK_SPR"},
    )
    select_cce = tile_op_dispatch_cce(select, TileOpType.ASCEND_C_API)

    with_dependency = predict_cce_cycles(arc, [*set_cmp_mask.cce_list, *select_cce.cce_list], barrier=True)
    consumer_only = predict_cce_cycles(arc, select_cce.cce_list, barrier=True)

    assert [item.inst for item in select_cce.cce_list] == [VInst.VSEL]
    assert with_dependency.cycles - consumer_only.cycles == pytest.approx(2.0)


def test_910b1_select_tensor_tensor_count_follows_dav_c220_source_sequence():
    arc = load_arc_config("910B1")
    mask = TileEntity("mask", DType.UINT8, MemLoc.UB, [8])
    src0 = TileEntity("src0", DType.FP16, MemLoc.UB, [64])
    src1 = TileEntity("src1", DType.FP16, MemLoc.UB, [64])
    dst = TileEntity("dst", DType.FP16, MemLoc.UB, [64])
    context = TileOpContext(arc, core_num=1, barrier=True, enable_small_pkt_bw=False)
    op = TileOpEntity(
        "select_tensor_tensor",
        TileOpCode.SELECT,
        [mask, src0, src1],
        [dst],
        context,
        attrs={"count": 64, "sel_mode": "VSEL_TENSOR_TENSOR_MODE"},
    )

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in lowered.cce_list] == [
        VInst.SET_MASK_COUNT,
        VInst.VMASK,
        VInst.VECTOR_DUP,
        VInst.PIPE_BARRIER,
        VInst.SET_CMP_MASK,
        VInst.PIPE_BARRIER,
        VInst.VMASK,
        VInst.VSEL,
        VInst.PIPE_BARRIER,
        VInst.VMASK,
        VInst.SET_MASK_NORM,
    ]
    assert lowered.cce_list[1].args["cce_args"] == [0, 32]
    assert lowered.cce_list[4].dtype is DType.UINT8
    assert lowered.cce_list[6].args["cce_args"] == [0, 64]
    assert lowered.cce_list[7].args["selMode"] == "VSEL_TENSOR_TENSOR_MODE"


def test_910b1_transpose_is_one_fixed_halfword_instruction():
    arc = load_arc_config("910B1")
    context = TileOpContext(arc, core_num=1, barrier=True, enable_small_pkt_bw=False)
    src = TileEntity("src", DType.FP16, MemLoc.UB, [256])
    dst = TileEntity("dst", DType.FP16, MemLoc.UB, [256])
    op = TileOpEntity("transpose", TileOpCode.TRANSPOSE, [src], [dst], context)

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert [(item.inst, item.dtype, item.repeat) for item in lowered.cce_list] == [
        (VInst.VTRANS, DType.FP16, 1),
    ]
    assert evaluated.cycles == pytest.approx(5.0)

    fp32 = TileEntity("fp32", DType.FP32, MemLoc.UB, [128])
    unsupported = TileOpEntity("transpose_fp32", TileOpCode.TRANSPOSE, [fp32], [fp32], context)
    with pytest.raises(NotImplementedError, match="16-bit"):
        tile_op_dispatch(unsupported, TileOpType.ASCEND_C_API)


@pytest.mark.parametrize(
    ("opcode", "inst", "input_count"),
    [
        (TileOpCode.ABS, VInst.VABS, 1),
        (TileOpCode.ADD, VInst.VADD, 2),
        (TileOpCode.DIV, VInst.VDIV, 2),
        (TileOpCode.EXP, VInst.VEXP, 1),
        (TileOpCode.LN, VInst.VLN, 1),
        (TileOpCode.MAX, VInst.VMAX, 2),
        (TileOpCode.MIN, VInst.VMIN, 2),
        (TileOpCode.MUL, VInst.VMUL, 2),
        (TileOpCode.SQRT, VInst.VSQRT, 1),
        (TileOpCode.SUB, VInst.VSUB, 2),
    ],
)
def test_count_mode_apis_follow_dav_c220_source_sequence(arc, opcode, inst, input_count):
    tile_op = _basic_vector_op(arc, opcode, input_count=input_count)

    lowered = tile_op_dispatch_cce(tile_op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API)

    assert lowered.latency == lowered.cycles == 0
    assert lowered.unit_latency == {}
    assert [item.inst for item in lowered.cce_list] == [
        VInst.SET_MASK_COUNT,
        VInst.VMASK,
        inst,
        VInst.SET_MASK_NORM,
        VInst.VMASK,
    ]
    assert lowered.cce_list[1].args == {"cce_args": [0, 256]}
    assert evaluated.cycles > 0
    assert set(evaluated.unit_latency) == {CoreUnit.VEC}


def test_a2a3_api_evaluation_uses_raw_cce_cost_without_api_calibration(arc):
    tile_op = _basic_vector_op(arc, TileOpCode.ADD, input_count=2, attrs={"count": 256})
    lowered = tile_op_dispatch_cce(tile_op, TileOpType.ASCEND_C_API)

    raw = predict_cce_cycles(arc, lowered.cce_list)
    evaluated = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API)

    assert evaluated.cycles == pytest.approx(raw.cycles)
    assert evaluated.unit_latency[CoreUnit.VEC] * arc.aiv_clock_freq == pytest.approx(
        raw.unit_cycles[CoreUnit.VEC]
    )
    assert "api_level_calibration" not in evaluated.metadata


def test_910b1_serialized_muls_prices_active_work_in_partial_terminal_repeat():
    arc = load_arc_config("910B1")

    def predict(count):
        op = _basic_vector_op(
            arc,
            TileOpCode.MULS,
            input_count=1,
            attrs={"count": count, "scalar": 1.25},
            dtype=DType.FP16,
        )
        op.context.barrier = True
        return tile_op_dispatch(op, TileOpType.ASCEND_C_API).cycles

    # Reference snapshots after near-integer export: C=1 and A=6.0703125.
    # These checks cover lowering; hardware-baseline tests gate measured accuracy.
    assert predict(128) == pytest.approx(14.0)
    assert predict(127) == pytest.approx(20.0703125)
    assert predict(129) == pytest.approx(21.0703125)
    assert predict(255 * 128) == pytest.approx(268.0)


def test_910b1_serialized_div_retains_count_mask_occupancy():
    arc = load_arc_config("910B1")

    def predict(count):
        op = _basic_vector_op(
            arc,
            TileOpCode.DIV,
            input_count=2,
            attrs={"count": count},
            dtype=DType.FP16,
        )
        op.context.barrier = True
        return tile_op_dispatch(op, TileOpType.ASCEND_C_API).cycles

    # The independent stage fit gives H=21, C~=8 and a six-cycle
    # unaligned correction. Mask/complete-call protocol adds 4+2 once.
    for count, expected in [(1, 27), (127, 33), (129, 35), (273, 43)]:
        assert predict(count) == pytest.approx(expected, abs=0.15)


def test_910b3_serialized_completion_does_not_append_legacy_interval(arc):
    op = _basic_vector_op(
        arc,
        TileOpCode.MULS,
        input_count=1,
        attrs={"count": 127, "scalar": 1.25},
        dtype=DType.FP16,
    )
    op.context.barrier = True

    result = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert result.cycles == pytest.approx(35.2508 + 1.030756)


@pytest.mark.parametrize(
    ("opcode", "inst", "input_count", "attrs"),
    [
        (TileOpCode.ADDS, VInst.VADDS, 1, {"scalar": 1.0}),
        (TileOpCode.MULS, VInst.VMULS, 1, {"scalar": 2.0}),
        (TileOpCode.DUPLICATE, VInst.VECTOR_DUP, 0, {"scalar": 0.0}),
        (TileOpCode.LEAKY_RELU, VInst.VLRELU, 1, {"scalar": 0.01}),
    ],
)
def test_wrapper_mask_apis_lower_through_control_api_models(arc, opcode, inst, input_count, attrs):
    tile_op = _basic_vector_op(arc, opcode, input_count=input_count, attrs=attrs)

    result = tile_op_dispatch_cce(tile_op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in result.cce_list] == [
        VInst.SET_MASK_COUNT,
        VInst.VMASK,
        inst,
        VInst.VMASK,
        VInst.SET_MASK_NORM,
    ]
    assert result.cce_list[1].args == {"cce_args": [0, 256]}
    assert result.cce_list[3].args == {"cce_args": [-1, -1]}
    assert result.cce_list[2].args["scalar"] == attrs["scalar"]


@pytest.mark.parametrize(
    ("opcode", "inst"),
    [
        (TileOpCode.BLOCK_REDUCE_MAX, VInst.VCGMAX),
        (TileOpCode.BLOCK_REDUCE_SUM, VInst.VCGADD),
        (TileOpCode.WHOLE_REDUCE_MAX, VInst.VCMAX),
        (TileOpCode.WHOLE_REDUCE_SUM, VInst.VCADD),
    ],
)
def test_fixed_reduce_apis_lower_mask_then_intrinsic(arc, opcode, inst):
    tile_op = _basic_vector_op(arc, opcode, attrs={"mask": 128, "repeat_time": 2})

    result = tile_op_dispatch_cce(tile_op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in result.cce_list] == [VInst.VMASK, inst]
    assert result.cce_list[0].args == {"cce_args": [-1, -1]}
    assert result.cce_list[1].repeat == 2


def test_direct_leaf_apis_use_source_vinsts(arc):
    select = _basic_vector_op(arc, TileOpCode.SELECT, input_count=2)
    brcb = _basic_vector_op(arc, TileOpCode.BRCB)
    copy = _basic_vector_op(arc, TileOpCode.DATA_COPY_UB2UB)

    results = [
        tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
        for op in (select, brcb, copy)
    ]

    assert [[item.inst for item in result.cce_list] for result in results] == [
        [VInst.VSEL],
        [VInst.VBRCB],
        [VInst.COPY_UBUF_TO_UBUF],
    ]
    assert results[2].cce_list[0].args["bytes"] == 512
    assert all(
        not {"name", "source", "row"}.intersection(item.args)
        for result in results
        for item in result.cce_list
    )


def test_mmad_uses_cube_costmodel(arc):
    a = TileEntity("a", DType.FP16, MemLoc.L0A, [16, 16])
    b = TileEntity("b", DType.FP16, MemLoc.L0B, [16, 16])
    c = TileEntity("c", DType.FP32, MemLoc.L0C, [16, 16])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    tile_op = TileOpEntity("mmad", TileOpCode.MMAD, [a, b], [c], context)

    lowered = tile_op_dispatch_cce(tile_op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in lowered.cce_list] == [VInst.MAD]
    assert lowered.cce_list[0].args["m"] == 16
    assert lowered.cce_list[0].args["k"] == 16
    assert lowered.cce_list[0].args["n"] == 16
    assert evaluated.cycles > 0
    assert set(evaluated.unit_latency) == {CoreUnit.CUBE}


def test_ascend_c_api_reduce_sum_is_vec_only(arc):
    tile_op = _tile_op(arc, TileOpCode.REDUCE_SUM, [16, 512], [16, 1])

    result = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API)

    assert result.latency > 0
    assert result.cycles > 0
    assert set(result.unit_latency) == {CoreUnit.VEC}


def test_logical_reduce_attrs_stay_on_version_zero(arc):
    tile_op = _tile_op(arc, TileOpCode.REDUCE_SUM, [16, 512], [16, 1])
    tile_op.attrs.update({"axis": 1, "keepdim": True, "pipeline_stage": 0})

    selected = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API)
    legacy = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API, version=0)

    assert selected.cycles == legacy.cycles
    assert [item.inst for item in selected.cce_list] == [item.inst for item in legacy.cce_list]


def test_ascend_c_api_reduce_large_axis_costs_more_than_small_axis(arc):
    small = _tile_op(arc, TileOpCode.REDUCE_MAX, [16, 32], [16, 1])
    large = _tile_op(arc, TileOpCode.REDUCE_MAX, [16, 512], [16, 1])

    small_result = tile_op_dispatch(small, TileOpType.ASCEND_C_API)
    large_result = tile_op_dispatch(large, TileOpType.ASCEND_C_API)

    assert large_result.cycles > small_result.cycles
    assert set(small_result.unit_latency) == {CoreUnit.VEC}
    assert set(large_result.unit_latency) == {CoreUnit.VEC}


def test_public_tileop_api_can_select_ascend_c_api(arc):
    tile_op = _tile_op(arc, TileOpCode.EXP, [8, 128], [8, 128])

    result = predict_tileop(
        tile_op=tile_op,
        arch=ArchName.N910B3,
        model_type=TileOpModelType.ASCEND_C_API,
    )

    assert result.latency > 0
    assert set(result.unit_latency) == {CoreUnit.VEC}


@pytest.mark.parametrize("model_type", [TileOpType.PLAIN, TileOpType.ASCEND_C_API])
def test_abs_fp32_uses_direct_vabs(arc, model_type):
    result = tile_op_dispatch(
        _tile_op(arc, TileOpCode.ABS, [1, 4, 2, 2], [1, 4, 2, 2]),
        model_type,
        version=0,
    )

    assert [step["intrinsic"] for step in result.metadata["cce_steps"]] == ["VABS"]


@pytest.mark.parametrize("model_type", [TileOpType.PLAIN, TileOpType.ASCEND_C_API])
def test_abs_int64_uses_cann_fallback_with_explicit_profiles(arc, model_type):
    result = tile_op_dispatch(
        _tile_op(arc, TileOpCode.ABS, [7, 7], [7, 7], dtype=DType.INT64),
        model_type,
        version=0,
    )

    assert [step["intrinsic"] for step in result.metadata["cce_steps"]] == [
        "VABS", "VADDS", "VMAX",
    ]
    assert result.metadata["semantic_instruction"] == "VNOT -> VADDS(1) -> VMAX"
    assert "INT64 repeat width" in result.metadata["profile_proxy"]


@pytest.mark.parametrize("model_type", [TileOpType.PLAIN, TileOpType.ASCEND_C_API])
def test_abs_bf16_uses_explicit_vabs_profile_proxy(arc, model_type):
    result = tile_op_dispatch(
        _tile_op(arc, TileOpCode.ABS, [64, 64], [64, 64], dtype=DType.BF16),
        model_type,
        version=0,
    )

    assert [step["intrinsic"] for step in result.metadata["cce_steps"]] == ["VABS"]
    assert result.metadata["semantic_instruction"] == "VABS"
    assert "BF16 repeat width" in result.metadata["profile_proxy"]


def test_range_int64_uses_output_elements_and_explicit_profile_proxy(arc):
    dst = TileEntity("dst", DType.INT64, MemLoc.UB, [13])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    tile_op = TileOpEntity("arange", TileOpCode.RANGE, [], [dst], context)

    result = tile_op_dispatch(tile_op, TileOpType.PLAIN)

    assert result.cycles > 0
    assert result.metadata["cce_steps"][0]["intrinsic"] == "VADD"
    assert result.metadata["cce_steps"][0]["repeat"] == 1
    assert result.metadata["semantic_instruction"] == "VADD recurrence after work-unit initialization"
    assert "INT64 repeat width" in result.metadata["profile_proxy"]


def test_eye_bf16_reports_zero_fill_and_omitted_diagonal_cost(arc):
    dst = TileEntity("dst", DType.BF16, MemLoc.UB, [11, 11])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    result = tile_op_dispatch(
        TileOpEntity("eye", TileOpCode.EYE, [], [dst], context), TileOpType.PLAIN,
    )

    assert result.metadata["cce_steps"][0]["intrinsic"] == "VECTOR_DUP"
    assert result.metadata["semantic_instruction"] == "zero-fill plus scalar diagonal writes"
    assert "diagonal scalar stores" in result.metadata["omitted_cost"]
    assert "BF16 repeat width" in result.metadata["profile_proxy"]


@pytest.mark.parametrize("model_type", [TileOpType.PLAIN, TileOpType.ASCEND_C_API])
def test_random_normal_reports_box_muller_proxy_chain(arc, model_type):
    out = TileEntity("randn", DType.FP32, MemLoc.UB, [30])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    tile_op = TileOpEntity("randn", TileOpCode.RANDOM_NORMAL, [], [out], context)

    result = tile_op_dispatch(tile_op, model_type)

    assert result.cycles > 0
    assert result.metadata["semantic_algorithm"].endswith("Box-Muller normal transform")
    assert result.metadata["source_generation"].startswith("arch35")
    assert [step["name"] for step in result.metadata["cce_steps"]] == [
        "Maxs(eps)", "Ln", "Muls(2*pi)", "Muls(-2)", "Sqrt",
        "Cos (VEXP profile proxy)", "Sin (VEXP profile proxy)",
        "Mul radius*cos", "Mul radius*sin",
    ]


@pytest.mark.parametrize("model_type", [TileOpType.PLAIN, TileOpType.ASCEND_C_API])
def test_random_uniform_reports_range_transform_and_omissions(arc, model_type):
    out = TileEntity("uniform_", DType.FP16, MemLoc.UB, [2, 3])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    tile_op = TileOpEntity("uniform_", TileOpCode.RANDOM_UNIFORM, [], [out], context)

    result = tile_op_dispatch(tile_op, model_type)

    assert result.cycles > 0
    assert result.metadata["semantic_algorithm"].endswith("from + (to-from) * U")
    assert "PhiloxRandom" in result.metadata["omitted_cost"]
    assert [step["name"] for step in result.metadata["cce_steps"]] == [
        "Muls(to-from)", "Adds(from)",
    ]


def test_ascend_c_api_cast_exposes_conversion_step(arc):
    src = TileEntity("src", DType.FP32, MemLoc.UB, [8, 128])
    dst = TileEntity("dst", DType.FP16, MemLoc.UB, [8, 128])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    tile_op = TileOpEntity("cast", TileOpCode.CAST, [src], [dst], context)

    result = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API)

    assert result.latency > 0
    assert set(result.unit_latency) == {CoreUnit.VEC}
    assert [item.inst for item in result.cce_list] == [
        VInst.SET_MASK_COUNT,
        VInst.VMASK,
        VInst.VCONV_F322F16,
        VInst.SET_MASK_NORM,
        VInst.VMASK,
    ]


def test_int64_to_fp16_cast_uses_explicit_uncalibrated_proxy(arc):
    src = TileEntity("src", DType.INT64, MemLoc.UB, [2, 2])
    dst = TileEntity("dst", DType.FP16, MemLoc.UB, [2, 2])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    tile_op = TileOpEntity("cast", TileOpCode.CAST, [src], [dst], context)

    result = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API, version=0)

    assert [step["intrinsic"] for step in result.metadata["cce_steps"]] == ["CONV_F322F16"]
    assert "INT64->FP16" in result.metadata["profile_proxy"]


def test_rsqrt_exposes_a2a3_sqrt_duplicate_div_sequence(arc):
    tile_op = _tile_op(arc, TileOpCode.RSQRT, [1, 26, 16, 1], [1, 26, 16, 1])
    result = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API, version=0)
    intrinsics = [
        step["intrinsic"] for step in result.metadata["cce_steps"]
        if step["intrinsic"] is not None
    ]
    assert intrinsics == ["VSQRT", "VECTOR_DUP", "VDIV"]
    assert result.latency > 0


def test_sqrt_exposes_a2a3_vsqrt_sequence(arc):
    tile_op = _tile_op(arc, TileOpCode.SQRT, [1, 30, 1], [1, 30, 1])
    result = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API, version=0)
    intrinsics = [
        step["intrinsic"] for step in result.metadata["cce_steps"]
        if step["intrinsic"] is not None
    ]
    assert intrinsics == ["VSQRT"]
    assert result.latency > 0


def test_fp16_sqrt_exposes_source_casts(arc):
    tile_op = _tile_op(arc, TileOpCode.SQRT, [2, 30, 1], [2, 30, 1], DType.FP16)
    result = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API, version=0)
    intrinsics = [
        step["intrinsic"] for step in result.metadata["cce_steps"]
        if step["intrinsic"] is not None
    ]
    assert intrinsics == ["CONV_F162F32", "VSQRT", "CONV_F322F16"]


def test_fp16_rsqrt_exposes_source_casts(arc):
    tile_op = _tile_op(arc, TileOpCode.RSQRT, [8, 1], [8, 1], DType.FP16)
    result = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API, version=0)
    intrinsics = [
        step["intrinsic"] for step in result.metadata["cce_steps"]
        if step["intrinsic"] is not None
    ]
    assert intrinsics == ["CONV_F162F32", "VSQRT", "VECTOR_DUP", "VDIV", "CONV_F322F16"]


def test_sin_exposes_a2a3_v3_polynomial_sequence(arc):
    tile_op = _tile_op(arc, TileOpCode.SIN, [4, 384], [4, 384])
    result = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API)
    intrinsics = [
        step["intrinsic"] for step in result.metadata["cce_steps"]
        if step["intrinsic"] is not None
    ]
    assert len(intrinsics) == 41
    assert intrinsics[:6] == ["VMULS", "VMULS", "VADD", "VADD", "VMULS", "VSUB"]
    assert intrinsics[-2:] == ["VMINS", "VMAXS"]
    assert result.latency > 0


def test_public_tileop_selection_falls_back_when_micro_api_missing(arc):
    src = TileEntity("src", DType.FP16, MemLoc.GM, [16, 128])
    dst = TileEntity("dst", DType.FP16, MemLoc.UB, [16, 128])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    tile_op = TileOpEntity("copy", TileOpCode.COPY, [src], [dst], context)
    request = TileOpRequest(
        tile_op=tile_op,
        arch=ArchName.N910B3,
        model_type=TileOpModelType.ASCEND_C_API,
    )

    result = predict_tileop_with_selection(
        request,
        selection=TileOpModelSelection(
            suite=TileOpModelType.ASCEND_C_API,
            fallback_suite=TileOpModelType.DEFAULT,
        ),
    )

    assert result.latency.latency > 0
    assert result.metadata.fallback is True
    assert result.metadata.used_suite == TileOpModelType.DEFAULT.value


def test_broadcast_sub_uses_softmax_brcb_sub_sequence(arc):
    lhs = TileEntity("lhs", DType.FP32, MemLoc.UB, [8, 512])
    rhs = TileEntity("rhs", DType.FP32, MemLoc.UB, [8, 1])
    dst = TileEntity("dst", DType.FP32, MemLoc.UB, [8, 512])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    broadcast_sub = TileOpEntity(
        "sub",
        TileOpCode.SUB,
        [lhs, rhs],
        [dst],
        context,
    )
    plain_sub = TileOpEntity("sub_plain", TileOpCode.SUB, [lhs, lhs], [dst], context)

    broadcast_result = tile_op_dispatch(broadcast_sub, TileOpType.ASCEND_C_API)
    plain_result = tile_op_dispatch(plain_sub, TileOpType.ASCEND_C_API)

    assert broadcast_result.cycles > plain_result.cycles
    assert set(broadcast_result.unit_latency) == {CoreUnit.VEC}
    assert [item.inst for item in broadcast_result.cce_list] == [
        VInst.VBRCB,
        VInst.PIPE_BARRIER,
        VInst.VSUB,
        VInst.PIPE_BARRIER,
    ]
    assert [item.inst.value for item in broadcast_result.cce_list] == [
        "VBRCB",
        "PIPE_BARRIER",
        "VSUB",
        "PIPE_BARRIER",
    ]


def test_ascend_c_api_can_return_cce_list_without_evaluating(arc):
    tile_op = _tile_op(arc, TileOpCode.EXP, [8, 128], [8, 128])

    result = tile_op_dispatch_cce(tile_op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API)

    assert result.latency == 0
    assert result.cycles == 0
    assert result.unit_latency == {}
    assert evaluated.cycles > 0
    assert evaluated.unit_latency
    assert [item.inst for item in result.cce_list] == [
        VInst.SET_MASK_COUNT,
        VInst.VMASK,
        VInst.VEXP,
        VInst.SET_MASK_NORM,
        VInst.VMASK,
    ]
    assert [item.repeat for item in result.cce_list if item.inst is VInst.VEXP] == [1]
    assert result.cce_list[1].args["cce_args"] == [0, 1024]


def test_exp_count_mode_preserves_one_vexp_and_scales_cycles(arc):
    small = _tile_op(arc, TileOpCode.EXP, [128], [128], dtype=DType.FP16)
    large = _tile_op(arc, TileOpCode.EXP, [1024], [1024], dtype=DType.FP16)

    small_result = tile_op_dispatch(small, TileOpType.ASCEND_C_API)
    large_result = tile_op_dispatch(large, TileOpType.ASCEND_C_API)

    assert [item.inst for item in large_result.cce_list].count(VInst.VEXP) == 1
    assert large_result.cce_list[1].args["cce_args"] == [0, 1024]
    assert large_result.cycles > small_result.cycles


def test_exp_equal_element_shapes_have_identical_lowering_and_cycles(arc):
    results = [
        tile_op_dispatch(
            _tile_op(arc, TileOpCode.EXP, shape, shape, dtype=DType.FP16),
            TileOpType.ASCEND_C_API,
        )
        for shape in ([1024], [8, 128], [16, 64])
    ]

    assert [result.cycles for result in results] == [results[0].cycles] * 3
    assert [[item.inst for item in result.cce_list] for result in results] == [
        [item.inst for item in results[0].cce_list]
    ] * 3
    assert [result.cce_list[1].args["cce_args"] for result in results] == [[0, 1024]] * 3


def test_independent_cce_costmodel_predicts_lowered_vec_list(arc):
    tile_op = _tile_op(arc, TileOpCode.EXP, [8, 128], [8, 128])
    lowered = tile_op_dispatch_cce(tile_op, TileOpType.ASCEND_C_API)

    result = predict_cce_cycles(arc, lowered.cce_list, barrier=tile_op.context.barrier)

    assert result.cycles > 0
    assert set(result.unit_cycles) == {CoreUnit.VEC}


def test_event_control_instructions_do_not_change_standalone_vec_pricing(arc):
    tile_op = _tile_op(arc, TileOpCode.EXP, [128], [128], dtype=DType.FP16)
    lowered = tile_op_dispatch_cce(tile_op, TileOpType.ASCEND_C_API).cce_list
    sync_args = {"cce_args": [CcePipe.PIPE_MTE2.value, CcePipe.PIPE_V.value, 0]}
    with_events = [
        CceInst(VInst.SET_FLAG, args=sync_args),
        *lowered,
        CceInst(VInst.WAIT_FLAG, args=sync_args),
    ]

    assert predict_cce_cycles(arc, with_events).cycles == predict_cce_cycles(arc, lowered).cycles


def test_control_instructions_are_explicitly_zero_cost_in_cce_model(arc):
    sync_args = {"cce_args": [CcePipe.PIPE_MTE2.value, CcePipe.PIPE_V.value, 0]}
    controls = [
        CceInst(VInst.VMASK, args={"cce_args": [0, 127]}),
        CceInst(VInst.PIPE_BARRIER, args={"cce_args": [CcePipe.PIPE_V.value]}),
        CceInst(VInst.SET_FLAG, args=sync_args),
        CceInst(VInst.WAIT_FLAG, args=sync_args),
    ]

    result = predict_cce_cycles(arc, controls)

    assert result.cycles == 0
    assert result.unit_cycles == {}


def test_910b1_empty_pipe_barrier_has_no_vector_drain_cost():
    arc = load_arc_config("910B1")
    barrier = CceInst(VInst.PIPE_BARRIER, args={"cce_args": [CcePipe.PIPE_V.value]})

    assert predict_cce_cycles(arc, [barrier]).cycles == 0


def test_910b1_explicit_pipe_barrier_waits_for_latest_pending_vector():
    arc = load_arc_config("910B1")
    barrier = CceInst(VInst.PIPE_BARRIER, args={"cce_args": [CcePipe.PIPE_V.value]})
    instructions = [
        CceInst(VInst.VADDS, dtype=DType.FP16, repeat=1),
        CceInst(VInst.VECTOR_DUP, dtype=DType.FP16, repeat=1),
        barrier,
    ]

    # Intrinsic completion is max(7, 1+2), followed by occupied PIPE_V=16.
    assert predict_cce_cycles(arc, instructions).cycles == pytest.approx(23.0)


def test_910b1_vmuls_pipe_barrier_uses_shared_completion_boundary():
    arc = load_arc_config("910B1")
    barrier = CceInst(VInst.PIPE_BARRIER, args={"cce_args": [CcePipe.PIPE_V.value]})
    vmuls = CceInst(VInst.VMULS, dtype=DType.FP16, repeat=1)

    # C=8; a complete-call observation adds 2, an occupied PIPE_V adds 16.
    # This sequence has no count-mask setup.
    assert predict_cce_cycles(arc, [vmuls], barrier=True).cycles == pytest.approx(10.0)
    assert predict_cce_cycles(arc, [vmuls, barrier]).cycles == pytest.approx(24.0)


def test_910b1_count_mask_protocol_is_charged_once():
    arc = load_arc_config("910B1")
    barrier = CceInst(VInst.PIPE_BARRIER, args={"cce_args": [CcePipe.PIPE_V.value]})
    instructions = [
        CceInst(VInst.SET_MASK_COUNT),
        CceInst(VInst.VMASK, args={"cce_args": [0, 128]}),
        CceInst(VInst.VMULS, dtype=DType.FP16, repeat=1),
        barrier,
        CceInst(VInst.SET_MASK_NORM),
        CceInst(VInst.VMASK, args={"cce_args": [-1, -1]}),
    ]

    assert predict_cce_cycles(arc, instructions).cycles == pytest.approx(28.0)


def test_910b1_source_api_call_boundary_serializes_adjacent_vectors():
    arc = load_arc_config("910B1")
    barrier = CceInst(VInst.PIPE_BARRIER, args={"cce_args": [CcePipe.PIPE_V.value]})
    instructions = [
        CceInst(VInst.VADDS, dtype=DType.FP16, repeat=1, source_api_call_start=True),
        CceInst(VInst.VECTOR_DUP, dtype=DType.FP16, repeat=1, source_api_call_start=True),
        barrier,
    ]

    # CANN 9.0 retains the two Level-0 calls. On 910B1 their boundary has the
    # same serialization semantics as splitting the direct CCE pair by PIPE_V.
    assert predict_cce_cycles(arc, instructions).cycles == pytest.approx(41.0)


def test_vinst_component_is_defined_by_instruction_enum():
    assert VInst.VEXP.component is CoreUnit.VEC
    assert VInst.MAD.component is CoreUnit.CUBE
    assert VInst.GET_ACC_VAL.component is CoreUnit.AIV_SCALAR
    assert VInst.SCALAR_UB_LOAD.component is CoreUnit.AIV_SCALAR
    assert VInst.PIPE_BARRIER.component is None
    assert VInst.SET_FLAG.component is None
    assert VInst.WAIT_FLAG.component is None


def test_910b1_v_to_scalar_event_waits_for_scalar_ready_point():
    arc = load_arc_config("910B1")
    event_args = {
        "cce_args": [CcePipe.PIPE_V.value, CcePipe.PIPE_S.value, 0],
    }
    instructions = [
        CceInst(VInst.VCADD, dtype=DType.FP16, repeat=1),
        CceInst(VInst.SET_FLAG, args=event_args),
        CceInst(VInst.WAIT_FLAG, args=event_args),
    ]

    vector_only = predict_cce_cycles(arc, instructions[:1], barrier=True)
    with_event = predict_cce_cycles(arc, instructions, barrier=True)

    assert vector_only.cycles == pytest.approx(32.0)
    assert with_event.cycles == pytest.approx(51.0)
    assert CoreUnit.AIV_SCALAR not in with_event.unit_cycles


def test_910b1_reduce_handoff_reuses_scalar_ready_state_across_consumers():
    arc = load_arc_config("910B1")

    def event(src, dst):
        args = {"cce_args": [src.value, dst.value, 0]}
        return [CceInst(VInst.SET_FLAG, args=args), CceInst(VInst.WAIT_FLAG, args=args)]

    through_vector = event(CcePipe.PIPE_V, CcePipe.PIPE_S)
    through_scalar = event(CcePipe.PIPE_S, CcePipe.PIPE_V)
    through_mte3 = event(CcePipe.PIPE_S, CcePipe.PIPE_MTE3)
    instructions = [
        CceInst(VInst.VCMAX, dtype=DType.FP16, repeat=1),
        *through_vector,
        CceInst(VInst.SCALAR_UB_LOAD, dtype=DType.FP16),
        CceInst(
            VInst.SCALAR_UB_STORE,
            dtype=DType.FP16,
            args={"dependency_source": "scalar_ub"},
        ),
        *through_scalar,
    ]

    scalar_ready = predict_cce_cycles(arc, instructions)
    both_consumers = predict_cce_cycles(arc, [*instructions, *through_mte3])

    assert scalar_ready.cycles == pytest.approx(76.0)
    assert both_consumers.cycles == pytest.approx(76.0)


def test_910b1_scalar_profiles_are_available():
    arc = load_arc_config("910B1")

    load = arc.cce_intrinsic("SCALAR_UB_LOAD", DType.FP16)
    scalar_op = arc.cce_intrinsic("SCALAR_OP", DType.FP32)
    idle_v_s = arc.cce_intrinsic("HARD_EVENT_V_S", None, "idle")
    get_acc = arc.cce_intrinsic("GET_ACC_VAL", DType.FP16)
    accumulator_store = arc.cce_intrinsic(
        "SCALAR_UB_STORE", DType.FP16, "accumulator"
    )
    vcadd_to_scalar = arc.vec_dependency(
        VecOpType.VCADD,
        DType.FP16,
        CcePipe.PIPE_S.value,
    )

    assert load is not None and load.issue_cycles == pytest.approx(17.0)
    assert scalar_op is not None and scalar_op.issue_cycles == pytest.approx(1.0)
    assert idle_v_s is not None and idle_v_s.ready_cycles == pytest.approx(5.0)
    assert get_acc is not None and get_acc.issue_cycles == pytest.approx(1.0)
    assert accumulator_store is not None and accumulator_store.ready_cycles == pytest.approx(22.0)
    assert vcadd_to_scalar is not None
    assert vcadd_to_scalar.ready_cycles == pytest.approx(51.0)
    assert vcadd_to_scalar.repeat_cycles == pytest.approx(3.0)


def test_910b1_vsel_mode2_uses_its_dependency_context():
    arc = load_arc_config("910B1")
    barrier = CceInst(VInst.PIPE_BARRIER, args={"cce_args": [CcePipe.PIPE_V.value]})
    mode2 = CceInst(
        VInst.VSEL,
        dtype=DType.FP16,
        repeat=1,
        args={"selMode": "VSEL_TENSOR_TENSOR_MODE"},
    )

    assert predict_cce_cycles(arc, [mode2, barrier]).cycles == pytest.approx(20.0)


def test_pipe_barrier_pipe_v_follows_source_arch_branch(arc):
    src = TileEntity("src", DType.FP32, MemLoc.UB, [1])
    dst = TileEntity("dst", DType.FP32, MemLoc.UB, [1])
    a2a3_context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    a2a3_op = TileOpEntity(
        "pipe_v",
        TileOpCode.PIPE_BARRIER,
        [src],
        [dst],
        a2a3_context,
        attrs={"pipe": CcePipe.PIPE_V},
    )

    a5 = load_arc_config("950PR_9599")
    a5_context = TileOpContext(a5, core_num=1, barrier=False, enable_small_pkt_bw=False)
    a5_op = TileOpEntity(
        "pipe_v",
        TileOpCode.PIPE_BARRIER,
        [src],
        [dst],
        a5_context,
        attrs={"pipe": CcePipe.PIPE_V},
    )

    a2a3_cce_list = tile_op_dispatch_cce(a2a3_op, TileOpType.ASCEND_C_API).cce_list
    assert [item.inst for item in a2a3_cce_list] == [VInst.PIPE_BARRIER]
    assert a2a3_cce_list[0].args["cce_args"] == [CcePipe.PIPE_V.value]

    a2a3_aic_op = TileOpEntity(
        "pipe_v_aic",
        TileOpCode.PIPE_BARRIER,
        [src],
        [dst],
        a2a3_context,
        attrs={"pipe": CcePipe.PIPE_V, "core_type": CoreType.AIC},
    )
    assert tile_op_dispatch_cce(a2a3_aic_op, TileOpType.ASCEND_C_API).cce_list == []
    a5_cce_list = tile_op_dispatch_cce(a5_op, TileOpType.ASCEND_C_API).cce_list
    assert [item.inst for item in a5_cce_list] == [VInst.PIPE_BARRIER]
    assert a5_cce_list[0].args["cce_args"] == [CcePipe.PIPE_V.value]


def test_set_mask_lowers_explicit_and_len_overloads(arc):
    explicit = _control_op(arc, TileOpCode.SET_MASK, cce_args=[0, 127])
    fp16_len = _control_op(arc, TileOpCode.SET_MASK, len=80, dtype=DType.FP16)
    fp32_full = _control_op(arc, TileOpCode.SET_MASK, len=64, dtype=DType.FP32)

    explicit_result = tile_op_dispatch_cce(explicit, TileOpType.ASCEND_C_API)
    fp16_result = tile_op_dispatch_cce(fp16_len, TileOpType.ASCEND_C_API)
    fp32_result = tile_op_dispatch_cce(fp32_full, TileOpType.ASCEND_C_API)

    assert [item.inst for item in explicit_result.cce_list] == [VInst.VMASK]
    assert explicit_result.cce_list[0].args == {"cce_args": [0, 127]}
    assert fp16_result.cce_list[0].args == {"cce_args": [(1 << 16) - 1, -1]}
    assert fp32_result.cce_list[0].args == {"cce_args": [0, -1]}


def test_set_mask_len_overload_rejects_non_dtype(arc):
    invalid = _control_op(arc, TileOpCode.SET_MASK, len=64, dtype="FP32")

    with pytest.raises(TypeError, match="SetMask dtype must be DType, got str"):
        tile_op_dispatch_cce(invalid, TileOpType.ASCEND_C_API)


def test_set_mask_and_reset_mask_follow_aic_noop_branch(arc):
    disabled = _control_op(arc, TileOpCode.SET_MASK, cce_args=[0, 1], is_set_mask=False)
    aic_set = _control_op(arc, TileOpCode.SET_MASK, cce_args=[0, 1], core_type=CoreType.AIC)
    aic_reset = _control_op(arc, TileOpCode.RESET_MASK, core_type=CoreType.AIC)
    aiv_reset = _control_op(arc, TileOpCode.RESET_MASK, core_type=CoreType.AIV)

    assert tile_op_dispatch_cce(disabled, TileOpType.ASCEND_C_API).cce_list == []
    assert tile_op_dispatch_cce(aic_set, TileOpType.ASCEND_C_API).cce_list == []
    assert tile_op_dispatch_cce(aic_reset, TileOpType.ASCEND_C_API).cce_list == []
    aiv_cce_list = tile_op_dispatch_cce(aiv_reset, TileOpType.ASCEND_C_API).cce_list
    assert [item.inst for item in aiv_cce_list] == [VInst.VMASK]
    assert aiv_cce_list[0].args == {"cce_args": [-1, -1]}


def test_a3_set_wait_flag_hard_event_lowering(arc):
    attrs = {"event": CceHardEvent.MTE2_V, "event_id": 3}
    set_flag = _control_op(arc, TileOpCode.SET_FLAG, **attrs)
    wait_flag = _control_op(arc, TileOpCode.WAIT_FLAG, **attrs)

    set_cce_list = tile_op_dispatch_cce(set_flag, TileOpType.ASCEND_C_API).cce_list
    wait_cce_list = tile_op_dispatch_cce(wait_flag, TileOpType.ASCEND_C_API).cce_list

    expected_args = [CcePipe.PIPE_MTE2.value, CcePipe.PIPE_V.value, 3]
    assert [item.inst for item in set_cce_list] == [VInst.SET_FLAG]
    assert set_cce_list[0].args == {"cce_args": expected_args}
    assert [item.inst for item in wait_cce_list] == [VInst.WAIT_FLAG]
    assert wait_cce_list[0].args == {"cce_args": expected_args}


def test_set_wait_flag_special_same_pipe_events_follow_source(arc):
    set_v_v = _control_op(arc, TileOpCode.SET_FLAG, event="HardEvent::V_V", event_id=0)
    wait_v_v = _control_op(arc, TileOpCode.WAIT_FLAG, event="V_V", event_id=0)
    set_fix_fix = _control_op(arc, TileOpCode.SET_FLAG, event="FIX_FIX", event_id=1)
    wait_fix_fix = _control_op(arc, TileOpCode.WAIT_FLAG, event="FIX_FIX", event_id=1)

    set_v_cce = tile_op_dispatch_cce(set_v_v, TileOpType.ASCEND_C_API).cce_list
    wait_v_cce = tile_op_dispatch_cce(wait_v_v, TileOpType.ASCEND_C_API).cce_list
    set_fix_cce = tile_op_dispatch_cce(set_fix_fix, TileOpType.ASCEND_C_API).cce_list
    wait_fix_cce = tile_op_dispatch_cce(wait_fix_fix, TileOpType.ASCEND_C_API).cce_list

    assert [item.inst for item in set_v_cce] == [VInst.PIPE_BARRIER]
    assert set_v_cce[0].args == {"cce_args": [CcePipe.PIPE_V.value]}
    assert wait_v_cce == []
    assert [item.inst for item in set_fix_cce] == [VInst.PIPE_BARRIER]
    assert [item.inst for item in wait_fix_cce] == [VInst.PIPE_BARRIER]
    assert set_fix_cce[0].args == wait_fix_cce[0].args == {"cce_args": [CcePipe.PIPE_FIX.value]}


def test_flag_direct_pipe_overload_is_arch_independent(arc):
    a5 = load_arc_config("950PR_9599")
    set_flag = _control_op(
        a5,
        TileOpCode.SET_FLAG,
        src_pipe=CcePipe.PIPE_MTE3,
        dst_pipe=CcePipe.PIPE_V,
        event_id=2,
    )
    wait_flag = _control_op(
        a5,
        TileOpCode.WAIT_FLAG,
        src_pipe="PIPE_MTE3",
        dst_pipe="PIPE_V",
        event_id=2,
    )

    set_cce_list = tile_op_dispatch_cce(set_flag, TileOpType.ASCEND_C_API).cce_list
    wait_cce_list = tile_op_dispatch_cce(wait_flag, TileOpType.ASCEND_C_API).cce_list

    assert [item.inst for item in set_cce_list] == [VInst.SET_FLAG]
    assert [item.inst for item in wait_cce_list] == [VInst.WAIT_FLAG]
    assert set_cce_list[0].args == wait_cce_list[0].args == {
        "cce_args": [CcePipe.PIPE_MTE3.value, CcePipe.PIPE_V.value, 2]
    }


def test_control_apis_use_cce_evaluation_path_and_keep_zero_cost(arc):
    controls = [
        _control_op(arc, TileOpCode.SET_MASK, cce_args=[0, 127]),
        _control_op(arc, TileOpCode.RESET_MASK, core_type=CoreType.AIV),
        _control_op(arc, TileOpCode.PIPE_BARRIER, pipe=CcePipe.PIPE_MTE2),
        _control_op(arc, TileOpCode.SET_MASK_COUNT),
        _control_op(arc, TileOpCode.SET_MASK_NORM),
        _control_op(arc, TileOpCode.SET_VECTOR_MASK, cce_args=[0, 127]),
        _control_op(
            arc,
            TileOpCode.SET_FLAG,
            src_pipe=CcePipe.PIPE_MTE2,
            dst_pipe=CcePipe.PIPE_V,
            event_id=0,
        ),
        _control_op(
            arc,
            TileOpCode.WAIT_FLAG,
            src_pipe=CcePipe.PIPE_MTE2,
            dst_pipe=CcePipe.PIPE_V,
            event_id=0,
        ),
    ]

    results = [tile_op_dispatch(control, TileOpType.ASCEND_C_API) for control in controls]

    assert [result.cycles for result in results] == [0] * 8
    assert [result.latency for result in results] == [0] * 8
    assert [result.unit_latency for result in results] == [{} for _ in range(8)]
    assert all(result.cce_list for result in results)


def test_add_with_broadcast_lhs_uses_materialized_output_shape(arc):
    small = TileEntity("small", DType.FP32, MemLoc.UB, [1, 1])
    full = TileEntity("full", DType.FP32, MemLoc.UB, [1, 4096])
    dst = TileEntity("dst", DType.FP32, MemLoc.UB, [1, 4096])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    broadcast = TileOpEntity("add_broadcast_lhs", TileOpCode.ADD, [small, full], [dst], context)
    no_broadcast = TileOpEntity("add_no_broadcast", TileOpCode.ADD, [full, full], [dst], context)

    broadcast_result = tile_op_dispatch(broadcast, TileOpType.ASCEND_C_API)
    no_broadcast_result = tile_op_dispatch(no_broadcast, TileOpType.ASCEND_C_API)

    assert broadcast_result.cycles == pytest.approx(no_broadcast_result.cycles)


def test_bitwise_and_reports_vand_source_with_explicit_profile_proxy(arc):
    lhs = TileEntity("lhs", DType.BOOL, MemLoc.UB, [3, 1, 12])
    rhs = TileEntity("rhs", DType.BOOL, MemLoc.UB, [3, 1, 12])
    dst = TileEntity("dst", DType.BOOL, MemLoc.UB, [3, 1, 12])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    tile_op = TileOpEntity(
        "bitwise_and",
        TileOpCode.BITWISE_AND,
        [lhs, rhs],
        [dst],
        context,
    )

    result = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API)

    assert result.cycles > 0
    assert result.metadata["cce_steps"][0]["name"] == "VAND (VMUL profile proxy)"
    assert result.metadata["cce_steps"][0]["intrinsic"] == "VMUL"
    assert result.metadata["cce_steps"][0]["source"] == "asc_and_impl.h"


def test_bitwise_not_reports_vnot_source_with_explicit_profile_proxy(arc):
    src = TileEntity("src", DType.BOOL, MemLoc.UB, [3, 1, 12])
    dst = TileEntity("dst", DType.BOOL, MemLoc.UB, [3, 1, 12])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    tile_op = TileOpEntity(
        "bitwise_not",
        TileOpCode.BITWISE_NOT,
        [src],
        [dst],
        context,
    )

    result = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API)

    assert result.cycles > 0
    assert result.metadata["cce_steps"][0]["name"] == "VNOT (VABS profile proxy)"
    assert result.metadata["cce_steps"][0]["intrinsic"] == "VABS"
    assert result.metadata["cce_steps"][0]["source"] == "asc_not_impl.h"


def test_bitwise_or_reports_vor_source_with_explicit_profile_proxy(arc):
    lhs = TileEntity("lhs", DType.BOOL, MemLoc.UB, [7, 9])
    rhs = TileEntity("rhs", DType.BOOL, MemLoc.UB, [7, 9])
    dst = TileEntity("dst", DType.BOOL, MemLoc.UB, [7, 9])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    tile_op = TileOpEntity(
        "bitwise_or",
        TileOpCode.BITWISE_OR,
        [lhs, rhs],
        [dst],
        context,
    )

    result = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API)

    assert result.cycles > 0
    assert result.metadata["cce_steps"][0]["name"] == "VOR (VADD profile proxy)"
    assert result.metadata["cce_steps"][0]["intrinsic"] == "VADD"
    assert result.metadata["cce_steps"][0]["source"] == "asc_or_impl.h"


def test_cos_reports_arch32_polynomial_sequence(arc):
    tile_op = _tile_op(arc, TileOpCode.COS, [1, 1, 32], [1, 1, 32])

    result = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API)

    intrinsic_steps = [
        step for step in result.metadata["cce_steps"]
        if step["intrinsic"] is not None
    ]
    assert result.cycles > 0
    assert len(intrinsic_steps) == 34
    assert intrinsic_steps[0]["name"] == "Muls(x, inv_pi)"
    assert intrinsic_steps[-1]["name"] == "Maxs(result, -1)"
    assert sum("profile proxy" in step["name"] for step in intrinsic_steps) == 2
    assert {step["source"] for step in intrinsic_steps} == {"cos_common_impl.h"}


@pytest.mark.parametrize(
    ("dtype", "shape", "prefix", "suffix"),
    [
        (DType.FP32, [1, 4, 11, 24], [], []),
        (DType.FP16, [1, 5, 13, 24], ["CONV_F162F32"], ["CONV_F322F16"]),
        (DType.BF16, [3, 2, 3, 24], ["CONV_BF162F32"], ["CONV_F322BF16"]),
    ],
)
def test_elu_reports_a2a3_precision_sequence(arc, dtype, shape, prefix, suffix):
    tile_op = _tile_op(arc, TileOpCode.ELU, shape, shape, dtype=dtype)

    result = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API)

    intrinsic_steps = [
        step for step in result.metadata["cce_steps"]
        if step["intrinsic"] is not None
    ]
    assert result.cycles > 0
    assert [step["intrinsic"] for step in intrinsic_steps] == prefix + [
        "VMINS", "VMULS", "VMAXS", "VEXP", "VADDS", "AXPY", "VMULS",
    ] + suffix
    assert {step["source"] for step in intrinsic_steps} == {
        "ops_legacy/elu.py::_elu_computer_precision"
    }


def test_nan_to_num_reports_three_compare_select_stages(arc):
    tile_op = _tile_op(arc, TileOpCode.NAN_TO_NUM, [2, 4, 64], [2, 4, 64])
    result = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API)
    intrinsic_steps = [s for s in result.metadata["cce_steps"] if s["intrinsic"] is not None]
    assert [s["intrinsic"] for s in intrinsic_steps] == [
        "CMPV_EQ", "VSEL", "CMPV_EQ", "VSEL", "CMPV_EQ", "VSEL",
    ]
    assert {s["source"] for s in intrinsic_steps} == {
        "ops_legacy/dynamic/nan_to_num.py::nan_to_num_compute"
    }


def test_floor_divide_reports_signed_integer_correction_sequence(arc):
    tile_op = _tile_op(arc, TileOpCode.FLOOR_DIVIDE, [11], [11], dtype=DType.INT64)
    result = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API)
    intrinsic_steps = [s for s in result.metadata["cce_steps"] if s["intrinsic"] is not None]
    assert [s["intrinsic"] for s in intrinsic_steps] == [
        "VCMPV_NE", "VDIV", "VMUL", "VSUB", "VCMPV_NE", "VSUB",
    ]
    assert result.metadata["semantic_algorithm"] == (
        "signed floor quotient with negative remainder correction"
    )


def test_reduce_output_shape_controls_source_broadcast_cost(arc):
    no_broadcast = _tile_op(arc, TileOpCode.REDUCE_SUM, [8, 512], [8, 1])
    with_broadcast = _tile_op(arc, TileOpCode.REDUCE_SUM, [8, 512], [8, 512])

    no_broadcast_result = tile_op_dispatch(no_broadcast, TileOpType.ASCEND_C_API)
    with_broadcast_result = tile_op_dispatch(with_broadcast, TileOpType.ASCEND_C_API)

    assert with_broadcast_result.cycles > no_broadcast_result.cycles
    assert set(with_broadcast_result.unit_latency) == {CoreUnit.VEC}
