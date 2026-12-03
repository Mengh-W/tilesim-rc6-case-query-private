# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Coverage tests for previously missing Ascend C API TileOps."""

import pytest

from core.backend.tile_op_costmodel.tile_op_registry import reset_tile_op_cache
from core.backend.vf_costmodel.entity import VfInstEntity

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import reset_tile_op_cache, tile_op_dispatch, tile_op_dispatch_cce
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import CceHardEvent, CcePipe, VInst


def _opcode(node):
    return VInst[node.name] if isinstance(node, VfInstEntity) else node.inst


def _context(arch_name):
    return TileOpContext(load_arc_config(arch_name), 1, False, False)


def _tensor(name, dtype, shape):
    return TileEntity(name, dtype, MemLoc.UB, list(shape))


@pytest.fixture
def fake_a5_vfsim(monkeypatch):
    import core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel as cce_costmodel

    # Cached results must not bypass this test's patched cost model.
    reset_tile_op_cache()
    calls = []

    def fake_predict(segment, arc_config, **kwargs):
        from core.backend.tile_op_costmodel.entity import TileOpLatency
        from core.common.entity import CoreUnit

        calls.append(segment)
        return TileOpLatency(latency=1.0 / arc_config.clock_freq, cycles=1, unit_latency={CoreUnit.VEC: 1.0})

    monkeypatch.setattr(cce_costmodel, "predict_vf_latency", fake_predict)
    try:
        yield calls
    finally:
        reset_tile_op_cache()


def _binary_vec_op(arch_name, opcode, attrs=None):
    ctx = _context(arch_name)
    lhs = _tensor("lhs", DType.FP32, [64])
    rhs = _tensor("rhs", DType.FP32, [64])
    if arch_name == "950PR_9599" and opcode is TileOpCode.COMPARE:
        dst = _tensor("dst", DType.UINT8, [8])
    else:
        dst = _tensor("dst", DType.FP32, [64])
    return TileOpEntity(opcode.value, opcode, [lhs, rhs], [dst], ctx, attrs=attrs or {})


@pytest.mark.parametrize("arch_name", ["910B3", "950PR_9599"])
def test_tanh_power_and_compare_cover_a2a3_and_a5(arch_name, fake_a5_vfsim):
    ctx = _context(arch_name)
    src = _tensor("src", DType.FP32, [64])
    dst = _tensor("dst", DType.FP32, [64])
    cases = [
        TileOpEntity(
            "tanh", TileOpCode.TANH, [src], [dst], ctx,
            attrs={"cal_count": 64, **({"tmp_buffer_bytes": 65536} if arch_name == "910B3" else {})},
        ),
        TileOpEntity(
            "power",
            TileOpCode.POWER,
            [src],
            [dst],
            ctx,
            attrs={"scalar_side": "exponent", "scalar": 2.0, "cal_count": 64},
        ),
        _binary_vec_op(arch_name, TileOpCode.COMPARE, {"compare_mode": "EQ", "count": 64}),
    ]

    for op in cases:
        lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
        if arch_name == "950PR_9599" and op.opcode is TileOpCode.POWER:
            assert lowered.cce_list[0].vf_entity is not None
            with pytest.raises(NotImplementedError, match="special-value leaves"):
                tile_op_dispatch(op, TileOpType.ASCEND_C_API)
            continue
        evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
        assert lowered.cycles == lowered.latency == 0
        assert evaluated.cycles > 0

    assert VInst.VEXP in [_opcode(item) for item in tile_op_dispatch_cce(cases[0], TileOpType.ASCEND_C_API).cce_list]
    power_cce = tile_op_dispatch_cce(cases[1], TileOpType.ASCEND_C_API).cce_list
    if arch_name == "910B3":
        assert VInst.VLN in [_opcode(item) for item in power_cce]
    else:
        segment = power_cce[0].vf_entity
        assert segment.attrs["source_impl"] == "PowFIntrinsicTensorScalarImpl"
    assert VInst.VCMP_EQ in [_opcode(item) for item in tile_op_dispatch_cce(cases[2], TileOpType.ASCEND_C_API).cce_list]


@pytest.mark.parametrize("arch_name", ["910B3", "950PR_9599"])
def test_softmax_sort_and_topk_cover_a2a3_and_a5(arch_name, fake_a5_vfsim):
    ctx = _context(arch_name)
    src = _tensor("src", DType.FP32, [2, 32])
    dst = _tensor("dst", DType.FP32, [2, 32])
    sum_tensor = _tensor("sum", DType.FP32, [2, 1])
    max_tensor = _tensor("max", DType.FP32, [2, 1])
    index = _tensor("index", DType.INT32, [64])
    dst_index = _tensor("dst_index", DType.INT32, [64])
    workspace = _tensor("workspace", DType.UINT8, [4096])
    finish = _tensor("finish", DType.INT32, [1])

    cases = [
        TileOpEntity("softmax", TileOpCode.SOFTMAX, [src], [dst, sum_tensor, max_tensor], ctx, attrs={}),
        TileOpEntity("flash", TileOpCode.SOFTMAX_FLASH_V2, [src],
                     [dst, _tensor("flash_sum", DType.FP32, [2, 8]),
                      _tensor("flash_max", DType.FP32, [2, 8])], ctx, attrs={}),
        TileOpEntity("sort", TileOpCode.SORT, [src, index, workspace], [dst, dst_index], ctx, attrs={"cal_count": 64}),
        TileOpEntity(
            "topk",
            TileOpCode.TOPK,
            [src, index, finish, workspace],
            [_tensor("values", DType.FP32, [2, 4]), _tensor("indices", DType.INT32, [2, 4])],
            ctx,
            attrs={"inner": 32, "k": 4, "n": 4},
        ),
    ]

    for op in cases:
        lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
        if arch_name == "950PR_9599" and op.opcode is TileOpCode.SORT:
            assert len(lowered.cce_list) == 18
            with pytest.raises(NotImplementedError, match="unsigned histogram"):
                tile_op_dispatch(op, TileOpType.ASCEND_C_API)
            continue
        evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
        assert lowered.cycles == lowered.latency == 0
        assert evaluated.cycles > 0

    assert VInst.VEXP in [_opcode(item) for item in tile_op_dispatch_cce(cases[0], TileOpType.ASCEND_C_API).cce_list]
    sort_cce = tile_op_dispatch_cce(cases[2], TileOpType.ASCEND_C_API).cce_list
    if arch_name == "910B3":
        assert VInst.VBITSORT in [_opcode(item) for item in sort_cce]
    else:
        assert sort_cce[0].vf_entity.attrs["source_impl"] == "TwiddleInData"


def test_a5_vec_uses_vfsim_not_vector_profile(monkeypatch, fake_a5_vfsim):
    ctx = _context("950PR_9599")

    def reject_vector(*args, **kwargs):
        raise AssertionError("A5 Ascend C vec path must not use predict_vector")

    monkeypatch.setattr(ctx.arc_config.performance, "predict_vector", reject_vector)
    op = TileOpEntity(
        "a5_add",
        TileOpCode.ADD,
        [_tensor("lhs", DType.FP32, [64]), _tensor("rhs", DType.FP32, [64])],
        [_tensor("dst", DType.FP32, [64])],
        ctx,
        attrs={"count": 64},
    )

    result = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert result.cycles > 0
    assert fake_a5_vfsim


def test_dav_c220_compare_level2_uses_input_dtype_and_source_repeat_count():
    ctx = _context("910B1")
    src0 = _tensor("src0", DType.FP16, [256])
    src1 = _tensor("src1", DType.FP16, [256])
    packed = _tensor("packed", DType.UINT8, [32])
    op = TileOpEntity(
        "compare_fp16_n256", TileOpCode.COMPARE, [src0, src1], [packed], ctx,
        attrs={"compare_mode": "GT", "count": 256},
    )

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)

    assert [_opcode(item) for item in lowered.cce_list] == [VInst.VCMPV_GT]
    assert lowered.cce_list[0].dtype is DType.FP16
    assert lowered.cce_list[0].repeat == 2


def test_dav_c220_compare_scalar_level2_supports_fp32_without_mask_protocol():
    ctx = _context("910B1")
    src = _tensor("src", DType.FP32, [128])
    packed = _tensor("packed", DType.UINT8, [16])
    op = TileOpEntity(
        "compare_scalar_fp32_n128", TileOpCode.COMPARE_SCALAR, [src], [packed], ctx,
        attrs={"compare_mode": "EQ", "scalar": 1.5, "count": 128},
    )

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)

    assert [_opcode(item) for item in lowered.cce_list] == [VInst.VCMPVS_EQ]
    assert lowered.cce_list[0].dtype is DType.FP32
    assert lowered.cce_list[0].repeat == 2


@pytest.mark.parametrize("mode,inst", [
    ("EQ", VInst.VCMP_EQ),
    ("NE", VInst.VCMP_NE),
    ("GE", VInst.VCMP_GE),
    ("GT", VInst.VCMP_GT),
    ("LT", VInst.VCMP_LT),
    ("LE", VInst.VCMP_LE),
])
def test_a5_compare_modes_follow_dav_c310_vcmp_leaves(mode, inst, fake_a5_vfsim):
    op = _binary_vec_op("950PR_9599", TileOpCode.COMPARE, {"compare_mode": mode, "count": 64})

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert inst in [_opcode(item) for item in lowered.cce_list]
    segment = lowered.cce_list[0].vf_entity
    assert segment.attrs["source_impl"] == "VcmpvImpl/Level2"
    assert segment.attrs["packed_output"] is True
    assert evaluated.cycles > 0
    assert fake_a5_vfsim


@pytest.mark.parametrize("mode,inst", [
    ("GT", VInst.VCMPV_GT),
    ("LT", VInst.VCMPV_LT),
    ("LE", VInst.VCMPV_LE),
])
def test_a2a3_compare_modes_follow_measured_vcmpv_profiles(mode, inst):
    op = _binary_vec_op("910B3", TileOpCode.COMPARE, {"compare_mode": mode, "count": 64})

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert inst in [_opcode(item) for item in lowered.cce_list]
    assert evaluated.cycles > 0


@pytest.mark.parametrize(
    "opcode",
    [
        TileOpCode.INIT_BUFFER,
        TileOpCode.ALLOC_TENSOR,
        TileOpCode.FREE_TENSOR,
        TileOpCode.ASC_SYNCTHREADS,
        TileOpCode.FLOAT2HALF,
    ],
)
def test_runtime_and_scalar_helper_apis_are_covered_as_metadata(opcode):
    result = tile_op_dispatch(
        TileOpEntity(opcode.value, opcode, [], [], _context("910B3"), attrs={}),
        TileOpType.ASCEND_C_API,
    )

    assert result.cycles == 0
    assert result.latency == 0
    assert result.cce_list == []
    assert result.metadata["state"] == opcode.value


@pytest.mark.parametrize("opcode,attrs,inst", [
    (TileOpCode.ASC_SYNCTHREADS, {}, VInst.ASC_SYNCTHREADS),
    (TileOpCode.ASC_VF_CALL, {"thread_nums": (1, 1, 1)}, VInst.ASC_VF_CALL),
    (TileOpCode.CROSS_CORE_BARRIER, {"pipe": CcePipe.PIPE_M}, VInst.PIPE_BARRIER),
    (TileOpCode.CROSS_CORE_SET_FLAG, {"event": CceHardEvent.M_FIX}, VInst.HSET_FLAG),
    (TileOpCode.CROSS_CORE_WAIT_FLAG, {"event": CceHardEvent.FIX_M}, VInst.HWAIT_FLAG),
])
def test_control_leaf_apis_preserve_source_cce_leaf(opcode, attrs, inst):
    result = tile_op_dispatch_cce(
        TileOpEntity(opcode.value, opcode, [], [], _context("950PR_9599"), attrs=attrs),
        TileOpType.ASCEND_C_API,
    )

    assert [_opcode(item) for item in result.cce_list] == [inst]
    assert result.cycles == 0


def test_a5_data_copy_pad_gm_to_l1_uses_gm_to_cbuf_bandwidth_leaf():
    ctx = _context("950PR_9599")
    src = TileEntity("gm", DType.FP16, MemLoc.GM, [2, 64])
    dst = TileEntity("l1", DType.FP16, MemLoc.L1, [2, 64])
    op = TileOpEntity(
        "pad_gm_l1",
        TileOpCode.DATA_COPY_PAD,
        [src],
        [dst],
        ctx,
        attrs={"block_count": 2, "block_len": 128, "is_pad": True, "padding_value": 0},
    )

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert [_opcode(item) for item in lowered.cce_list] == [VInst.SET_MOV_PAD_VAL, VInst.COPY_GM_TO_CBUF]
    assert lowered.cce_list[-1].args["align_v2"] is True
    assert lowered.cce_list[-1].args["burstLength"] == 128
    assert evaluated.cycles > 0


def test_a5_data_copy_gm_to_ub_uses_align_v2_leaf():
    ctx = _context("950PR_9599")
    src = TileEntity("gm", DType.FP16, MemLoc.GM, [2, 64])
    dst = TileEntity("ub", DType.FP16, MemLoc.UB, [2, 64])
    op = TileOpEntity(
        "copy_gm_ub",
        TileOpCode.DATA_COPY,
        [src],
        [dst],
        ctx,
        attrs={"block_count": 2, "block_len": 4, "src_stride": 1, "dst_stride": 2},
    )

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    copy = lowered.cce_list[0]

    assert _opcode(copy) is VInst.COPY_GM_TO_UBUF_ALIGN_B16
    assert copy.args["align_v2"] is True
    assert copy.args["burstLength"] == 128
    assert copy.args["srcStrideBytes"] == 160
    assert copy.args["dstStrideBytes"] == 192


def test_a5_data_copy_slice_uses_source_pad_align_v2_route():
    ctx = _context("950PR_9599")
    src = TileEntity("gm", DType.FP16, MemLoc.GM, [2, 64])
    dst = TileEntity("ub", DType.FP16, MemLoc.UB, [2, 64])
    op = TileOpEntity(
        "slice",
        TileOpCode.DATA_COPY,
        [src],
        [dst],
        ctx,
        attrs={
            "overload": "slice",
            "block_count": 2,
            "block_len": 4,
            "src_stride": 3,
            "dst_stride": 5,
        },
    )

    copy = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API).cce_list[0]

    assert _opcode(copy) is VInst.COPY_GM_TO_UBUF_ALIGN_B16
    assert copy.args["burstLength"] == 128
    assert copy.args["srcStrideBytes"] == 224
    assert copy.args["dstStrideBytes"] == 288


def test_a5_data_copy_dn2nz_preserves_mte2_configuration_and_copy_leaf():
    ctx = _context("950PR_9599")
    src = TileEntity("gm", DType.FP16, MemLoc.GM, [2, 4, 32])
    dst = TileEntity("l1", DType.FP16, MemLoc.L1, [2, 4, 32])
    op = TileOpEntity(
        "dn2nz",
        TileOpCode.DATA_COPY,
        [src],
        [dst],
        ctx,
        attrs={
            "overload": "dn2nz",
            "dn_num": 2,
            "n_value": 4,
            "d_value": 32,
            "src_dn_matrix_stride": 128,
            "dst_nz_n_stride": 2,
            "dst_nz_c0_stride": 4,
            "dst_nz_matrix_stride": 128,
        },
    )

    cce_list = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API).cce_list

    assert [_opcode(item) for item in cce_list] == [
        VInst.SET_MTE2_NZ_PARA,
        VInst.COPY_GM_TO_CBUF_MULTI_DN2NZ_B16,
    ]
    assert cce_list[1].args["loop1SrcStride"] == 64
    assert cce_list[1].args["loop4SrcStride"] == 256


def test_a5_data_copy_multi_copy_preserves_nddma_configuration_sequence():
    ctx = _context("950PR_9599")
    src = TileEntity("gm", DType.INT8, MemLoc.GM, [2, 8])
    dst = TileEntity("ub", DType.INT8, MemLoc.UB, [2, 10])
    op = TileOpEntity(
        "multi_copy",
        TileOpCode.DATA_COPY,
        [src],
        [dst],
        ctx,
        attrs={
            "overload": "multi_copy",
            "loop_size": [8, 2],
            "loop_src_stride": [1, 8],
            "loop_dst_stride": [1, 10],
            "loop_left_padding": [1, 2],
            "loop_right_padding": [1, 3],
            "const_value": -1,
        },
    )

    cce_list = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API).cce_list

    assert [_opcode(item) for item in cce_list] == [
        VInst.SET_PAD_CNT_NDDMA,
        VInst.SET_LOOP0_STRIDE_NDDMA,
        VInst.SET_LOOP1_STRIDE_NDDMA,
        VInst.SET_LOOP2_STRIDE_NDDMA,
        VInst.SET_LOOP3_STRIDE_NDDMA,
        VInst.SET_LOOP4_STRIDE_NDDMA,
        VInst.SET_PCIE_RD_CTRL,
        VInst.SET_PAD_VAL_NDDMA,
        VInst.NDDMA_OUT_TO_UB_B8,
    ]
    assert cce_list[-1].args["loopSize"] == [8, 2]


def test_a5_data_copy_pad_ub_to_l1_preserves_split_core_nd2nz_sequence():
    ctx = _context("950PR_9599")
    src = TileEntity("ub", DType.FP16, MemLoc.UB, [4, 32])
    dst = TileEntity("l1", DType.FP16, MemLoc.L1, [4, 32])
    op = TileOpEntity(
        "pad_ub_l1",
        TileOpCode.DATA_COPY_PAD,
        [src],
        [dst],
        ctx,
        attrs={
            "overload": "nd2nz",
            "block_count": 1,
            "block_len": 256,
            "n_value": 4,
            "d_value": 32,
            "nd_num": 1,
        },
    )

    cce_list = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API).cce_list

    assert [_opcode(item) for item in cce_list] == [
        VInst.SET_FLAG,
        VInst.WAIT_FLAG,
        VInst.COPY_UBUF_TO_GM_ALIGN_B16,
        VInst.SET_MTE2_NZ_PARA,
        VInst.COPY_GM_TO_CBUF_ND2NZ_B16,
        VInst.SET_FLAG,
        VInst.WAIT_FLAG,
    ]
    assert cce_list[-2].args["cce_args"][:2] == ["PIPE_MTE2", "PIPE_MTE1"]


def test_a5_data_copy_ub_to_l1_uses_direct_mte3_when_ssbuf_is_enabled():
    ctx = _context("950PR_9599")
    src = TileEntity("ub", DType.FP16, MemLoc.UB, [128])
    dst = TileEntity("l1", DType.FP16, MemLoc.L1, [128])
    op = TileOpEntity(
        "ub_l1",
        TileOpCode.DATA_COPY,
        [src],
        [dst],
        ctx,
        attrs={
            "block_count": 1,
            "block_len": 8,
            "kfc_c310_ssbuf": True,
        },
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)

    assert [_opcode(item) for item in result.cce_list] == [VInst.COPY_UBUF_TO_CBUF]
    assert result.cce_list[0].args["bytes"] == 256
    assert result.metadata["a5_path"] == "direct_mte3"
    assert tile_op_dispatch(op, TileOpType.ASCEND_C_API).cycles > 0


def test_a5_data_copy_l1_to_ub_uses_dav_c310_mte1_copy():
    ctx = _context("950PR_9599")
    src = TileEntity("l1", DType.FP16, MemLoc.L1, [128])
    dst = TileEntity("ub", DType.FP16, MemLoc.UB, [128])
    op = TileOpEntity(
        "l1_ub",
        TileOpCode.DATA_COPY,
        [src],
        [dst],
        ctx,
        attrs={"block_count": 1, "block_len": 8},
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)

    assert [_opcode(item) for item in result.cce_list] == [VInst.COPY_CBUF_TO_UBUF]
    assert result.metadata["source_impl"] == "DataCopyL12UBImpl"
    assert result.metadata["model_status"] == "structural_unpriced"


def test_a5_data_copy_gm_to_l1_preserves_align_v2_stride_units():
    ctx = _context("950PR_9599")
    src = TileEntity("gm", DType.FP16, MemLoc.GM, [2, 64])
    dst = TileEntity("l1", DType.FP16, MemLoc.L1, [2, 64])
    op = TileOpEntity(
        "gm_l1",
        TileOpCode.DATA_COPY,
        [src],
        [dst],
        ctx,
        attrs={"block_count": 2, "block_len": 4, "src_stride": 1, "dst_stride": 2},
    )

    copy = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API).cce_list[0]

    assert _opcode(copy) is VInst.COPY_GM_TO_CBUF
    assert copy.args["burstLength"] == 128
    assert copy.args["srcStrideBytes"] == 160
    assert copy.args["dstStrideBytes"] == 192


def test_a5_data_copy_ub_to_l1_nd2nz_models_direct_transpose_and_mte3_copy():
    ctx = _context("950PR_9599")
    src = TileEntity("ub", DType.FP16, MemLoc.UB, [4, 32])
    dst = TileEntity("l1", DType.FP16, MemLoc.L1, [4, 32])
    op = TileOpEntity(
        "ub_l1_nd2nz",
        TileOpCode.DATA_COPY,
        [src],
        [dst],
        ctx,
        attrs={
            "overload": "nd2nz",
            "nd_num": 1,
            "n_value": 4,
            "d_value": 32,
            "src_d_value": 32,
            "dst_nz_n_stride": 1,
            "dst_nz_c0_stride": 4,
            "kfc_c310_ssbuf": True,
        },
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    instructions = [_opcode(item) for item in result.cce_list]

    assert instructions == [
        VInst.VADDS,
        VInst.VADDS,
        VInst.SET_FLAG,
        VInst.WAIT_FLAG,
        VInst.COPY_UBUF_TO_CBUF,
        VInst.PIPE_BARRIER,
    ]
    assert result.cce_list[0].repeat == 4
    assert result.cce_list[-2].args["blockLen"] == 8
    assert result.metadata["a5_path"] == "direct_trans_nd2nz_mte3"


def test_a2a3_data_copy_pad_gm_to_l1_fails_loudly():
    ctx = _context("910B3")
    src = TileEntity("gm", DType.FP16, MemLoc.GM, [2, 64])
    dst = TileEntity("l1", DType.FP16, MemLoc.L1, [2, 64])
    op = TileOpEntity("pad_gm_l1", TileOpCode.DATA_COPY_PAD, [src], [dst], ctx, attrs={})

    with pytest.raises(NotImplementedError, match="GM->L1"):
        tile_op_dispatch(op, TileOpType.ASCEND_C_API)


@pytest.fixture(scope="module")
def shared_a5_compare_op():
    return _binary_vec_op("950PR_9599", TileOpCode.COMPARE, {"compare_mode": "EQ", "count": 64})


@pytest.mark.parametrize("iteration", range(2))
def test_patched_cost_model_cache_is_isolated(iteration, shared_a5_compare_op, fake_a5_vfsim):
    """Reuse the exact operation across tests, while retaining caching within each test."""
    tile_op_dispatch(shared_a5_compare_op, TileOpType.ASCEND_C_API)
    tile_op_dispatch(shared_a5_compare_op, TileOpType.ASCEND_C_API)
    assert len(fake_a5_vfsim) == 1
