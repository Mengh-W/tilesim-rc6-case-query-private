# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Coverage for the remaining source-defined A2/A3 Ascend C API models."""

import pytest

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce
from core.common.cce_vinst import CcePipe
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@pytest.fixture(scope="module")
def arc():
    return load_arc_config("910B3")


def _context(arc):
    return TileOpContext(arc, 1, False, False)


@pytest.mark.parametrize(
    ("opcode", "inst"),
    [
        (TileOpCode.BLOCK_REDUCE_MIN, VInst.VCGMIN),
        (TileOpCode.WHOLE_REDUCE_MIN, VInst.VCMIN),
    ],
)
def test_reduce_min_uses_source_min_intrinsic(arc, opcode, inst):
    src = TileEntity("src", DType.FP32, MemLoc.UB, [64])
    dst = TileEntity("dst", DType.FP32, MemLoc.UB, [1])
    result = tile_op_dispatch_cce(
        TileOpEntity("min", opcode, [src], [dst], _context(arc), attrs={}),
        TileOpType.ASCEND_C_API,
    )
    assert inst in [item.inst for item in result.cce_list]


@pytest.mark.parametrize(
    ("opcode", "inst"),
    [
        (TileOpCode.SET_ATOMIC_ADD, VInst.SET_ATOMIC_ADD),
        (TileOpCode.SET_ATOMIC_MAX, VInst.SET_ATOMIC_MAX),
        (TileOpCode.SET_ATOMIC_MIN, VInst.SET_ATOMIC_MIN),
        (TileOpCode.SET_ATOMIC_NONE, VInst.SET_ATOMIC_NONE),
    ],
)
def test_atomic_state_keeps_direct_leaf(arc, opcode, inst):
    result = tile_op_dispatch(
        TileOpEntity("atomic", opcode, [], [], _context(arc), attrs={}),
        TileOpType.ASCEND_C_API,
    )
    assert result.cycles == 0
    assert [item.inst for item in result.cce_list] == [inst]


def test_load_data_2d_uses_fixed_fractal_work(arc):
    src = TileEntity("src", DType.FP16, MemLoc.L1, [16, 16])
    dst = TileEntity("dst", DType.FP16, MemLoc.L0A, [32, 16])
    result = tile_op_dispatch_cce(
        TileOpEntity("load2d", TileOpCode.LOAD_DATA, [src], [dst], _context(arc),
                     attrs={"overload": "2d", "repeat_time": 2}),
        TileOpType.ASCEND_C_API,
    )
    assert [item.inst for item in result.cce_list] == [VInst.LOAD2D]
    assert result.cce_list[0].args["bytes"] == 1024


def test_load_data_3d_v2_uses_extension_work(arc):
    src = TileEntity("src", DType.FP32, MemLoc.L1, [32, 16])
    dst = TileEntity("dst", DType.FP32, MemLoc.L0B, [32, 16])
    result = tile_op_dispatch_cce(
        TileOpEntity("load3d", TileOpCode.LOAD_DATA, [src], [dst], _context(arc), attrs={
            "overload": "3d_v2", "params": {"mExtension": 32, "kExtension": 16},
        }),
        TileOpType.ASCEND_C_API,
    )
    assert [item.inst for item in result.cce_list] == [VInst.LOAD3D]
    assert result.cce_list[0].repeat == 2
    assert result.cce_list[0].args["bytes"] == 2048


@pytest.mark.parametrize("overload", ["3d_v1", "2d_v2"])
def test_load_data_rejects_unsupported_dav_c220_overloads(arc, overload):
    src = TileEntity("src", DType.FP16, MemLoc.L1, [16, 16])
    dst = TileEntity("dst", DType.FP16, MemLoc.L0A, [16, 16])
    op = TileOpEntity("load", TileOpCode.LOAD_DATA, [src], [dst], _context(arc),
                      attrs={"overload": overload})
    with pytest.raises(NotImplementedError):
        tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)


def test_load_data_rejects_l1_to_ub_on_dav_c220(arc):
    src = TileEntity("src", DType.FP16, MemLoc.L1, [16, 16])
    dst = TileEntity("dst", DType.FP16, MemLoc.UB, [16, 16])
    op = TileOpEntity("load", TileOpCode.LOAD_DATA, [src], [dst], _context(arc), attrs={})
    with pytest.raises(NotImplementedError, match="L0A/L0B"):
        tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)


def test_a5_mx_load_data_emits_packed_data_then_scale_leaves():
    a5 = load_arc_config("950PR_9599")
    data = TileEntity("data", DType.FP8, MemLoc.L1, [256, 128])
    scale = TileEntity("scale", DType.FP16, MemLoc.L1, [256, 4])
    dst = TileEntity("dst", DType.FP8, MemLoc.L0A, [256, 128])
    op = TileOpEntity(
        "mx_load", TileOpCode.LOAD_DATA, [data, scale], [dst], _context(a5),
        attrs={"overload": "2d_mx"},
    )
    result = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in result.cce_list] == [
        VInst.LOAD_CBUF_TO_CA_S4,
        VInst.LOAD_CBUF_TO_CA_MX,
    ]
    assert [item.args["bytes"] for item in result.cce_list] == [32768, 2048]
    assert result.cycles > 0


def test_a5_mxfp8_load_data_emits_standard_data_then_scale_leaves():
    a5 = load_arc_config("950PR_9599")
    data = TileEntity("data", DType.FP8, MemLoc.L1, [256, 128])
    scale = TileEntity("scale", DType.FP16, MemLoc.L1, [256, 2])
    dst = TileEntity("dst", DType.FP8, MemLoc.L0A, [256, 128])
    op = TileOpEntity(
        "mxfp8_load", TileOpCode.LOAD_DATA, [data, scale], [dst], _context(a5),
        attrs={"overload": "2d_mx", "mx_data_mode": "fp8"},
    )
    result = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in result.cce_list] == [
        VInst.LOAD_CBUF_TO_CA,
        VInst.LOAD_CBUF_TO_CA_MX,
    ]
    assert [item.args["bytes"] for item in result.cce_list] == [32768, 1024]
    assert result.metadata["packed_storage"] is False
    assert result.cycles > 0


@pytest.mark.parametrize(
    ("dst_mem", "inst"),
    [(MemLoc.L0A, VInst.LOAD_CBUF_TO_CA), (MemLoc.L0B, VInst.LOAD_CBUF_TO_CB)],
)
def test_a5_standard_2d_load_data_uses_dav_c310_matrix_leaf(dst_mem, inst):
    a5 = load_arc_config("950PR_9599")
    src = TileEntity("src", DType.BF16, MemLoc.L1, [64, 64])
    dst = TileEntity("dst", DType.BF16, dst_mem, [64, 64])
    op = TileOpEntity("load2d", TileOpCode.LOAD_DATA, [src], [dst], _context(a5), attrs={"overload": "2d"})

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in lowered.cce_list] == [inst]
    assert lowered.cce_list[0].args["bytes"] == 64 * 64 * DType.BF16.size
    assert tile_op_dispatch(op, TileOpType.ASCEND_C_API).cycles > 0


def test_load_data_with_transpose_l0b_lowers_cb_transpose(arc):
    # dav_c220 TransposeCal bodies are now available: L0B lowers to the
    # load_cbuf_to_cb_transpose MTE1 move. Only the V2 params overload is
    # explicitly unsupported in the source.
    src = TileEntity("src", DType.FP16, MemLoc.L1, [16, 16])
    dst = TileEntity("dst", DType.FP16, MemLoc.L0B, [16, 16])
    op = TileOpEntity("load2d", TileOpCode.LOAD_DATA_WITH_TRANSPOSE, [src], [dst], _context(arc), attrs={})
    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    assert [item.inst for item in result.cce_list] == [VInst.LOAD_CBUF_TO_CB_TRANSPOSE]

    v2_op = TileOpEntity(
        "load2d", TileOpCode.LOAD_DATA_WITH_TRANSPOSE, [src], [dst], _context(arc),
        attrs={"params_version": 2},
    )
    with pytest.raises(NotImplementedError, match="ParamsV2"):
        tile_op_dispatch_cce(v2_op, TileOpType.ASCEND_C_API)


def test_normalize_lowers_rstd_and_cast_helpers_from_cann_source(arc):
    mean = TileEntity("mean", DType.FP32, MemLoc.UB, [2])
    variance = TileEntity("variance", DType.FP32, MemLoc.UB, [2])
    src = TileEntity("src", DType.FP16, MemLoc.UB, [2, 32])
    gamma = TileEntity("gamma", DType.FP16, MemLoc.UB, [32])
    beta = TileEntity("beta", DType.FP16, MemLoc.UB, [32])
    workspace = TileEntity("workspace", DType.UINT8, MemLoc.UB, [2 * 2 * 32 * 4])
    output = TileEntity("output", DType.FP16, MemLoc.UB, [2, 32])
    rstd = TileEntity("rstd", DType.FP32, MemLoc.UB, [2])
    op = TileOpEntity(
        "normalize", TileOpCode.NORMALIZE,
        [mean, variance, src, gamma, beta, workspace], [output, rstd], _context(arc),
        attrs={"epsilon": 1e-5, "a_length": 2, "r_length": 32, "r_length_with_padding": 32},
    )
    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    insts = [item.inst for item in result.cce_list]

    rstd_chain = [VInst.VADDS, VInst.VECTOR_DUP, VInst.VSQRT, VInst.VDIV]
    search_from = 0
    for inst in rstd_chain:
        idx = insts.index(inst, search_from)
        search_from = idx + 1
    assert insts.count(VInst.VCONV_F162F32) >= 2
    assert VInst.VPLACEHOLDER not in insts
    assert tile_op_dispatch(op, TileOpType.ASCEND_C_API).cycles > 0


def test_layer_norm_child_lowers_visible_path_and_reduce_sum_helper(arc):
    src = TileEntity("src", DType.FP16, MemLoc.UB, [2, 32])
    gamma = TileEntity("gamma", DType.FP32, MemLoc.UB, [32])
    beta = TileEntity("beta", DType.FP32, MemLoc.UB, [32])
    workspace = TileEntity("workspace", DType.UINT8, MemLoc.UB, [4096])
    output = TileEntity("output", DType.FP16, MemLoc.UB, [2, 32])
    mean = TileEntity("mean", DType.FP32, MemLoc.UB, [2])
    rstd = TileEntity("rstd", DType.FP32, MemLoc.UB, [2])
    attrs = {
        "epsilon": 1e-5,
        "a_length": 2,
        "r_length": 32,
        "r_length_with_padding": 32,
        "loop_round": 1,
    }
    op = TileOpEntity(
        "layer_norm",
        TileOpCode.LAYER_NORM,
        [src, gamma, beta, workspace],
        [output, mean, rstd],
        _context(arc),
        attrs=attrs,
    )

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    symbols = [item.args.get("source_symbol") for item in lowered.cce_list]
    insts = [item.inst for item in lowered.cce_list]

    assert lowered.cce_list[0].inst is VInst.SET_MASK_COUNT
    assert insts.count(VInst.VCADD) >= 4
    assert VInst.VPLACEHOLDER not in insts
    assert "GetNormalizeOutputRstd" not in symbols
    assert tile_op_dispatch(op, TileOpType.ASCEND_C_API).cycles > 0

    multi_round = TileOpEntity(
        "layer_norm_multi_round",
        TileOpCode.LAYER_NORM,
        [src, gamma, beta, workspace],
        [output, mean, rstd],
        _context(arc),
        attrs={**attrs, "loop_round": 2},
    )
    with pytest.raises(NotImplementedError, match="LayerNormSeparateTiling"):
        tile_op_dispatch_cce(multi_round, TileOpType.ASCEND_C_API)


def test_matmul_iterate_and_get_tensor_c(arc):
    a = TileEntity("a", DType.FP16, MemLoc.L0A, [16, 16])
    b = TileEntity("b", DType.FP16, MemLoc.L0B, [16, 16])
    acc = TileEntity("acc", DType.FP32, MemLoc.L0C, [16, 16])
    iterate = TileOpEntity("iterate", TileOpCode.MATMUL_ITERATE, [a, b, acc], [acc], _context(arc), attrs={})
    assert tile_op_dispatch(iterate, TileOpType.ASCEND_C_API).cycles > 0

    dst = TileEntity("dst", DType.FP32, MemLoc.GM, [16, 16])
    get_c = TileOpEntity("get_c", TileOpCode.MATMUL_GET_TENSOR_C, [acc], [dst], _context(arc), attrs={})
    lowered = tile_op_dispatch_cce(get_c, TileOpType.ASCEND_C_API)
    assert [item.inst for item in lowered.cce_list] == [VInst.COPY_MTX_CC_TO_GM]


def test_matmul_wait_iterate_all_lowers_fix_mte2_fence(arc):
    op = TileOpEntity(
        "wait_iterate_all",
        TileOpCode.MATMUL_WAIT_ITERATE_ALL,
        [],
        [],
        _context(arc),
        attrs={},
    )
    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in lowered.cce_list] == [VInst.SET_FLAG, VInst.WAIT_FLAG]
    expected_args = {"cce_args": [CcePipe.PIPE_FIX.value, CcePipe.PIPE_MTE2.value, 0]}
    assert [item.args for item in lowered.cce_list] == [expected_args, expected_args]
    assert lowered.latency == lowered.cycles == 0
    assert lowered.unit_latency == {}


def test_matmul_state_setters_have_no_fake_cce(arc):
    src = TileEntity("a", DType.FP16, MemLoc.GM, [16, 16])
    op = TileOpEntity("set_a", TileOpCode.MATMUL_SET_TENSOR_A, [src], [], _context(arc), attrs={})
    result = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
    assert result.cce_list == []
    assert result.metadata["state"] == "SetTensorA"
