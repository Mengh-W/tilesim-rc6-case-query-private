# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Source-structure tests for public dav_c310 Tensor APIs built from Reg APIs."""

import pytest
from core.backend.vf_costmodel.entity import VfInstEntity

def _opcode(node):
    return VInst[node.name] if isinstance(node, VfInstEntity) else node.inst


from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce
from core.common.entity import CoreType, DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfLoopEntity as VfLoopOp


def _context() -> TileOpContext:
    return TileOpContext(load_arc_config("950PR_9599"), 1, False, False)


def _tensor(name: str, dtype: DType, count: int) -> TileEntity:
    return TileEntity(name, dtype, MemLoc.UB, [count])


def test_a5_sort32_uses_dav_c310_vbs_leaf():
    op = TileOpEntity(
        "sort32",
        TileOpCode.SORT32,
        [_tensor("src", DType.FP32, 64), _tensor("index", DType.INT32, 64)],
        [_tensor("dst", DType.FP32, 512)],
        _context(),
        attrs={"repeat_time": 2},
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)

    assert [_opcode(item) for item in result.cce_list] == [VInst.VBS32]
    assert result.cce_list[0].args["cce_args"] == [2 << 56]
    assert result.cce_list[0].args["source_op"] == "vbs"
    assert set(result.cce_list[0].args["operands"]) == {"dst", "src0", "src1"}


def test_a5_merge_sort_expands_dav_c310_full_sort_levels():
    count = 160
    op = TileOpEntity(
        "sort",
        TileOpCode.SORT,
        [
            _tensor("src", DType.FP32, count),
            _tensor("src_index", DType.INT32, count),
            _tensor("workspace", DType.UINT8, count * 8),
        ],
        [
            _tensor("dst", DType.FP32, count * 2),
            _tensor("dst_index", DType.INT32, count),
        ],
        _context(),
        attrs={"count": count, "sort_type": "MERGE_SORT", "is_descend": True},
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)
    instructions = [_opcode(item) for item in result.cce_list]

    assert instructions[0] is VInst.VBS32
    assert instructions[-1] is VInst.VPLACEHOLDER  # dav_c310 ExtractVf
    assert instructions.count(VInst.VMS4V2) == 2
    assert instructions.count(VInst.COPY_UBUF_TO_UBUF) == 4
    assert instructions.count(VInst.PIPE_BARRIER) == 7
    assert result.metadata["source_impl"] == "SortImpl<MERGE_SORT>/DoFullSort"
    assert result.metadata["merge_levels"] == 2


@pytest.mark.parametrize("opcode, terminal", [
    (TileOpCode.SET_FLAG, VInst.SET_FLAG),
    (TileOpCode.WAIT_FLAG, VInst.WAIT_FLAG),
])
def test_a5_hard_event_respects_dav_c310_split_pipe_domains(opcode, terminal):
    vector_op = TileOpEntity(
        "flag",
        opcode,
        [],
        [],
        _context(),
        attrs={"event": "MTE2_MTE3", "event_id": 1, "core_type": CoreType.AIV},
    )
    cube_op = TileOpEntity(
        "flag",
        opcode,
        [],
        [],
        _context(),
        attrs={"event": "MTE2_MTE3", "event_id": 1, "core_type": CoreType.AIC},
    )

    assert [_opcode(item) for item in tile_op_dispatch_cce(
        vector_op, TileOpType.ASCEND_C_API
    ).cce_list] == [terminal]
    assert tile_op_dispatch_cce(cube_op, TileOpType.ASCEND_C_API).cce_list == []


def test_a5_set_load_data_repeat_updates_software_state_without_cce():
    op = TileOpEntity(
        "repeat",
        TileOpCode.SET_LOAD_DATA_REPEAT,
        [],
        [],
        _context(),
        attrs={"repeat_stride": 3, "repeat_time": 2, "repeat_mode": 1, "dst_stride": 0},
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)

    assert result.cce_list == []
    assert result.metadata["state"] == "Internal::g_rptConfig"
    assert result.metadata["rpt_config"] == 3 | (2 << 16) | (1 << 24)


def test_a5_sync_all_models_configured_pipes_and_loose_coupled_path():
    op = TileOpEntity(
        "sync",
        TileOpCode.SYNC_ALL,
        [],
        [],
        _context(),
        attrs={
            "is_aiv_only": False,
            "core_type": CoreType.AIV,
            "mix_core_aic_ratio_one": False,
        },
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)

    assert [_opcode(item) for item in result.cce_list] == [
        VInst.PIPE_BARRIER,
        VInst.SET_INTRA_BLOCK,
        VInst.WAIT_INTRA_BLOCK,
    ]


@pytest.mark.parametrize(
    (
        "src_dtype",
        "dst_dtype",
        "terminal",
        "load_dist",
        "store_dist",
        "repeat_stride",
        "repeat_count",
    ),
    [
        (DType.FP16, DType.FP32, VInst.VCVT_F16_TO_F32, "DIST_UNPACK_B16", "DIST_NORM", 64, 2),
        (DType.FP32, DType.FP16, VInst.VCVT_F32_TO_F16, "DIST_NORM", "DIST_PACK_B32", 64, 2),
        (DType.INT32, DType.FP32, VInst.VCVT_S32_TO_F32, "DIST_NORM", "DIST_NORM", 64, 2),
        (DType.INT8, DType.FP16, VInst.VPLACEHOLDER, "DIST_UNPACK_B8", "DIST_NORM", 128, 1),
    ],
)
def test_a5_cast_preserves_width_dependent_mask_and_copy_distribution(
    src_dtype: DType,
    dst_dtype: DType,
    terminal: VInst,
    load_dist: str,
    store_dist: str,
    repeat_stride: int,
    repeat_count: int,
):
    op = TileOpEntity(
        "cast",
        TileOpCode.CAST,
        [_tensor("src", src_dtype, 65)],
        [_tensor("dst", dst_dtype, 65)],
        _context(),
        attrs={"count": 65},
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)

    assert [_opcode(item) for item in result.cce_list] == [terminal]
    segment = result.cce_list[0].vf_entity
    assert segment.attrs["source_impl"] == "CastIntrinsicsImplVF"
    assert segment.attrs["repeat_stride"] == repeat_stride
    loop = segment.body[0]
    assert isinstance(loop, VfLoopOp)
    assert loop.count == repeat_count
    assert loop.body[-3].attrs["load_dist"] == load_dist
    assert loop.body[-1].attrs["store_dist"] == store_dist
    assert loop.body[-2].attrs["source_api"] == "Reg::Cast"
    assert loop.body[-1].src[0] is loop.body[-2].dst[0]
    if (src_dtype, dst_dtype) in {
        (DType.FP32, DType.FP16),
        (DType.INT32, DType.FP32),
    }:
        assert loop.body[-2].attrs["round_mode"] == "CAST_RINT"


def test_a5_select_restores_compare_mask_before_counter_loop():
    op = TileOpEntity(
        "select",
        TileOpCode.SELECT,
        [_tensor("src0", DType.FP16, 65), _tensor("src1", DType.FP16, 65)],
        [_tensor("dst", DType.FP16, 65)],
        _context(),
        attrs={"count": 65},
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)

    assert [_opcode(item) for item in result.cce_list] == [
        VInst.SET_FLAG,
        VInst.WAIT_FLAG,
        VInst.SET_FLAG,
        VInst.WAIT_FLAG,
        VInst.VSEL,
    ]
    segment = result.cce_list[-1].vf_entity
    assert segment.attrs["source_impl"] == "SelectWithoutMaskMode0ImplVF"
    assert segment.attrs["counter_mode"] is True
    assert segment.body[0].attrs["load_dist"] == "DIST_US"
    assert segment.body[1].attrs["source_api"] == "Reg::MoveMask"
    assert segment.body[2].attrs["store_dist"] == "DIST_PACK"
    assert segment.body[3].attrs["source_api"] == "Reg::LocalMemBar"
    assert segment.body[4].attrs["source_op"] == "SCALAR_LOAD"
    loop = segment.body[5]
    assert isinstance(loop, VfLoopOp)
    assert loop.count == 1
    assert [_opcode(node) for node in loop.body] == [
        VInst.VPLACEHOLDER,
        VInst.VLDS,
        VInst.VLDS,
        VInst.VSEL,
        VInst.VSTS,
    ]
    assert loop.body[3].src[2] is segment.body[0].dst[0]


@pytest.mark.parametrize("dtype", [DType.INT16, DType.BF16, DType.INT32])
def test_a5_select_supports_dav_c310_integer_and_bfloat_types(dtype: DType):
    op = TileOpEntity(
        "select",
        TileOpCode.SELECT,
        [_tensor("src0", dtype, 65), _tensor("src1", dtype, 65)],
        [_tensor("dst", dtype, 65)],
        _context(),
        attrs={"count": 65},
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)

    assert result.cce_list[-1].vf_entity.attrs["source_api"] == "Select"


def test_a5_fp32_select_preserves_unaligned_mask_generation_chain():
    op = TileOpEntity(
        "select",
        TileOpCode.SELECT,
        [_tensor("src0", DType.FP32, 64), _tensor("src1", DType.FP32, 64)],
        [_tensor("dst", DType.FP32, 64)],
        _context(),
        attrs={"count": 64},
    )

    segment = tile_op_dispatch_cce(
        op, TileOpType.ASCEND_C_API, version=1
    ).cce_list[-1].vf_entity

    assert [node.attrs["source_api"] for node in segment.body[:3]] == [
        "Reg::LoadUnAlignPre",
        "Reg::LoadUnAlign",
        "Reg::MaskGenWithRegTensor",
    ]
    assert segment.body[2].src[0] is segment.body[1].dst[0]


def test_a5_select_tensor_scalar_uses_mode1_source_vf():
    op = TileOpEntity(
        "select_mode1",
        TileOpCode.SELECT,
        [_tensor("selector", DType.UINT8, 8), _tensor("src", DType.FP16, 65)],
        [_tensor("dst", DType.FP16, 65)],
        _context(),
        attrs={
            "count": 65,
            "sel_mode": "VSEL_TENSOR_SCALAR_MODE",
            "scalar": 1.5,
        },
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)

    assert [_opcode(item) for item in result.cce_list] == [
        VInst.SET_FLAG,
        VInst.WAIT_FLAG,
        VInst.VSEL,
    ]
    segment = result.cce_list[-1].vf_entity
    assert segment.attrs["source_impl"] == "SelectWithoutMaskMode1ImplVF"
    assert segment.body[4].attrs["source_api"] == "Reg::Duplicate"
    loop = segment.body[5]
    assert [item.attrs["source_api"] for item in loop.body] == [
        "Reg::UpdateMask",
        "Reg::LoadAlign",
        "Reg::LoadAlign",
        "Reg::Select",
        "Reg::StoreAlign",
    ]


def test_a5_select_tensor_tensor_uses_mode2_source_vf():
    op = TileOpEntity(
        "select_mode2",
        TileOpCode.SELECT,
        [
            _tensor("src0", DType.FP32, 64),
            _tensor("src1", DType.FP32, 64),
            _tensor("selector", DType.UINT8, 8),
        ],
        [_tensor("dst", DType.FP32, 64)],
        _context(),
        attrs={"count": 64, "sel_mode": "VSEL_TENSOR_TENSOR_MODE"},
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)

    assert [_opcode(item) for item in result.cce_list] == [VInst.VSEL]
    segment = result.cce_list[0].vf_entity
    assert segment.attrs["source_impl"] == "SelectMode2Level2"
    assert segment.attrs["counter_mode"] is False
    assert segment.body[0].attrs["source_op"] == "PSET_B8"
    loop = segment.body[1]
    assert loop.count == 1
    assert [item.attrs.get("source_op", item.name) for item in loop.body] == [
        "PLDS", "PUNPACK", "PLT_B32", "VLDS", "VLDS", "VSEL", "VSTS",
    ]


def test_a5_duplicate_mask_preserves_source_level0_template():
    op = TileOpEntity(
        "duplicate_mask",
        TileOpCode.DUPLICATE,
        [],
        [_tensor("dst", DType.FP16, 128)],
        _context(),
        attrs={
            "overload": "mask",
            "scalar": 0.0,
            "mask": 64,
            "repeat_time": 2,
            "dst_block_stride": 1,
            "dst_repeat_stride": 8,
        },
    )

    segment = tile_op_dispatch_cce(
        op, TileOpType.ASCEND_C_API, version=1
    ).cce_list[0].vf_entity

    assert segment.attrs["source_impl"] == "VecDupLevel0Template"
    assert segment.attrs["structure_only"] is True
    assert segment.body[0].attrs["mask"] == 64


def test_a5_arith_progression_preserves_source_reg_sequence():
    op = TileOpEntity(
        "arith_progression",
        TileOpCode.ARITH_PROGRESSION,
        [],
        [_tensor("dst", DType.INT32, 130)],
        _context(),
        attrs={"first_value": 3, "common_diff": 2, "count": 130},
    )

    segment = tile_op_dispatch_cce(
        op, TileOpType.ASCEND_C_API, version=1
    ).cce_list[0].vf_entity

    assert segment.attrs["source_impl"] == "VfCallArithProgression"
    assert [item.attrs["source_api"] for item in segment.body[:7]] == [
        "Reg::CreateMask",
        "Reg::CreateMask",
        "Reg::Arange",
        "Reg::Muls",
        "Reg::Adds",
        "Reg::Duplicate",
        "Reg::Muls",
    ]
    assert segment.body[0].attrs["source_op"] == "PSET_B32"
    assert segment.body[1].attrs["source_op"] == "PSET_B8"
    # The base sequence uses the byte predicate; the step and recurrence use
    # the outer dtype-width predicate, matching both CANN and compiled IR.
    assert segment.body[3].src[-1] == segment.body[1].dst[0]
    assert segment.body[4].src[-1] == segment.body[1].dst[0]
    assert segment.body[6].src[-1] == segment.body[0].dst[0]
    loop = segment.body[7]
    assert isinstance(loop, VfLoopOp)
    assert loop.count == 3
    assert [item.attrs["source_api"] for item in loop.body] == [
        "Reg::UpdateMask",
        "Reg::StoreAlign",
        "Reg::Add",
    ]


def test_a5_reduce_sum_uses_workspace_above_four_vectors():
    op = TileOpEntity(
        "reduce_sum",
        TileOpCode.REDUCE_SUM,
        [_tensor("src", DType.FP32, 257), _tensor("workspace", DType.FP32, 5)],
        [_tensor("dst", DType.FP32, 1)],
        _context(),
        attrs={"overload": "count", "count": 257},
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)

    assert [_opcode(item) for item in result.cce_list if item.inst is not VInst.SCALAR_OP] == [
        VInst.VCADD,
        VInst.SET_FLAG,
        VInst.WAIT_FLAG,
    ]
    segment = result.cce_list[0].vf_entity
    assert segment.attrs["source_impl"] == "ReduceSumCounterMode"
    assert segment.attrs["shape_scope"] == 5
    assert segment.attrs["stage_count_0"] == 257
    assert segment.attrs["stage_count_1"] == 5
    first_loop, first_post, barrier, second_loop, second_post = segment.body
    assert first_loop.count == 5
    assert second_loop.count == 1
    assert barrier.barrier.value == "VST_VLD"
    assert first_post.src[1] is first_loop.body[-1].src[2]
    assert second_post.src[1] is second_loop.body[-1].src[2]
    assert second_loop.body[1].src[0] is first_loop.body[-1].dst[0]


@pytest.mark.parametrize(
    ("opcode", "terminal", "elementwise", "reduction"),
    [
        (TileOpCode.REDUCE_MAX, VInst.VCMAX, VInst.VMAX, VInst.VCMAX),
        (TileOpCode.REDUCE_MIN, VInst.VCMIN, VInst.VMIN, VInst.VCMIN),
    ],
)
def test_a5_reduce_max_min_preserves_accumulator_merge_and_final_reduce(
    opcode: TileOpCode, terminal: VInst, elementwise: VInst, reduction: VInst
):
    op = TileOpEntity(
        opcode.name,
        opcode,
        [_tensor("src", DType.FP32, 65)],
        [_tensor("dst", DType.FP32, 1)],
        _context(),
        attrs={"overload": "count", "count": 65, "cal_index": False},
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)

    assert [_opcode(item) for item in result.cce_list] == [terminal]
    segment = result.cce_list[0].vf_entity
    assert segment.attrs["source_impl"] == "ReduceNoIndexTemplate"
    create_mask, duplicate, loop, final_reduce, store, post = segment.body
    assert create_mask.attrs["source_api"] == "Reg::CreateMask"
    assert duplicate.attrs["source_api"] == "Reg::Duplicate"
    assert duplicate.name == "VBR"
    assert len(duplicate.src) == 1  # unmasked broadcast, not masked VDUP
    assert loop.count == 2
    assert _opcode(loop.body[2]) is elementwise
    assert _opcode(loop.body[3]) is VInst.VSEL
    assert loop.body[3].dst[0] is duplicate.dst[0]
    assert _opcode(final_reduce) is reduction
    assert store.src[1] is final_reduce.dst[0]
    assert post.src[1] is store.src[2]


@pytest.mark.parametrize(
    ("opcode", "terminal"),
    [
        (TileOpCode.REDUCE_SUM, VInst.VCADD),
        (TileOpCode.REDUCE_MAX, VInst.VCMAX),
        (TileOpCode.REDUCE_MIN, VInst.VCMIN),
    ],
)
def test_a5_reduce_high_level_ar_uses_reduce_ar_less_than_vl(
    opcode: TileOpCode, terminal: VInst
):
    op = TileOpEntity(
        opcode.name,
        opcode,
        [_tensor("src", DType.FP32, 64)],
        [_tensor("dst", DType.FP32, 2)],
        _context(),
        attrs={"overload": "high_level", "pattern": "AR", "src_shape": [2, 32]},
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)

    assert [_opcode(item) for item in result.cce_list] == [terminal]
    segment = result.cce_list[0].vf_entity
    assert segment.attrs["source_impl"] == "ReduceARLessThanVL"
    assert segment.attrs["dim_a"] == 2
    assert segment.attrs["dim_r"] == 32
    assert segment.body[1].count == 2


@pytest.mark.parametrize(
    "opcode",
    [TileOpCode.REDUCE_SUM, TileOpCode.REDUCE_MAX, TileOpCode.REDUCE_MIN],
)
def test_a5_reduce_high_level_ar_dim_r_one_uses_source_copy_branch(opcode: TileOpCode):
    op = TileOpEntity(
        opcode.name,
        opcode,
        [_tensor("src", DType.FP32, 7)],
        [_tensor("dst", DType.FP32, 7)],
        _context(),
        attrs={"overload": "high_level", "pattern": "AR", "src_shape": [7, 1]},
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)

    segment = result.cce_list[0].vf_entity
    assert segment.attrs["source_impl"] == "ReduceCopyOutImpl"
    assert segment.attrs["copy_bytes"] == 28


def test_a5_reduce_high_level_ra_preserves_source_dispatch():
    op = TileOpEntity(
        "reduce_sum",
        TileOpCode.REDUCE_SUM,
        [_tensor("src", DType.FP32, 64)],
        [_tensor("dst", DType.FP32, 32)],
        _context(),
        attrs={"overload": "high_level", "pattern": "RA", "src_shape": [2, 32]},
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)

    segment = result.cce_list[0].vf_entity
    assert segment.attrs["source_impl"] == "ReduceSumRAReuseSourceCompute"
    assert segment.attrs["pattern"] == "RA"
    assert segment.attrs["structure_only"] is True
    assert segment.body[0].attrs["source_op"] == "ReduceSumRAReuseSourceCompute"


@pytest.mark.parametrize(
    ("opcode", "dtype", "source_impl"),
    [
        (TileOpCode.REDUCE_MAX, DType.INT32, "ReduceNoIndexTemplate"),
        (TileOpCode.REDUCE_MIN, DType.INT16, "ReduceNoIndexTemplate"),
        (TileOpCode.REDUCE_SUM, DType.INT64, "ReduceB64SumImpl"),
        (TileOpCode.REDUCE_MAX, DType.UINT64, "ReduceB64NoIndexTemplate"),
    ],
)
def test_a5_reduce_count_covers_source_supported_integer_paths(
    opcode: TileOpCode, dtype: DType, source_impl: str
):
    op = TileOpEntity(
        opcode.name,
        opcode,
        [_tensor("src", dtype, 65), _tensor("workspace", dtype, 65)],
        [_tensor("dst", dtype, 1)],
        _context(),
        attrs={"overload": "count", "count": 65},
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)

    segment = result.cce_list[0].vf_entity
    assert segment.attrs["source_impl"] == source_impl
    if dtype.size == 8:
        assert segment.attrs["structure_only"] is True


def test_a5_reduce_max_index_preserves_source_index_template():
    op = TileOpEntity(
        "reduce_max_index",
        TileOpCode.REDUCE_MAX,
        [_tensor("src", DType.FP32, 65), _tensor("workspace", DType.FP32, 65)],
        [_tensor("dst", DType.FP32, 2)],
        _context(),
        attrs={"overload": "count", "count": 65, "cal_index": True},
    )

    segment = tile_op_dispatch_cce(
        op, TileOpType.ASCEND_C_API, version=1
    ).cce_list[0].vf_entity

    assert segment.attrs["source_impl"] == "ReduceIndexTemplate"
    assert segment.attrs["cal_index"] is True
    assert segment.attrs["structure_only"] is True


@pytest.mark.parametrize("opcode, leaf", [
    (TileOpCode.BLOCK_REDUCE_MAX, "VCGMAX"),
    (TileOpCode.BLOCK_REDUCE_MIN, "VCGMIN"),
    (TileOpCode.WHOLE_REDUCE_SUM, "VCADD"),
    (TileOpCode.WHOLE_REDUCE_MAX, "VCMAX"),
    (TileOpCode.WHOLE_REDUCE_MIN, "VCMIN"),
])
@pytest.mark.parametrize("dtype", [DType.FP16, DType.FP32])
@pytest.mark.parametrize("stride", [0, 1, 2])
def test_a5_fixed_reduce_expands_source_template(opcode, leaf, dtype, stride):
    op = TileOpEntity(opcode.name, opcode, [_tensor("src", dtype, 256)],
        [_tensor("dst", dtype, 64)], _context(),
        attrs={"mask": 256 // dtype.size - 1, "repeat_time": 2,
               "dst_repeat_stride": stride, "order": "ORDER_ONLY_VALUE"})
    segment = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1).vf_entity
    loop = segment.body[1]
    assert loop.count == (1 if stride == 0 else 2)
    assert loop.body[0].attrs["source_op"] == "VSLDB"
    assert loop.body[1].attrs.get("source_op", loop.body[1].name) == leaf
    outputs = 8 if opcode in {TileOpCode.BLOCK_REDUCE_MAX, TileOpCode.BLOCK_REDUCE_MIN} else 1
    assert loop.body[2].attrs["post_update_bytes"] == outputs * dtype.size
    assert segment.body[-1].attrs["source_op"] == "VSTAS" if stride == 1 else loop.body[-1].attrs["source_op"] == "VSTAS"
    assert segment.attrs["outputs_per_repeat"] == outputs


def test_a5_compare_scalar_count_writes_packed_predicate_result():
    op = TileOpEntity(
        "compare_scalar",
        TileOpCode.COMPARE_SCALAR,
        [_tensor("src", DType.FP16, 129)],
        [_tensor("dst", DType.UINT8, 17)],
        _context(),
        attrs={"overload": "count", "count": 129, "scalar": 0.0, "compare_mode": "GE"},
    )

    segment = tile_op_dispatch_cce(
        op, TileOpType.ASCEND_C_API, version=1
    ).cce_list[0].vf_entity

    assert segment.attrs["source_impl"] == "CompareScalarLevel2"
    assert segment.attrs["packed_output"] is True
    loop = segment.body[0]
    assert loop.count == 2
    assert [item.attrs["source_api"] for item in loop.body] == [
        "Reg::UpdateMask",
        "Reg::LoadAlign",
        "Reg::CompareScalar",
        "Reg::StoreUnAlign",
    ]
    assert loop.body[-1].attrs["source_op"] == "PSTU"
    assert segment.body[1].attrs["source_api"] == "Reg::StoreUnAlignPost"


def test_a5_compare_scalar_b64_preserves_compound_source_vf():
    op = TileOpEntity(
        "compare_scalar_b64",
        TileOpCode.COMPARE_SCALAR,
        [_tensor("src", DType.INT64, 65)],
        [_tensor("dst", DType.UINT8, 9)],
        _context(),
        attrs={"overload": "count", "count": 65, "scalar": 7, "compare_mode": "LT"},
    )

    segment = tile_op_dispatch_cce(
        op, TileOpType.ASCEND_C_API, version=1
    ).cce_list[0].vf_entity

    assert segment.attrs["source_impl"] == "CompareScalarLevel2B64"
    assert segment.attrs["structure_only"] is True
    assert segment.body[0].attrs["source_op"] == "CompareScalarLevel2B64"


@pytest.mark.parametrize("dtype", [DType.FP16, DType.FP32])
def test_a5_extract_preserves_pair_loop_and_tail(dtype: DType):
    op = TileOpEntity(
        "extract",
        TileOpCode.EXTRACT,
        [_tensor("sorted", dtype, 256)],
        [_tensor("values", dtype, 96), _tensor("indices", DType.INT32, 96)],
        _context(),
        attrs={"repeat_time": 3},
    )

    segment = tile_op_dispatch_cce(
        op, TileOpType.ASCEND_C_API, version=1
    ).cce_list[0].vf_entity

    assert segment.attrs["source_impl"] == "ExtractVf"
    assert segment.attrs["pair_loops"] == 1
    assert segment.attrs["tail"] == 1
    pair_loop = next(item for item in segment.body if isinstance(item, VfLoopOp))
    assert pair_loop.count == 1
    assert pair_loop.body[0].attrs["source_op"] == "VLDS_DIST_DINTLV_B32"
    if dtype is DType.FP16:
        assert pair_loop.body[1].attrs["source_api"] == "Reg::Squeeze"
        assert any(
            getattr(item, "attrs", {}).get("mask_pattern") == "Q"
            for item in segment.body
        )
    else:
        assert any(
            getattr(item, "attrs", {}).get("source_api") == "Reg::DeInterleave"
            for item in segment.body
        )


def test_a5_gather_mask_squeeze_normal_uses_reg_vsqz_chain():
    op = TileOpEntity(
        "gather_mask",
        TileOpCode.GATHER_MASK,
        [_tensor("src", DType.FP16, 256)],
        [_tensor("dst", DType.FP16, 128)],
        _context(),
        attrs={"src1_pattern": 3, "reduce_mode": False, "mask": 0, "repeat_time": 2},
    )

    segment = tile_op_dispatch_cce(
        op, TileOpType.ASCEND_C_API, version=1
    ).vf_entity

    assert segment.attrs["source_impl"] == "GatherMaskSqueezeNormalTmpBuffer"
    assert segment.attrs["src1_pattern"] == 3
    loop = next(item for item in segment.body if isinstance(item, VfLoopOp))
    assert [item.attrs["source_api"] for item in loop.body] == [
        "Reg::LoadAlign",
        "Reg::GatherMask",
        "Reg::StoreUnAlign",
    ]
    assert loop.body[1].attrs["source_op"] == "VSQZ"


def test_a5_gather_mask_reduce_preserves_nested_repeat_structure():
    op = TileOpEntity(
        "gather_mask_reduce",
        TileOpCode.GATHER_MASK,
        [_tensor("src", DType.FP32, 256)],
        [_tensor("dst", DType.FP32, 256)],
        _context(),
        attrs={"src1_pattern": 7, "reduce_mode": True, "mask": 96, "repeat_time": 2},
    )

    segment = tile_op_dispatch_cce(
        op, TileOpType.ASCEND_C_API, version=1
    ).cce_list[0].vf_entity

    assert segment.attrs["source_impl"] == "GatherMaskAllReduceElePerVec"
    outer = next(item for item in segment.body if isinstance(item, VfLoopOp))
    inner = outer.body[0]
    assert isinstance(inner, VfLoopOp)
    assert outer.count == 2
    assert inner.count == 2
    assert inner.body[0].attrs["source_api"] == "Reg::UpdateMask"
    assert inner.body[2].attrs["source_api"] == "Reg::GatherMask"
