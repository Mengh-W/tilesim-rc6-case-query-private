# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Source-structure tests for dav_c310 count-overload Reg API lowerings."""

import pytest
from core.backend.vf_costmodel.entity import VfInstEntity

def _opcode(node):
    return VInst[node.name] if isinstance(node, VfInstEntity) else node.inst


from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfLoopEntity as VfLoopOp


def _op(
    opcode: TileOpCode,
    input_count: int,
    attrs: dict | None = None,
    dtype: DType = DType.FP32,
) -> TileOpEntity:
    context = TileOpContext(load_arc_config("950PR_9599"), 1, False, False)
    inputs = [TileEntity(f"src{i}", dtype, MemLoc.UB, [65]) for i in range(input_count)]
    output = TileEntity("dst", dtype, MemLoc.UB, [65])
    return TileOpEntity(opcode.name, opcode, inputs, [output], context, attrs=attrs or {})


@pytest.mark.parametrize(
    ("opcode", "input_count", "terminal", "source_api", "body"),
    [
        (TileOpCode.ABS, 1, VInst.VABS, "Abs", [VInst.VPLACEHOLDER, VInst.VLDS, VInst.VABS, VInst.VSTS]),
        (TileOpCode.DIV, 2, VInst.VDIV, "Div", [VInst.VPLACEHOLDER, VInst.VLDS, VInst.VLDS, VInst.VDIV, VInst.VSTS]),
        (TileOpCode.EXP, 1, VInst.VEXP, "Exp", [VInst.VPLACEHOLDER, VInst.VLDS, VInst.VEXP, VInst.VSTS]),
        (TileOpCode.LN, 1, VInst.VLN, "Ln", [VInst.VPLACEHOLDER, VInst.VLDS, VInst.VPLACEHOLDER, VInst.VSTS]),
        (TileOpCode.MAX, 2, VInst.VMAX, "Max", [VInst.VPLACEHOLDER, VInst.VLDS, VInst.VLDS, VInst.VMAX, VInst.VSTS]),
        (TileOpCode.MIN, 2, VInst.VMIN, "Min", [VInst.VPLACEHOLDER, VInst.VLDS, VInst.VLDS, VInst.VMIN, VInst.VSTS]),
        (TileOpCode.MUL, 2, VInst.VMUL, "Mul", [VInst.VPLACEHOLDER, VInst.VLDS, VInst.VLDS, VInst.VMUL, VInst.VSTS]),
        (TileOpCode.SQRT, 1, VInst.VSQRT, "Sqrt", [VInst.VPLACEHOLDER, VInst.VLDS, VInst.VPLACEHOLDER, VInst.VSTS]),
        (TileOpCode.SUB, 2, VInst.VSUB, "Sub", [VInst.VPLACEHOLDER, VInst.VLDS, VInst.VLDS, VInst.VSUB, VInst.VSTS]),
    ],
)
def test_a5_count_api_preserves_continuous_reg_loop(
    opcode: TileOpCode,
    input_count: int,
    terminal: VInst,
    source_api: str,
    body: list[VInst],
):
    result = tile_op_dispatch_cce(
        _op(opcode, input_count), TileOpType.ASCEND_C_API, version=1
    )

    assert [_opcode(item) for item in result.cce_list] == [terminal]
    segment = result.cce_list[0].vf_entity
    assert segment.attrs["source_api"] == source_api
    assert segment.attrs["cal_count"] == 65
    assert segment.attrs["repeat_stride"] == 64
    assert segment.attrs["tail_elements"] == 1
    loop = segment.body[0]
    assert isinstance(loop, VfLoopOp)
    assert loop.count == 2
    assert [_opcode(node) for node in loop.body] == body
    assert loop.body[-1].src[0] is loop.body[-2].dst[0]


@pytest.mark.parametrize(
    ("opcode", "terminal", "source_api"),
    [
        (TileOpCode.ADDS, VInst.VADDS, "Reg::Adds"),
        (TileOpCode.MULS, VInst.VMULS, "Reg::Muls"),
    ],
)
def test_a5_scalar_api_preserves_scalar_reg_operand(
    opcode: TileOpCode, terminal: VInst, source_api: str
):
    result = tile_op_dispatch_cce(
        _op(opcode, 1, {"scalar": 2.5}), TileOpType.ASCEND_C_API, version=1
    )
    loop = result.cce_list[0].vf_entity.body[0]
    compute = loop.body[-2]

    assert result.cce_list[0].inst is terminal
    assert compute.attrs["source_api"] == source_api
    assert result.vf_entity.attrs[f"scalar_value_{compute.src[1]}"] == 2.5


def test_a5_leaky_relu_uses_dav_c310_reg_loop():
    result = tile_op_dispatch_cce(
        _op(TileOpCode.LEAKY_RELU, 1, {"scalar": 0.1}),
        TileOpType.ASCEND_C_API,
        version=1,
    )
    segment = result.cce_list[0].vf_entity
    loop = segment.body[0]

    assert segment.attrs["source_api"] == "LeakyRelu"
    assert [_opcode(node) for node in loop.body] == [
        VInst.VPLACEHOLDER,
        VInst.VLDS,
        VInst.VLRELU,
        VInst.VSTS,
    ]


@pytest.mark.parametrize(
    ("opcode", "input_count", "dtype", "terminal"),
    [
        (TileOpCode.ABS, 1, DType.INT8, VInst.VABS),
        (TileOpCode.ADD, 2, DType.UINT8, VInst.VADD),
        (TileOpCode.SUB, 2, DType.BF16, VInst.VSUB),
        (TileOpCode.MAX, 2, DType.INT32, VInst.VMAX),
        (TileOpCode.MIN, 2, DType.INT16, VInst.VMIN),
        (TileOpCode.MUL, 2, DType.BF16, VInst.VMUL),
        (TileOpCode.DIV, 2, DType.INT32, VInst.VDIV),
        (TileOpCode.ADDS, 1, DType.INT8, VInst.VADDS),
    ],
)
def test_a5_count_apis_cover_source_supported_non_float_types(
    opcode: TileOpCode, input_count: int, dtype: DType, terminal: VInst
):
    attrs = {"scalar": 2} if opcode is TileOpCode.ADDS else {}

    result = tile_op_dispatch_cce(
        _op(opcode, input_count, attrs, dtype), TileOpType.ASCEND_C_API, version=1
    )

    assert result.cce_list[0].inst is terminal
    assert result.cce_list[0].dtype is dtype


def test_a5_bf16_muls_uses_source_duplicate_mul_helper():
    result = tile_op_dispatch_cce(
        _op(TileOpCode.MULS, 1, {"scalar": 2.0}, DType.BF16),
        TileOpType.ASCEND_C_API,
        version=1,
    )
    segment = result.cce_list[0].vf_entity
    loop = segment.body[0]

    assert segment.attrs["source_helper"] == "RegMuls::Muls"
    assert [_opcode(node) for node in loop.body[-3:]] == [VInst.VDUP, VInst.VMUL, VInst.VSTS]


@pytest.mark.parametrize(
    ("opcode", "input_count", "dtype", "source_impl"),
    [
        (TileOpCode.ABS, 1, DType.INT64, "AbsB64Impl"),
        (TileOpCode.SUB, 2, DType.INT64, "SubB64Impl"),
        (TileOpCode.MUL, 2, DType.UINT64, "MulB64Impl"),
        (TileOpCode.DIV, 2, DType.INT64, "DivB64Impl"),
        (TileOpCode.MAX, 2, DType.UINT64, "MaxOperator"),
        (TileOpCode.MIN, 2, DType.INT64, "MinOperator"),
    ],
)
def test_a5_count_apis_preserve_b64_compound_reg_branch(
    opcode: TileOpCode, input_count: int, dtype: DType, source_impl: str
):
    result = tile_op_dispatch_cce(
        _op(opcode, input_count, dtype=dtype), TileOpType.ASCEND_C_API, version=1
    )
    segment = result.cce_list[0].vf_entity
    loop = segment.body[0]

    assert segment.attrs["reg_trait"] == "RegTraitNumTwo"
    assert segment.attrs["repeat_stride"] == 64
    assert any(node.attrs.get("source_op") == source_impl for node in loop.body)


@pytest.mark.parametrize(
    ("opcode", "terminal", "scalar_idx", "broadcast_dist"),
    [
        (TileOpCode.ADDS, VInst.VADD, 0, "DIST_BRC_B32"),
        (TileOpCode.ADDS, VInst.VADD, 1, "DIST_BRC_B32"),
        (TileOpCode.MULS, VInst.VMUL, 0, "DIST_BRC_B32"),
        (TileOpCode.MULS, VInst.VMUL, 1, "DIST_BRC_B32"),
    ],
)
def test_a5_tensor_scalar_api_uses_source_broadcast_load(
    opcode: TileOpCode, terminal: VInst, scalar_idx: int, broadcast_dist: str
):
    result = tile_op_dispatch_cce(
        _op(opcode, 2, {"scalar_idx": scalar_idx}), TileOpType.ASCEND_C_API, version=1
    )
    segment = result.cce_list[0].vf_entity
    loop = segment.body[0]

    assert segment.attrs["source_impl"] == "BinaryScalarOpTemplateCnt"
    assert segment.attrs["scalar_idx"] == scalar_idx
    assert [_opcode(node) for node in loop.body] == [
        VInst.VPLACEHOLDER,
        VInst.VLDS,
        VInst.VLDS,
        terminal,
        VInst.VSTS,
    ]
    assert loop.body[1 + scalar_idx].attrs["load_dist"] == broadcast_dist
    assert loop.body[2 - scalar_idx].attrs["load_dist"] == "DIST_NORM"


@pytest.mark.parametrize("opcode", [TileOpCode.ADDS, TileOpCode.MULS])
@pytest.mark.parametrize("input_count", [1, 2])
def test_a5_scalar_api_preserves_b64_trait_two_structure(
    opcode: TileOpCode, input_count: int
):
    context = TileOpContext(load_arc_config("950PR_9599"), 1, False, False)
    inputs = [TileEntity(f"src{i}", DType.INT64, MemLoc.UB, [33]) for i in range(input_count)]
    output = TileEntity("dst", DType.INT64, MemLoc.UB, [33])
    attrs = {"scalar": 2} if input_count == 1 else {"scalar_idx": 1}
    op = TileOpEntity(opcode.name, opcode, inputs, [output], context, attrs=attrs)

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)
    segment = result.cce_list[0].vf_entity
    loop = segment.body[-1]

    assert segment.attrs["reg_trait"] == "RegTraitNumTwo"
    assert segment.attrs["repeat_stride"] == 64
    assert loop.count == 1
    assert all(_opcode(node) is VInst.VPLACEHOLDER for node in loop.body)


def test_a5_copy_count_uses_reg_load_store_loop_for_b64():
    context = TileOpContext(load_arc_config("950PR_9599"), 1, False, False)
    src = TileEntity("src", DType.INT64, MemLoc.UB, [33])
    dst = TileEntity("dst", DType.INT64, MemLoc.UB, [33])
    op = TileOpEntity("copy", TileOpCode.COPY, [src], [dst], context, attrs={})

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)
    segment = result.cce_list[0].vf_entity
    loop = segment.body[0]

    assert result.cce_list[0].inst is VInst.VSTS
    assert segment.attrs["source_impl"] == "CopyImpl"
    assert segment.attrs["b64_reinterpret_as_b32"] is True
    assert segment.attrs["repeat_stride"] == 32
    assert [_opcode(node) for node in loop.body] == [VInst.VPLACEHOLDER, VInst.VLDS, VInst.VSTS]


def test_a5_copy_level0_preserves_local_mem_bar_and_data_block_copy():
    context = TileOpContext(load_arc_config("950PR_9599"), 1, False, False)
    src = TileEntity("src", DType.FP32, MemLoc.UB, [128])
    dst = TileEntity("dst", DType.FP32, MemLoc.UB, [128])
    op = TileOpEntity(
        "copy",
        TileOpCode.COPY,
        [src],
        [dst],
        context,
        attrs={"overload": "mask_count", "repeat_time": 2, "src_stride": 3, "dst_stride": 4},
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)
    segment = result.cce_list[0].vf_entity
    loop = segment.body[1]

    assert segment.attrs["source_impl"] == "VecCopyLevel0VFImpl"
    assert segment.attrs["has_barrier"] is True
    assert segment.body[0].attrs["source_op"] == "VecMicroGetMaskReg"
    assert [_opcode(node) for node in loop.body] == [VInst.VPLACEHOLDER, VInst.VLDS, VInst.VSTS]
    assert loop.body[0].attrs["source_api"] == "Reg::LocalMemBar"
    assert loop.body[1].attrs["data_copy_mode"] == "DATA_BLOCK_COPY"
    assert loop.body[1].attrs["block_stride"] == 3
    assert loop.body[2].attrs["block_stride"] == 4
    assert loop.body[1].src[-1] is loop.body[0].dst[0]


def test_a5_copy_counter_mode_preserves_nested_post_update_loop():
    context = TileOpContext(load_arc_config("950PR_9599"), 1, False, False)
    src = TileEntity("src", DType.FP16, MemLoc.UB, [129])
    dst = TileEntity("dst", DType.FP16, MemLoc.UB, [129])
    op = TileOpEntity(
        "copy_counter",
        TileOpCode.COPY,
        [src],
        [dst],
        context,
        attrs={
            "overload": "mask_count",
            "counter_mode": True,
            "repeat_time": 2,
            "src_stride": 3,
            "dst_stride": 4,
        },
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)
    segment = result.cce_list[0].vf_entity
    outer = segment.body[0]
    inner = outer.body[0]

    assert outer.count == 2
    assert inner.count == 3
    assert [_opcode(node) for node in inner.body] == [
        VInst.VPLACEHOLDER,
        VInst.VPLACEHOLDER,
        VInst.VLDS,
        VInst.VSTS,
    ]
    assert inner.body[2].attrs["post_update_stride"] == 24
    assert inner.body[3].attrs["post_update_stride"] == 32


def test_a5_duplicate_hoists_full_mask_and_duplicate_before_store_loop():
    result = tile_op_dispatch_cce(
        _op(TileOpCode.DUPLICATE, 0, {"scalar": 3.0}),
        TileOpType.ASCEND_C_API,
        version=1,
    )
    segment = result.cce_list[0].vf_entity

    assert result.cce_list[0].inst is VInst.VDUP
    assert [_opcode(node) for node in segment.body[:2]] == [VInst.VPLACEHOLDER, VInst.VDUP]
    assert segment.body[0].attrs["source_api"] == "Reg::CreateMask"
    assert segment.body[1].attrs["source_api"] == "Reg::Duplicate"
    assert segment.body[1].attrs["source_kind"] == "scalar"
    loop = segment.body[2]
    assert [_opcode(node) for node in loop.body] == [VInst.VPLACEHOLDER, VInst.VSTS]
    assert loop.body[1].src[0] is segment.body[1].dst[0]


def test_a5_duplicate_tensor_loads_source_once_before_store_loop():
    result = tile_op_dispatch_cce(
        _op(TileOpCode.DUPLICATE, 1),
        TileOpType.ASCEND_C_API,
        version=1,
    )
    segment = result.cce_list[0].vf_entity

    assert segment.attrs["source_impl"] == "DuplicateFromTensorImpl"
    assert [_opcode(node) for node in segment.body[:3]] == [
        VInst.VLDS,
        VInst.VPLACEHOLDER,
        VInst.VDUP,
    ]
    assert segment.body[2].attrs["source_kind"] == "RegTensor"
    assert segment.body[2].src[0] is segment.body[0].dst[0]


@pytest.mark.parametrize("dtype", [DType.BOOL, DType.INT8, DType.INT16, DType.BF16, DType.INT32])
def test_a5_duplicate_supports_source_declared_single_register_types(dtype: DType):
    result = tile_op_dispatch_cce(
        _op(TileOpCode.DUPLICATE, 0, {"scalar": 1}, dtype),
        TileOpType.ASCEND_C_API,
        version=1,
    )

    assert result.cce_list[0].vf_entity.body[1].attrs["source_api"] == "Reg::Duplicate"


@pytest.mark.parametrize("input_count", [0, 1])
def test_a5_duplicate_preserves_b64_trait_two_source_branch(input_count: int):
    attrs = {"scalar": 1} if input_count == 0 else {}
    result = tile_op_dispatch_cce(
        _op(TileOpCode.DUPLICATE, input_count, attrs, DType.INT64),
        TileOpType.ASCEND_C_API,
        version=1,
    )
    segment = result.cce_list[0].vf_entity

    assert segment.attrs["reg_trait"] == "RegTraitNumTwo"
    assert segment.attrs["repeat_stride"] == 64
    assert any(
        node.attrs.get("source_op") == "DuplicateB64Impl"
        for node in segment.body[:-1]
    )


def test_a5_unary_mask_overload_preserves_mask_and_strides():
    result = tile_op_dispatch_cce(
        _op(
            TileOpCode.ABS,
            1,
            {"overload": "mask", "mask": 37, "repeat_time": 2,
             "src_repeat_stride": 3, "dst_repeat_stride": 4},
        ),
        TileOpType.ASCEND_C_API,
        version=1,
    )
    segment = result.cce_list[0].vf_entity
    loop = segment.body[1]

    assert segment.attrs["source_impl"] == "VecUnaryLevel0Template"
    assert segment.body[0].attrs["mask"] == 37
    assert loop.count == 2
    assert loop.body[0].attrs["post_update_stride"] == 24
    assert loop.body[-1].attrs["post_update_stride"] == 32


@pytest.mark.parametrize(
    ("opcode", "input_count", "terminal"),
    [
        (TileOpCode.ADD, 2, VInst.VADD),
        (TileOpCode.MUL, 2, VInst.VMUL),
        (TileOpCode.SUB, 2, VInst.VSUB),
        (TileOpCode.MAX, 2, VInst.VMAX),
        (TileOpCode.MIN, 2, VInst.VMIN),
        (TileOpCode.EXP, 1, VInst.VEXP),
        (TileOpCode.LN, 1, VInst.VLN),
        (TileOpCode.SQRT, 1, VInst.VSQRT),
    ],
)
def test_a5_mask_overload_uses_dav_c310_level0_vf(
    opcode: TileOpCode, input_count: int, terminal: VInst
):
    attrs = {"overload": "mask", "mask": [0, 0xFFFF], "repeat_time": 2}
    result = tile_op_dispatch_cce(
        _op(opcode, input_count, attrs, DType.FP32),
        TileOpType.ASCEND_C_API,
        version=1,
    )
    segment = result.cce_list[0].vf_entity

    assert result.cce_list[0].inst is terminal
    assert segment.attrs["overload"] == "mask"
    assert segment.body[0].attrs["mask_kind"] == "bitmap"


@pytest.mark.parametrize(
    ("opcode", "input_count", "dtype", "algo", "source_op"),
    [
        (TileOpCode.DIV, 2, DType.FP32, "PRECISION_0ULP_FTZ_FALSE",
         "DivIEEE754FloatImpl<is0ULP=true>"),
        (TileOpCode.DIV, 2, DType.FP16, "PRECISION_1ULP_FTZ_FALSE",
         "DivIEEE754HalfImpl"),
        (TileOpCode.EXP, 1, DType.FP32, "PRECISION_1ULP_FTZ_FALSE",
         "ExpImpl<PRECISION_1ULP_FTZ_FALSE>"),
        (TileOpCode.LN, 1, DType.FP16, "PRECISION_1ULP_FTZ_FALSE", "LnCompute"),
        (TileOpCode.SQRT, 1, DType.FP32, "FAST_INVERSE", "SqrtFastInverseImpl"),
        (TileOpCode.SQRT, 1, DType.FP16, "PRECISION_1ULP_FTZ_FALSE",
         "SqrtImpl<PRECISION_1ULP_FTZ_FALSE>"),
    ],
)
def test_a5_special_function_preserves_compound_precision_branch(
    opcode: TileOpCode,
    input_count: int,
    dtype: DType,
    algo: str,
    source_op: str,
):
    result = tile_op_dispatch_cce(
        _op(opcode, input_count, {"algo": algo}, dtype),
        TileOpType.ASCEND_C_API,
        version=1,
    )
    segment = result.cce_list[0].vf_entity
    loop = segment.body[0]

    assert segment.attrs["algo"] == algo
    assert any(node.attrs.get("source_op") == source_op for node in loop.body)
    assert loop.body[-1].attrs["reason"].startswith("store_depends_on")
