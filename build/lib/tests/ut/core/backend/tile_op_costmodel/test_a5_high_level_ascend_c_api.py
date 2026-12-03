# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Source-structure tests for dav_c310 high-level Ascend C API models."""

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfInstEntity as VfInstOp, VfLoopEntity as VfLoopOp
from core.backend.vf_costmodel.vf_program import vf_ir_to_vfsim_program


def _context():
    return TileOpContext(load_arc_config("950PR_9599"), 1, False, False)


def _ub(name, dtype, shape):
    return TileEntity(name, dtype, MemLoc.UB, list(shape))


def _instructions(nodes):
    result = []
    for node in nodes:
        if isinstance(node, VfInstOp):
            result.append(node)
        elif isinstance(node, VfLoopOp):
            result.extend(_instructions(node.body))
    return result


def test_a5_exp_high_level_builds_exp_compute_vf():
    src, dst = _ub("src", DType.FP32, [96]), _ub("dst", DType.FP32, [96])
    workspace = _ub("workspace", DType.UINT8, [1024])
    op = TileOpEntity(
        "exp_high", TileOpCode.EXP, [src, workspace], [dst], _context(),
        attrs={"cal_count": 96, "taylor_expand_level": 3,
               "tmp_buffer_mode": "explicit", "tmp_buffer_bytes": 1024},
    )
    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=2)
    segment = result.cce_list[0].vf_entity
    assert segment.attrs["source_impl"] == "ExpCompute"
    assert segment.attrs["taylor_expand_level"] == 3
    insts = [_opcode(item) for item in _instructions(segment.body)]
    assert VInst.VPLACEHOLDER in insts  # Reg::Truncate/CreateMask are retained diagnostically.
    assert VInst.VEXP in insts
    assert VInst.VMUL in insts
    bit_comparisons = [item for item in _instructions(segment.body)
                       if item.attrs.get("source_op") == "VCMPS_EQ"]
    assert bit_comparisons
    for item in bit_comparisons:
        assert item.attrs["operand_dtype"] == "uint32"
        assert item.attrs["reinterpret_src0"] is True
        assert item.attrs["form"] == "u32"
    program = vf_ir_to_vfsim_program(segment)
    barrier_index = next(i for i, node in enumerate(program.body)
                         if getattr(node, "barrier", None) == "VST_VLD")
    assert program.body[barrier_index - 1].op == "VSTS"
    assert program.body[barrier_index + 1].name == "ExpCompute_repeat"


def test_a5_log_uses_its_dav_c310_reg_log_vf():
    src, dst = _ub("src", DType.FP32, [96]), _ub("dst", DType.FP32, [96])
    op = TileOpEntity(
        "log", TileOpCode.LOG, [src], [dst], _context(), attrs={"count": 96}
    )

    segment = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API).cce_list[0].vf_entity

    assert segment.attrs["source_api"] == "Log"
    assert VInst.VLN in [_opcode(item) for item in _instructions(segment.body)]


def test_a5_sigmoid_and_tanh_use_independent_source_vfs():
    src, dst = _ub("src", DType.FP16, [96]), _ub("dst", DType.FP16, [96])
    sigmoid = TileOpEntity(
        "sigmoid", TileOpCode.SIGMOID, [src], [dst], _context(), attrs={"cal_count": 96}
    )
    tanh = TileOpEntity(
        "tanh", TileOpCode.TANH, [src], [dst], _context(), attrs={"cal_count": 96}
    )
    sigmoid_seg = tile_op_dispatch_cce(sigmoid, TileOpType.ASCEND_C_API).cce_list[0].vf_entity
    tanh_seg = tile_op_dispatch_cce(tanh, TileOpType.ASCEND_C_API).cce_list[0].vf_entity
    assert sigmoid_seg.attrs["source_impl"] == "SigmoidImplVF"
    assert tanh_seg.attrs["source_impl"] == "TanhIntrinsicImpl"
    assert VInst.VDIV in [_opcode(item) for item in _instructions(sigmoid_seg.body)]
    assert VInst.VMINS in [_opcode(item) for item in _instructions(tanh_seg.body)]


def test_a5_swish_uses_swish_compute_vf():
    src, dst = _ub("src", DType.FP16, [96]), _ub("dst", DType.FP16, [96])
    op = TileOpEntity(
        "swish", TileOpCode.SWISH, [src], [dst], _context(),
        attrs={"data_size": 96, "scalar_value": 1.5},
    )

    segment = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API).cce_list[0].vf_entity
    leaves = _instructions(segment.body)

    assert segment.attrs["source_impl"] == "SwishComputeVF"
    assert [item.attrs.get("source_api") for item in leaves[1:-1]] == [
        "Reg::LoadAlign",
        "Reg::Muls",
        "Reg::Exp",
        "Reg::Adds",
        "Reg::Div",
    ]


def test_a5_select_with_bytes_mask_accepts_strided_mask_axis():
    src = _ub("src", DType.FP16, [2, 32])
    mask = _ub("mask", DType.UINT8, [2, 64])
    workspace = _ub("workspace", DType.UINT8, [1024])
    dst = _ub("dst", DType.FP16, [2, 32])
    op = TileOpEntity(
        "select", TileOpCode.SELECT_WITH_BYTES_MASK, [src, mask, workspace], [dst], _context(),
        attrs={"scalar": 0.0, "scalar_side": "src1", "first_axis": 2,
               "src_last_axis": 32, "mask_last_axis": 64, "is_reuse_mask": True},
    )
    segment = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API).cce_list[0].vf_entity
    assert segment.attrs["source_impl"] == "SelectWithBytesMaskPerAxisImpl"
    assert segment.attrs["mask_last_axis"] == 64
    assert VInst.VSEL in [_opcode(item) for item in _instructions(segment.body)]


def test_a5_normalize_and_layer_norm_route_to_c310_models():
    ctx = _context()
    mean, variance = _ub("mean", DType.FP32, [2]), _ub("variance", DType.FP32, [2])
    src = _ub("src", DType.FP16, [2, 32])
    gamma, beta = _ub("gamma", DType.FP16, [32]), _ub("beta", DType.FP16, [32])
    workspace = _ub("workspace", DType.UINT8, [4096])
    output, rstd = _ub("output", DType.FP16, [2, 32]), _ub("rstd", DType.FP32, [2])
    attrs = {"epsilon": 1e-5, "a_length": 2, "r_length": 32,
             "r_length_with_padding": 32}
    normalize = TileOpEntity(
        "normalize", TileOpCode.NORMALIZE,
        [mean, variance, src, gamma, beta, workspace], [output, rstd], ctx, attrs=attrs,
    )
    normalize_seg = tile_op_dispatch_cce(normalize, TileOpType.ASCEND_C_API).cce_list[0].vf_entity
    assert normalize_seg.attrs["source_impl"] == "NormalizeVFImpl"

    layer_norm = TileOpEntity(
        "layer_norm", TileOpCode.LAYER_NORM, [src, gamma, beta, workspace],
        [output, mean, rstd], ctx, attrs={**attrs, "loop_round": 1},
    )
    result = tile_op_dispatch_cce(layer_norm, TileOpType.ASCEND_C_API)
    segments = [item.vf_entity for item in result.cce_list if item.vf_entity]
    assert [segment.attrs.get("source_impl") for segment in segments] == [
        "ComputeMeanVariance",
        "NormalizeVFImpl",
    ]
    mean_variance = _instructions(segments[0].body)
    assert len(mean_variance) == 1
    assert _opcode(mean_variance[0]) is VInst.VPLACEHOLDER
    assert mean_variance[0].attrs["source_op"] == "ComputeMeanVariance"


def test_a5_power_and_softmax_family_build_reg_vfs():
    ctx = _context()
    src, dst = _ub("src", DType.FP32, [2, 32]), _ub("dst", DType.FP32, [2, 32])
    power = TileOpEntity(
        "power", TileOpCode.POWER, [src], [dst], ctx,
        attrs={"scalar_side": "exponent", "scalar": 2.0, "cal_count": 64},
    )
    power_seg = tile_op_dispatch_cce(power, TileOpType.ASCEND_C_API).cce_list[0].vf_entity
    assert power_seg.attrs["source_impl"] == "PowFIntrinsicTensorScalarImpl"
    power_leaves = _instructions(power_seg.body)
    assert any(item.attrs and item.attrs.get("source_api") == "Reg::Ln" for item in power_leaves)
    assert VInst.VEXP in [_opcode(item) for item in power_leaves]

    power_workspace = _ub("power_workspace", DType.UINT8, [1024])
    power_with_tmp = TileOpEntity(
        "power_with_tmp", TileOpCode.POWER, [src, power_workspace], [dst], ctx,
        attrs={"scalar_side": "exponent", "scalar": 2.0, "cal_count": 64,
               "has_shared_tmp": True, "power_algo": "DEFAULT"},
    )
    power_tmp_seg = tile_op_dispatch_cce(
        power_with_tmp, TileOpType.ASCEND_C_API
    ).cce_list[0].vf_entity
    assert power_tmp_seg.attrs["source_impl"] == "PowFIntrinsicTensorScalarImpl"

    power_double = TileOpEntity(
        "power_double", TileOpCode.POWER, [src, power_workspace], [dst], ctx,
        attrs={"scalar_side": "exponent", "scalar": 2.0, "cal_count": 64,
               "has_shared_tmp": True, "power_algo": "DOUBLE_FLOAT_TECH"},
    )
    power_double_seg = tile_op_dispatch_cce(
        power_double, TileOpType.ASCEND_C_API
    ).cce_list[0].vf_entity
    assert power_double_seg.attrs["source_impl"] == "PowFComputeImplTensorScalar"
    assert power_double_seg.attrs["source_vf_count_per_chunk"] == 4
    assert [item.attrs["source_op"] for item in _instructions(power_double_seg.body)] == [
        "ComputePowFBaseLogStepOneImpl",
        "ComputePowFBaseLogStepTwoImpl",
        "ComputePowFExpImpl",
        "ComputePowFSpecialCaseImpl",
    ]

    sum_tensor, max_tensor = _ub("sum", DType.FP32, [2]), _ub("max", DType.FP32, [2])
    softmax = TileOpEntity(
        "softmax", TileOpCode.SOFTMAX, [src], [dst, sum_tensor, max_tensor], ctx, attrs={}
    )
    flash = TileOpEntity(
        "flash", TileOpCode.SOFTMAX_FLASH_V2, [src], [dst, sum_tensor, max_tensor], ctx, attrs={}
    )
    softmax_seg = tile_op_dispatch_cce(softmax, TileOpType.ASCEND_C_API).cce_list[0].vf_entity
    flash_seg = tile_op_dispatch_cce(flash, TileOpType.ASCEND_C_API).cce_list[0].vf_entity
    assert softmax_seg.attrs["source_impl"] == "SingleSoftMaxGenericNDVFImpl"
    assert VInst.VDIV in [_opcode(item) for item in _instructions(softmax_seg.body)]
    assert VInst.VDIV not in [_opcode(item) for item in _instructions(flash_seg.body)]

    softmax_without_stats = TileOpEntity(
        "softmax_no_stats", TileOpCode.SOFTMAX, [src], [dst], ctx, attrs={}
    )
    no_stats_seg = tile_op_dispatch_cce(
        softmax_without_stats, TileOpType.ASCEND_C_API
    ).cce_list[0].vf_entity
    assert no_stats_seg.attrs["source_impl"] == "SingleSoftMaxGenericNDVFImpl"


def test_a5_softmax_flash_update_preserves_fused_source_chain():
    ctx = _context()
    src, dst = _ub("src", DType.FP32, [1, 32]), _ub("dst", DType.FP32, [1, 32])
    in_sum, in_max = _ub("in_sum", DType.FP32, [1]), _ub("in_max", DType.FP32, [1])
    exp_sum, max_tensor = _ub("exp_sum", DType.FP32, [1]), _ub("max", DType.FP32, [1])
    exp_max = _ub("exp_max", DType.FP32, [1])
    op = TileOpEntity(
        "flash_update", TileOpCode.SOFTMAX_FLASH_V2, [src, in_sum, in_max],
        [dst, exp_sum, max_tensor, exp_max], ctx, attrs={"is_update": True},
    )
    result = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
    segment = result.cce_list[0].vf_entity
    assert segment.attrs["source_impl"] == "SoftmaxFlashV2M1NDUpdateVFImpl"
    source_ops = [item.attrs.get("source_op") for item in _instructions(segment.body)]
    assert source_ops.count("VEXPDIF") == 2
    assert result.cycles > 0


def test_a5_softmax_family_selects_layout_and_tail_source_vfs():
    ctx = _context()
    src, dst = _ub("src", DType.FP32, [2, 96]), _ub("dst", DType.FP32, [2, 96])
    sum_tensor, max_tensor = _ub("sum", DType.FP32, [2]), _ub("max", DType.FP32, [2])

    nd = TileOpEntity(
        "softmax_nd", TileOpCode.SOFTMAX, [src], [dst, sum_tensor, max_tensor], ctx,
        attrs={"src_k": 128},
    )
    nd_segment = tile_op_dispatch_cce(nd, TileOpType.ASCEND_C_API).cce_list[0].vf_entity
    assert nd_segment.attrs["source_impl"] == "SoftMaxGenericNDWithTailVFImpl"
    assert nd_segment.attrs["structure_only"] is True

    nz = TileOpEntity(
        "softmax_nz", TileOpCode.SOFTMAX_FLASH_V2,
        [src], [dst, sum_tensor, max_tensor], ctx,
        attrs={"src_k": 128, "is_data_format_nz": True},
    )
    nz_segment = tile_op_dispatch_cce(nz, TileOpType.ASCEND_C_API).cce_list[0].vf_entity
    assert nz_segment.attrs["source_impl"] == "SoftmaxFlashV2NZWithTailNoUpdateVFImpl"


def test_a5_sort_and_topk_preserve_multi_vf_radix_pipeline():
    ctx = _context()
    src, index = _ub("src", DType.FP32, [64]), _ub("index", DType.INT32, [64])
    dst, dst_index = _ub("dst", DType.FP32, [64]), _ub("dst_index", DType.INT32, [64])
    workspace = _ub("workspace", DType.UINT8, [8192])
    sort = TileOpEntity(
        "sort", TileOpCode.SORT, [src, index, workspace], [dst, dst_index], ctx,
        attrs={"cal_count": 64},
    )
    sort_result = tile_op_dispatch_cce(sort, TileOpType.ASCEND_C_API)
    source_impls = [item.vf_entity.attrs["source_impl"] for item in sort_result.cce_list]
    assert source_impls.count("GetExclusiveSum") == DType.FP32.size
    assert source_impls.count("LocalSort") == DType.FP32.size

    finish = _ub("finish", DType.BOOL, [1])
    topk = TileOpEntity(
        "topk", TileOpCode.TOPK, [src, index, finish, workspace],
        [_ub("values", DType.FP32, [4]), _ub("indices", DType.INT32, [4])], ctx,
        attrs={"inner": 64, "n": 64, "k": 4, "outer": 1, "sorted": False},
    )
    topk_result = tile_op_dispatch_cce(topk, TileOpType.ASCEND_C_API)
    topk_impls = [
        item.vf_entity.attrs["source_impl"]
        for item in topk_result.cce_list if item.vf_entity is not None
    ]
    assert topk_impls.count("GenerateAccumulateData") == DType.FP32.size
    assert "GatherGreaterAndEqualKData" in topk_impls
    assert "GatherGreaterAndEqualKIndex" in topk_impls
    assert "SaveData+TwiddleOutData" in topk_impls


def test_a5_topk_nsmall_preserves_final_unaligned_save():
    ctx = _context()
    src = _ub("src", DType.FP16, [64])
    index = _ub("index", DType.INT32, [64])
    finish = _ub("finish", DType.BOOL, [2])
    workspace = _ub("workspace", DType.UINT8, [8192])
    op = TileOpEntity(
        "topk_nsmall",
        TileOpCode.TOPK,
        [src, index, finish, workspace],
        [_ub("values", DType.FP16, [8]), _ub("indices", DType.INT32, [8])],
        ctx,
        attrs={
            "inner": 32,
            "n": 32,
            "k": 4,
            "outer": 2,
            "topk_mode": "TOPK_NSMALL",
            "sorted": False,
        },
    )

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    source_impls = [
        item.vf_entity.attrs["source_impl"]
        for item in result.cce_list
        if item.vf_entity is not None
    ]

    assert source_impls.count("GenerateAccumulateData") == 2 * DType.FP16.size
    assert source_impls[-1] == "SaveDataUnAlign"
    assert result.metadata["topk_mode"] == "TOPK_NSMALL"


def _opcode(node):
    return VInst[node.name] if isinstance(node, VfInstOp) else node.inst
