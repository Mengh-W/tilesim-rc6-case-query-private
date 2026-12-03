# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Source-structure regressions for the calibrated FP32 branches."""

import pytest
from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpEntity, TileOpContext
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType


def tensor(name, shape, dtype=DType.FP32, location=MemLoc.UB):
    return TileEntity(name, dtype, location, shape)


def lower(code, inputs, outputs, **attrs):
    op = TileOpEntity(
        code.value,
        code,
        inputs,
        outputs,
        TileOpContext(load_arc_config("950PR_9599"), 1, False, False),
        attrs=attrs,
    )
    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)
    assert result.cycles == result.latency == 0
    return result


def leaves(nodes):
    for node in nodes:
        if hasattr(node, "body"):
            yield from leaves(node.body)
        elif hasattr(node, "name"):
            yield node


@pytest.mark.parametrize("rows", [2, 4, 64])
@pytest.mark.parametrize("layer_norm", [False, True])
def test_normalization_helpers_have_real_leaves_and_distinct_row_addresses(rows, layer_norm):
    x, y = tensor("x", [rows, 64]), tensor("y", [rows, 64])
    mean, var, rstd = [tensor(n, [rows]) for n in ("mean", "variance", "rstd")]
    gamma, beta = tensor("gamma", [64]), tensor("beta", [64])
    work = tensor("workspace", [49152], DType.UINT8)
    inputs = [x, gamma, beta, work] if layer_norm else [mean, var, x, gamma, beta, work]
    outputs = [y, mean, rstd] if layer_norm else [y, rstd]
    result = lower(
        TileOpCode.LAYER_NORM if layer_norm else TileOpCode.NORMALIZE,
        inputs,
        outputs,
        a_length=rows,
        r_length=64,
        r_length_with_padding=64,
        loop_round=1,
        output_mode="rstd",
    )
    assert len(result.cce_list) == (2 if layer_norm else 1)
    segment = result.cce_list[-1].vf_entity
    instructions = list(leaves(segment.body))
    ops = [n.attrs.get("source_op", n.name) for n in instructions]
    assert "RsqrtUtil" not in ops and "StoreRstd" not in ops
    assert ops.count("VMULA") == 10 and ops.count("VSQRT") == 2
    assert segment.values["variance_ub_0"].offsets != segment.values["variance_ub_1"].offsets
    assert (
        segment.values["variance_ub_0"].storage_object_id == segment.values["variance_ub_1"].storage_object_id
    )
    loops = {n.name: n for n in segment.body if hasattr(n, "count")}
    assert loops["paired_rstd"].count == loops["paired_normalize"].count == rows // 2
    if layer_norm:
        stats = result.cce_list[0].vf_entity
        assert stats.attrs["source_impl"] == "ComputeMeanVariance64VF"
        assert stats.body[-1].count == rows
        assert sum(n.name == "VCADD" for n in leaves(stats.body)) == 2


def test_power_special_values_preserve_merging_and_predicate_dependencies():
    result = lower(
        TileOpCode.POWER, [tensor("base", [65]), tensor("exp", [65])], [tensor("dst", [65])], count=65
    )
    segment = result.cce_list[0].vf_entity
    nodes = list(leaves(segment.body))
    assert all(n.attrs.get("source_op") != "ProcessSpecialCaseForPowF" for n in nodes)
    merging = [n for n in nodes if n.attrs.get("mask_merge_mode") == "MERGING"]
    assert len(merging) == 5
    assert any(n.attrs.get("source_op") == "VMADD" for n in merging)
    assert all(n.dst[0] in n.src for n in merging)
    assert sum(n.attrs.get("source_op") == "VTRC" for n in nodes) == 2
    assert segment.attrs["scalar_value_r10_coeff"] == 0x7F800000


@pytest.mark.parametrize("count", [64, 256, 1024])
def test_radix_sort_has_twiddle_and_closed_unsigned_histogram_bodies(count):
    inputs = [
        tensor("src", [count]),
        tensor("index", [count], DType.INT32),
        tensor("work", [49152], DType.UINT8),
    ]
    result = lower(
        TileOpCode.SORT,
        inputs,
        [tensor("dst", [count]), tensor("dst_index", [count], DType.INT32)],
        cal_count=count,
    )
    segments = [x.vf_entity for x in result.cce_list]
    assert len(segments) == 18
    assert [s.attrs["scalar_value_byte_shift"] for s in segments
            if s.attrs["source_impl"] == "GetExclusiveSum"] == [0, 8, 16, 24]
    assert segments[0].attrs["source_impl"] == "TwiddleInData"
    assert segments[-1].attrs["source_impl"] == "TwiddleOutData"
    histogram = segments[1]
    hist_ops = [n.attrs.get("source_op") for n in leaves(histogram.body)]
    assert hist_ops.count("DHISTV2") == hist_ops.count("CHISTV2") == 2
    assert histogram.body[5].count == (count + 255) // 256
    assert histogram.values["distribution_0"].dtype == "uint16"
    assert (
        segments[2].values["keys_copy"].storage_object_id
        == segments[3].values["local_index"].storage_object_id
    )
    assert all(
        n.attrs.get("source_op") not in {"GetExclusiveSum", "EightBitsSort", "LocalSort"}
        for seg in segments
        for n in leaves(seg.body)
    )
    passes = next(n for n in segments[2].body if getattr(n, "name", None) == "two_bit_pass")
    assert passes.count == 4
    assert sum(n.attrs.get("source_op") == "MOV" for n in leaves(passes.body)) == 2


def test_topk_histogram_passes_are_guarded_and_index_workspace_is_not_input_index():
    count = 256
    result = lower(
        TileOpCode.TOPK,
        [
            tensor("src", [count]),
            tensor("input_index", [count], DType.INT32),
            tensor("finish", [1], DType.BOOL),
            tensor("work", [49152], DType.UINT8),
        ],
        [tensor("dst", [8]), tensor("dst_index", [8], DType.INT32)],
        inner=count,
        n=count,
        k=8,
        outer=1,
        sorted=False,
        algo="RADIX_SELECT",
    )
    segments = [x.vf_entity for x in result.cce_list if x.vf_entity is not None]
    assert segments[0].attrs["source_impl"] == "CreateVecIndexCalcVci2"
    assert segments[0].values["generated_index"].storage_object_id == "work"
    histograms = [s for s in segments if s.attrs["source_impl"] == "GenerateAccumulateData"]
    assert len(histograms) == 4 and all("execution_condition" in s.attrs for s in histograms)
    assert [s.attrs["scalar_value_byte_shift"] for s in histograms] == [24, 16, 8, 0]
    assert [s.attrs["scalar_value_mask_shift"] for s in histograms] == [32, 24, 16, 8]
    gather = next(s for s in segments if s.attrs["source_impl"] == "GatherGreaterAndEqualKData")
    assert [n.count for n in gather.body if hasattr(n, "body")] == [4, 4]
    assert result.metadata["scalar_control"]
    assert any(i.args.get("op") == "BRANCH" for i in result.cce_list)


@pytest.mark.parametrize("available,count,transfers", [(65280, 64, 1), (256, 129, 3), (256, 0, 0)])
def test_init_memory_fills_stack_capacity_and_splits_gm_transfers(available, count, transfers):
    result = lower(
        TileOpCode.INIT_GLOBAL_MEMORY,
        [],
        [tensor("gm", [max(count, 1)], location=MemLoc.GM)],
        count=count,
        value=3.25,
        available_ub_bytes=available,
    )
    assert result.cce_list[0].vf_entity is not None
    assert result.metadata["pop_elements"] == available // 4
    copies = [x for x in result.cce_list if "dst_offset_bytes" in x.args]
    assert len(copies) == transfers
    assert sum(x.args["bytes"] for x in copies) == count * 4


def test_init_memory_does_not_append_to_cached_child_instructions():
    context = TileOpContext(load_arc_config("950PR_9599"), 1, False, False)

    def initialize(count):
        return tile_op_dispatch_cce(
            TileOpEntity(
                "init_shared_stack", TileOpCode.INIT_GLOBAL_MEMORY, [],
                [tensor("gm", [max(count, 1)], location=MemLoc.GM)], context,
                attrs={"count": count, "value": 3.25, "available_ub_bytes": 256},
            ),
            TileOpType.ASCEND_C_API, version=1,
        )

    first = initialize(129)
    empty = initialize(0)
    first_copies = [x for x in first.cce_list if "dst_offset_bytes" in x.args]
    assert len(first_copies) == 3
    assert [x.args["dst_offset_bytes"] for x in first_copies] == [0, 256, 512]
    assert not any("dst_offset_bytes" in x.args for x in empty.cce_list)


def test_child_lowering_does_not_share_mutable_instruction_arguments():
    from core.backend.tile_op_costmodel.ascend_c_api._child_api import lower_api_child

    parent = TileOpEntity(
        "child_cache_isolation", TileOpCode.INIT_GLOBAL_MEMORY, [], [],
        TileOpContext(load_arc_config("950PR_9599"), 1, False, False),
    )
    inputs = [tensor("ub", [64])]
    outputs = [tensor("gm", [64], location=MemLoc.GM)]

    def copy():
        return lower_api_child(
            parent, TileOpCode.DATA_COPY_PAD, inputs=inputs, outputs=outputs,
            attrs={"overload": "ext_params", "block_count": 1, "block_len": 256,
                   "src_stride": 0, "dst_stride": 0}, version=1,
        )

    first = copy()
    first[0].args["dst_offset_bytes"] = 4096
    second = copy()
    assert "dst_offset_bytes" not in second[0].args
    assert second[0] is not first[0]


@pytest.mark.parametrize("mode", ["ADD", "MAX", "MIN", "NONE"])
def test_atomic_fp32_retains_both_ctrl_read_modify_write_sequences(mode):
    result = lower(getattr(TileOpCode, "SET_ATOMIC_" + mode), [], [], dtype=DType.FP32)
    instructions = result.cce_list
    assert instructions[0].inst.name == "GET_CTRL"
    assert instructions[-1].inst.name == "SET_CTRL"
    assert len(instructions) == (5 if mode == "NONE" else 9)
    bits = [x.args["bit"] for x in instructions if x.inst.name.startswith("SBITSET")]
    assert bits == ([6, 7, 8] if mode == "NONE" else [6, 7, 8, 9, 10] if mode == "ADD" else [9, 10, 6, 7, 8])


def test_a5_fixpipe_uses_loop3_register_and_real_fix_barrier():
    result = lower(
        TileOpCode.FIXPIPE,
        [tensor("acc", [32, 16], location=MemLoc.L0C)],
        [tensor("out", [32, 16], location=MemLoc.GM)],
        m_size=32,
        n_size=16,
        src_stride=32,
        dst_stride=16,
        nd_num=1,
        src_nd_stride=0,
        dst_nd_stride=0,
        format="ROW_MAJOR",
        quant_pre="NoQuant",
    )
    assert [x.inst.name for x in result.cce_list] == ["SET_LOOP3_PARA", "PIPE_BARRIER", "COPY_MTX_CC_TO_GM"]
    assert result.cce_list[0].args["loop3_para"] == 1


def test_a5_nd2nz_retains_mte2_configuration_and_geometry():
    result = lower(
        TileOpCode.DATA_COPY,
        [tensor("gm", [32, 16], DType.FP16, MemLoc.GM)],
        [tensor("l1", [32, 16], DType.FP16, MemLoc.L1)],
        overload="nd2nz",
        n_value=32,
        d_value=16,
        src_d_value=16,
        dst_nz_c0_stride=32,
        dst_nz_n_stride=1,
    )
    assert [x.inst.name for x in result.cce_list] == ["SET_MTE2_NZ_PARA", "COPY_GM_TO_CBUF_MULTI_ND2NZ_B16"]
    assert result.cce_list[0].args["cce_args"] == [(32 << 32) | (1 << 16) | 1]
    assert result.cce_list[1].args["bytes"] == 1024


def test_a5_merge_and_transpose_do_not_use_vf_proxy_instructions():
    result = lower(
        TileOpCode.MRGSORT,
        [tensor(f"list{i}", [32]) for i in range(4)],
        [tensor("out", [128])],
        element_lengths=[16] * 4,
        repeat_time=1,
    )
    assert result.cce_list[0].inst.name == "VMS4V2"
    assert result.cce_list[0].args["execution_domain"] == "outside_vf"
    result = lower(
        TileOpCode.TRANS_DATA_TO_5HD,
        [tensor(f"src{i}", [256], DType.FP16) for i in range(16)],
        [tensor(f"dst{i}", [256], DType.FP16) for i in range(16)],
        repeat_times=2,
    )
    assert [x.inst.name for x in result.cce_list] == ["SET_VA_REG_SB"] * 4 + ["VNCHWCONV"]
    assert all(x.vf_entity is None for x in result.cce_list)
