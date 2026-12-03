# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""UTs for the QuantLightningIndexer sort/merge/gather/fill TileOp costmodels.

Covers Sort32 / MrgSort / GatherMask / Extract / ArithProgression /
InitGlobalMemory (A2_A3, ASCEND_C_API) plus the INT32 Duplicate/Adds support
and the symbolic Fixpipe tail dims. Source references live in the docstring of
each costmodel under core/backend/tile_op_costmodel/ascend_c_api/.
"""

import pytest

from core.arch import ArchName
from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce
from core.common.entity import CoreUnit, DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@pytest.fixture(scope="module")
def arc():
    return load_arc_config(ArchName.B910B3 if hasattr(ArchName, "B910B3") else "910B3")


def _ctx(arc):
    return TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)


def _op(arc, opcode, inputs, outputs, attrs=None):
    return TileOpEntity("op", opcode, inputs, outputs, _ctx(arc), attrs=attrs or {})


def _ub(name, dtype, count):
    return TileEntity(name, dtype, MemLoc.UB, [count])


class TestSort32:
    def test_lowers_single_vbitsort_with_source_repeat(self, arc):
        op = _op(
            arc, TileOpCode.SORT32,
            [_ub("src0", DType.FP32, 64), _ub("src1", DType.UINT64, 64)],
            [_ub("dst", DType.FP32, 64)],
            {"repeat_time": 2},
        )
        lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
        evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

        assert lowered.latency == lowered.cycles == 0
        assert lowered.unit_latency == {}
        assert [item.inst for item in lowered.cce_list] == [VInst.VBITSORT]
        assert lowered.cce_list[0].repeat == 2
        assert evaluated.cycles > 0
        assert set(evaluated.unit_latency) == {CoreUnit.VEC}

    def test_rejects_unsupported_dtype_and_bad_repeat(self, arc):
        fp16_op = _op(
            arc, TileOpCode.SORT32,
            [_ub("s0", DType.INT32, 64), _ub("s1", DType.UINT64, 64)],
            [_ub("d", DType.INT32, 64)],
            {"repeat_time": 1},
        )
        with pytest.raises(NotImplementedError):
            tile_op_dispatch_cce(fp16_op, TileOpType.ASCEND_C_API)
        no_repeat = _op(
            arc, TileOpCode.SORT32,
            [_ub("s0", DType.FP32, 64), _ub("s1", DType.UINT64, 64)],
            [_ub("d", DType.FP32, 64)],
            {},
        )
        with pytest.raises(ValueError):
            tile_op_dispatch_cce(no_repeat, TileOpType.ASCEND_C_API)


class TestMrgSort:
    def test_lowers_single_vmrgsort4_with_packed_params(self, arc):
        op = _op(
            arc, TileOpCode.MRGSORT,
            [_ub(f"s{i}", DType.FP32, 2048) for i in range(4)],
            [_ub("dst", DType.FP32, 2048)],
            {"element_lengths": [2048, 2048, 2048, 2048], "valid_bit": 0b1111, "repeat_time": 1},
        )
        lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
        evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

        assert [item.inst for item in lowered.cce_list] == [VInst.VMRGSORT4]
        # config = repeat | validBit<<8 | suspension<<12 == 0xF01
        assert lowered.cce_list[0].args["cce_args"] == [2048 * (1 + 2**16 + 2**32 + 2**48), 0x0F01]
        assert evaluated.cycles > 0

    def test_validates_valid_bit_and_lengths(self, arc):
        bad_bit = _op(
            arc, TileOpCode.MRGSORT, [_ub("s", DType.FP32, 8)], [_ub("d", DType.FP32, 8)],
            {"element_lengths": [1, 1, 1, 1], "valid_bit": 0b0001, "repeat_time": 1},
        )
        with pytest.raises(ValueError):
            tile_op_dispatch_cce(bad_bit, TileOpType.ASCEND_C_API)
        bad_len = _op(
            arc, TileOpCode.MRGSORT, [_ub("s", DType.FP32, 8)], [_ub("d", DType.FP32, 8)],
            {"element_lengths": [1, 2], "valid_bit": 0b0011, "repeat_time": 1},
        )
        with pytest.raises(ValueError):
            tile_op_dispatch_cce(bad_len, TileOpType.ASCEND_C_API)


class TestGatherMask:
    def test_src1_pattern_mode_lowers_mask_wrappers_then_vreducev2(self, arc):
        op = _op(
            arc, TileOpCode.GATHER_MASK,
            [_ub("src0", DType.FP32, 256)],
            [_ub("dst", DType.INT32, 128)],
            {"src1_pattern": 2, "repeat_time": 2},
        )
        lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
        evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

        # Source: reduceMode=false -> SetMaskNorm(); set_vector_mask(0, 0);
        # vreducev2; SetMaskNorm().
        assert [item.inst for item in lowered.cce_list] == [
            VInst.SET_MASK_NORM,
            VInst.VMASK,
            VInst.VREDUCEV2,
            VInst.SET_MASK_NORM,
        ]
        assert lowered.cce_list[1].args == {"cce_args": [0, 0]}
        assert evaluated.cycles > 0
        assert set(evaluated.unit_latency) == {CoreUnit.VEC}

    def test_reduce_mode_uses_set_mask_count(self, arc):
        op = _op(
            arc, TileOpCode.GATHER_MASK,
            [_ub("src0", DType.FP32, 256)],
            [_ub("dst", DType.FP32, 128)],
            {"src1_pattern": 1, "reduce_mode": True, "mask": 128, "repeat_time": 1},
        )
        lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
        assert lowered.cce_list[0].inst is VInst.SET_MASK_COUNT
        assert lowered.cce_list[1].args == {"cce_args": [0, 128]}

    def test_rejects_bad_pattern(self, arc):
        op = _op(
            arc, TileOpCode.GATHER_MASK,
            [_ub("src0", DType.FP32, 64)], [_ub("dst", DType.FP32, 32)],
            {"src1_pattern": 8, "repeat_time": 1},
        )
        with pytest.raises(ValueError):
            tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)


class TestExtract:
    def test_cascades_two_gather_masks_with_pipe_barrier(self, arc):
        op = _op(
            arc, TileOpCode.EXTRACT,
            [_ub("sorted", DType.FP32, 2048)],
            [_ub("dv", DType.FP32, 2048), _ub("di", DType.INT32, 2048)],
            {"repeat_time": 64},
        )
        lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
        evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

        # float path: value GatherMask(pattern=1, repeat=64);
        # PipeBarrier<PIPE_V>; index GatherMask(pattern=2, repeat=128).
        assert [item.inst for item in lowered.cce_list] == [
            VInst.SET_MASK_NORM, VInst.VMASK, VInst.VREDUCEV2, VInst.SET_MASK_NORM,
            VInst.PIPE_BARRIER,
            VInst.SET_MASK_NORM, VInst.VMASK, VInst.VREDUCEV2, VInst.SET_MASK_NORM,
        ]
        assert lowered.cce_list[2].args["cce_args"][0] == 1
        assert lowered.cce_list[2].repeat == 64
        assert lowered.cce_list[7].args["cce_args"][0] == 2
        assert lowered.cce_list[7].repeat == 128
        assert evaluated.cycles > 0


class TestArithProgression:
    def test_2048_count_runs_block_broadcast_and_repeat_chain(self, arc):
        dst = _ub("dst", DType.INT32, 2048)
        op = _op(arc, TileOpCode.ARITH_PROGRESSION, [], [dst],
                 {"first_term": 0, "common_diff": 1, "count": 2048})
        lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
        evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

        vadds = [item for item in lowered.cce_list if item.inst is VInst.VADDS]
        # int32: BLOCK_NUM=8, REPEAT_NUM=64. count=2048 > REPEAT_NUM:
        # 7 block broadcasts + (2048/64 - 1) = 31 repeat-chain steps; tail = 0.
        assert len(vadds) == 7 + 31
        assert evaluated.cycles > 0
        assert set(evaluated.unit_latency) == {CoreUnit.VEC}

    def test_small_count_takes_scalar_only_branch(self, arc):
        dst = _ub("dst", DType.INT32, 8)
        op = _op(arc, TileOpCode.ARITH_PROGRESSION, [], [dst],
                 {"first_term": 0, "common_diff": 1, "count": 8})
        lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
        # count <= 8 (BLOCK_NUM for int32): only V_S/S_V fences, no VADDS.
        assert all(item.inst is not VInst.VADDS for item in lowered.cce_list)

    def test_rejects_unsupported_dtype(self, arc):
        dst = _ub("dst", DType.FP8, 64)
        op = _op(arc, TileOpCode.ARITH_PROGRESSION, [], [dst],
                 {"first_term": 0, "common_diff": 1, "count": 64})
        with pytest.raises(NotImplementedError):
            tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)


class TestInitGlobalMemory:
    def test_lowers_mte3_fill_with_byte_volume(self, arc):
        gm = TileEntity("out", DType.INT32, MemLoc.GM, [8192])
        op = _op(arc, TileOpCode.INIT_GLOBAL_MEMORY, [], [gm], {"count": 8192, "value": -1})
        lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
        evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

        assert [item.inst for item in lowered.cce_list] == [VInst.INIT_GLOBAL_MEMORY]
        assert lowered.cce_list[0].args["bytes"] == 8192 * 4
        assert lowered.cce_list[0].args["scalar"] == -1
        assert evaluated.cycles > 0
        assert CoreUnit.AIV_MTE3 in evaluated.unit_latency

    def test_requires_gm_dst(self, arc):
        dst = _ub("out", DType.INT32, 64)
        op = _op(arc, TileOpCode.INIT_GLOBAL_MEMORY, [], [dst], {"count": 64, "value": -1})
        with pytest.raises(ValueError):
            tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)


class TestInt32DuplicateAdds:
    def test_duplicate_int32_keeps_wrapper_mask_sequence(self, arc):
        op = _op(arc, TileOpCode.DUPLICATE, [], [_ub("dst", DType.INT32, 256)], {"scalar": -1})
        result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
        assert [item.inst for item in result.cce_list] == [
            VInst.SET_MASK_COUNT, VInst.VMASK, VInst.VECTOR_DUP, VInst.VMASK, VInst.SET_MASK_NORM,
        ]
        assert tile_op_dispatch(op, TileOpType.ASCEND_C_API).cycles > 0

    def test_adds_int32_scalar_broadcast(self, arc):
        op = _op(
            arc, TileOpCode.ADDS,
            [_ub("src", DType.INT32, 256)], [_ub("dst", DType.INT32, 256)],
            {"scalar": 1024},
        )
        result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
        assert result.cce_list[2].inst is VInst.VADDS
        assert result.cce_list[2].args["scalar"] == 1024
        assert tile_op_dispatch(op, TileOpType.ASCEND_C_API).cycles > 0


class TestFixpipeSymbolicDims:
    def _op(arc, **attrs):  # noqa: N805
        src = TileEntity("c", DType.FP32, MemLoc.L0C, [64, 128])
        dst = TileEntity("l1", DType.FP16, MemLoc.L1, [64, 128])
        base = {"m_size": 64, "src_stride": 0, "dst_stride": 0, "quant_pre": "NoQuant"}
        base.update(attrs)
        return TileOpEntity("fp", TileOpCode.FIXPIPE, [src], [dst], _ctx(arc), attrs=base)

    def test_symbolic_n_size_evaluates_with_env(self, arc):
        op = TestFixpipeSymbolicDims._op(arc, n_size="min(k_count, 128)", _eval_env={"k_count": 96})
        evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
        assert evaluated.cycles > 0
        copy_inst = [i for i in evaluated.cce_list if i.inst.value.startswith("COPY_MTX")]
        assert copy_inst and copy_inst[0].args["cal_n"] == 96

    def test_symbolic_n_size_without_env_raises(self, arc):
        op = TestFixpipeSymbolicDims._op(arc, n_size="min(k_count, 128)")
        with pytest.raises(ValueError):
            tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    def test_int_dims_still_accepted(self, arc):
        op = TestFixpipeSymbolicDims._op(arc, n_size=128)
        assert tile_op_dispatch(op, TileOpType.ASCEND_C_API).cycles > 0


class TestLoadDataWithTranspose:
    def test_l0b_transpose_lowers_cb_transpose_move(self, arc):
        src = TileEntity("s", DType.FP16, MemLoc.L1, [128, 16])
        dst = TileEntity("d", DType.FP16, MemLoc.L0B, [16, 128])
        op = TileOpEntity(
            "ldwt", TileOpCode.LOAD_DATA_WITH_TRANSPOSE, [src], [dst], _ctx(arc),
            attrs={"repeat_time": 8},
        )
        lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
        evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
        assert [item.inst for item in lowered.cce_list] == [VInst.LOAD_CBUF_TO_CB_TRANSPOSE]
        assert evaluated.cycles > 0

    def test_v2_params_unsupported(self, arc):
        src = TileEntity("s", DType.FP16, MemLoc.L1, [128, 16])
        dst = TileEntity("d", DType.FP16, MemLoc.L0A, [128, 16])
        op = TileOpEntity(
            "ldwt", TileOpCode.LOAD_DATA_WITH_TRANSPOSE, [src], [dst], _ctx(arc),
            attrs={"repeat_time": 8, "params_version": 2},
        )
        with pytest.raises(NotImplementedError):
            tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)


class TestCceArgsPurity:
    @pytest.mark.parametrize(
        "opcode",
        [
            TileOpCode.SORT32,
            TileOpCode.MRGSORT,
            TileOpCode.GATHER_MASK,
            TileOpCode.ARITH_PROGRESSION,
            TileOpCode.INIT_GLOBAL_MEMORY,
        ],
    )
    def test_cce_args_carry_no_debug_fields(self, arc, opcode):
        if opcode is TileOpCode.SORT32:
            op = _op(arc, opcode,
                     [_ub("s0", DType.FP32, 64), _ub("s1", DType.UINT64, 64)],
                     [_ub("d", DType.FP32, 64)], {"repeat_time": 1})
        elif opcode is TileOpCode.MRGSORT:
            op = _op(arc, opcode, [_ub("s", DType.FP32, 8)], [_ub("d", DType.FP32, 8)],
                     {"element_lengths": [1, 1, 1, 1], "valid_bit": 0b0011, "repeat_time": 1})
        elif opcode is TileOpCode.GATHER_MASK:
            op = _op(arc, opcode, [_ub("s", DType.FP32, 64)], [_ub("d", DType.FP32, 32)],
                     {"src1_pattern": 2, "repeat_time": 1})
        elif opcode is TileOpCode.ARITH_PROGRESSION:
            op = _op(arc, opcode, [], [_ub("d", DType.INT32, 64)],
                     {"first_term": 0, "common_diff": 1, "count": 64})
        else:
            gm = TileEntity("g", DType.INT32, MemLoc.GM, [64])
            op = _op(arc, opcode, [], [gm], {"count": 64, "value": -1})

        lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
        for item in lowered.cce_list:
            assert not (set(item.args) & {"name", "source", "row"}), (
                f"{opcode.name} leaked debug fields: {item.args}"
            )
