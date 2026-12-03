# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Source-structure tests for the dav_c310 Add Reg API lowering."""

import pytest

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import (
    TileEntity,
    TileOpContext,
    TileOpEntity,
    TileOpLatency,
)
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce
from core.backend.vf_costmodel.entity import VfLoopEntity
from core.backend.vf_costmodel.vf_program import vf_ir_to_vfsim_program
from core.common.vinst import VInst
from core.common.entity import CoreUnit, DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType


def _add(count: int, *, dtype: DType = DType.FP32, attrs: dict | None = None,
         arch: str = "950PR_9599") -> TileOpEntity:
    context = TileOpContext(load_arc_config(arch), 1, False, False)
    lhs = TileEntity("lhs", dtype, MemLoc.UB, [count])
    rhs = TileEntity("rhs", dtype, MemLoc.UB, [count])
    dst = TileEntity("dst", dtype, MemLoc.UB, [count])
    return TileOpEntity("add", TileOpCode.ADD, [lhs, rhs], [dst], context, attrs=attrs or {})


@pytest.mark.parametrize("arch", ["950PR_9599", "950PR_9579"])
def test_a5_add_lowers_complete_continuous_reg_api_loop(arch):
    result = tile_op_dispatch_cce(_add(65, arch=arch), TileOpType.ASCEND_C_API)

    assert result.cycles == result.latency == 0
    assert result.cce_list[0].vf_entity is result.vf_entity
    segment = result.vf_entity
    assert segment is not None
    assert segment.attrs == {
        "vf_id": "a5_ascend_c_Add",
        "has_barrier": False,
        "source_api": "Add",
        "source_impl": "BinaryContinuousImplTemplate",
        "cal_count": 65,
        "repeat_stride": 64,
        "tail_elements": 1,
        "reg_trait": "RegTraitNumOne",
        "mask_merge_mode": "ZEROING",
        "scalar_value_sreg": 65,
    }

    loop = segment.body[0]
    assert isinstance(loop, VfLoopEntity)
    assert loop.count == 2
    assert [node.name for node in loop.body] == ["VPLACEHOLDER", "VLDS", "VLDS", "VADD", "VSTS"]
    update_mask, load0, load1, add, store = loop.body
    assert update_mask.attrs["source_api"] == "Reg::UpdateMask"
    assert update_mask.attrs["source_op"] == "PLT_B32"
    assert load0.attrs["source_api"] == "Reg::LoadAlign"
    assert load1.attrs["source_api"] == "Reg::LoadAlign"
    assert add.attrs["source_api"] == "Reg::Add"
    assert store.attrs["source_api"] == "Reg::StoreAlign"
    assert add.src[:2] == [load0.dst[0], load1.dst[0]]
    assert store.src[0] == add.dst[0]
    assert add.src[2] == update_mask.dst[0]
    assert store.src[1] == update_mask.dst[0]


def test_a5_add_prices_the_whole_reg_api_as_one_vf_segment(monkeypatch):
    import core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel as add_model

    calls = []

    def fake_predict(segment, arc_config, **kwargs):
        calls.append(segment)
        return TileOpLatency(
            latency=37 / arc_config.aiv_clock_freq,
            cycles=37,
            unit_latency={CoreUnit.VEC: 37 / arc_config.aiv_clock_freq},
        )

    monkeypatch.setattr(add_model, "predict_vf_latency", fake_predict)
    result = tile_op_dispatch(_add(65), TileOpType.ASCEND_C_API)

    assert result.cycles == 37
    assert len(calls) == 1
    assert result.metadata["vf_placeholders"][0]["source_api"] == "Reg::UpdateMask"


def test_a5_add_vfsimulator_program_preserves_load_compute_store_dependencies():
    lowered = tile_op_dispatch_cce(_add(64), TileOpType.ASCEND_C_API)
    program = vf_ir_to_vfsim_program(lowered.vf_entity)
    loop = program.body[0]
    assert loop.count == 1
    assert [node.op for node in loop.body] == ["VLDS", "VLDS", "VADD", "VSTS"]
    load0, load1, add, store = loop.body
    assert add.src[:2] == [load0.dst[0], load1.dst[0]]
    assert store.src[0] == add.dst[0]


@pytest.mark.parametrize("dtype", [DType.FP16, DType.FP32])
def test_a5_add_runs_real_canonical_vfsimulator(tmp_path, dtype):
    from core.backend.vf_costmodel.vf_program import predict_vf_latency
    from vfsimulator import program_to_canonical
    op = _add(129, dtype=dtype)
    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    canonical = program_to_canonical(vf_ir_to_vfsim_program(lowered.vf_entity))
    assert len(canonical.context[0].body[2].inputs) == 2
    result = predict_vf_latency(lowered.vf_entity, op.context.arc_config, out_dir=tmp_path)
    assert result.cycles > 0


def test_a5_fp16_add_uses_b16_mask_and_128_element_repeat_stride():
    lowered = tile_op_dispatch_cce(_add(129, dtype=DType.FP16), TileOpType.ASCEND_C_API)
    segment = lowered.vf_entity
    loop = segment.body[0]

    assert segment.attrs["repeat_stride"] == 128
    assert segment.attrs["tail_elements"] == 1
    assert loop.count == 2
    assert loop.body[0].attrs["source_op"] == "PLT_B16"
    assert segment.dtype == "fp16"


def test_a5_add_records_typed_memory_register_and_predicate_values():
    from core.backend.vf_costmodel.entity import VfStorageKind

    segment = tile_op_dispatch_cce(_add(129, dtype=DType.FP16), TileOpType.ASCEND_C_API).vf_entity
    assert segment.values["sreg"].storage is VfStorageKind.SCALAR
    assert segment.values["src0"].storage == "UB"
    assert segment.values["src0"].shape == (129,)
    assert segment.values["src0_reg"].storage == "Register"
    assert segment.values["src0_reg"].dtype == "fp16"
    assert segment.values["mask"].storage == "Register"
    assert segment.values["mask"].dtype == "bool"


def test_a5_add_keeps_aliasing_ub_storage_identity():
    op = _add(64)
    op.i_operand[1] = op.i_operand[0]
    op.o_operand[0] = op.i_operand[0]
    segment = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API).vf_entity
    program = vf_ir_to_vfsim_program(segment)
    for values in (segment.values, program.values):
        assert {values[v].storage_object_id for v in ("src0", "src1", "dst")} == {"lhs"}


def test_a5_add_mask_overload_uses_source_level0_template():
    result = tile_op_dispatch_cce(
        _add(64, attrs={"overload": "mask"}), TileOpType.ASCEND_C_API
    )

    assert [item.inst for item in result.cce_list] == [VInst.VADD]
    segment = result.cce_list[0].vf_entity
    assert segment.attrs["source_impl"] == "VecBinaryImplTemplate"
    assert segment.attrs["overload"] == "mask"


def test_a5_add_zero_count_keeps_vf_call_with_zero_trip_loop():
    result = tile_op_dispatch(_add(0), TileOpType.ASCEND_C_API)

    assert result.cycles == result.latency == 0
    assert len(result.cce_list) == 1
    assert result.cce_list[0].vf_entity.body[0].count == 0


@pytest.mark.parametrize("arch", ["950PR_9599", "950PR_9579"])
@pytest.mark.parametrize("count, repeats, tail", [
    pytest.param(0, 0, 0, id="empty"),
    pytest.param(1, 1, 1, id="single-element"),
    pytest.param(63, 1, 63, id="below-vector-width"),
    pytest.param(64, 1, 0, id="full-vector"),
    pytest.param(65, 2, 1, id="one-element-tail"),
    pytest.param(129, 3, 1, id="multiple-vectors-and-tail"),
])
def test_fp32_add_count_boundaries_reach_vfsim(arch, count, repeats, tail):
    segment = tile_op_dispatch_cce(_add(count, arch=arch), TileOpType.ASCEND_C_API).vf_entity
    assert segment.dtype == "fp32"
    assert segment.attrs["cal_count"] == count
    assert segment.attrs["repeat_stride"] == 64
    assert segment.attrs["tail_elements"] == tail
    assert segment.attrs["scalar_value_sreg"] == count
    assert segment.body[0].count == repeats

    program = vf_ir_to_vfsim_program(segment)
    assert program.dtype == "fp32"
    assert program.config["scalar_value_sreg"] == count
    if count == 0:
        assert program.body == []
    else:
        assert len(program.body) == 1
        loop = program.body[0]
        assert loop.count == repeats
        # Verify the simulator receives the complete load/compute/store chain;
        # the preserved UpdateMask placeholder is not an executable instruction.
        assert [(node.op, node.src, node.dst) for node in loop.body] == [
            ("VLDS", ["src0"], ["src0_reg"]),
            ("VLDS", ["src1"], ["src1_reg"]),
            ("VADD", ["src0_reg", "src1_reg", "mask"], ["dst_reg"]),
            ("VSTS", ["dst_reg", "mask"], ["dst"]),
        ]


@pytest.mark.parametrize("arch", ["950PR_9599", "950PR_9579"])
def test_fp32_add_preserves_multidimensional_view_address_in_vfsim(arch):
    op = _add(65, arch=arch)
    for tensor in [*op.i_operand, *op.o_operand]:
        tensor.shape = [1, 65]
        tensor.raw_shape = [4, 73]
        tensor.offset = [2, 3]
        tensor.raw_magic = "shared_allocation"
        tensor.start_addr = 4096
    segment = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API).vf_entity
    program = vf_ir_to_vfsim_program(segment)
    # The view starts at element 149 (2 * 73 + 3) of a 292-element
    # allocation. The VF repeat advances by 64 FP32 elements, not bytes.
    for values in (segment.values, program.values):
        for name in ("src0", "src1", "dst"):
            value = values[name]
            assert value.storage_object_id == "shared_allocation"
            assert value.shape == (65,)
            assert value.storage_shape == (292,)
            assert value.offsets == ("(149) + AddImpl_repeat * 64",)
