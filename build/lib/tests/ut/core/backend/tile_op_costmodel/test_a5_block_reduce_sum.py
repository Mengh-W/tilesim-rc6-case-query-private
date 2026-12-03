# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Regressions for the CANN 9.1 normal-mask BlockReduceSum VF branches."""

import pytest

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce
from core.backend.vf_costmodel.entity import VfStorageKind
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType


def operation(dtype=DType.FP32, **attrs):
    return TileOpEntity(
        "block_reduce_sum", TileOpCode.BLOCK_REDUCE_SUM,
        [TileEntity("input", dtype, MemLoc.UB, [32768])],
        [TileEntity("output", dtype, MemLoc.UB, [32768])],
        TileOpContext(load_arc_config("950PR_9599"), 1, False, False),
        attrs={"repeat_time": 2, **attrs},
    )


def lower(op):
    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)
    assert result.cycles == 0
    assert sum(i.vf_entity is not None for i in result.cce_list) == 1
    assert result.cce_list[0].inst.name == "GET_CTRL"
    return result.vf_entity


@pytest.mark.parametrize("dtype", [DType.FP16, DType.FP32])
@pytest.mark.parametrize("repeat", [1, 2, 255])
@pytest.mark.parametrize("tail", [False, True])
def test_normal_mask_is_produced_once_and_store_flush_is_outside_loop(dtype, repeat, tail):
    mask = 256 // dtype.size - int(tail)
    segment = lower(operation(dtype, repeat_time=repeat, mask=mask))
    predicate, loop, flush = segment.body
    assert predicate.attrs["source_op"] == f"PLT_B{dtype.size * 8}"
    assert loop.count == repeat
    load, reduce, store = loop.body
    assert [n.attrs["source_op"] for n in loop.body] == ["VSLDB", "VCGADD", "VSTUS"]
    assert flush.attrs["source_op"] == "VSTAS"
    assert predicate.dst[0] in load.src and predicate.dst[0] in reduce.src
    assert load.dst[0] in reduce.src and reduce.dst[0] in store.src
    assert load.src[1] in load.dst  # Source pointer is loop-carried.
    assert "store_alignment" in store.src and "store_alignment" in store.dst
    assert "store_alignment" in flush.src
    assert "store_alignment" not in flush.dst
    assert "dst_address_offset_bytes" in store.src and "dst_address_offset_bytes" in store.dst
    assert "dst_address_offset_bytes" in flush.src and "dst_address_offset_bytes" in flush.dst
    assert segment.values["src_address_offset_bytes"].storage is VfStorageKind.SCALAR
    assert segment.values["store_alignment"].shape == (32,)
    assert segment.attrs["scalar_value_mask_count"] == mask
    assert load.attrs["packed_stride"] == 65544
    assert load.attrs["post_update_bytes"] == 256
    assert store.attrs["post_update_bytes"] == 8 * dtype.size
    assert flush.attrs["post_update_bytes"] == 0


@pytest.mark.parametrize("dtype", [DType.FP16, DType.FP32])
@pytest.mark.parametrize("dst_stride", [0, 2, 65535])
def test_destination_stride_selects_last_repeat_or_per_repeat_flush(dtype, dst_stride):
    segment = lower(operation(dtype, repeat_time=3, dst_repeat_stride=dst_stride,
                              src_block_stride=2, src_repeat_stride=17))
    assert len(segment.body) == 2
    loop = segment.body[1]
    assert loop.count == (1 if dst_stride == 0 else 3)
    assert [n.attrs["source_op"] for n in loop.body] == ["VSLDB", "VCGADD", "VSTUS", "VSTAS"]
    assert segment.attrs["scalar_value_src_address_offset_bytes"] == (2 * 17 * 32 if dst_stride == 0 else 0)
    assert loop.body[0].attrs["packed_stride"] == (2 << 16) | 17
    assert loop.body[-1].attrs["post_update_bytes"] == max(0, dst_stride - 1) * 8 * dtype.size


@pytest.mark.parametrize("attrs", [
    {"mask": [0, 1]}, {"is_set_mask": False}, {"mask_mode": "counter"},
    {"is_counter_mode": True}, {"repeat_time": 0}, {"overload": "count"},
])
def test_unmodeled_branches_are_explicit(attrs):
    with pytest.raises(NotImplementedError):
        lower(operation(**attrs))


@pytest.mark.parametrize("attrs", [
    {"mask": True}, {"mask": 65}, {"mask": 0}, {"repeat_time": 256},
    {"repeat_time": -1}, {"src_block_stride": -1}, {"src_repeat_stride": 65536},
    {"dst_repeat_stride": True},
])
def test_invalid_parameters_are_rejected(attrs):
    with pytest.raises(ValueError):
        lower(operation(**attrs))


def test_incomplete_backend_cannot_return_empty_program_cycles():
    op = operation()
    op.context.evaluate_cce = True
    with pytest.raises(NotImplementedError, match="no valid cycle prediction"):
        tile_op_dispatch(op, TileOpType.ASCEND_C_API, version=1)
