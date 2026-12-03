"""Backend operand registration must preserve view identity and metadata."""
from dataclasses import replace

import pytest

from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder
from core.backend.vf_costmodel.entity import VfInstEntity, VfStorageKind, VfValueEntity


def test_distinct_views_receive_distinct_ids_and_identical_views_reuse_ids():
    builder = VfSegmentBuilder()
    view = VfValueEntity("tensor", VfStorageKind.UB, "fp32", (16,), "allocation", (0,), (64,))
    first = builder.operand(view, byte_base=0)
    assert builder.operand(view, byte_base=0) == first
    second = builder.operand(replace(view, offsets=(16,)), byte_base=0)
    third = builder.operand(view, byte_base=64)
    assert len({first, second, third}) == 3
    segment = builder.build([VfInstEntity("VPLACEHOLDER", src=[first.value_id, second.value_id, third.value_id])], dtype="fp32")
    assert segment.values[second.value_id].offsets == (16,)
    assert {v.storage_object_id for v in segment.values.values()} == {"allocation"}


def test_scalar_and_initializer_metadata_survive_segment_construction():
    builder = VfSegmentBuilder()
    scalar = builder.operand(VfValueEntity("count", VfStorageKind.SCALAR, "int32"), scalar_value=0)
    reg = builder.operand(VfValueEntity("align", VfStorageKind.REGISTER, "uint8", (32,)),
                          initializer="llvm.hivm.init.vector.align.data")
    node = VfInstEntity("VPLACEHOLDER", src=[scalar.value_id], dst=[reg.value_id])
    node.attrs["source_api"] = "original"
    segment = builder.build([node], dtype="fp32", attrs={"source_api": "test"})
    node.attrs["source_api"] = "changed_after_build"
    assert segment.body[0].attrs["source_api"] == "original"
    assert segment.attrs == {
        "source_api": "test", "scalar_value_count": 0,
        "value_initializer_align": "llvm.hivm.init.vector.align.data",
    }


def test_segment_rejects_unregistered_operands():
    with pytest.raises(ValueError, match="not been registered"):
        VfSegmentBuilder().build([VfInstEntity("VADD", src=["unknown"])], dtype="fp32")
