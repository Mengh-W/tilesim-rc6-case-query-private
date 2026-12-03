from core.common.entity import DType, MemLoc
from core.frontend.ir.mir.effects import Effect, EffectKind, TensorRegion


def test_tensor_region_overlap_static_boxes():
    left = TensorRegion("workspace", (0, 0), (16, 16), MemLoc.UB, DType.FP16)
    right = TensorRegion("workspace", (8, 0), (16, 16), MemLoc.UB, DType.FP16)
    disjoint = TensorRegion("workspace", (32, 0), (16, 16), MemLoc.UB, DType.FP16)

    assert left.may_overlap(right)
    assert not left.may_overlap(disjoint)


def test_tensor_region_overlap_uses_alias_set():
    first = TensorRegion("buf_a", (0,), (16,), MemLoc.UB, DType.FP16, alias_set="shared")
    second = TensorRegion("buf_b", (8,), (16,), MemLoc.UB, DType.FP16, alias_set="shared")

    assert first.may_overlap(second)


def test_tensor_region_overlap_is_conservative_for_symbols():
    dynamic = TensorRegion("workspace", ("i * tile",), (16,), MemLoc.UB, DType.FP16)
    static = TensorRegion("workspace", (128,), (16,), MemLoc.UB, DType.FP16)

    assert dynamic.may_overlap(static)


def test_effect_helpers_mark_read_write_semantics():
    region = TensorRegion("acc", (0,), (128,), MemLoc.L0C, DType.FP32)

    read = Effect.read(region)
    write = Effect.write(region)
    read_write = Effect.read_write(region)

    assert read.kind is EffectKind.READ
    assert read.reads and not read.writes
    assert write.writes and not write.reads
    assert read_write.reads and read_write.writes

