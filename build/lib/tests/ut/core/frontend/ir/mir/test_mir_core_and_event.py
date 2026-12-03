import pytest

from core.common.entity import CoreUnit, DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.channel import ChannelDef, ChannelMode
from core.frontend.ir.mir.core import FuncOp, IndexVar, MirOp, Module, SourceLoc, Symbol, TaskOp, Value
from core.frontend.ir.mir.effects import Effect, TensorRegion
from core.frontend.ir.mir.event_view import Event, PredecessorKind, ResourceId
from core.frontend.ir.mir.schema import AttrDef, EffectDef, OpDef
from core.frontend.ir.mir.verifier import VerificationError, verify_module


def test_verify_module_accepts_structured_task():
    src = Value("src")
    dst = Value("dst")
    src_region = TensorRegion("src", (0,), (128,), MemLoc.GM, DType.FP16)
    dst_region = TensorRegion("dst", (0,), (128,), MemLoc.UB, DType.FP16)
    copy = MirOp(
        op="ts.copy",
        inputs=[src],
        outputs=[dst],
        effects=[Effect.read(src_region), Effect.write(dst_region)],
    )
    task = TaskOp(
        name="copy_task",
        indices=[IndexVar("i")],
        ranges=["tiles"],
        body=[copy],
        attrs={"core_type": "AIV"},
    )
    module = Module([FuncOp("kernel", symbols=[Symbol("tiles")], body=[task])])

    verify_module(module)


def test_verify_module_rejects_task_range_mismatch():
    task = TaskOp(name="bad_task", indices=[IndexVar("i")], ranges=[], body=[])
    module = Module([FuncOp("kernel", body=[task])])

    with pytest.raises(VerificationError, match="indices/ranges mismatch"):
        verify_module(module)


def test_verify_module_rejects_invalid_task_core_type():
    task = TaskOp(
        name="bad_core",
        indices=[IndexVar("i")],
        ranges=[1],
        body=[],
        attrs={"core_type": "GPU"},
    )
    module = Module([FuncOp("kernel", body=[task])])

    with pytest.raises(VerificationError, match="bad_core.*core_type"):
        verify_module(module)


def test_verify_module_rejects_unknown_channel_reference():
    pop = MirOp(
        op="ts.channel_pop",
        attrs={"channel": "missing_pipe", "token": 0, "consumer": None},
    )
    task = TaskOp(
        name="consumer",
        indices=[IndexVar("i")],
        ranges=[1],
        body=[pop],
        attrs={"core_type": "AIV"},
    )
    module = Module([FuncOp("kernel", body=[task])])

    with pytest.raises(VerificationError, match="unknown channel"):
        verify_module(module)


def test_verify_module_accepts_declared_broadcast_channel():
    push = MirOp(
        op="ts.channel_push",
        attrs={"channel": "qk_pipe", "token": 0},
    )
    pop = MirOp(
        op="ts.channel_pop",
        attrs={"channel": "qk_pipe", "token": 0, "consumer": "i"},
    )
    producer = TaskOp(
        name="producer",
        indices=[IndexVar("i")],
        ranges=[1],
        body=[push],
        attrs={"core_type": "AIC"},
    )
    consumer = TaskOp(
        name="consumer",
        indices=[IndexVar("i")],
        ranges=[2],
        body=[pop],
        attrs={"core_type": "AIV"},
    )
    channel = ChannelDef("qk_pipe", mode=ChannelMode.BROADCAST, capacity=2, fanout=2)
    module = Module([FuncOp("kernel", channels=[channel], body=[producer, consumer])])

    verify_module(module)


def test_verify_module_accepts_external_channel_without_producer():
    pop = MirOp(
        op="ts.channel_pop",
        attrs={"channel": "input_pipe", "token": 0, "consumer": 0},
    )
    task = TaskOp(
        name="consumer",
        indices=[IndexVar("i")],
        ranges=[1],
        body=[pop],
        attrs={"core_type": "AIV"},
    )
    channel = ChannelDef("input_pipe", attrs={"external": True})
    module = Module([FuncOp("kernel", channels=[channel], body=[task])])

    verify_module(module)


def test_verify_module_rejects_channel_pop_without_producer():
    pop = MirOp(
        op="ts.channel_pop",
        attrs={"channel": "qk_pipe", "token": 0, "consumer": 0},
    )
    task = TaskOp(
        name="consumer",
        indices=[IndexVar("i")],
        ranges=[1],
        body=[pop],
        attrs={"core_type": "AIV"},
    )
    channel = ChannelDef("qk_pipe")
    module = Module([FuncOp("kernel", channels=[channel], body=[task])])

    with pytest.raises(VerificationError, match="pop has no producer"):
        verify_module(module)


def test_verify_module_rejects_broadcast_fanout_mismatch():
    push = MirOp(
        op="ts.channel_push",
        attrs={"channel": "qk_pipe", "token": 0},
    )
    pop = MirOp(
        op="ts.channel_pop",
        attrs={"channel": "qk_pipe", "token": 0, "consumer": 0},
    )
    channel = ChannelDef("qk_pipe", mode=ChannelMode.BROADCAST, capacity=2, fanout=2)
    module = Module(
        [
            FuncOp(
                "kernel",
                channels=[channel],
                body=[
                    TaskOp("producer", [IndexVar("i")], [1], [push], attrs={"core_type": "AIC"}),
                    TaskOp("consumer", [IndexVar("i")], [1], [pop], attrs={"core_type": "AIV"}),
                ],
            )
        ]
    )

    with pytest.raises(VerificationError, match=r"broadcast fanout 2 does not match consumers \[0\]"):
        verify_module(module)


def test_verify_module_rejects_invalid_alloc_attrs():
    alloc = MirOp(
        op="ts.alloc",
        outputs=[Value("buf")],
        attrs={"mem_loc": "BAD", "shape": [16], "dtype": "float16"},
    )
    module = Module([FuncOp("kernel", body=[alloc])])

    with pytest.raises(VerificationError, match="invalid mem_loc"):
        verify_module(module)


def test_verify_module_rejects_mmad_wrong_memory_location():
    acc = Value("acc", attrs={"mem_loc": MemLoc.UB})
    a = Value("a", attrs={"mem_loc": MemLoc.L0A})
    b = Value("b", attrs={"mem_loc": MemLoc.L0B})
    mmad = MirOp(
        op="ts.mmad",
        inputs=[acc, a, b],
        outputs=[acc],
        attrs={"accumulate": True, "transpose_a": False, "transpose_b": False},
        effects=[
            Effect.read_write(TensorRegion("acc", (0,), (16,), MemLoc.UB, DType.FP32)),
            Effect.read(TensorRegion("a", (0,), (16,), MemLoc.L0A, DType.FP16)),
            Effect.read(TensorRegion("b", (0,), (16,), MemLoc.L0B, DType.FP16)),
        ],
    )
    task = TaskOp(
        name="mmad_task",
        indices=[IndexVar("i")],
        ranges=[1],
        body=[mmad],
        attrs={"core_type": "AIC"},
    )
    module = Module([FuncOp("kernel", body=[task])])

    with pytest.raises(VerificationError, match="expects acc in L0C"):
        verify_module(module)


def test_verify_module_rejects_invalid_tensor_region_shape():
    op = MirOp(
        op="ts.copy",
        inputs=[Value("src")],
        outputs=[Value("dst")],
        effects=[
            Effect.read(TensorRegion("src", (0,), (0,), MemLoc.GM, DType.FP16)),
            Effect.write(TensorRegion("dst", (0,), (16,), MemLoc.UB, DType.FP16, attrs={"raw_shape": (16, 16)})),
        ],
    )
    module = Module([FuncOp("kernel", body=[op])])

    with pytest.raises(VerificationError, match="non-positive size"):
        verify_module(module)

    op.effects[0] = Effect.read(TensorRegion("src", (0,), (16,), MemLoc.GM, DType.FP16))
    with pytest.raises(VerificationError, match="raw_shape rank"):
        verify_module(module)


def test_verify_module_rejects_aiv_lane_out_of_range():
    src = TensorRegion("src", (0,), (16,), MemLoc.UB, DType.FP16)
    dst = TensorRegion("dst", (0,), (16,), MemLoc.UB, DType.FP16)
    op = MirOp(
        op="ts.exp",
        inputs=[Value("src")],
        outputs=[Value("dst")],
        attrs={"aiv_lane": 2},
        effects=[Effect.read(src), Effect.write(dst)],
    )
    module = Module([FuncOp("kernel", body=[op])])

    with pytest.raises(VerificationError, match="exceeds lanes per group"):
        verify_module(module)


def test_verify_module_rejects_vec_op_on_l1_region():
    src = TensorRegion("src", (0,), (16,), MemLoc.L1, DType.FP16)
    dst = TensorRegion("dst", (0,), (16,), MemLoc.UB, DType.FP16)
    op = MirOp(
        op="ts.exp",
        inputs=[Value("src")],
        outputs=[Value("dst")],
        effects=[Effect.read(src), Effect.write(dst)],
    )
    module = Module([FuncOp("kernel", body=[op])])

    with pytest.raises(VerificationError, match="vec op expects UB/GM"):
        verify_module(module)


def test_verify_module_rejects_gemm_read_from_l0c():
    a = TensorRegion("a", (0, 0), (16, 16), MemLoc.L0C, DType.FP16)
    b = TensorRegion("b", (0, 0), (16, 16), MemLoc.L0B, DType.FP16)
    c = TensorRegion("c", (0, 0), (16, 16), MemLoc.L0C, DType.FP16)
    op = MirOp(
        op="ts.gemm",
        inputs=[Value("a"), Value("b")],
        outputs=[Value("c")],
        effects=[Effect.read(a), Effect.read(b), Effect.write(c)],
    )
    module = Module([FuncOp("kernel", body=[op])])

    with pytest.raises(VerificationError, match="unsupported gemm input mem_loc"):
        verify_module(module)


def test_verify_module_error_message_contains_context_and_source_line():
    alloc = MirOp(
        op="ts.alloc",
        outputs=[Value("buf")],
        attrs={"mem_loc": "BAD", "shape": [16], "dtype": "float16"},
        loc=SourceLoc(line=42, column=3),
    )
    task = TaskOp(
        name="bad_task",
        indices=[IndexVar("i")],
        ranges=[1],
        body=[alloc],
        attrs={"core_type": "AIV"},
    )
    module = Module([FuncOp("kernel", body=[task])])

    with pytest.raises(VerificationError) as exc_info:
        verify_module(module)

    message = str(exc_info.value)
    assert "func 'kernel'" in message
    assert "task 'bad_task'" in message
    assert "op 'ts.alloc'" in message
    assert "line 42:3" in message


def test_resource_id_models_cv_group_and_aiv_lane():
    aic = ResourceId(CoreUnit.CUBE, cv_group=3)
    aiv0 = ResourceId(CoreUnit.VEC, cv_group=3, lane=0)
    aiv1 = ResourceId(CoreUnit.VEC, cv_group=3, lane=1)

    assert aic.cv_group == aiv0.cv_group == aiv1.cv_group
    assert aic.lane is None
    assert {aiv0.lane, aiv1.lane} == {0, 1}


def test_event_keeps_predecessor_kind_and_reason():
    event = Event(id=2, op_code=TileOpCode.ADD, resource=ResourceId(CoreUnit.VEC, cv_group=0, lane=1))

    event.add_predecessor(1, PredecessorKind.RAW, "read workspace after copy")

    assert event.predecessors[0].event_id == 1
    assert event.predecessors[0].kind is PredecessorKind.RAW
    assert event.predecessors[0].reason == "read workspace after copy"


def test_opdef_normalizes_defaults_and_rejects_unknown_attrs():
    op_def = OpDef(
        name="ts.tile.mmad",
        op_code=TileOpCode.MMAD,
        inputs=("acc", "a", "b"),
        outputs=("acc",),
        attrs={"accumulate": AttrDef("bool", default=True)},
        effects=(
            EffectDef("a", Effect.read(TensorRegion("a", (0,), (1,), MemLoc.L0A, DType.FP16)).kind),
        ),
    )

    assert op_def.normalize_attrs({}) == {"accumulate": True}
    with pytest.raises(ValueError, match="Unknown attrs"):
        op_def.normalize_attrs({"accumulate": True, "bad": 1})
