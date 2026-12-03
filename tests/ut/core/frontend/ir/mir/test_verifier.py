# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Verifier enhancement tests: token coverage + VerifyOptions lane injection."""
from __future__ import annotations

import pytest

from core.backend.planning.subtask_graph import SubTaskGraph
from core.backend.planning.symbols import SymbolEnv
from core.common.entity import DType, MemLoc
from core.frontend.ir.mir.channel import ChannelDef, ChannelMode
from core.frontend.ir.mir.core import ForOp, FuncOp, IfOp, IndexVar, MirOp, Module, TaskOp, Value
from core.frontend.ir.mir.effects import Effect, TensorRegion
from core.frontend.ir.mir.verifier import VerificationError, VerifyOptions, verify_module


def _push(channel: str, token) -> MirOp:
    return MirOp(
        op="ts.channel_push",
        inputs=[],
        attrs={"channel": channel, "token": token},
    )


def _pop(channel: str, token, consumer=0) -> MirOp:
    return MirOp(
        op="ts.channel_pop",
        attrs={"channel": channel, "token": token, "consumer": consumer},
    )


def _module_with_channel(channel: ChannelDef, producer_body, consumer_body, producer_ranges=(1,), consumer_ranges=(1,)):
    return Module(
        [
            FuncOp(
                "kernel",
                channels=[channel],
                body=[
                    TaskOp("producer", [IndexVar("i")], list(producer_ranges), producer_body, attrs={"core_type": "AIC"}),
                    TaskOp("consumer", [IndexVar("j")], list(consumer_ranges), consumer_body, attrs={"core_type": "AIV"}),
                ],
            )
        ]
    )


def test_token_coverage_accepts_matched_tokens():
    module = _module_with_channel(
        ChannelDef("pipe"),
        producer_body=[_push("pipe", 0), _push("pipe", 1)],
        consumer_body=[_pop("pipe", 0), _pop("pipe", 1)],
    )
    verify_module(module)  # both popped tokens are produced -> ok


@pytest.mark.parametrize(("channel", "stage", "message"), [
    (ChannelDef("pipe", attrs={"fixed_slots": True}), -1, "nonnegative integer"),
    (ChannelDef("pipe"), 1, "single-producer fixed-slot QueuePipe"),
    (ChannelDef("pipe", producers=2, attrs={"fixed_slots": True}), 1, "single-producer"),
])
def test_verifier_rejects_invalid_channel_stage(channel, stage, message):
    push = _push("pipe", 0)
    push.attrs["stage"] = stage
    with pytest.raises(VerificationError, match=message):
        verify_module(_module_with_channel(channel, [push], []))


def test_task_recurrence_accepts_previous_instance_token():
    module = Module([FuncOp("kernel", channels=[ChannelDef("state")], body=[
        TaskOp("seed", [], [], [_push("state", 0)]),
        TaskOp("step", [IndexVar("i")], [3], [_pop("state", "i"), _push("state", "i + 1")]),
        TaskOp("finish", [], [], [_pop("state", 3)]),
    ])])
    verify_module(module)
    graph = SubTaskGraph.from_func(module.funcs[0])
    assert graph.dependencies["step(0,)"] == {"seed()"}
    assert graph.dependencies["step(1,)"] == {"step(0,)"}
    assert graph.dependencies["step(2,)"] == {"step(1,)"}
    assert graph.dependencies["finish()"] == {"step(2,)"}


def test_empty_task_does_not_require_a_producer():
    module = Module([FuncOp("kernel", channels=[ChannelDef("partial")], body=[
        TaskOp("disabled", [IndexVar("i")], [0], [_pop("partial", 0)]),
    ])])
    verify_module(module)


def test_token_coverage_checks_only_the_active_ends_of_a_tile_chain():
    pop = _pop("pipe", "t - 1")
    step = TaskOp("step", [IndexVar("t")], [3], [
        IfOp("t > 0", then_body=[pop]),
        IfOp("t < 2", then_body=[_push("pipe", "t")]),
    ])
    module = Module([FuncOp("kernel", channels=[ChannelDef("pipe")], body=[step])])
    verify_module(module)

    step.body[0] = pop  # Removing the guard makes tile 0 consume token -1.
    with pytest.raises(VerificationError, match=r"pop token\(s\) \[-1\] have no matching producer"):
        verify_module(module)


def test_nested_inactive_else_cannot_produce_a_token():
    module = _module_with_channel(
        ChannelDef("pipe"),
        producer_body=[IfOp("i > 0", then_body=[
            IfOp("i == 1", then_body=[_push("pipe", 0)], else_body=[_push("pipe", 7)]),
        ])],
        consumer_body=[_pop("pipe", 7)],
        producer_ranges=(2,),
    )
    with pytest.raises(VerificationError, match=r"pop token\(s\) \[7\] have no matching producer"):
        verify_module(module)


@pytest.mark.parametrize(("extent", "pop"), [
    (1, IfOp("j > 0", then_body=[_pop("pipe", 3)])),
    (1, IfOp("ACTIVE[j]", then_body=[_pop("pipe", 3)])),
    ("tiles", _pop("pipe", 3)),
])
def test_pop_that_may_never_run_does_not_require_a_producer(extent, pop):
    module = _module_with_channel(
        ChannelDef("pipe"), producer_body=[], consumer_body=[pop], consumer_ranges=(extent,),
    )
    verify_module(module)


def test_conditional_queue_consumption_is_checked_after_input_binding():
    reader = IfOp("ACTIVE[j]", then_body=[_pop("pipe", "j")])
    module = _module_with_channel(
        ChannelDef("pipe"), [IfOp("i == 1", then_body=[_push("pipe", "i")])], [reader],
        producer_ranges=(2,), consumer_ranges=(2,),
    )
    verify_module(module)
    graph = SubTaskGraph.from_func(module.funcs[0], symbols=SymbolEnv({"ACTIVE": [0, 1]}))
    assert [(edge.src, edge.dst, edge.token) for edge in graph.edges] == [("producer(1,)", "consumer(1,)", 1)]
    with pytest.raises(ValueError, match=r"Token has no producer: \('pipe', 0,"):
        SubTaskGraph.from_func(module.funcs[0], symbols=SymbolEnv({"ACTIVE": [1, 1]}))

    reader.condition = "j == 0 or ACTIVE[j]"
    with pytest.raises(VerificationError, match=r"pop token\(s\) \[0\]"):
        verify_module(module)


def test_broadcast_fanout_requires_a_definite_publication():
    writer = IfOp("ACTIVE[i]", then_body=[_push("pipe", "i")])
    module = _module_with_channel(
        ChannelDef("pipe", mode=ChannelMode.BROADCAST, fanout=2), [writer],
        [IfOp("ACTIVE[j]", then_body=[_pop("pipe", "j", consumer=0)])], producer_ranges=(2,), consumer_ranges=(2,),
    )
    verify_module(module)
    assert not SubTaskGraph.from_func(module.funcs[0], symbols=SymbolEnv({"ACTIVE": [0, 0]})).edges
    with pytest.raises(ValueError, match="requires 2 distinct consumers"):
        SubTaskGraph.from_func(module.funcs[0], symbols=SymbolEnv({"ACTIVE": [0, 1]}))

    writer.condition = "i == 1 or ACTIVE[i]"
    with pytest.raises(VerificationError, match=r"broadcast fanout 2 does not match consumers \[0\]"):
        verify_module(module)


def test_broadcast_fanout_counts_only_active_readers():
    channel = ChannelDef("pipe", mode=ChannelMode.BROADCAST, fanout=2)
    producer = TaskOp("producer", [], [], [_push("pipe", 0)])
    readers = TaskOp("readers", [IndexVar("j")], [2], [
        IfOp("j == 0", then_body=[_pop("pipe", 0, consumer="j")]),
    ])
    module = Module([FuncOp("kernel", channels=[channel], body=[producer, readers])])
    with pytest.raises(VerificationError, match=r"broadcast fanout 2 does not match consumers \[0\]"):
        verify_module(module)


@pytest.mark.parametrize("condition", ["runtime_flag", None])
def test_unresolved_condition_keeps_both_possible_branches(condition):
    module = _module_with_channel(
        ChannelDef("pipe"),
        producer_body=[IfOp(condition, then_body=[_push("pipe", 0)], else_body=[_push("pipe", 1)])],
        consumer_body=[_pop("pipe", 0), _pop("pipe", 1)],
    )
    verify_module(module)
    module.funcs[0].body[1].body.append(_pop("pipe", 2))
    with pytest.raises(VerificationError, match=r"pop token\(s\) \[2\] have no matching producer"):
        verify_module(module)


@pytest.mark.parametrize("token", [5, "5 if j == 0 else runtime_token"])
def test_token_coverage_rejects_unmatched_pop_token(token):
    module = _module_with_channel(
        ChannelDef("pipe"),
        producer_body=[_push("pipe", 0)],
        consumer_body=[_pop("pipe", token)], consumer_ranges=(2,),
    )
    with pytest.raises(VerificationError, match="pop token.*5.*no matching producer"):
        verify_module(module)


def test_token_coverage_skips_when_tokens_are_symbolic():
    # Producer token is a symbolic expr over a non-static range -> unresolvable.
    # The check must skip (no false positive) even though pop token 9 is unmatched.
    module = _module_with_channel(
        ChannelDef("pipe"),
        producer_body=[_push("pipe", "i")],
        consumer_body=[_pop("pipe", 9)],
        producer_ranges=("tiles",),
    )
    verify_module(module)


def test_token_using_serial_loop_index_is_rejected_at_the_push():
    module = _module_with_channel(
        ChannelDef("pipe"),
        producer_body=[
            ForOp(
                index=IndexVar("kb"),
                start=0,
                end=2,
                body=[_push("pipe", "i * 2 + kb")],
            )
        ],
        consumer_body=[_pop("pipe", 9)],
        producer_ranges=(2,),
    )
    with pytest.raises(VerificationError, match="task 'producer'.*ts.channel_push.*channel 'pipe'.*outside loops"):
        verify_module(module)


def test_same_subtask_channel_bind_is_rejected():
    module = _module_with_channel(
        ChannelDef("local_pipe", bind="same_subtask"),
        producer_body=[_push("local_pipe", 0)],
        consumer_body=[_pop("local_pipe", 0)],
    )
    with pytest.raises(VerificationError, match="invalid bind"):
        verify_module(module)


def test_token_coverage_ignores_external_channels():
    module = _module_with_channel(
        ChannelDef("ext", attrs={"external": True}),
        producer_body=[],
        consumer_body=[_pop("ext", 7)],
    )
    verify_module(module)  # external channels bypass producer checks


def test_verify_options_lane_count_accepts_lane_within_configured_group():
    src = TensorRegion("src", (0,), (16,), MemLoc.UB, DType.FP16)
    dst = TensorRegion("dst", (0,), (16,), MemLoc.UB, DType.FP16)
    op = MirOp(
        op="ts.exp",
        inputs=[Value("src")],
        outputs=[Value("dst")],
        attrs={"aiv_lane": 3},
        effects=[Effect.read(src), Effect.write(dst)],
    )
    module = Module([FuncOp("kernel", body=[op])])
    # lane 3 is valid when the arch/mapping config declares 4 lanes per group.
    verify_module(module, options=VerifyOptions(aiv_lanes_per_group=4))


def test_verify_options_default_lane_count_rejects_lane_three():
    src = TensorRegion("src", (0,), (16,), MemLoc.UB, DType.FP16)
    dst = TensorRegion("dst", (0,), (16,), MemLoc.UB, DType.FP16)
    op = MirOp(
        op="ts.exp",
        inputs=[Value("src")],
        outputs=[Value("dst")],
        attrs={"aiv_lane": 3},
        effects=[Effect.read(src), Effect.write(dst)],
    )
    module = Module([FuncOp("kernel", body=[op])])
    with pytest.raises(VerificationError, match="exceeds lanes per group"):
        verify_module(module)  # default VerifyOptions.aiv_lanes_per_group == 2
