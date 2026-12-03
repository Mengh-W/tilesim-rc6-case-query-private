# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Verifier enhancement tests: token coverage + VerifyOptions lane injection."""
from __future__ import annotations

import pytest

from core.common.entity import DType, MemLoc
from core.frontend.ir.mir.channel import ChannelDef
from core.frontend.ir.mir.core import ForOp, FuncOp, IndexVar, MirOp, Module, TaskOp, Value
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


def _module_with_channel(channel: ChannelDef, producer_body, consumer_body, producer_ranges=(1,)):
    return Module(
        [
            FuncOp(
                "kernel",
                channels=[channel],
                body=[
                    TaskOp("producer", [IndexVar("i")], list(producer_ranges), producer_body, attrs={"core_type": "AIC"}),
                    TaskOp("consumer", [IndexVar("j")], [1], consumer_body, attrs={"core_type": "AIV"}),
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
    from core.backend.planning.subtask_graph import SubTaskGraph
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


def test_token_coverage_rejects_unmatched_pop_token():
    module = _module_with_channel(
        ChannelDef("pipe"),
        producer_body=[_push("pipe", 0)],
        consumer_body=[_pop("pipe", 5)],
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
