# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Public and nested API calls retain the same VF identities and timing."""

from copy import copy
from dataclasses import replace

import pytest

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.ascend_c_api import cce_costmodel
from core.backend.tile_op_costmodel.entity import (
    CceInst,
    TileEntity,
    TileOpContext,
    TileOpEntity,
    TileOpLatency,
)
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce
from core.common.entity import CoreUnit, DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


def _add(count=65):
    tensors = [TileEntity(name, DType.FP32, MemLoc.UB, [count]) for name in ("a", "b", "dst")]
    return TileOpEntity(
        "add",
        TileOpCode.ADD,
        tensors[:2],
        tensors[2:],
        TileOpContext(load_arc_config("950PR_9599"), 1, False, False),
    )


@pytest.mark.parametrize("dispatch", [tile_op_dispatch_cce, tile_op_dispatch])
def test_cache_retains_each_calls_storage_and_aliases(monkeypatch, dispatch):
    monkeypatch.setattr(cce_costmodel, "predict_vf_latency", lambda *args: TileOpLatency(0, 0, {}))
    first = _add()
    old = dispatch(first, TileOpType.ASCEND_C_API)
    shared = replace(first.i_operand[0], magic="view", raw_magic=0)
    second = replace(first, i_operand=[shared, shared], o_operand=[shared])
    new = dispatch(second, TileOpType.ASCEND_C_API)

    assert {new.vf_entity.values[name].storage_object_id for name in ("src0", "src1", "dst")} == {"0"}
    assert {old.vf_entity.values[name].storage_object_id for name in ("src0", "src1", "dst")} == {
        "a",
        "b",
        "dst",
    }


@pytest.mark.parametrize("count", [0, 65])
def test_direct_and_nested_vf_calls_share_timing_and_diagnostics(monkeypatch, count):
    calls = []

    def predict(segment, arc_config):
        calls.append(segment)
        return TileOpLatency(0, 37, {})

    monkeypatch.setattr(cce_costmodel, "predict_vf_latency", predict)
    op = _add(count)
    op.context.arc_config = copy(op.context.arc_config)
    op.context.arc_config.aiv_clock_freq = 1500
    op.context.arc_config.clock_freq = 1000
    direct = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    nested = cce_costmodel.evaluate_cce_latency(op, lowered.cce_list)

    assert direct.cycles == nested.cycles == (37 if count else 0)
    assert direct.latency == nested.latency == direct.cycles / 1500
    assert direct.metadata == nested.metadata
    assert direct.metadata["vf_placeholders"][0]["source_op"] == "PLT_B32"
    assert len(calls) == (2 if count else 0)
    if count:
        assert direct.unit_latency == {CoreUnit.VEC: 37 / 1500}


def test_cce_keeps_existing_positional_call_boundary_argument():
    item = CceInst(VInst.VADD, DType.FP32, 1, {}, True)
    assert item.source_api_call_start is True
    assert item.vf_entity is None
