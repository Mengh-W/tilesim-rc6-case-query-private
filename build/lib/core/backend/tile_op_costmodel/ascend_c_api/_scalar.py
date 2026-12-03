# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Scalar leaves around A5 VF calls; operands and control edges remain explicit."""
from core.backend.tile_op_costmodel.entity import CceInst
from core.common.entity import DType
from core.common.vinst import VInst, CcePipe


def scalar(op, dst=None, *src, **attrs):
    return CceInst(VInst.SCALAR_OP, dtype=DType.UINT64,
                   args={"op": op, "dst": dst, "src": list(src), **attrs})


def event_allocate(prefix):
    pool, bits, event = f"{prefix}:pool", f"{prefix}:bits", f"{prefix}:event"
    return [scalar("LOAD", pool, "g_vecTPipePtr"),
            scalar("ADD", pool, pool, 64),  # TEventPool[V_S], sizeof(pool entry)=8
            scalar("LOAD", bits, pool, bytes=8),
            scalar("SFF0", event, bits), scalar("SBITSET1", bits, bits, event),
            scalar("STORE", pool, bits, bytes=8),
            scalar("SHL", event, event, 56), scalar("ASHR", event, event, 56)]


def event_sync(prefix):
    args = {"form": "REG", "cce_args": [CcePipe.PIPE_V.value, CcePipe.PIPE_S.value, f"{prefix}:event"]}
    return [CceInst(VInst.SET_FLAG, args=dict(args)), CceInst(VInst.WAIT_FLAG, args=dict(args))]


def event_release(prefix):
    pool, bits, event = f"{prefix}:pool", f"{prefix}:bits", f"{prefix}:event"
    return [scalar("LOAD", pool, "g_vecTPipePtr"), scalar("ADD", pool, pool, 64),
            scalar("LOAD", bits, pool, bytes=8), scalar("SBITSET0", bits, bits, event),
            scalar("STORE", pool, bits, bytes=8)]
