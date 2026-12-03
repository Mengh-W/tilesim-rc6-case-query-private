# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""Shared VEC instruction-step construction and latency helpers."""

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from core.arch.performance import VectorRequest
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.common.entity import CoreUnit, CycleType, DType, VecOpType
from core.common.vinst import VInst

MAX_REPEAT_TIMES = 255


class VecStepKind(str, Enum):
    INTRINSIC = "intrinsic"
    PIPE_BARRIER = "pipe_barrier"


@dataclass(frozen=True)
class VecMicroStep:
    """One VEC pipeline step in a TileOp costmodel sequence."""

    name: str
    intrinsic: VecOpType | None
    dtype: DType
    repeat: int = 1
    kind: VecStepKind = VecStepKind.INTRINSIC
    source: str | None = None


# Same-pipeline profile aliases. These do not change the source sequence; they
# only let the current vector predictor run when an intrinsic has no fitted
# 910B3 entry yet. The source intrinsic remains in VecMicroStep.intrinsic.
PROFILE_ALIASES = {
    VecOpType.VCMAX: VecOpType.VCGMAX,
    # VMINS is the symmetric scalar clamp instruction and is
    # used only when the requested VMAXS profile field is unavailable.
    VecOpType.VMAXS: VecOpType.VMINS,
    VecOpType.CONV_F322F16O: VecOpType.CONV_F322F16,
    VecOpType.CONV_F322F16A: VecOpType.CONV_F322F16,
    VecOpType.CONV_F322BF16A: VecOpType.CONV_F322BF16,
}

VEC_OP_TO_VINST = {
    VecOpType.VABS: VInst.VABS,
    VecOpType.VADD: VInst.VADD,
    VecOpType.VADDS: VInst.VADDS,
    VecOpType.AXPY: VInst.AXPY,
    VecOpType.VBRCB: VInst.VBRCB,
    VecOpType.VCADD: VInst.VCADD,
    VecOpType.VCGADD: VInst.VCGADD,
    VecOpType.VCGMAX: VInst.VCGMAX,
    VecOpType.VCGMIN: VInst.VCGMIN,
    VecOpType.VCMAX: VInst.VCMAX,
    VecOpType.VCMIN: VInst.VCMIN,
    VecOpType.CMPV_EQ: VInst.CMPV_EQ,
    VecOpType.CONV_BF162F32: VInst.CONV_BF162F32,
    VecOpType.CONV_DEQ: VInst.CONV_DEQ,
    VecOpType.CONV_F162F32: VInst.CONV_F162F32,
    VecOpType.CONV_F162S8R: VInst.CONV_F162S8R,
    VecOpType.CONV_F322BF16: VInst.CONV_F322BF16,
    VecOpType.CONV_F322F16: VInst.CONV_F322F16,
    VecOpType.CONV_F322S32R: VInst.CONV_F322S32R,
    VecOpType.CONV_S322F32: VInst.CONV_S322F32,
    VecOpType.VCOPY: VInst.VCOPY,
    VecOpType.VCMPV_GE: VInst.VCMPV_GE,
    VecOpType.VCMPV_NE: VInst.VCMPV_NE,
    VecOpType.VCMPVS_EQ: VInst.VCMPVS_EQ,
    VecOpType.VDIV: VInst.VDIV,
    VecOpType.VDIVS: VInst.VDIVS,
    VecOpType.VEXP: VInst.VEXP,
    VecOpType.LOG: VInst.LOG,
    VecOpType.VMAX: VInst.VMAX,
    VecOpType.VMAXS: VInst.VMAXS,
    VecOpType.VMIN: VInst.VMIN,
    VecOpType.VMINS: VInst.VMINS,
    VecOpType.VMUL: VInst.VMUL,
    VecOpType.VMULS: VInst.VMULS,
    VecOpType.RELU: VInst.RELU,
    VecOpType.VSEL: VInst.VSEL,
    VecOpType.VSQRT: VInst.VSQRT,
    VecOpType.VSUB: VInst.VSUB,
    VecOpType.VTRANS: VInst.VTRANS,
    VecOpType.VECTOR_DUP: VInst.VECTOR_DUP,
}


def ceildiv(lhs: int, rhs: int) -> int:
    return (int(lhs) + int(rhs) - 1) // int(rhs)


def elements_per_repeat(arc_config, dtype: DType) -> int:
    return int(arc_config.vec_config.vec_size_single_repeat[dtype] // dtype.size)


def repeat_for_elements(arc_config, dtype: DType, elements: int) -> int:
    if elements <= 0:
        return 0
    return ceildiv(elements, elements_per_repeat(arc_config, dtype))


def shape_elements(shape: Iterable[int]) -> int:
    total = 1
    for dim in shape:
        total *= int(dim)
    return total


def intrinsic_step(name: str, intrinsic: VecOpType, dtype: DType, repeat: int = 1, source: str | None = None):
    return VecMicroStep(name=name, intrinsic=intrinsic, dtype=dtype, repeat=max(1, int(repeat)), source=source)


def pipe_barrier(dtype: DType, source: str | None = None):
    return VecMicroStep(
        name="PipeBarrier<PIPE_V>",
        intrinsic=None,
        dtype=dtype,
        repeat=1,
        kind=VecStepKind.PIPE_BARRIER,
        source=source,
    )


def steps_to_latency(tile_op: TileOpEntity, steps: Iterable[VecMicroStep]) -> TileOpLatency:
    arc_config = tile_op.context.arc_config
    cycles = 0.0
    last_intrinsic: tuple[VecOpType, DType] | None = None
    step_list = list(steps)
    cce_list = steps_to_cce_list(step_list)
    if not getattr(tile_op.context, "evaluate_cce", True):
        return TileOpLatency(
            latency=0,
            unit_latency={},
            cycles=0,
            cce_list=cce_list,
        )

    pending_completion_at = 0.0
    cce_steps = []
    for step in step_list:
        cce_steps.append({
            "name": step.name,
            "intrinsic": step.intrinsic.value if step.intrinsic is not None else None,
            "dtype": step.dtype.desc,
            "repeat": step.repeat,
            "kind": step.kind.value,
            "source": step.source,
        })
        if step.kind is VecStepKind.PIPE_BARRIER:
            cycles = max(cycles, pending_completion_at)
            pending_completion_at = 0.0
            continue
        if step.intrinsic is None:
            continue
        remaining = step.repeat
        while remaining > 0:
            repeat = min(remaining, MAX_REPEAT_TIMES)
            pending_completion_at = max(pending_completion_at, cycles + vector_cycles(
                arc_config, step.intrinsic, step.dtype, CycleType.COMPLETION_CYCLES, repeat,
            ))
            cycles += vector_cycles(arc_config, step.intrinsic, step.dtype, CycleType.COMPUTING_CYCLES, repeat)
            remaining -= repeat
        last_intrinsic = (step.intrinsic, step.dtype)

    if tile_op.context.barrier and last_intrinsic is not None:
        # Keep this local to avoid a circular import through plain_ops.
        from core.backend.tile_op_costmodel.plain_ops.vec_overhead import (
            completion_wait_cycles, tile_overhead_cycles,
        )
        intrinsic, dtype = last_intrinsic
        # The explicit issue window already accounts for one completion wait.
        # Retain the plain aggregate estimate for additional tiles/cores.
        overhead = tile_overhead_cycles(tile_op, intrinsic, dtype)
        if pending_completion_at:
            cycles = max(cycles, pending_completion_at)
        overhead -= completion_wait_cycles(arc_config, intrinsic, dtype)
        cycles += overhead

    raw_cycles = cycles
    # Completion timestamps already account for overlap. The old aggregate
    # chain discount was calibrated with additive barrier costs and can erase
    # all useful work if applied a second time to this timeline.

    latency = cycles / arc_config.aiv_clock_freq
    return TileOpLatency(
        latency=latency,
        unit_latency={CoreUnit.VEC: latency},
        cycles=cycles,
        cce_list=cce_list,
        metadata={
            "cce_step_count": len(cce_steps),
            "cce_steps": cce_steps,
            "raw_cycles": raw_cycles,
            "internal_chain_adjusted_cycles": cycles,
        },
    )


def steps_to_cce_list(steps: Iterable[VecMicroStep]) -> list[CceInst]:
    cce_list = []
    for step in steps:
        inst = VEC_OP_TO_VINST[step.intrinsic] if step.intrinsic is not None else VInst.PIPE_BARRIER
        item = CceInst(inst=inst, dtype=step.dtype, repeat=step.repeat)
        cce_list.append(item)
    return cce_list


def chunked_compute_cycles(arc_config, intrinsic: VecOpType, dtype: DType, repeat: int) -> float:
    if repeat <= 0:
        return 0.0
    cycles = 0.0
    remaining = int(repeat)
    while remaining > 0:
        current = min(remaining, MAX_REPEAT_TIMES)
        cycles += vector_cycles(arc_config, intrinsic, dtype, CycleType.COMPUTING_CYCLES, repeat=current)
        remaining -= current
    return cycles


def chunked_completion_cycles(
    arc_config,
    intrinsic: VecOpType,
    dtype: DType,
    repeat: int,
    *,
    partial_last_repeat: bool = False,
    active_elements_last_repeat: int | None = None,
    elements_per_repeat_count: int | None = None,
) -> float:
    """Price serialized completion, retaining a count-masked tail on the last chunk."""
    if repeat <= 0:
        return 0.0
    cycles = 0.0
    remaining = int(repeat)
    while remaining > 0:
        current = min(remaining, MAX_REPEAT_TIMES)
        remaining -= current
        cycles += vector_cycles(
            arc_config,
            intrinsic,
            dtype,
            CycleType.COMPLETION_CYCLES,
            repeat=current,
            partial_last_repeat=partial_last_repeat and remaining == 0,
            active_elements_last_repeat=active_elements_last_repeat if remaining == 0 else None,
            elements_per_repeat_count=elements_per_repeat_count if remaining == 0 else None,
        )
    return cycles


def vector_cycles(
    arc_config,
    intrinsic: VecOpType,
    dtype: DType,
    cycle_type: CycleType,
    repeat: int = 1,
    *,
    partial_last_repeat: bool = False,
    active_elements_last_repeat: int | None = None,
    elements_per_repeat_count: int | None = None,
) -> float:
    repeat = max(1, int(repeat))
    current = intrinsic
    visited = set()
    while True:
        try:
            return arc_config.performance.predict_vector(
                VectorRequest(
                    current,
                    dtype,
                    cycle_type,
                    repeat=repeat,
                    partial_last_repeat=partial_last_repeat,
                    active_elements_last_repeat=active_elements_last_repeat,
                    elements_per_repeat=elements_per_repeat_count,
                )
            ).cycles
        except KeyError:
            visited.add(current)
            fallback = PROFILE_ALIASES.get(current)
            if fallback is None or fallback in visited:
                raise
            current = fallback
