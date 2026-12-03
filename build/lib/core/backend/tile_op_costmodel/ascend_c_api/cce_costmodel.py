# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供当前模块的相关实现。"""

from dataclasses import dataclass, field, replace
import math
from typing import Iterable

from core.arch.config import ArcConfig
from core.arch.names import ArchFamily
from core.arch.performance import BandwidthRequest, CubeRequest, VectorRequest
from core.backend.vf_costmodel.entity import VfInstEntity, VfLoopEntity, VfSegmentEntity, VfStorageKind, VfValueEntity
from core.backend.tile_op_costmodel.copy_timing import predict_copy_timing
from core.backend.vf_costmodel.vf_program import collect_vf_placeholders, predict_vf_latency
from core.backend.tile_op_costmodel.vector_steps import (
    chunked_completion_cycles,
    chunked_compute_cycles,
    repeat_for_elements,
    vector_cycles,
)
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.common.entity import CoreType, CoreUnit, CycleType, DType, MemLoc, VecOpType
from core.common.vinst import CcePipe, VInst


_CMPMASK_STATE = "CMPMASK"


@dataclass
class CceCostResult:
    """处理 `CceCostResult` 的职责。"""
    cycles: float
    unit_cycles: dict[CoreUnit, float] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _PendingStateTiming:
    ready_at: float
    completion_at: float


@dataclass(frozen=True)
class _PendingVectorTiming:
    intrinsic: VecOpType
    dtype: DType
    issue_at: float
    completion_at: float
    scalar_ready_at: float
    pipe_barrier_cycles: float = 0.0


def _cmpmask_instruction_timing(arc_config: ArcConfig, dtype: DType) -> tuple[float, float, float] | None:
    """Read the distinct issue, state-ready and completion observations."""

    try:
        issue = vector_cycles(arc_config, VecOpType.SET_CMP_MASK, dtype, CycleType.COMPUTING_CYCLES)
        ready = vector_cycles(arc_config, VecOpType.SET_CMP_MASK, dtype, CycleType.HEAD_CYCLES)
        completion = vector_cycles(
            arc_config,
            VecOpType.SET_CMP_MASK,
            dtype,
            CycleType.COMPLETION_CYCLES,
        )
    except KeyError:
        return None
    if issue < 0 or ready < issue or completion < ready:
        raise ValueError(
            "invalid SET_CMP_MASK vector timing: "
            f"issue_interval={issue}, ready={ready}, completion={completion}"
        )
    return float(issue), float(ready), float(completion)


def _reads_cmpmask(item: CceInst) -> bool:
    return (
        item.inst is VInst.GET_CMP_MASK
        or (
            item.inst is VInst.VSEL
            and item.args.get("selMode", "VSEL_CMPMASK_SPR") == "VSEL_CMPMASK_SPR"
        )
    )


def _is_vector_pipe_barrier(item: CceInst) -> bool:
    if item.inst is not VInst.PIPE_BARRIER:
        return False
    cce_args = item.args.get("cce_args", [])
    if not cce_args:
        return True
    pipe = cce_args[0]
    pipe = getattr(pipe, "value", pipe)
    return str(pipe) == "PIPE_V"


VINST_TO_VEC_OP: dict[VInst, VecOpType] = {
    VInst.SET_CMP_MASK: VecOpType.SET_CMP_MASK,
    VInst.VABS: VecOpType.VABS,
    VInst.VADD: VecOpType.VADD,
    VInst.VADDS: VecOpType.VADDS,
    VInst.VBRCB: VecOpType.VBRCB,
    VInst.VCADD: VecOpType.VCADD,
    VInst.VCGADD: VecOpType.VCGADD,
    VInst.VCGMAX: VecOpType.VCGMAX,
    VInst.VCGMIN: VecOpType.VCGMIN,
    VInst.VCMAX: VecOpType.VCMAX,
    VInst.VCMIN: VecOpType.VCMIN,
    VInst.CMPV_EQ: VecOpType.CMPV_EQ,
    VInst.CONV_BF162F32: VecOpType.CONV_BF162F32,
    VInst.VCONV_BF162F32: VecOpType.CONV_BF162F32,
    VInst.CONV_DEQ: VecOpType.CONV_DEQ,
    VInst.VCONV_DEQ: VecOpType.CONV_DEQ,
    VInst.CONV_F162F32: VecOpType.CONV_F162F32,
    VInst.VCONV_F162F32: VecOpType.CONV_F162F32,
    VInst.CONV_F162S8R: VecOpType.CONV_F162S8R,
    VInst.VCONV_F162S8R: VecOpType.CONV_F162S8R,
    VInst.VCONV_S82F16: VecOpType.CONV_DEQ,
    VInst.VCONV_U82F16: VecOpType.CONV_DEQ,
    VInst.VCONV_S162F16: VecOpType.CONV_DEQ,
    VInst.CONV_F322BF16: VecOpType.CONV_F322BF16,
    VInst.VCONV_F322BF16R: VecOpType.CONV_F322BF16,
    VInst.VCONV_F322BF16A: VecOpType.CONV_F322BF16A,
    VInst.CONV_F322F16: VecOpType.CONV_F322F16,
    VInst.VCONV_F322F16: VecOpType.CONV_F322F16,
    VInst.VCONV_F322F16A: VecOpType.CONV_F322F16A,
    VInst.VCONV_F322F16O: VecOpType.CONV_F322F16O,
    VInst.CONV_F322S32R: VecOpType.CONV_F322S32R,
    VInst.VCONV_F322S32R: VecOpType.CONV_F322S32R,
    VInst.CONV_S322F32: VecOpType.CONV_S322F32,
    VInst.VCONV_S322F32: VecOpType.CONV_S322F32,
    # No independent A3 profile exists for FP32->FP32 CAST_FLOOR yet.
    # The closest measured vconv floor variant is used until calibration.
    VInst.VCONV_F322F32F: VecOpType.CONV_F322S32R,
    VInst.VCOPY: VecOpType.VCOPY,
    VInst.VCMPV_GE: VecOpType.VCMPV_GE,
    VInst.VCMPV_GT: VecOpType.VCMPV_GT,
    VInst.VCMPV_LT: VecOpType.VCMPV_LT,
    VInst.VCMPV_LE: VecOpType.VCMPV_LE,
    VInst.VCMPV_NE: VecOpType.VCMPV_NE,
    VInst.VCMPVS_EQ: VecOpType.VCMPVS_EQ,
    VInst.VCMP_EQ: VecOpType.CMPV_EQ,
    VInst.VCMP_NE: VecOpType.VCMPV_NE,
    VInst.VDIV: VecOpType.VDIV,
    VInst.VDIVS: VecOpType.VDIVS,
    VInst.VEXP: VecOpType.VEXP,
    VInst.VLN: VecOpType.LOG,
    VInst.VLRELU: VecOpType.VLRELU,
    VInst.LOG: VecOpType.LOG,
    VInst.VMAX: VecOpType.VMAX,
    VInst.VMAXS: VecOpType.VMAXS,
    VInst.VMIN: VecOpType.VMIN,
    VInst.VMINS: VecOpType.VMINS,
    VInst.VMUL: VecOpType.VMUL,
    VInst.VMULS: VecOpType.VMULS,
    VInst.RELU: VecOpType.RELU,
    VInst.VSEL: VecOpType.VSEL,
    VInst.VSQRT: VecOpType.VSQRT,
    VInst.VRSQRT: VecOpType.VRSQRT,
    VInst.VSUB: VecOpType.VSUB,
    VInst.VTRANS: VecOpType.VTRANS,
    VInst.VECTOR_DUP: VecOpType.VECTOR_DUP,
    # Sort/merge/gather family. 910B3 profiles for VBS32 and VMS4V2 live in
    # core/config/arc_config/910B3/vec_910B3.yaml and override the legacy CSV.
    VInst.VBITSORT: VecOpType.VBS32,
    VInst.VBS32: VecOpType.VBS32,
    VInst.VMRGSORT4: VecOpType.VMS4V2,
    VInst.VMS4V2: VecOpType.VMS4V2,
    VInst.VREDUCEV2: VecOpType.VREDUCEV2,
    VInst.GET_VMS4_SR: VecOpType.VMS4V2,
    VInst.VEXTRACT: VecOpType.VREDUCEV2,
    VInst.VCONCAT: VecOpType.VREDUCEV2,
}


def predict_cce_cycles(
    arc_config: ArcConfig,
    cce_list: Iterable[CceInst],
    *,
    barrier: bool = False,
) -> CceCostResult:
    """处理 `predict_cce_cycles` 的职责。"""

    cycles = 0.0
    unit_cycles: dict[CoreUnit, float] = {}
    intrinsic_step_count = 0
    pending_a2a3_vectors: list[_PendingVectorTiming] = []
    pending_state_timing: dict[str, _PendingStateTiming] = {}
    state_instruction_metadata: list[dict] = []
    transfers = []
    vf_placeholders: list[dict] = []
    external_sort_metadata: list[dict] = []
    pending_hard_events: set[tuple[str, str, str]] = set()
    pending_scalar_ready_at: float | None = None
    count_mask_mode = False
    mask_count = None
    instructions = list(cce_list)
    # These are scalar/VF-external instructions, not Reg API vector work.
    # Preserve lowering while refusing an invented zero or VF proxy latency.
    for item in instructions:
        if item.inst in {VInst.GET_CTRL, VInst.SET_CTRL, VInst.SBITSET0,
                         VInst.SBITSET1, VInst.VNCHWCONV}:
            raise NotImplementedError(f"{item.inst.name}: VF-external timing model is unavailable")
    vector_config = arc_config.performance_models.get('vector', {})
    mask_protocol_cycles = float(vector_config.get('mask_protocol_cycles', 0))
    completion_boundary_cycles = float(vector_config.get('completion_boundary_cycles', 0))
    if any(not math.isfinite(value) or value < 0 for value in
           (mask_protocol_cycles, completion_boundary_cycles)):
        raise ValueError('Vector protocol cycles must be finite and non-negative')

    def wait_for_state(state: str, *, completion: bool, consume: bool = False) -> None:
        nonlocal cycles
        timing = pending_state_timing.get(state)
        if timing is None:
            return
        target = timing.completion_at if completion else timing.ready_at
        stall = max(0.0, target - cycles)
        cycles += stall
        unit_cycles[CoreUnit.VEC] = unit_cycles.get(CoreUnit.VEC, 0.0) + stall
        if completion or consume:
            pending_state_timing.pop(state, None)

    def complete_states() -> None:
        for state in sorted(
            pending_state_timing,
            key=lambda name: pending_state_timing[name].completion_at,
        ):
            wait_for_state(state, completion=True)

    def complete_vectors(*, scalar_boundary: bool = False, drain_restart: bool = False) -> None:
        """Complete the current asynchronous V-pipe issue window.

        Instructions issued in one window overlap; the boundary waits for the
        latest completion rather than summing every pending latency.
        """

        nonlocal cycles
        if not pending_a2a3_vectors:
            return
        completion_at = max(
            item.scalar_ready_at if scalar_boundary else item.completion_at
            for item in pending_a2a3_vectors
        )
        stall = max(0.0, completion_at - cycles)
        cycles += stall
        unit_cycles[CoreUnit.VEC] = unit_cycles.get(CoreUnit.VEC, 0.0) + stall
        if drain_restart:
            # The predictor resolves the YAML default/override against the
            # same completion profile; no second CSV boundary cost is added.
            # Keep every producer's completion deadline: an earlier slow
            # instruction must not be hidden by the last issued instruction.
            barrier_overheads = [
                item.pipe_barrier_cycles
                for item in pending_a2a3_vectors
            ]
            barrier_at = max(
                item.completion_at + overhead
                for item, overhead in zip(pending_a2a3_vectors, barrier_overheads)
            )
            drain = max(min(barrier_overheads), barrier_at - cycles)
            cycles += drain
            unit_cycles[CoreUnit.VEC] = unit_cycles.get(CoreUnit.VEC, 0.0) + drain
        pending_a2a3_vectors.clear()

    for item in instructions:
        if arc_config.arch_family is ArchFamily.A5 and item.inst in {VInst.VBS32, VInst.VMS4V2}:
            complete_vectors()
            complete_states()
            sort_cycles, detail = _a5_external_sort_cycles(arc_config, item)
            detail["start_cycle"] = cycles
            cycles += sort_cycles
            detail["end_cycle"] = cycles
            unit_cycles[CoreUnit.VEC] = unit_cycles.get(CoreUnit.VEC, 0.0) + sort_cycles
            external_sort_metadata.append(detail)
            continue
        if item.vf_entity is not None:
            complete_vectors()
            complete_states()
            segment = item.vf_entity
            vf_placeholders.extend(collect_vf_placeholders(segment))
            # Count templates retain the VF boundary for runtime count=0, but
            # execute no vector work. Apply this to direct and child APIs alike.
            if segment.attrs.get("cal_count") == 0:
                continue
            vf_cycles = float(predict_vf_latency(segment, arc_config).cycles)
            cycles += vf_cycles
            unit_cycles[CoreUnit.VEC] = unit_cycles.get(CoreUnit.VEC, 0.0) + vf_cycles
            continue
        inst = item.inst
        if inst is VInst.PIPE_BARRIER:
            if _is_vector_pipe_barrier(item):
                complete_vectors(drain_restart=True)
                complete_states()
            continue
        if inst is VInst.SET_MASK_COUNT:
            if not count_mask_mode and mask_protocol_cycles:
                # Calibrated complete count-mask protocol, charged once per
                # source epoch. Child instructions with is_set_mask=False
                # share their caller's epoch.
                cycles += mask_protocol_cycles
                unit_cycles[CoreUnit.AIV_SCALAR] = (
                    unit_cycles.get(CoreUnit.AIV_SCALAR, 0.0) + mask_protocol_cycles
                )
            count_mask_mode = True
            mask_count = None
            continue
        if inst is VInst.SET_MASK_NORM:
            count_mask_mode = False
            mask_count = None
            continue
        if inst is VInst.VMASK:
            cce_args = item.args.get("cce_args", [])
            if count_mask_mode and len(cce_args) >= 2 and int(cce_args[0]) == 0:
                mask_count = int(cce_args[1])
            continue
        if inst is VInst.SET_CMP_MASK:
            dtype = item.dtype or DType.UINT8
            timing = _cmpmask_instruction_timing(arc_config, dtype)
            if timing is None:
                continue
            issue_interval, ready_cycles, completion_cycles = timing
            issue_at = cycles
            cycles += issue_interval
            unit_cycles[CoreUnit.VEC] = unit_cycles.get(CoreUnit.VEC, 0.0) + issue_interval
            pending_state_timing[_CMPMASK_STATE] = _PendingStateTiming(
                ready_at=issue_at + ready_cycles,
                completion_at=issue_at + completion_cycles,
            )
            state_instruction_metadata.append({
                "inst": inst.name,
                "issue_interval_cycles": issue_interval,
                "ready_cycles": ready_cycles,
                "completion_cycles": completion_cycles,
                "writes_state": _CMPMASK_STATE,
            })
            continue
        if _reads_cmpmask(item):
            # A real CMPMASK consumer waits only for state readiness. Its
            # dependency edge subsumes the pending write for later barriers.
            wait_for_state(_CMPMASK_STATE, completion=False, consume=True)
            if inst is VInst.GET_CMP_MASK:
                # GET.CMPMASK has no independent instruction profile yet.
                continue
        if inst in {VInst.SET_FLAG, VInst.WAIT_FLAG}:
            cce_args = list(item.args.get("cce_args", []))
            if len(cce_args) < 3:
                continue
            key = (str(cce_args[0]), str(cce_args[1]), str(cce_args[2]))
            if inst is VInst.SET_FLAG:
                pending_hard_events.add(key)
                continue
            if key not in pending_hard_events:
                continue
            if CcePipe.from_value(cce_args[0]) is CcePipe.PIPE_V:
                had_pending_vector = bool(pending_a2a3_vectors)
                complete_vectors(scalar_boundary=True)
                if not had_pending_vector:
                    timing = arc_config.cce_intrinsic("HARD_EVENT_V_S", None, "idle")
                    if timing is not None:
                        cycles += timing.ready_cycles
                        unit_cycles[CoreUnit.AIV_SCALAR] = (
                            unit_cycles.get(CoreUnit.AIV_SCALAR, 0.0) + timing.ready_cycles
                        )
            elif CcePipe.from_value(cce_args[0]) is CcePipe.PIPE_S:
                if pending_scalar_ready_at is not None:
                    stall = max(0.0, pending_scalar_ready_at - cycles)
                    cycles += stall
                    unit_cycles[CoreUnit.AIV_SCALAR] = (
                        unit_cycles.get(CoreUnit.AIV_SCALAR, 0.0) + stall
                    )
                    # S_V and S_MTE3 observe the same scalar-store epoch. Only
                    # the MTE3 edge retires it; a preceding S_V must not make
                    # the following edge pay a second completion charge.
                    if CcePipe.from_value(cce_args[1]) is CcePipe.PIPE_MTE3:
                        pending_scalar_ready_at = None
            pending_hard_events.remove(key)
            continue
        if inst in {
            VInst.SET_MOV_PAD_VAL,
            VInst.SET_MTE2_NZ_PARA,
            VInst.SET_PAD_CNT_NDDMA,
            VInst.SET_LOOP0_STRIDE_NDDMA,
            VInst.SET_LOOP1_STRIDE_NDDMA,
            VInst.SET_LOOP2_STRIDE_NDDMA,
            VInst.SET_LOOP3_STRIDE_NDDMA,
            VInst.SET_LOOP4_STRIDE_NDDMA,
            VInst.SET_PCIE_RD_CTRL,
            VInst.SET_PAD_VAL_NDDMA,
            VInst.SET_VA_REG_SB,
            VInst.VLD_VA_REG,
            VInst.FFTS_CROSS_CORE_SYNC,
            VInst.WAIT_FLAG_DEV,
            VInst.SET_INTRA_BLOCK,
            VInst.WAIT_INTRA_BLOCK,
            VInst.SET_L3D_RPT,
            VInst.SET_FMATRIX,
            VInst.SET_FMATRIX_B,
            VInst.SET_HF32_MODE,
            VInst.DATA_CACHE_CLEAN_AND_INVALID,
            VInst.SET_ATOMIC_ADD,
            VInst.SET_ATOMIC_MAX,
            VInst.SET_ATOMIC_MIN,
            VInst.SET_ATOMIC_NONE,
            VInst.ASC_SYNCTHREADS,
            VInst.ASC_VF_CALL,
            VInst.HSET_FLAG,
            VInst.HWAIT_FLAG,
            VInst.GET_RSVD_CNT,
        }:
            # Event synchronization affects dependency ordering. Its standalone
            # issue/wait cost is not priced by the current vector cost model.
            continue

        if inst.component is CoreUnit.AIV_SCALAR:
            variant = str(item.args.get("dependency_source", ""))
            timing = arc_config.cce_intrinsic(inst.name, item.dtype, variant)
            if timing is None:
                continue
            issue_at = cycles
            issue_cycles = timing.issue_cycles * max(1, int(item.repeat))
            cycles += issue_cycles
            unit_cycles[CoreUnit.AIV_SCALAR] = (
                unit_cycles.get(CoreUnit.AIV_SCALAR, 0.0) + issue_cycles
            )
            if inst is VInst.SCALAR_UB_STORE:
                ready_at = issue_at + timing.ready_cycles
                pending_scalar_ready_at = max(pending_scalar_ready_at or ready_at, ready_at)
            continue

        if inst is VInst.COPY_UBUF_TO_UBUF:
            copy_cycles = _copy_ub2ub_cycles(arc_config, item, serialized_complete=barrier, transfers=transfers)
            cycles += copy_cycles
            unit_cycles[CoreUnit.VEC] = unit_cycles.get(CoreUnit.VEC, 0.0) + copy_cycles
            continue

        if inst in _DATA_MOVE_INSTS:
            move_cycles, unit = _data_move_cycles(arc_config, item, transfers)
            cycles += move_cycles
            unit_cycles[unit] = unit_cycles.get(unit, 0.0) + move_cycles
            continue

        if inst is VInst.MAD:
            args = item.args
            prediction = arc_config.performance.predict_cube(CubeRequest(
                int(args["m"]), int(args["k"]), int(args["n"]), item.dtype
            ))
            mad_cycles = float(prediction.cycles)
            cycles += mad_cycles
            unit_cycles[CoreUnit.CUBE] = unit_cycles.get(CoreUnit.CUBE, 0.0) + mad_cycles
            continue

        if inst in _FIXPIPE_INSTS:
            fixpipe_cycles = _fixpipe_cycles(arc_config, item, transfers)
            cycles += fixpipe_cycles
            unit_cycles[CoreUnit.AIC_FIXPIPE] = unit_cycles.get(CoreUnit.AIC_FIXPIPE, 0.0) + fixpipe_cycles
            continue

        component = inst.component
        if component is not CoreUnit.VEC:
            component_name = component.desc if component is not None else "none"
            raise NotImplementedError(f"CCE costmodel does not support component {component_name} yet")

        dtype = item.dtype
        effective_repeat = item.repeat
        partial_last_repeat = False
        active_tail = None
        repeat_elements = None
        if count_mask_mode and mask_count is not None:
            effective_repeat = repeat_for_elements(arc_config, dtype, mask_count)
            repeat_elements = int(arc_config.vec_config.vec_size_single_repeat[dtype] / dtype.size)
            active_tail = mask_count % repeat_elements
            partial_last_repeat = active_tail != 0
            if not partial_last_repeat:
                active_tail = None
        if getattr(arc_config, "arch_family", None) is ArchFamily.A5:
            step_cycles = _a5_vf_cycles(arc_config, item, effective_repeat)
        else:
            intrinsic = VINST_TO_VEC_OP[inst]
            if inst is VInst.VLRELU and arc_config.spec_name == "910B3":
                # Preserve this profile's existing approximation until VLRELU
                # is measured there; the new independent fit is for 910B1.
                intrinsic = VecOpType.RELU
            if item.args.get("mask_overload"):
                if inst is VInst.VMINS:
                    intrinsic = VecOpType.VMINS_RAW
                elif inst is VInst.VMAXS:
                    intrinsic = VecOpType.VMAXS_RAW
            if inst is VInst.VSEL and item.args.get("selMode") == "VSEL_TENSOR_TENSOR_MODE":
                intrinsic = VecOpType.VSEL_MODE2
            if item.source_api_call_start and pending_a2a3_vectors:
                # Two adjacent source-level Level-0 calls are not equivalent
                # to two inlined CCE intrinsics on dav-c220. The retained call
                # boundary serializes the first vector operation like PIPE_V.
                complete_vectors(drain_restart=True)
            issue_at = cycles
            step_cycles = chunked_compute_cycles(arc_config, intrinsic, dtype, effective_repeat)
            completion_cycles = chunked_completion_cycles(
                arc_config,
                intrinsic,
                dtype,
                effective_repeat,
                partial_last_repeat=partial_last_repeat,
                active_elements_last_repeat=active_tail,
                elements_per_repeat_count=repeat_elements,
            )
            dependency = arc_config.vec_dependency(
                intrinsic,
                dtype,
                CcePipe.PIPE_S.value,
            )
            scalar_ready_cycles = completion_cycles
            if dependency is not None:
                # Legacy V-to-S observations include their mask protocol and
                # complete-call endpoint. These are now scheduled separately,
                # just as for the normalized vector completion profiles.
                reference_cycles = completion_boundary_cycles
                if count_mask_mode:
                    reference_cycles += mask_protocol_cycles
                scalar_ready_cycles = (
                    dependency.ready_cycles
                    + max(0, effective_repeat - 1) * dependency.repeat_cycles
                    - reference_cycles
                )
            pending_a2a3_vectors.append(_PendingVectorTiming(
                intrinsic=intrinsic,
                dtype=dtype,
                issue_at=issue_at,
                completion_at=issue_at + completion_cycles,
                scalar_ready_at=issue_at + scalar_ready_cycles,
                pipe_barrier_cycles=arc_config.performance.predict_vector(
                    VectorRequest(intrinsic, dtype)
                ).pipe_barrier_cycles,
            ))
        cycles += step_cycles
        unit_cycles[CoreUnit.VEC] = unit_cycles.get(CoreUnit.VEC, 0.0) + step_cycles
        intrinsic_step_count += 1

    if barrier:
        complete_vectors()
        complete_states()
        if intrinsic_step_count:
            # The complete-API measurement observes an occupied final fence
            # relative to an idle-loop control. This shared endpoint is not
            # an internal PIPE_V and is charged once, including after an API
            # that already has internal barriers.
            cycles += completion_boundary_cycles
            unit_cycles[CoreUnit.VEC] = unit_cycles.get(CoreUnit.VEC, 0.0) + completion_boundary_cycles

    metadata = {"small_packet_transfers": transfers}
    if external_sort_metadata:
        metadata["external_sort_instructions"] = external_sort_metadata
    if state_instruction_metadata:
        metadata["state_instructions"] = state_instruction_metadata
    if vf_placeholders:
        metadata["vf_placeholders"] = vf_placeholders

    return CceCostResult(
        cycles=cycles,
        unit_cycles=unit_cycles,
        metadata=metadata,
    )


def _a5_external_sort_cycles(arc_config: ArcConfig, item: CceInst) -> tuple[float, dict]:
    """UB sorting is outside VF. Charge startup once per issued instruction.

    This is an additive completion model, not an issue-throughput model; no VF
    launch/drain overhead is added. Profiles must opt in to these measurements.
    """
    profile = arc_config.performance_models.get("external_sort", {})
    if not profile:
        raise NotImplementedError(f"{arc_config.spec_name}: VF-external sort timing is unavailable")
    repeat = item.repeat
    if type(repeat) is not int or not 0 <= repeat <= 255:
        raise ValueError("External sort repeat must be an integer in [0, 255]")
    groups = None
    if item.inst is VInst.VBS32:
        timing = profile["vbs32"]
    else:
        # Use semantic fields retained by MrgSort lowering, not opcode spelling
        # or the MoE group_count. A batch merges 2, 3 or 4 sorted queues.
        valid_bit = item.args.get("valid_bit")
        if valid_bit not in (3, 7, 15):
            raise ValueError("VMS4V2 requires explicit valid_bit 3, 7 or 15")
        if item.args.get("if_exhausted_suspension", False):
            raise NotImplementedError("VMS4V2 suspension/resumption timing is not calibrated")
        groups = valid_bit.bit_count()
        timing = profile["vms4v2"]
    startup = timing["startup_cycles"]
    per_repeat = timing["cycles_per_repeat"]
    if any(isinstance(value, bool) or not math.isfinite(value) or value < 0
           for value in (startup, per_repeat)):
        raise ValueError("External sort timing coefficients must be finite and non-negative")
    cycles = float(startup + per_repeat * repeat)
    return cycles, {"instruction": item.inst.name, "execution_domain": "outside_vf",
                    "repeat": repeat, "merge_groups": groups,
                    "startup_cycles": startup, "cycles_per_repeat": per_repeat, "cycles": cycles,
                    "merge_level": item.args.get("merge_level"),
                    "element_lengths": item.args.get("element_lengths"),
                    "model": "startup_plus_repeat"}


def _a5_vf_cycles(arc_config: ArcConfig, item: CceInst, repeat: int) -> float:
    """处理 `_a5_vf_cycles` 的职责。"""

    if item.inst is VInst.VBS32:
        raise NotImplementedError(
            "A5 VBS32 is a VF-external UB sort instruction; VFSim accumulator fallback is not a timing model"
        )
    repeat = max(1, int(repeat))
    dtype = item.dtype
    acc = "a5_vf_acc"
    vf_dtype = dtype.desc.lower()
    values = {acc: VfValueEntity(acc, VfStorageKind.REGISTER, vf_dtype)}
    sources = [acc]
    if item.inst in {VInst.VADD, VInst.VSUB, VInst.VMUL, VInst.VDIV, VInst.VMAX, VInst.VMIN, VInst.VAND,
                     VInst.VCMP_EQ, VInst.VCMP_GE, VInst.VCMP_GT, VInst.VCMP_LE, VInst.VCMP_LT}:
        # This CCE path already models a single dependency chain. Represent
        # both binary slots explicitly with that same accumulator.
        sources.append(acc)
    scalar_ops = {VInst.VADDS, VInst.VMULS, VInst.VMAXS, VInst.VMINS, VInst.VSHLS, VInst.VSHRS}
    if item.inst in scalar_ops or (item.inst is VInst.VDUP and "scalar" in item.args):
        if "scalar" not in item.args:
            raise ValueError(f"{item.inst.mnemonic} CCE description requires scalar")
        scalar = "a5_vf_scalar"
        values[scalar] = VfValueEntity(scalar, VfStorageKind.SCALAR, vf_dtype)
        sources = [scalar] if item.inst is VInst.VDUP else [acc, scalar]
    inst = VfInstEntity(item.inst.mnemonic, src=sources, dst=[acc],
                        attrs={"scalar": item.args["scalar"]} if "scalar" in item.args else {})
    body = [VfLoopEntity(count=repeat, unroll=1, body=[inst], name=f"{item.inst.value}_repeat")]
    segment = VfSegmentEntity(body=body, dtype=vf_dtype, values=values, attrs={
        "vf_id": f"a5_ascend_c_{item.inst.value}",
        "has_barrier": False,
        "operand_model": "single_dependency_chain_from_cce_inst",
    })
    return float(predict_vf_latency(segment, arc_config).cycles)


def evaluate_cce_latency(tile_op: TileOpEntity, cce_list: Iterable[CceInst]) -> TileOpLatency:
    """评估cce latency相关内容。"""

    instructions = list(cce_list)
    if tile_op.attrs.get("pipe_barrier_after", False):
        from core.backend.tile_op_costmodel.ascend_c_api._child_api import lower_api_child
        from core.common.tile_op_enum import TileOpCode
        instructions.extend(lower_api_child(
            tile_op, TileOpCode.PIPE_BARRIER, inputs=tile_op.i_operand,
            outputs=tile_op.o_operand, attrs={"pipe": CcePipe.PIPE_V}))
    latency = TileOpLatency(latency=0, unit_latency={}, cycles=0, cce_list=instructions)
    if not tile_op.context.evaluate_cce:
        return latency

    if tile_op.context.l2_probabilities:
        gm_indices = [i for i, item in enumerate(instructions)
                      if MemLoc.GM in {item.args.get("src_mem"), item.args.get("dst_mem")}
                      and "bytes" in item.args]
        if len(gm_indices) != len(tile_op.context.l2_probabilities):
            raise ValueError("SDCM transfer count changed during CCE evaluation")
        for index, h in zip(gm_indices, tile_op.context.l2_probabilities):
            item = instructions[index]
            if h is not None:
                instructions[index] = replace(item, args={**item.args, "l2_hit_probability": h})

    cost = predict_cce_cycles(
        tile_op.context.arc_config,
        instructions,
        barrier=tile_op.context.barrier,
    )
    latency.cycles = cost.cycles
    latency.unit_latency = {
        unit: cycles / _unit_clock(tile_op.context.arc_config, unit)
        for unit, cycles in cost.unit_cycles.items()
    }
    # predict_cce_cycles has already accounted for overlap and attributed each
    # advance of its serial timeline to a unit. Summing those advances retains
    # scalar setup and cross-pipeline waits; taking the maximum loses them.
    latency.latency = sum(latency.unit_latency.values())
    latency.metadata.update(cost.metadata)
    for transfer in cost.metadata.get('small_packet_transfers', []):
        path = (MemLoc(transfer['src_mem']), MemLoc(transfer['dst_mem']))
        latency.data_transfer[path] = latency.data_transfer.get(path, 0) + transfer['bytes']
        if transfer['is_small_packet']:
            latency.small_pkt_transfer[path] = latency.small_pkt_transfer.get(path, 0) + transfer['bytes']
    return latency


def _copy_ub2ub_cycles(
    arc_config: ArcConfig,
    item: CceInst,
    *,
    serialized_complete: bool,
    transfers: list | None = None,
) -> float:
    byte_count = int(item.args.get("bytes", 0))
    block_count = int(item.args.get("blockCount", max(item.repeat, 1)))
    block_len = int(item.args.get("blockLen", 1))
    if arc_config.performance.supports_bandwidth(MemLoc.UB, MemLoc.UB):
        timing = predict_copy_timing(arc_config, BandwidthRequest(
            burst=max(block_count, 1),
            burst_len=max(block_len, 1) * 32,
            src_mem=MemLoc.UB,
            dst_mem=MemLoc.UB,
            core_type=CoreType.AIV,
            core_count=1,
        ))
        if transfers is not None:
            transfers.append(timing.small_packet)
        return float(timing.cycles)
    elements = max(1, byte_count // item.dtype.size)
    repeats = repeat_for_elements(arc_config, item.dtype, elements)
    if serialized_complete:
        return chunked_completion_cycles(arc_config, VecOpType.VCOPY, item.dtype, repeats)
    return chunked_compute_cycles(arc_config, VecOpType.VCOPY, item.dtype, repeats)


def _unit_clock(arc_config: ArcConfig, unit: CoreUnit) -> float:
    """处理 `_unit_clock` 的职责。"""
    aic_units = {
        CoreUnit.CUBE,
        CoreUnit.AIC_MTE1,
        CoreUnit.AIC_MTE2,
        CoreUnit.AIC_MTE3,
        CoreUnit.AIC_FIXPIPE,
    }
    return arc_config.clock_freq if unit in aic_units else arc_config.aiv_clock_freq


_DATA_MOVE_INSTS = {
    VInst.COPY_UBUF_TO_CBUF,
    VInst.COPY_CBUF_TO_UBUF,
    VInst.COPY_GM_TO_UBUF,
    VInst.COPY_UBUF_TO_GM,
    VInst.COPY_GM_TO_UBUF_ALIGN_B8,
    VInst.COPY_GM_TO_UBUF_ALIGN_B16,
    VInst.COPY_GM_TO_UBUF_ALIGN_B32,
    VInst.COPY_UBUF_TO_GM_ALIGN_B8,
    VInst.COPY_UBUF_TO_GM_ALIGN_B16,
    VInst.COPY_UBUF_TO_GM_ALIGN_B32,
    VInst.COPY_GM_TO_CBUF,
    VInst.COPY_CBUF_TO_GM,
    VInst.COPY_GM_TO_CBUF_ND2NZ_B8,
    VInst.COPY_GM_TO_CBUF_ND2NZ_B16,
    VInst.COPY_GM_TO_CBUF_ND2NZ_B32,
    VInst.COPY_GM_TO_CBUF_MULTI_ND2NZ_B8,
    VInst.COPY_GM_TO_CBUF_MULTI_ND2NZ_B16,
    VInst.COPY_GM_TO_CBUF_MULTI_ND2NZ_B32,
    VInst.COPY_GM_TO_CBUF_MULTI_DN2NZ_B8,
    VInst.COPY_GM_TO_CBUF_MULTI_DN2NZ_B16,
    VInst.COPY_GM_TO_CBUF_MULTI_DN2NZ_B32,
    VInst.NDDMA_OUT_TO_UB_B8,
    VInst.NDDMA_OUT_TO_UB_B16,
    VInst.NDDMA_OUT_TO_UB_B32,
    VInst.COPY_CBUF_TO_CC,
    VInst.LOAD2D,
    VInst.LOAD3D,
    VInst.LOAD_CBUF_TO_CA,
    VInst.LOAD_CBUF_TO_CB,
    VInst.LOAD_CBUF_TO_CA_S4,
    VInst.LOAD_CBUF_TO_CB_S4,
    VInst.LOAD_CBUF_TO_CA_MX,
    VInst.LOAD_CBUF_TO_CB_MX,
    VInst.LOAD_CBUF_TO_CA_TRANSPOSE,
    VInst.LOAD_CBUF_TO_CB_TRANSPOSE,
    # AIV MTE3 GM constant-fill intrinsic (InitGlobalMemory).
    VInst.INIT_GLOBAL_MEMORY,
}


def _data_move_cycles(arc_config: ArcConfig, item: CceInst, transfers=None) -> tuple[float, CoreUnit]:
    """处理 `_data_move_cycles` 的职责。"""
    src_mem = item.args.get("src_mem")
    dst_mem = item.args.get("dst_mem")
    if not isinstance(src_mem, MemLoc) or not isinstance(dst_mem, MemLoc):
        raise ValueError(f"{item.inst.value} requires MemLoc src_mem/dst_mem")
    byte_count = int(item.args.get("bytes", 0))
    block_count = int(item.args.get("blockCount", max(item.repeat, 1)))
    if byte_count < 0 or block_count < 0:
        raise ValueError(f"{item.inst.value} bytes/blockCount must be non-negative")
    core_type = item.args.get("core_type", CoreType.AIV)
    if not isinstance(core_type, CoreType):
        raise TypeError(f"{item.inst.value} core_type must be CoreType")
    if core_type is CoreType.AIC:
        unit = CoreUnit.AIC_MTE1 if (
            dst_mem in {MemLoc.L0A, MemLoc.L0B, MemLoc.L0C}
            or (src_mem is MemLoc.L1 and dst_mem is MemLoc.UB)
        ) else (
            CoreUnit.AIC_MTE3 if dst_mem is MemLoc.GM else CoreUnit.AIC_MTE2
        )
    else:
        unit = CoreUnit.AIV_MTE2 if dst_mem is MemLoc.UB else CoreUnit.AIV_MTE3
    if byte_count == 0:
        return 0.0, unit
    if not arc_config.performance.supports_bandwidth(src_mem, dst_mem):
        raise NotImplementedError(
            f"no {core_type.desc} bandwidth model for {src_mem.value}->{dst_mem.value}"
        )
    timing = predict_copy_timing(arc_config, BandwidthRequest(
        burst=max(block_count, 1),
        burst_len=max(1, (byte_count + max(block_count, 1) - 1) // max(block_count, 1)),
        src_mem=src_mem,
        dst_mem=dst_mem,
        core_type=core_type,
        core_count=int(item.args.get("core_count", 1)),
        l2_hit_probability=item.args.get("l2_hit_probability"),
    ))
    if transfers is not None:
        transfers.append(timing.small_packet)
    return float(timing.cycles), unit


# Fixpipe intrinsics handled by the dedicated fixpipe bandwidth path.
_FIXPIPE_INSTS = {
    VInst.COPY_MTX_CC_TO_CBUF,
    VInst.COPY_MTX_CC_TO_GM,
    VInst.COPY_MTX_CC_TO_UB,
    VInst.COPY_CBUF_TO_FBUF,
    VInst.SET_FPC,
    VInst.SET_ND_PARA,
    VInst.SET_LOOP3_PARA,
    VInst.SET_QUANT_PRE,
}


def _fixpipe_cycles(arc_config: ArcConfig, item: CceInst, transfers=None) -> float:
    """处理 `_fixpipe_cycles` 的职责。"""
    inst = item.inst
    if inst in {
        VInst.COPY_CBUF_TO_FBUF,
        VInst.SET_FPC,
        VInst.SET_ND_PARA,
        VInst.SET_LOOP3_PARA,
        VInst.SET_QUANT_PRE,
    }:
        # No independent A2/A3 timing curve is available for the internal FB
        # staging/configuration sequence. Preserve it in cce_list for source
        # fidelity, but do not disguise it as a vector copy.
        return 0.0

    bytes_per_core = int(item.args.get("bytes", 0))
    if bytes_per_core <= 0:
        return 0.0

    src_mem = item.args.get("src_mem")
    dst_mem = item.args.get("dst_mem")
    if src_mem is None or dst_mem is None:
        raise ValueError(
            f"{inst.value} requires src_mem/dst_mem in CceInst.args to predict cycles"
        )

    if arc_config.performance.supports_bandwidth(src_mem, dst_mem):
        core_type = item.args.get("core_type", CoreType.AIC)
        timing = predict_copy_timing(arc_config, BandwidthRequest(
            burst=1,
            burst_len=bytes_per_core,
            src_mem=src_mem,
            dst_mem=dst_mem,
            core_type=core_type,
            core_count=int(item.args.get("core_count", 1)),
        ))
        if transfers is not None:
            transfers.append(timing.small_packet)
        # Fixpipe occupies an AIC pipeline even for an L0C -> UB transfer.
        return float(timing.latency * arc_config.clock_freq)

    raise NotImplementedError(
        f"no AIC Fixpipe bandwidth model for {src_mem.value}->{dst_mem.value}"
    )


__all__ = [
    "CceCostResult",
    "VINST_TO_VEC_OP",
    "evaluate_cce_latency",
    "predict_cce_cycles",
]
