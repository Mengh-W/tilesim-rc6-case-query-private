# Copyright (c) Huawei Technologies Co., Ltd. 2026- 2026. All rights reserved.
import math
from dataclasses import dataclass

from core.backend.backend_entity.backend_entity import TensorEntity
from core.backend.tile_op_costmodel.tile_op_backend_entity import TileOpContext
from core.backend.backend_entity.backend_logistic import VFEntity, OpEntity, ForEntity, IfEntity, LogisticEntity
from core.backend.backend_entity.backend_entity import VarEntity
from core.backend.backend_entity.backend_math import RangeEntity
from core.common.entity import VecOpType, CycleType, DType, CoreUnit
from core.common.tile_op_enum import TileOpCode
from core.backend.tile_op_costmodel.tile_op_backend_entity import TileOpLatency


@dataclass
class VFLoop:
    count: int
    body: list['VFLoop | VFInst | MemBar']


@dataclass
class MemBar:
    name: str = "VST_VLD"


@dataclass
class VFInst:
    name: str
    src: list[TensorEntity]
    dst: list[TensorEntity]
    mode: str = "NORM"
    config: dict | None = None


@dataclass
class VFInfo:
    context: TileOpContext
    loops: list[VFLoop | VFInst | MemBar]
    has_barrier: bool = True
    unroll: int = 1


@dataclass
class VFLatency:
    cycles: int
    inst_counts: dict[str, int]
    inst_cycles: dict[str, int]


_VF_TILEOP_TO_VEC_INST = {
    TileOpCode.ADD: VecOpType.VADD.desc,
    TileOpCode.SUB: VecOpType.VSUB.desc,
    TileOpCode.MUL: VecOpType.VMUL.desc,
    TileOpCode.DIV: VecOpType.VDIV.desc,
    TileOpCode.MAX: VecOpType.VMAX.desc,
    TileOpCode.MIN: VecOpType.VMIN.desc,
    TileOpCode.ADDS: VecOpType.VADDS.desc,
    TileOpCode.SUBS: VecOpType.VSUBS.desc,
    TileOpCode.MULS: VecOpType.VMULS.desc,
    TileOpCode.DIVS: VecOpType.VDIVS.desc,
    TileOpCode.MAXS: VecOpType.VMAXS.desc,
    TileOpCode.MINS: VecOpType.VMINS.desc,
    TileOpCode.ABS: VecOpType.VABS.desc,
    TileOpCode.EXP: VecOpType.VEXP.desc,
    TileOpCode.SQRT: VecOpType.VSQRT.desc,
    TileOpCode.RELU: VecOpType.RELU.desc,
    TileOpCode.LOG: VecOpType.LOG.desc,
    TileOpCode.BROADCAST: VecOpType.VBRCB.desc,
    TileOpCode.SELECT: VecOpType.VSEL.desc,
    TileOpCode.NOT_EQUAL: VecOpType.VCMPV_NE.desc,
    TileOpCode.GREATER_EQUAL: VecOpType.VCMPV_GE.desc,
    TileOpCode.TRANSPOSE: VecOpType.VTRANS.desc,
}


def map_tileop_to_vf_insts(
        opcode: TileOpCode,
        src: list[TensorEntity],
        dst: list[TensorEntity],
        mode: str = "NORM",
        config: dict | None = None
) -> list[VFInst]:
    if opcode in _VF_TILEOP_TO_VEC_INST:
        return [VFInst(name=_VF_TILEOP_TO_VEC_INST[opcode], src=src, dst=dst, mode=mode, config=config)]

    if opcode == TileOpCode.CAST:
        src_dtype = src[0].dtype if src else (dst[0].dtype if dst else DType.FP16)
        dst_dtype = dst[0].dtype if dst else src_dtype
        if src_dtype.size == dst_dtype.size:
            return []
        if src_dtype == DType.FP32 and dst_dtype == DType.FP16:
            inst = VecOpType.CONV_F322F16.desc
        elif src_dtype == DType.FP32 and dst_dtype == DType.BF16:
            inst = VecOpType.CONV_F322BF16.desc
        elif src_dtype == DType.FP16 and dst_dtype == DType.FP32:
            inst = VecOpType.CONV_F162F32.desc
        elif src_dtype == DType.BF16 and dst_dtype == DType.FP32:
            inst = VecOpType.CONV_BF162F32.desc
        else:
            inst = VecOpType.CONV_F322F16.desc
        return [VFInst(name=inst, src=src, dst=dst, mode=mode, config=config)]

    return []


def predict_vf_cycles(vf_info: VFInfo) -> VFLatency:
    arc_config = vf_info.context.arc_config
    inst_counts: dict[str, int] = {}
    inst_cycles: dict[str, int] = {}
    total_cycles = 0

    def _dtype_and_elems(inst: VFInst) -> tuple[DType, int]:
        ref = inst.src[0] if inst.src else inst.dst[0]
        return ref.dtype, max(1, int(math.prod(ref.shape)))

    def _lookup_cycle_safe(vec_inst: VecOpType, dtype: DType, cycle_type: CycleType) -> int:
        try:
            return int(arc_config.lookup_vec_cycle(vec_inst, dtype, cycle_type))
        except Exception:
            return int(arc_config.lookup_vec_cycle(VecOpType.VADD, dtype, cycle_type))

    def _count_inst(inst_name: str, cycles: int, mul: int):
        inst_counts[inst_name] = inst_counts.get(inst_name, 0) + mul
        inst_cycles[inst_name] = inst_cycles.get(inst_name, 0) + cycles * mul

    def _simple_inst_cycles(vec_inst: VecOpType, dtype: DType, elems: int) -> int:
        repeat_bytes = arc_config.vec_config.vec_size_single_repeat[dtype]
        repeats = (elems * dtype.size + repeat_bytes - 1) // repeat_bytes
        return _lookup_cycle_safe(vec_inst, dtype, CycleType.COMPUTING_CYCLES) * repeats

    def _inst_cycles(inst: VFInst) -> tuple[int, dict[str, int]]:
        dtype, elems = _dtype_and_elems(inst)
        # VFInst.name should already be vec instruction name.
        try:
            vec_inst = VecOpType.from_str(inst.name)
        except Exception:
            vec_inst = VecOpType.VADD
        cycles = _simple_inst_cycles(vec_inst, dtype, elems)
        return cycles, {vec_inst.desc: cycles}

    def _walk(nodes: list[VFLoop | VFInst | MemBar], loop_mul: int = 1):
        nonlocal total_cycles
        for node in nodes:
            if isinstance(node, VFLoop):
                _walk(node.body, loop_mul * max(1, int(node.count)))
            elif isinstance(node, VFInst):
                cycles, breakdown = _inst_cycles(node)
                cycles *= loop_mul
                total_cycles += cycles
                for inst_name, sub_cycles in breakdown.items():
                    _count_inst(inst_name, sub_cycles, loop_mul)
            elif isinstance(node, MemBar):
                # Use a small fixed penalty in the first version.
                total_cycles += 4 * loop_mul

    _walk(vf_info.loops)

    # First version fusion gain: up to 10%, scaled by unroll and inst count.
    total_inst = sum(inst_counts.values())
    if total_inst > 1:
        gain_ratio = min(0.10, 0.02 * max(1, vf_info.unroll))
        total_cycles = int(total_cycles * (1.0 - gain_ratio))

    if vf_info.has_barrier and total_inst > 0:
        total_cycles += total_inst

    return VFLatency(cycles=max(0, int(total_cycles)), inst_counts=inst_counts, inst_cycles=inst_cycles)


def predict_vf_latency(vf_info: VFInfo) -> TileOpLatency:
    """Predict VF latency and convert to TileOpLatency for tile-op dispatcher."""
    if not vf_info.loops:
        return TileOpLatency(latency=0.0, unit_latency={}, cycles=0)

    latency = predict_vf_cycles(vf_info)
    cost = latency.cycles / vf_info.context.arc_config.clock_freq
    if latency.cycles <= 0:
        return TileOpLatency(latency=0.0, unit_latency={}, cycles=0)
    return TileOpLatency(latency=cost, unit_latency={CoreUnit.VEC: cost}, cycles=latency.cycles)


def build_vf_info_from_entity(vf: VFEntity, context: 'TileOpContext') -> VFInfo:
    def _range_count(range_var: VarEntity) -> int:
        value = range_var.value
        if not isinstance(value, RangeEntity):
            raise ValueError("VF for-range must be evaluated to RangeEntity before vf costmodel.")
        start, end, step = value.start, value.end, value.step
        if not all(isinstance(x, int) for x in (start, end, step)):
            raise ValueError("VF for-range start/end/step must be int.")
        if step == 0:
            raise ValueError("VF for-range step cannot be 0.")
        return len(range(start, end, step))

    def _to_vf_nodes(nodes: list[LogisticEntity]) -> list[VFLoop | VFInst | MemBar]:
        out: list[VFLoop | VFInst | MemBar] = []
        for node in nodes:
            if isinstance(node, OpEntity):
                src = [x for x in node.inputs if isinstance(x, TensorEntity)]
                dst = [x for x in node.outputs if isinstance(x, TensorEntity)]
                out.extend(map_tileop_to_vf_insts(node.op_code, src=src, dst=dst, config=node.config))
                continue
            if isinstance(node, ForEntity):
                out.append(VFLoop(count=_range_count(node.range), body=_to_vf_nodes(node.body)))
                continue
            else:
                raise ValueError(f"Convert to VF nodes failed. Unsupported entity type: {type(node)}")
        return out

    cfg = vf.config or {}
    return VFInfo(
        context=context,
        loops=_to_vf_nodes(vf.body),
        has_barrier=cfg.get("has_barrier", context.barrier),
        unroll=max(1, int(cfg.get("unroll", 1))),
    )
