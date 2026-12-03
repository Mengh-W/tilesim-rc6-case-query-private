# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Timing expansion for MoE's packed 32-bit UB proposal queues.

The simulator does not execute comparisons or resolve data-dependent selected
addresses. Inputs conservatively retain the complete pairs/selection buffers.
The expansion accounts for sort instructions, not scalar pointer arithmetic or
SDK workspace copies. It must not be used as an executable kernel lowering.
"""
from math import prod

from core.arch.names import ArchFamily
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.common.vinst import VInst
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from ._common import resolve_symbolic_int
from .cce_costmodel import evaluate_cce_latency


def merge_tree(lengths):
    """Yield (level, source lengths) for a four-way tree; carry singletons free."""
    level = 0
    while len(lengths) > 1:
        following = []
        for start in range(0, len(lengths), 4):
            group = lengths[start:start + 4]
            if len(group) > 1:
                yield level, group
            following.append(sum(group))
        lengths = following
        level += 1


def lower_packed_sort(tile_op: TileOpEntity) -> TileOpLatency:
    if tile_op.context.arc_config.arch_family is not ArchFamily.A5:
        raise NotImplementedError("Packed UB sort timing is implemented only for A5")
    if len(tile_op.i_operand) != 2 or len(tile_op.o_operand) != 1:
        raise ValueError("Packed sort requires two UB inputs and one UB output")
    if any(x.buffer_type is not MemLoc.UB for x in [*tile_op.i_operand, *tile_op.o_operand]):
        raise ValueError("Packed sort operands must be in UB")
    if any(x.data_type_str not in {DType.FP32, DType.INT32}
           for x in [*tile_op.i_operand, *tile_op.o_operand]):
        raise ValueError("Packed sort requires 32-bit key/index buffers")
    attrs = tile_op.attrs
    instructions = []
    if tile_op.opcode is TileOpCode.SORT:
        count = resolve_symbolic_int(attrs['count'], attrs, 'packed sort count', lo=1, hi=65535)
        if count % 32:
            raise ValueError("Packed sort count must include padding to a multiple of 32")
        # MoE also sorts nonnegative group-index bit patterns via Sort<float>.
        if any(prod(x.shape) < count for x in tile_op.i_operand):
            raise ValueError("Packed sort inputs are smaller than padded count")
        if prod(tile_op.o_operand[0].shape) < 2 * count:
            raise ValueError("Packed sort output needs two 32-bit words per pair")
        lengths = [32] * (count // 32)
        for start in range(0, len(lengths), 255):
            instructions.append(CceInst(VInst.VBS32, dtype=DType.FP32,
                repeat=min(255, len(lengths) - start), args={
                    'execution_domain': 'outside_vf', 'first_queue': start}))
    else:
        count = resolve_symbolic_int(attrs['queue_count'], attrs, 'selected queue count', lo=1, hi=65535)
        length = resolve_symbolic_int(attrs['queue_length'], attrs, 'selected queue length', lo=1, hi=65535)
        if prod(tile_op.i_operand[0].shape) < 2 * count * length:
            raise ValueError("Selected queues exceed the source pairs buffer")
        if prod(tile_op.i_operand[1].shape) < count:
            raise ValueError("Selected index buffer is too small")
        if prod(tile_op.o_operand[0].shape) < 2 * count * length:
            raise ValueError("Merged output buffer is too small")
        lengths = [length] * count
    for level, group in merge_tree(lengths):
        if any(length > 65535 for length in group):
            raise ValueError("VMS4V2 source queue length exceeds 65535")
        args = {
            'execution_domain': 'outside_vf', 'merge_level': level,
            'valid_bit': (1 << len(group)) - 1,
            'element_lengths': group + [0] * (4 - len(group)),
            'if_exhausted_suspension': False}
        # Full groups at the same level use the native repeat field, as in
        # DoFullSort. Charging repeat=1 separately would duplicate startup.
        if (instructions and instructions[-1].inst is VInst.VMS4V2
                and instructions[-1].args == args and instructions[-1].repeat < 255):
            instructions[-1].repeat += 1
        else:
            instructions.append(CceInst(VInst.VMS4V2, dtype=DType.FP32, repeat=1, args=args))
    result = evaluate_cce_latency(tile_op, instructions)
    result.metadata.update({
        'execution_domain': 'outside_vf',
        'operand_model': 'packed_queues_with_conservative_UB_dependencies',
        'timing_scope': 'sort_instructions_only',
        'unmodeled_work': ['scalar_address_setup', 'workspace_copies'],
    })
    return result
