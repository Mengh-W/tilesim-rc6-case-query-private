"""A5 count overloads for the generic bitwise_and/or/not registry entries.

Source: CANN 9.1 dav_3510 BinaryContinuousImplTemplate and
VecUnaryLevel2VFImpl. A2/A3 retain their existing vector_steps handlers.
"""
from math import prod

from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfLoopEntity
from ._common import element_count, require_dtype
from .reg_api import (
    evaluate_structured_segment, lower_reg_load_align, lower_reg_store_align,
    lower_reg_update_mask, mask_value, reg_value, require_count_overload,
    require_matching_ub_operands, scalar_value, tensor_value,
)
from .reg_api.bitwise_and import lower_reg_and
from .reg_api.bitwise_or import lower_reg_or
from .reg_api.bitwise_not import lower_reg_not
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


def lower_a5_bitwise(tile_op, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    api, lowerer, arity = {
        TileOpCode.BITWISE_AND: ("And", lower_reg_and, 2),
        TileOpCode.BITWISE_OR: ("Or", lower_reg_or, 2),
        TileOpCode.BITWISE_NOT: ("Not", lower_reg_not, 1),
    }[tile_op.opcode]
    require_count_overload(tile_op, api)
    if len(tile_op.i_operand) != arity or len(tile_op.o_operand) != 1:
        raise ValueError(f"A5 {api} requires {arity} UB inputs and one output")
    dtype = require_dtype(tile_op, {DType.INT16, DType.INT32})
    tensors = [*tile_op.i_operand, *tile_op.o_operand]
    require_matching_ub_operands(tensors, dtype, api)
    count = element_count(tile_op)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"A5 {api} count must be a non-negative integer")
    if any(prod(t.shape) < count for t in tensors):
        raise ValueError(f"A5 {api} count exceeds operand storage; broadcasting is not supported")
    lanes = 256 // dtype.size
    repeat = (count + lanes - 1) // lanes
    if repeat > 65535:
        raise NotImplementedError(f"A5 {api} repeat counter exceeds the source uint16 loop")
    loop_name = f"{api}_repeat"
    memories = []
    for i, tensor in enumerate(tensors):
        memory = tensor_value(tensor, dtype, f"ub_{i}", builder=builder)
        memory = builder.update_operand(memory, shape=tuple([lanes]), storage_shape=tuple([prod(tensor.shape)]), offsets=tuple([f'{loop_name} * {lanes}']))
        memories.append(memory)
    sources = [reg_value(dtype, f"src_{i}", builder=builder) for i in range(arity)]
    target, mask = reg_value(dtype, "dst", builder=builder), mask_value(dtype, builder=builder)
    remaining = scalar_value("remaining", value=count, builder=builder)
    body = [lower_reg_update_mask(mask, remaining, dtype)]
    body.extend(lower_reg_load_align(reg, mem) for reg, mem in zip(sources, memories))
    body.append(lowerer(target, *sources, mask, dtype))
    body.append(lower_reg_store_align(memories[-1], target, mask))
    # These instructions operate on b16/b32 bit patterns. Keep INT16/INT32
    # values, but select the actual machine form (no floating-point bitcast).
    for instruction in body[1:]:
        instruction.attrs["form"] = f"b{dtype.size * 8}"
    if tile_op.context.evaluate_cce:
        missing = "PLT and integer VAND timing" if api == "And" else f"PLT and V{api.upper()}"
        raise NotImplementedError(
            f"A5 {api} complete timing requires {missing}; arithmetic profile proxy removed"
        )
    return evaluate_structured_segment(
        tile_op, api_name=api,
        source_impl="BinaryContinuousImplTemplate" if arity == 2 else "VecUnaryLevel2VFImpl",
        terminal=VInst.VAND if api == "And" else VInst.VPLACEHOLDER,
        dtype=dtype, count=count, repeat=repeat, repeat_stride=lanes,
        body=[VfLoopEntity(count=repeat, unroll=1, name=loop_name, body=body)],
        config={"timing_status": "unsupported_complete_api", "calibrated_overload": "count"},
        builder=builder,
    )
