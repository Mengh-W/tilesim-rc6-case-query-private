# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from ._packed_sort import lower_packed_sort
from core.backend.tile_op_costmodel.ascend_c_api._common import resolve_symbolic_int
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst

_VALID_BITS = {0b0011, 0b0111, 0b1111}


@tile_op_handler(TileOpCode.MRGSORT, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_mrg_sort(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_mrg_sort` 的职责。"""
    if tile_op.attrs.get("packed_pairs"):
        return lower_packed_sort(tile_op)
    operands = tile_op.i_operand
    if not operands or not tile_op.o_operand:
        raise ValueError("MrgSort requires at least one src queue and one dst output")
    dtype = operands[0].data_type_str
    if not isinstance(dtype, DType) or dtype not in {DType.FP16, DType.FP32}:
        raise NotImplementedError("MrgSort supports half / float only")

    attrs = tile_op.attrs
    element_lengths = attrs.get("element_lengths")
    if not isinstance(element_lengths, (list, tuple)) or len(element_lengths) != 4:
        raise ValueError("MrgSort requires attrs['element_lengths'] as a 4-item sequence")
    length_limit = (
        65535 if tile_op.context.arc_config.arch_family is ArchFamily.A5 else 4095
    )
    for length in element_lengths:
        if (
            not isinstance(length, int)
            or isinstance(length, bool)
            or not 0 <= length <= length_limit
        ):
            raise ValueError(
                f"MrgSort element_lengths entries must be ints in [0, {length_limit}]"
            )

    valid_bit = attrs.get("valid_bit", 0b1111)
    if valid_bit is None:
        valid_bit = 0b1111
    if not isinstance(valid_bit, int) or isinstance(valid_bit, bool) or valid_bit not in _VALID_BITS:
        raise ValueError("MrgSort valid_bit must be one of 0b0011 / 0b0111 / 0b1111")

    repeat = attrs.get("repeat_time")
    if repeat is None:
        raise ValueError("MrgSort requires attrs['repeat_time']")
    repeat = resolve_symbolic_int(repeat, attrs, "MrgSort repeat_time", lo=0, hi=255)

    exhausted = attrs.get("if_exhausted_suspension", False)
    if not isinstance(exhausted, bool):
        raise TypeError("MrgSort if_exhausted_suspension must be bool")

    # Vmrgsort4Cal packs the params exactly like the source: config carries
    # repeat/validBit/suspension bits; src1 packs the four queue lengths.
    config = (repeat & 0xFF) | ((valid_bit & 0xF) << 8) | ((1 if exhausted else 0) << 12)
    packed_lengths = 0
    for index, length in enumerate(element_lengths):
        packed_lengths |= (length & 0xFFFF) << (16 * index)

    cce_list = [
        CceInst(
            VInst.VMS4V2 if tile_op.context.arc_config.arch_family is ArchFamily.A5 else VInst.VMRGSORT4,
            dtype=dtype,
            repeat=repeat,
            args={"cce_args": [packed_lengths, config],
                  "valid_bit": valid_bit, "element_lengths": list(element_lengths),
                  "if_exhausted_suspension": exhausted,
                  **({"execution_domain": "outside_vf",
                      "src_addresses": [x.start_addr for x in operands],
                      "dst_address": tile_op.o_operand[0].start_addr}
                     if tile_op.context.arc_config.arch_family is ArchFamily.A5 else {})},
        )
    ]
    return evaluate_cce_latency(tile_op, cce_list)


__all__ = ["ascend_c_api_mrg_sort"]
