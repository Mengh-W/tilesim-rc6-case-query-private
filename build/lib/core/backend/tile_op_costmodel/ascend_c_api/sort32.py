# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from ._state import memory_operand
from core.backend.tile_op_costmodel.ascend_c_api._common import resolve_symbolic_int
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.SORT32, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_sort32(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_sort32` 的职责。"""
    operands = tile_op.i_operand
    if not operands or not tile_op.o_operand:
        raise ValueError("Sort32 requires (src0, src1) inputs and one dst output")
    dtype = operands[0].data_type_str
    if not isinstance(dtype, DType) or dtype not in {DType.FP16, DType.FP32}:
        raise NotImplementedError("Sort32 supports half / float only")

    repeat = tile_op.attrs.get("repeat_time")
    if repeat is None:
        raise ValueError("Sort32 requires attrs['repeat_time'] (logitsNum / 32 in the caller)")
    repeat = resolve_symbolic_int(repeat, tile_op.attrs, "Sort32 repeat_time", lo=0, hi=255)

    is_a5 = tile_op.context.arc_config.arch_family is ArchFamily.A5
    cce_list = [
        CceInst(
            VInst.VBS32 if is_a5 else VInst.VBITSORT,
            dtype=dtype,
            repeat=repeat,
            args={
                "cce_args": [repeat << 56] if is_a5 else [repeat],
                "source_op": "vbs" if is_a5 else "vbitsort",
            },
        )
    ]
    if is_a5:
        if len(operands) != 2:
            raise ValueError("A5 Sort32 requires value and index inputs")
        cce_list[0].args["execution_domain"] = "outside_vf"
        cce_list[0].args["operands"] = {
            "dst": memory_operand(tile_op.o_operand[0]),
            "src0": memory_operand(operands[0]), "src1": memory_operand(operands[1])}
    return evaluate_cce_latency(tile_op, cce_list)


__all__ = ["ascend_c_api_sort32"]
