# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from copy import deepcopy

from core.backend.tile_op_costmodel.entity import CceInst, TileEntity, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce
from core.common.tile_op_enum import TileOpCode, TileOpType


def lower_api_child(
    parent: TileOpEntity,
    opcode: TileOpCode,
    *,
    inputs: list[TileEntity],
    outputs: list[TileEntity],
    attrs: dict,
    version: int | None = None,
) -> list[CceInst]:
    """下沉api child相关内容。"""
    child = TileOpEntity(
        magic=f"{parent.magic}:{opcode.value}",
        opcode=opcode,
        i_operand=inputs,
        o_operand=outputs,
        context=parent.context,
        attrs=attrs,
    )
    # Parent lowerings append to this list and annotate instruction arguments.
    # Keep those edits out of the dispatch cache and other child invocations,
    # including separate transfers with identical geometry but different offsets.
    instructions = deepcopy(
        tile_op_dispatch_cce(child, TileOpType.ASCEND_C_API, version=version).cce_list
    )
    if instructions:
        instructions[0].source_api_call_start = True
    return instructions


__all__ = ["lower_api_child"]
