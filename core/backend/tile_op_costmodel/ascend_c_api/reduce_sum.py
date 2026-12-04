# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供 reduce_sum 相关实现。"""
from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._reduce_api import lower_reduce
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import lower_tensor_reduce
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.REDUCE_SUM, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_reduce_sum(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_reduce_sum` 的职责。"""
    arch = getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3)
    if arch is ArchFamily.A5 and "overload" in tile_op.attrs:
        if tile_op.attrs.get("overload") == "count":
            count = tile_op.attrs.get("count")
            if count is not None and not isinstance(count, int):
                raise NotImplementedError("reduce_sum: unresolved or unpriced A5 workload; structural DSL only")
        return lower_tensor_reduce(
            tile_op,
            api_name="ReduceSum",
            terminal=VInst.VCADD,
        )
    return lower_reduce(tile_op, VInst.VCADD)


__all__ = ["ascend_c_api_reduce_sum"]
