"""Explicit A5 placeholder for Ascend C Sum(SumParams).

The TileOp is intentionally not assigned a guessed duration. The source
semantics and callsite remain visible in MIR/diagnostics until a verified
A5 SumParams lowering is added.
"""
from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType


@tile_op_handler(TileOpCode.SUM, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A5])
def ascend_c_api_sum(tile_op: TileOpEntity) -> TileOpLatency:
    raise NotImplementedError("sum: unresolved or unpriced A5 workload; structural DSL only")


__all__ = ["ascend_c_api_sum"]
