"""Explicit A5 placeholder for the CumSum<T, Config> Ascend C API overload."""
from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType


@tile_op_handler(
    TileOpCode.CUMSUM_ASCEND_C,
    TileOpType.ASCEND_C_API,
    version=1,
    arch=[ArchFamily.A5],
)
def ascend_c_api_cumsum(tile_op: TileOpEntity) -> TileOpLatency:
    raise NotImplementedError("cumsum_ascend_c: unresolved or unpriced A5 workload; structural DSL only")


__all__ = ["ascend_c_api_cumsum"]
