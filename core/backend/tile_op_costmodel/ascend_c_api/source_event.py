"""Source-derived A5 StageDAG annotation; not a priced operation."""
from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType


@tile_op_handler(
    TileOpCode.SOURCE_EVENT,
    TileOpType.ASCEND_C_API,
    version=1,
    arch=[ArchFamily.A5],
)
def ascend_c_api_source_event(tile_op: TileOpEntity) -> TileOpLatency:
    raise NotImplementedError("Source event is a structural annotation, not a priced TileOp")


__all__ = ["ascend_c_api_source_event"]
