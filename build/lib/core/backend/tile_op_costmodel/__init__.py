"""TileOp costmodel 的实体、注册、实现和公开调用入口。"""

from .entity import (
    CceInst,
    TileEntity,
    TileOpCode,
    TileOpContext,
    TileOpDispatchMetadata,
    TileOpDispatchResult,
    TileOpEntity,
    TileOpLatency,
    TileOpModelKey,
    TileOpModelSelection,
    TileOpModelStatus,
    TileOpModelType,
    TileOpRequest,
    TileOpType,
    normalize_op_name,
    tile_op_code_from_name,
)
from .tile_op_registry import (
    GLOBAL_TILEOP_REGISTRY,
    TileOpRegistry,
    reset_tile_op_cache,
    tile_op_dispatch,
    tile_op_dispatch_cce,
    tile_op_handler,
    tileop_model,
)

from .ascend_c_api import predict_cce_cycles
# 导入实现模块以完成 handler 注册；顺序沿用现有 costmodel 依赖关系。
from . import plain_ops, ascend_c_api, triton
from .dispatcher import (
    dispatch_tileop,
    dispatch_tileop_with_selection,
    predict_tileop,
    predict_tileop_with_selection,
)

__all__ = [
    "CceInst",
    "GLOBAL_TILEOP_REGISTRY",
    "TileEntity",
    "TileOpCode",
    "TileOpContext",
    "TileOpDispatchMetadata",
    "TileOpDispatchResult",
    "TileOpEntity",
    "TileOpLatency",
    "TileOpModelKey",
    "TileOpModelSelection",
    "TileOpModelStatus",
    "TileOpModelType",
    "TileOpRegistry",
    "TileOpRequest",
    "TileOpType",
    "ascend_c_api",
    "dispatch_tileop",
    "dispatch_tileop_with_selection",
    "normalize_op_name",
    "plain_ops",
    "predict_cce_cycles",
    "predict_tileop",
    "predict_tileop_with_selection",
    "reset_tile_op_cache",
    "tile_op_code_from_name",
    "tile_op_dispatch",
    "tile_op_dispatch_cce",
    "tile_op_handler",
    "tileop_model",
]
