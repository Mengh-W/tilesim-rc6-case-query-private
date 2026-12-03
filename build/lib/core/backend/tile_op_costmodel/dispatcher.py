# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""面向调用方的 TileOp costmodel 接口。"""

from __future__ import annotations

from dataclasses import replace

from core.arch import ArchName
from core.backend.tile_op_costmodel.entity import (
    TileOpDispatchResult,
    TileOpEntity,
    TileOpLatency,
    TileOpModelSelection,
    TileOpModelStatus,
    TileOpModelType,
    TileOpRequest,
    TileOpType,
)
from core.backend.tile_op_costmodel.tile_op_registry import GLOBAL_TILEOP_REGISTRY, TileOpRegistry


def dispatch_tileop(
    request: TileOpRequest,
    registry: TileOpRegistry = GLOBAL_TILEOP_REGISTRY,
) -> TileOpLatency:
    """按请求中的明确 suite/version 调用模型。"""

    item = registry.get(
        request.normalized_op_name(),
        request.normalized_model_type(),
        request.version,
        arch=request.arch,
    )
    return item.handler(request)


def dispatch_tileop_with_selection(
    request: TileOpRequest,
    selection: TileOpModelSelection,
    registry: TileOpRegistry = GLOBAL_TILEOP_REGISTRY,
) -> TileOpDispatchResult:
    """解析主套件和回退套件，并返回实际选中的模型信息。"""

    item, metadata = registry.resolve_with_selection(request, selection)
    resolved_request = TileOpRequest(
        tile_op=request.tile_op,
        arch=request.arch,
        model_type=item.key.model_type,
        version=item.key.version,
        op_name=request.op_name,
        attrs=request.attrs,
    )
    latency = item.handler(resolved_request)
    if (TileOpModelStatus.from_value(metadata.status) is TileOpModelStatus.REAL
            and latency.metadata.get("status") == TileOpModelStatus.APPROXIMATION.value):
        metadata = replace(metadata, status=TileOpModelStatus.APPROXIMATION,
                           status_reason=latency.metadata.get("status_reason"))
    return TileOpDispatchResult(latency=latency, metadata=metadata)


def predict_tileop(
    request: TileOpRequest | None = None,
    *,
    tile_op: TileOpEntity | None = None,
    op_name: str | None = None,
    arch: ArchName | None = None,
    model_type: TileOpModelType | TileOpType | str = TileOpModelType.PLAIN,
    version: int | None = None,
    attrs: dict | None = None,
) -> TileOpLatency:
    """直接预测一个 TileOp 的时延。"""

    request = request or _build_request(tile_op, op_name, arch, model_type, version, attrs)
    return dispatch_tileop(request)


def predict_tileop_with_selection(
    request: TileOpRequest | None = None,
    *,
    tile_op: TileOpEntity | None = None,
    op_name: str | None = None,
    arch: ArchName | None = None,
    selection: TileOpModelSelection | None = None,
    attrs: dict | None = None,
) -> TileOpDispatchResult:
    """按 suite/fallback 选择模型并预测时延。"""

    request = request or _build_request(
        tile_op,
        op_name,
        arch,
        TileOpModelType.PLAIN,
        None,
        attrs,
    )
    return dispatch_tileop_with_selection(request, selection or TileOpModelSelection())


def _build_request(
    tile_op: TileOpEntity | None,
    op_name: str | None,
    arch: ArchName | None,
    model_type: TileOpModelType | TileOpType | str,
    version: int | None,
    attrs: dict | None,
) -> TileOpRequest:
    if tile_op is None:
        raise ValueError("tile_op is required when request is not provided")
    if arch is None:
        if tile_op.context is None or tile_op.context.arc_config is None:
            raise ValueError("arch is required when tile_op.context.arc_config is missing")
        arch = ArchName.from_value(tile_op.context.arc_config.spec_name)
    return TileOpRequest(
        tile_op=tile_op,
        arch=arch,
        model_type=model_type,
        version=version,
        op_name=op_name,
        attrs=attrs or {},
    )


__all__ = [
    "dispatch_tileop",
    "dispatch_tileop_with_selection",
    "predict_tileop",
    "predict_tileop_with_selection",
]
