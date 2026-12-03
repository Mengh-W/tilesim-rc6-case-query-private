# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""TileOp costmodel 的统一注册与分发。"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, replace
from typing import Callable, Iterable

from core.arch import ArchFamily, ArchName
from core.backend.tile_op_costmodel.entity import (
    TileOpDispatchMetadata,
    TileOpEntity,
    TileOpLatency,
    TileOpModelKey,
    TileOpModelSelection,
    TileOpModelStatus,
    TileOpModelType,
    TileOpRequest,
    normalize_op_name,
)
from core.common.tile_op_enum import TileOpCode, TileOpType


TileOpHandler = Callable[[TileOpRequest], TileOpLatency]
_ANY_ARCH = "*"


@dataclass(frozen=True)
class TileOpRegistryItem:
    key: TileOpModelKey
    handler: TileOpHandler
    status: TileOpModelStatus = TileOpModelStatus.REAL
    status_reason: str | None = None


class TileOpRegistry:
    """保存 TileOp handler，并统一处理架构、套件和版本选择。"""

    def __init__(self):
        self._items: dict[TileOpModelKey, TileOpRegistryItem] = {}
        self._max_version: dict[tuple[str, str, TileOpModelType], int] = {}

    def register(self, item: TileOpRegistryItem) -> None:
        if item.key in self._items:
            raise ValueError(f"duplicate TileOp model registration: {item.key}")
        self._items[item.key] = item
        version_key = (item.key.op_name, item.key.arch_name, item.key.model_type)
        self._max_version[version_key] = max(item.key.version, self._max_version.get(version_key, item.key.version))

    def items(self) -> tuple[TileOpRegistryItem, ...]:
        return tuple(sorted(
            self._items.values(),
            key=lambda item: (item.key.op_name, item.key.arch_name, item.key.model_type.value, item.key.version),
        ))

    def get_max_version(
        self,
        op_name: str | TileOpCode,
        model_type_or_arch: TileOpModelType | TileOpType | ArchName | ArchFamily | str,
        public_model_type: TileOpModelType | TileOpType | str | None = None,
        arch: ArchName | ArchFamily | str | None = None,
    ) -> int:
        if public_model_type is not None:
            arch = model_type_or_arch
            model_type = public_model_type
        else:
            model_type = model_type_or_arch
        normalized_op = normalize_op_name(op_name)
        normalized_model = TileOpModelType.from_value(model_type)
        for arch_key in _arch_lookup_keys(arch):
            version = self._max_version.get((normalized_op, arch_key, normalized_model))
            if version is not None:
                return version
        raise KeyError(f"no TileOp model registered for {(normalized_op, arch, normalized_model)}")

    def get(
        self,
        op_name: str | TileOpCode,
        model_type_or_arch: TileOpModelType | TileOpType | ArchName | ArchFamily | str,
        version_or_model_type: int | TileOpModelType | TileOpType | str | None = None,
        version: int | None = None,
        arch: ArchName | ArchFamily | str | None = None,
    ) -> TileOpRegistryItem:
        if version_or_model_type is not None and not isinstance(version_or_model_type, int):
            arch = model_type_or_arch
            model_type = version_or_model_type
        else:
            model_type = model_type_or_arch
            version = version_or_model_type
        normalized_op = normalize_op_name(op_name)
        normalized_model = TileOpModelType.from_value(model_type)
        for arch_key in _arch_lookup_keys(arch):
            resolved_version = version
            if resolved_version is None:
                resolved_version = self._max_version.get((normalized_op, arch_key, normalized_model))
            if resolved_version is None:
                continue
            item = self._items.get(TileOpModelKey(normalized_op, arch_key, normalized_model, resolved_version))
            if item is not None:
                return item
        raise KeyError(
            f"no TileOp model registered for op={normalized_op!r}, arch={arch!r}, "
            f"suite={normalized_model.value!r}, version={version!r}"
        )

    def has(
        self,
        op_name: str | TileOpCode,
        arch: ArchName | ArchFamily | str,
        model_type: TileOpModelType | TileOpType | str,
        version: int | None = None,
    ) -> bool:
        try:
            self.get(op_name, model_type, version, arch=arch)
        except KeyError:
            return False
        return True

    def resolve_with_selection(
        self,
        request: TileOpRequest,
        selection: TileOpModelSelection,
    ) -> tuple[TileOpRegistryItem, TileOpDispatchMetadata]:
        op_name = request.normalized_op_name()
        primary_name = _suite_name(selection.suite)
        fallback_name = _suite_name(selection.fallback_suite)
        version = None if selection.version == "latest" else selection.version

        try:
            primary = TileOpModelType.from_value(selection.suite)
            item = self.get(op_name, primary, version, arch=request.arch)
        except (KeyError, ValueError) as primary_error:
            if selection.fallback_suite is None:
                raise KeyError(
                    f"No TileOp costmodel for {op_name!r}: suite={primary_name!r} failed with "
                    f"{primary_error}; fallback is disabled"
                ) from primary_error
            try:
                fallback = TileOpModelType.from_value(selection.fallback_suite)
                item = self.get(op_name, fallback, None, arch=request.arch)
            except (KeyError, ValueError) as fallback_error:
                raise KeyError(
                    f"No TileOp costmodel for {op_name!r}: suite={primary_name!r} failed with "
                    f"{primary_error}; fallback_suite={fallback_name!r} failed with {fallback_error}"
                ) from fallback_error
            return item, _dispatch_metadata(
                request, item, requested_suite=primary_name, used_suite=fallback.value,
                fallback=True, reason=str(primary_error),
            )

        return item, _dispatch_metadata(
            request, item, requested_suite=primary_name, used_suite=primary.value,
        )


GLOBAL_TILEOP_REGISTRY = TileOpRegistry()
_TILE_OP_REGISTRY = GLOBAL_TILEOP_REGISTRY
_TILE_OP_LATENCY_CACHE: dict[tuple, TileOpLatency] = {}


def tileop_model(
    op: str | TileOpCode | list[str | TileOpCode],
    arch: ArchName | str | list[ArchName | str],
    model_type: TileOpModelType | str = TileOpModelType.PLAIN,
    version: int = 0,
    status: TileOpModelStatus | str = TileOpModelStatus.REAL,
    status_reason: str | None = None,
    registry: TileOpRegistry = GLOBAL_TILEOP_REGISTRY,
):
    """注册直接接收 :class:`TileOpRequest` 的模型。"""

    def decorator(func: TileOpHandler):
        if not callable(func):
            raise TypeError("tileop_model expects a callable")
        normalized_model = TileOpModelType.from_value(model_type)
        normalized_status = TileOpModelStatus.from_value(status)
        for single_op in _as_iter(op):
            for single_arch in _as_iter(arch):
                registry.register(TileOpRegistryItem(
                    key=TileOpModelKey(
                        normalize_op_name(single_op),
                        ArchName.from_value(single_arch).value,
                        normalized_model,
                        version,
                    ),
                    handler=func,
                    status=normalized_status,
                    status_reason=status_reason,
                ))
        return func

    return decorator


def tile_op_handler(
    opcode: TileOpCode | list[TileOpCode],
    op_type: TileOpType | list[TileOpType] = TileOpType.PLAIN,
    version: int = 0,
    arch: ArchFamily | list[ArchFamily] | None = None,
):
    """注册现有的 ``TileOpEntity -> TileOpLatency`` 后端 handler。"""

    def decorator(func):
        _validate_backend_handler(func, opcode, op_type, arch, version)
        for single_type in _as_iter(op_type):
            model_type = TileOpModelType.from_backend_type(single_type)
            suites = (model_type, TileOpModelType.DEFAULT) if model_type is TileOpModelType.PLAIN else (model_type,)
            for single_code in _as_iter(opcode):
                status, reason = _builtin_model_status(single_code, single_type)
                for single_arch in _as_iter(arch):
                    arch_key = _registry_arch_key(single_arch)
                    for suite in suites:
                        def request_handler(request: TileOpRequest, handler=func) -> TileOpLatency:
                            return handler(request.tile_op)

                        GLOBAL_TILEOP_REGISTRY.register(TileOpRegistryItem(
                            key=TileOpModelKey(normalize_op_name(single_code), arch_key, suite, version),
                            handler=request_handler,
                            status=status,
                            status_reason=reason,
                        ))
        return func

    return decorator


def reset_tile_op_cache() -> None:
    _TILE_OP_LATENCY_CACHE.clear()


def tile_op_dispatch(
    tile_op: TileOpEntity,
    op_type: TileOpType,
    version: int | None = None,
) -> TileOpLatency:
    return _tile_op_dispatch(tile_op, op_type, version, evaluate_cce=True)


def tile_op_dispatch_cce(
    tile_op: TileOpEntity,
    op_type: TileOpType,
    version: int | None = None,
) -> TileOpLatency:
    return _tile_op_dispatch(tile_op, op_type, version, evaluate_cce=False)


def _tile_op_dispatch(
    tile_op: TileOpEntity,
    op_type: TileOpType,
    version: int | None,
    evaluate_cce: bool,
) -> TileOpLatency:
    request_arch, registry_arch = _tile_op_arch(tile_op)
    # Ascend C lowering embeds allocation identities in CCE/VF operands.
    # Shape-only reuse would return another call's buffers and aliasing.
    storage_key = ()
    if op_type in (TileOpType.ASCEND_C_API, TileOpType.TRITON):
        storage_key = (tile_op.magic, tuple(
            (operand.magic, operand.raw_magic)
            for operand in (*tile_op.i_operand, *tile_op.o_operand)
        ))
    cache_key = (hash(tile_op), op_type, registry_arch, version, evaluate_cce, storage_key)
    cached = _TILE_OP_LATENCY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if tile_op.context is not None and getattr(tile_op.context, "evaluate_cce", True) != evaluate_cce:
        tile_op = replace(tile_op, context=replace(tile_op.context, evaluate_cce=evaluate_cce))
    request = TileOpRequest(tile_op=tile_op, arch=request_arch, model_type=op_type, version=version)
    item = GLOBAL_TILEOP_REGISTRY.get(tile_op.opcode, op_type, version, arch=registry_arch)
    latency = item.handler(request)
    _TILE_OP_LATENCY_CACHE[cache_key] = latency
    return latency


def _dispatch_metadata(
    request: TileOpRequest,
    item: TileOpRegistryItem,
    *,
    requested_suite: str,
    used_suite: str,
    fallback: bool = False,
    reason: str | None = None,
) -> TileOpDispatchMetadata:
    return TileOpDispatchMetadata(
        tileop=request.normalized_op_name(),
        requested_suite=requested_suite,
        used_suite=used_suite,
        arch=request.normalized_arch_name(),
        version=item.key.version,
        status=item.status,
        status_reason=item.status_reason,
        fallback=fallback,
        reason=reason,
    )


def _tile_op_arch(tile_op: TileOpEntity) -> tuple[ArchName, ArchName | ArchFamily]:
    if tile_op.context is None or tile_op.context.arc_config is None:
        return ArchName.N910B1, ArchName.N910B1
    config = tile_op.context.arc_config
    try:
        arch_name = ArchName.from_value(config.spec_name)
    except ValueError:
        family = ArchFamily.from_value(getattr(config, "arch_family", ArchFamily.A2_A3))
        representative = ArchName.N950PR_9599 if family is ArchFamily.A5 else ArchName.N910B1
        return representative, family
    return arch_name, arch_name


def _arch_lookup_keys(arch: ArchName | ArchFamily | str | None) -> tuple[str, ...]:
    if arch is None:
        return (_ANY_ARCH,)
    if isinstance(arch, ArchFamily):
        return (_family_key(arch), _ANY_ARCH)
    try:
        arch_name = ArchName.from_value(arch)
    except (TypeError, ValueError):
        family = ArchFamily.from_value(arch)
        return (_family_key(family), _ANY_ARCH)
    return (arch_name.value, _family_key(_arch_family(arch_name)), _ANY_ARCH)


def _registry_arch_key(arch: ArchFamily | None) -> str:
    if arch is None:
        return _ANY_ARCH
    if not isinstance(arch, ArchFamily):
        raise TypeError(f"arch must be ArchFamily or None, got {type(arch).__name__}")
    return _family_key(arch)


def _family_key(family: ArchFamily) -> str:
    return f"family:{family.value}"


def _arch_family(arch: ArchName) -> ArchFamily:
    a5_arches = {ArchName.N950PR_9599, ArchName.N950PR_9579, ArchName.N950DT_9582}
    return ArchFamily.A5 if arch in a5_arches else ArchFamily.A2_A3


def _as_iter(value) -> Iterable:
    if value is None:
        return (None,)
    if isinstance(value, (list, tuple, set, frozenset)):
        return value
    return (value,)


def _suite_name(suite) -> str:
    return suite.value if hasattr(suite, "value") else str(suite)


def _validate_backend_handler(func, opcode, op_type, arch, version) -> None:
    if not callable(func):
        raise TypeError("tile_op_handler decorator expects a callable")
    signature = inspect.signature(func)
    params = list(signature.parameters.values())
    if len(params) != 1:
        raise TypeError(f"Op '{(opcode, op_type, arch, version)}' must have exactly 1 input parameter")
    annotation = params[0].annotation
    if annotation is inspect.Parameter.empty or not issubclass(annotation, TileOpEntity):
        raise TypeError(f"Input type of op '{opcode}' must inherit from TileOpEntity")
    output = signature.return_annotation
    if output is inspect.Signature.empty or not issubclass(output, TileOpLatency):
        raise TypeError(f"Return type of op '{opcode}' must inherit from TileOpLatency")


def _builtin_model_status(opcode: TileOpCode, op_type: TileOpType) -> tuple[TileOpModelStatus, str]:
    if op_type is TileOpType.TRITON:
        if opcode is TileOpCode.COPY:
            return TileOpModelStatus.REAL, "delegates transfers to the existing bandwidth model"
        return TileOpModelStatus.APPROXIMATION, "measured isolated Triton TileOp; subsequent VF fusion is not modeled"
    if op_type is TileOpType.ASCEND_C_API:
        return _ascend_c_api_model_status(opcode)
    if opcode in {
        TileOpCode.ALLOC, TileOpCode.VIEW, TileOpCode.BARRIER, TileOpCode.NULL_OP,
        TileOpCode.SET_FLAG, TileOpCode.WAIT_FLAG,
    }:
        return TileOpModelStatus.METADATA, "zero-time modeling construct; no runtime cost is currently modeled"
    if opcode is TileOpCode.ASSEMBLE:
        return TileOpModelStatus.PLACEHOLDER, "zero-latency graph assembly placeholder"
    if opcode in {
        TileOpCode.CAST, TileOpCode.FLOOR_DIVIDE, TileOpCode.TOPK, TileOpCode.ROUND,
        TileOpCode.SCALAR_AIC, TileOpCode.SCALAR_AIV,
        TileOpCode.DEINTERLEAVE, TileOpCode.REDUCE_MAX_WITH_INDEX,
    }:
        return TileOpModelStatus.APPROXIMATION, "implemented as a simplified migration costmodel"
    return TileOpModelStatus.REAL, "registered bundled TileOp costmodel"


def _ascend_c_api_model_status(opcode: TileOpCode) -> tuple[TileOpModelStatus, str]:
    if opcode is TileOpCode.LAYER_NORM:
        return TileOpModelStatus.PLACEHOLDER, "LayerNorm helper bodies are still incomplete"
    if opcode is TileOpCode.NORMALIZE:
        return TileOpModelStatus.PLACEHOLDER, "Normalize helper bodies are still incomplete"
    if opcode in {TileOpCode.BLOCK_REDUCE_MIN, TileOpCode.WHOLE_REDUCE_MIN}:
        return TileOpModelStatus.APPROXIMATION, "VCMIN timing temporarily reuses the available VCGMIN profile"
    if opcode in {
        TileOpCode.MATMUL_WAIT_ITERATE_ALL, TileOpCode.LOAD_DATA, TileOpCode.SET_FMATRIX,
        TileOpCode.SET_HF32, TileOpCode.MATMUL_ITERATE, TileOpCode.MATMUL_ITERATE_ALL,
        TileOpCode.MATMUL_GET_TENSOR_C, TileOpCode.FLOOR_DIVIDE, TileOpCode.CAST,
        TileOpCode.LEAKY_RELU, TileOpCode.DATA_COPY_UB2UB, TileOpCode.REDUCE_SUM,
        TileOpCode.REDUCE_MAX, TileOpCode.REDUCE_MIN, TileOpCode.SET_FLAG, TileOpCode.WAIT_FLAG,
    }:
        return TileOpModelStatus.APPROXIMATION, "source-shaped implementation with a documented timing approximation"
    if opcode in {
        TileOpCode.SET_L2_CACHE_HINT, TileOpCode.MATMUL_SET_TENSOR_A, TileOpCode.MATMUL_SET_TENSOR_B,
        TileOpCode.MATMUL_SET_BIAS, TileOpCode.MATMUL_SET_ORG_SHAPE, TileOpCode.MATMUL_SET_SINGLE_SHAPE,
        TileOpCode.MATMUL_END,
    }:
        return TileOpModelStatus.METADATA, "state/lifecycle API with no standalone compute cost"
    return TileOpModelStatus.REAL, "registered Ascend C API-backed TileOp costmodel"


__all__ = [
    "GLOBAL_TILEOP_REGISTRY",
    "TileOpHandler",
    "TileOpRegistry",
    "TileOpRegistryItem",
    "reset_tile_op_cache",
    "tile_op_dispatch",
    "tile_op_dispatch_cce",
    "tile_op_handler",
    "tileop_model",
]
