"""管理 core mapping 策略的注册和按配置构造。"""

from typing import Type

from core.backend.planning.core_mapping import CoreMappingFn


MAPPING_REGISTRY: dict[str, Type] = {}


def register_mapping(name: str):
    """注册一个可由名称构造的 core mapping 策略。"""

    def decorator(mapping_type):
        """将策略类型写入 mapping 注册表。"""
        MAPPING_REGISTRY[name] = mapping_type
        return mapping_type

    return decorator


def build_mapping(config: dict) -> CoreMappingFn:
    """按名称和参数构造 core mapping 策略。"""
    name = config.get("name")
    try:
        mapping_type = MAPPING_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"unknown mapping strategy: {name}") from exc
    return mapping_type(**dict(config.get("params") or {}))
