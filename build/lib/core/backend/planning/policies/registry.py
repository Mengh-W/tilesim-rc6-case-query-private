"""管理 scheduling policy 的注册和按配置构造。"""
from typing import Protocol

from core.backend.planning.subtask_graph import SubTask


class SchedulingPolicy(Protocol):
    """约束从 ready subtask 中选择下一个任务的策略。"""
    def choose(self, ready: list[SubTask]) -> SubTask:
        """处理 `choose` 的职责。"""
        ...


POLICY_REGISTRY: dict[str, type] = {}


def register_policy(name: str):
    """注册一个可由名称构造的 scheduling policy。"""
    def decorator(cls):
        """将策略类型写入 policy 注册表。"""
        POLICY_REGISTRY[name] = cls
        return cls
    return decorator


def build_policy(config: dict) -> SchedulingPolicy:
    """按名称和参数构造 scheduling policy。"""
    name = config.get("name")
    try:
        policy_type = POLICY_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"unknown scheduling policy: {name}") from exc
    return policy_type(**dict(config.get("params") or {}))
