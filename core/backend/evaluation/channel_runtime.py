"""提供当前模块的相关实现。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.backend.planning.subtask_graph import SubTask, SubTaskGraph


@dataclass
class RuntimeToken:
    """处理 `RuntimeToken` 的职责。"""
    produced_by: set[str] = field(default_factory=set)
    consumed_by: set[int] = field(default_factory=set)


@dataclass
class ChannelRuntime:
    """处理 `ChannelRuntime` 的职责。"""

    graph: SubTaskGraph
    record_actions: bool = True
    live_tokens: dict[tuple[str, object, int | None], RuntimeToken] = field(default_factory=dict)
    live_counts: dict[tuple[str, int | None], int] = field(default_factory=dict)
    actions: list[dict] = field(default_factory=list)

    def can_run(self, subtask: SubTask) -> bool:
        """处理 `can_run` 的职责。"""
        return not self.block_reasons(subtask)

    def block_reasons(self, subtask: SubTask) -> list[dict[str, Any]]:
        """处理 `block_reasons` 的职责。"""
        reasons: list[dict[str, Any]] = []
        released_by_pops: set[tuple[str, object, int | None]] = set()
        for pop in subtask.pops:
            channel = self.graph.channels.get(pop.channel)
            key = self._key(pop.channel, pop.token, subtask.cv_group)
            token = self.live_tokens.get(key)
            if token is None:
                reasons.append({
                    "reason": "missing_token",
                    "subtask_id": subtask.id,
                    "channel": pop.channel,
                    "token": pop.token,
                    "cv_group": key[2],
                })
                continue
            if channel is not None and len(token.produced_by) < channel.producers:
                reasons.append({
                    "reason": "producer_count_not_met",
                    "subtask_id": subtask.id,
                    "channel": pop.channel,
                    "token": pop.token,
                    "produced": len(token.produced_by),
                    "required": channel.producers,
                })
            consumer = self._consumer_id(pop.consumer, subtask)
            if consumer in token.consumed_by:
                reasons.append({
                    "reason": "consumer_already_consumed",
                    "subtask_id": subtask.id,
                    "channel": pop.channel,
                    "token": pop.token,
                    "consumer": consumer,
                })
            fanout = channel.fanout if channel is not None else 1
            if len(token.consumed_by | {consumer}) >= fanout:
                released_by_pops.add(key)
        for push in subtask.pushes:
            channel = self.graph.channels.get(push.channel)
            if channel is None:
                continue
            key = self._key(push.channel, push.token, subtask.cv_group)
            token = self.live_tokens.get(key)
            if token is not None:
                if subtask.id in token.produced_by:
                    reasons.append({
                        "reason": "producer_already_pushed",
                        "subtask_id": subtask.id,
                        "channel": push.channel,
                        "token": push.token,
                    })
                    continue
                if len(token.produced_by) >= channel.producers:
                    reasons.append({
                        "reason": "producer_slots_full",
                        "subtask_id": subtask.id,
                        "channel": push.channel,
                        "token": push.token,
                        "produced": len(token.produced_by),
                        "capacity": channel.producers,
                    })
                continue
            live = self.live_counts.get(self._live_key(key), 0)
            live -= sum(1 for released in released_by_pops if self._live_key(released) == self._live_key(key))
            if live >= channel.capacity:
                reasons.append({
                    "reason": "channel_capacity_full",
                    "subtask_id": subtask.id,
                    "channel": push.channel,
                    "token": push.token,
                    "live": live,
                    "capacity": channel.capacity,
                    "cv_group": key[2],
                })
        return reasons

    def commit(self, subtask: SubTask) -> None:
        """处理 `commit` 的职责。"""
        for push in subtask.pushes:
            channel = self.graph.channels.get(push.channel)
            key = self._key(push.channel, push.token, subtask.cv_group)
            token = self.live_tokens.get(key)
            if token is None:
                token = RuntimeToken()
                self.live_tokens[key] = token
                live_key = self._live_key(key)
                self.live_counts[live_key] = self.live_counts.get(live_key, 0) + 1
            token.produced_by.add(subtask.id)
            if self.record_actions:
                self.actions.append({
                    "action": "push",
                    "subtask_id": subtask.id,
                    "channel": push.channel,
                    "token": push.token,
                    "cv_group": key[2],
                    "lane": subtask.lane,
                    "producer_count": len(token.produced_by),
                    "mode": channel.mode.value if channel is not None else None,
                    "capacity": channel.capacity if channel is not None else None,
                    "fanout": channel.fanout if channel is not None else None,
                    "producers": channel.producers if channel is not None else None,
                    "attrs": dict(channel.attrs) if channel is not None else {},
                })
        for pop in subtask.pops:
            channel = self.graph.channels.get(pop.channel)
            key = self._key(pop.channel, pop.token, subtask.cv_group)
            token = self.live_tokens.get(key)
            if token is None:
                raise RuntimeError(f"Pop without live token: {key}")
            consumer_id = self._consumer_id(pop.consumer, subtask)
            token.consumed_by.add(consumer_id)
            fanout = channel.fanout if channel is not None else 1
            released = len(token.consumed_by) >= fanout
            if released:
                self.live_tokens.pop(key, None)
                live_key = self._live_key(key)
                self.live_counts[live_key] = max(0, self.live_counts.get(live_key, 0) - 1)
            if self.record_actions:
                self.actions.append({
                    "action": "pop",
                    "subtask_id": subtask.id,
                    "channel": pop.channel,
                    "token": pop.token,
                    "cv_group": key[2],
                    "lane": subtask.lane,
                    "consumer": consumer_id,
                    "released": released,
                })

    def _key(self, channel: str, token: object, cv_group: int | None) -> tuple[str, object, int | None]:
        """处理 `_key` 的职责。"""
        channel_def = self.graph.channels.get(channel)
        return channel, token, cv_group if channel_def is None or channel_def.bind == "same_cv_group" else None

    @staticmethod
    def _live_key(key: tuple[str, object, int | None]) -> tuple[str, int | None]:
        """处理 `_live_key` 的职责。"""
        return key[0], key[2]

    @staticmethod
    def _consumer_id(consumer: object, subtask: SubTask) -> int:
        """处理 `_consumer_id` 的职责。"""
        if isinstance(consumer, int):
            return consumer
        return subtask.lane if subtask.lane is not None else 0
