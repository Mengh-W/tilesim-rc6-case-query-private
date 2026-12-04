"""Channel publication and fixed-slot ownership shared by planning and evaluation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from core.backend.planning.subtask_graph import SubTask, SubTaskGraph


@dataclass
class RuntimeToken:
    """处理 `RuntimeToken` 的职责。"""
    produced_by: set[str] = field(default_factory=set)
    consumed_by: set[int] = field(default_factory=set)
    stage: int = 0
    remaining_publications: int = 1
    fanout: int = 1


@dataclass
class ChannelRuntime:
    """处理 `ChannelRuntime` 的职责。"""

    graph: SubTaskGraph
    record_actions: bool = True
    live_tokens: dict[tuple[str, object, int | None], RuntimeToken] = field(default_factory=dict)
    live_counts: dict[tuple[str, int | None], int] = field(default_factory=dict)
    actions: list[dict] = field(default_factory=list)
    slot_owners: dict[tuple[str, int | None, int], tuple[str, object, int | None]] = field(default_factory=dict)
    pending_slot_tokens: dict[tuple[str, int | None, int], deque[int]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        ordered = {name for name, channel in self.graph.channels.items() if channel.attrs.get("ordered_tokens")}
        if not ordered:
            return
        tokens_by_slot: dict[tuple[str, int | None, int], set[int]] = {}
        for task in self.graph.subtasks:
            for push in task.pushes:
                if push.channel in ordered and push.stage == 0:
                    if type(push.token) is not int:
                        raise ValueError(f"Ordered fixed-slot token must resolve to an integer in {task.id}: {push.token!r}")
                    group = self._key(push.channel, push.token, task.cv_group)[2]
                    slot_key = push.channel, group, push.workspace_slot
                    tokens_by_slot.setdefault(slot_key, set()).add(push.token)
        self.pending_slot_tokens = {slot: deque(sorted(tokens)) for slot, tokens in tokens_by_slot.items()}

    def touched_pools(self, subtask: SubTask) -> set[tuple[str, int | None]]:
        """Return the bound channels whose capacity, slots or token state the subtask accesses."""
        return {
            self._live_key(self._key(access.channel, access.token, subtask.cv_group))
            for access in (*subtask.pops, *subtask.pushes)
        }

    def can_run(self, subtask: SubTask) -> bool:
        """处理 `can_run` 的职责。"""
        return not self.block_reasons(subtask)

    def block_reasons(self, subtask: SubTask) -> list[dict[str, Any]]:
        """处理 `block_reasons` 的职责。"""
        reasons: list[dict[str, Any]] = []
        released_by_pops: set[tuple[str, object, int | None]] = set()
        advancing = {}
        readers_by_token = {}
        for pop in subtask.pops:
            channel = self.graph.channels.get(pop.channel)
            key = self._key(pop.channel, pop.token, subtask.cv_group)
            token = self.live_tokens.get(key)
            if token is None or token.stage != pop.stage:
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
            readers = readers_by_token.setdefault(key, set())
            if consumer in token.consumed_by or consumer in readers:
                reasons.append({
                    "reason": "consumer_already_consumed",
                    "subtask_id": subtask.id,
                    "channel": pop.channel,
                    "token": pop.token,
                    "consumer": consumer,
                })
            readers.add(consumer)
            if len(token.consumed_by) + len(readers) >= token.fanout:
                if token.remaining_publications:
                    advancing[key] = pop.stage + 1
                else:
                    released_by_pops.add(key)
        pushes_by_group = {}
        for push in subtask.pushes:
            channel = self.graph.channels.get(push.channel)
            if channel is None:
                continue
            key = self._key(push.channel, push.token, subtask.cv_group)
            token = self.live_tokens.get(key)
            needs_slot = token is None or key in released_by_pops
            pushes_by_group.setdefault(self._live_key(key), {})[push.token] = needs_slot
            if channel.attrs.get("fixed_slots"):
                slot_key = push.channel, key[2], push.workspace_slot
                owner = self.slot_owners.get(slot_key)
                pending = self.pending_slot_tokens.get(slot_key)
                if owner is not None and owner != key and owner not in released_by_pops:
                    reasons.append({
                        "reason": "slot_occupied", "subtask_id": subtask.id,
                        "channel": push.channel, "workspace_slot": push.workspace_slot,
                        "token": push.token, "owner": owner[1],
                    })
                elif owner != key and pending and pending[0] != push.token:
                    reasons.append({
                        "reason": "slot_token_order", "subtask_id": subtask.id,
                        "channel": push.channel, "workspace_slot": push.workspace_slot,
                        "token": push.token, "next_token": pending[0],
                    })
            if push.stage and advancing.get(key) == push.stage:
                continue
            if push.stage != (token.stage if token else 0):
                reasons.append({
                    "reason": "stage_not_ready", "subtask_id": subtask.id,
                    "channel": push.channel, "token": push.token, "stage": push.stage,
                })
                continue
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
        for live_key, tokens in pushes_by_group.items():
            channel_name, group = live_key
            capacity = self.graph.channels[channel_name].capacity
            if len(tokens) > capacity:
                raise ValueError(f"Subtask {subtask.id} publishes {len(tokens)} distinct tokens on "
                                 f"channel {channel_name!r} in group {group}, exceeding capacity {capacity}")
            live = self.live_counts.get(live_key, 0)
            live -= sum(self._live_key(key) == live_key for key in released_by_pops)
            for token_id, needs_slot in tokens.items():
                if not needs_slot:
                    continue
                if live >= capacity:
                    reasons.append({
                        "reason": "channel_capacity_full",
                        "subtask_id": subtask.id,
                        "channel": channel_name,
                        "token": token_id,
                        "live": live,
                        "capacity": capacity,
                        "cv_group": group,
                    })
                live += 1
        return reasons

    def commit(self, subtask: SubTask) -> None:
        """处理 `commit` 的职责。"""
        for pop in subtask.pops:
            channel = self.graph.channels.get(pop.channel)
            key = self._key(pop.channel, pop.token, subtask.cv_group)
            token = self.live_tokens.get(key)
            if token is None:
                raise RuntimeError(f"Pop without live token: {key}")
            consumer_id = self._consumer_id(pop.consumer, subtask)
            token.consumed_by.add(consumer_id)
            all_read = len(token.consumed_by) >= token.fanout
            released = all_read and token.remaining_publications == 0
            if all_read and token.remaining_publications:
                # The next publisher may run in a later task. Only the current
                # publication is consumed; the slot and capacity remain owned.
                token.stage += 1
                token.consumed_by.clear()
                token.produced_by.clear()
            elif released:
                if channel is not None and channel.attrs.get("fixed_slots"):
                    del self.slot_owners[pop.channel, key[2], pop.workspace_slot]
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
                    "stage": pop.stage,
                })
        for push in subtask.pushes:
            channel = self.graph.channels.get(push.channel)
            key = self._key(push.channel, push.token, subtask.cv_group)
            token = self.live_tokens.get(key)
            if token is None:
                fanout = (push.fanout or channel.fanout) if channel is not None else 1
                token = RuntimeToken(remaining_publications=self.graph.publication_counts.get(key, 1), fanout=fanout)
                self.live_tokens[key] = token
                live_key = self._live_key(key)
                self.live_counts[live_key] = self.live_counts.get(live_key, 0) + 1
                if channel is not None and channel.attrs.get("fixed_slots"):
                    slot_key = push.channel, key[2], push.workspace_slot
                    self.slot_owners[slot_key] = key
                    if slot_key in self.pending_slot_tokens:
                        self.pending_slot_tokens[slot_key].popleft()
            token.produced_by.add(subtask.id)
            if len(token.produced_by) == (channel.producers if channel is not None else 1):
                token.remaining_publications -= 1
            if self.record_actions:
                self.actions.append({
                    "action": "push",
                    "subtask_id": subtask.id,
                    "channel": push.channel,
                    "token": push.token,
                    "stage": push.stage,
                    "cv_group": key[2],
                    "lane": subtask.lane,
                    "producer_count": len(token.produced_by),
                    "mode": channel.mode.value if channel is not None else None,
                    "capacity": channel.capacity if channel is not None else None,
                    "fanout": token.fanout if channel is not None else None,
                    "producers": channel.producers if channel is not None else None,
                    "attrs": dict(channel.attrs) if channel is not None else {},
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
