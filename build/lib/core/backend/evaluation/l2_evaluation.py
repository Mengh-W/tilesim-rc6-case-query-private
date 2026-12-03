# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Prepare physical transfers and inject per-transfer SDCM probabilities."""
from core.backend.evaluation.duration_provider import MirCostModelDurationProvider
from core.backend.evaluation.l2_access import extract_l2_transfers, validate_l2_event, UnsupportedL2Access, SDCMCostModelError
from core.common.entity import MemLoc


class SDCMDurationProvider:
    """Physical transfer collector; optional fixed probabilities support diagnostics."""
    def __init__(self, backend, *, expected=None, probabilities=None):
        self.backend = backend
        self.arc_config = backend.hardware.config
        self.inner = MirCostModelDurationProvider(backend, collect_l2_transfers=True)
        self.expected = expected
        self.probabilities = probabilities
        self.transfers = {}
        self.seen = set()

    def describe(self, event):
        """Describe shadow GM traffic using the existing lowering, cached by shape.

        Only the first occurrence of a cost geometry invokes the costmodel to
        obtain its physical instruction descriptors; no per-event timing state
        or prepared Event IDs are retained by this collector.
        """
        validate_l2_event(event)
        inputs, outputs = self.inner._event_regions(event)
        attrs = self.inner._resolved_cost_attrs(event)
        key = self.inner._region_cost_key(event, inputs, outputs, attrs)
        cached = self.inner._cost_memo.get(key)
        if cached is None:
            # Keep all the original hidden-GM and bandwidth validation.
            self.estimate(event)
            transfers = self.transfers.pop(event.id, ())
            self.seen.clear()
            self.inner._prepared_keys.clear()
            self.inner._prepared_ops.clear()
            return transfers
        return extract_l2_transfers(event, cached[-1], attrs)

    def estimate(self, event):
        validate_l2_event(event)
        if event.id in self.seen:
            raise ValueError(f"SDCM duplicate event id {event.id}")
        self.seen.add(event.id)
        if self.expected is not None:
            expected = self.expected.get(event.id, ())
            if expected:
                event.attrs["_l2_probabilities"] = tuple(
                    self.probabilities[t.key].probability if t.kind == "read" else None
                    for t in expected)
        try:
            result = self.inner.estimate(event)
        except (KeyError, ValueError, NotImplementedError) as exc:
            raise SDCMCostModelError(f"SDCM event {event.id} ({event.op_code.value}): {exc}") from exc
        described_gm = any("GM" in {d.get("src_mem"), d.get("dst_mem")}
                           for d in result.costmodel.get("transfer_instructions", ()))
        if any(MemLoc.GM in path and count > 0 for path, count in result.data_transfer.items()) and not described_gm:
            raise UnsupportedL2Access(f"SDCM event {event.id}: hidden GM traffic has no physical description")
        transfers = extract_l2_transfers(event, result.costmodel, self.inner._resolved_cost_attrs(event))
        for transfer in transfers:
            if transfer.kind == "read":
                # Paths are checked against the actual lowered transfer, including
                # paths not present in the MIR operand types of compound APIs.
                if not self.arc_config.performance.supports_bandwidth(MemLoc.L2, transfer.dst_mem):
                    raise UnsupportedL2Access(f"SDCM event {event.id}: missing L2->{transfer.dst_mem.value} bandwidth curve")
        if self.expected is not None and transfers != self.expected.get(event.id, ()):
            raise ValueError(f"SDCM transfer identity or geometry changed at event {event.id}")
        if transfers:
            self.transfers[event.id] = transfers
            if self.probabilities is not None:
                event.attrs["_l2_accesses"] = [{
                    "transfer_index": t.key[1], "kind": t.kind,
                    "bytes": self.probabilities[t.key].bytes,
                    "hit_probability": self.probabilities[t.key].probability,
                    "hit_bytes": self.probabilities[t.key].hit_bytes,
                    "miss_bytes": self.probabilities[t.key].bytes - self.probabilities[t.key].hit_bytes,
                } for t in transfers]
        return result


def ordered_transfers(provider, timings):
    # Every predecessor is created before its consumer, and has end <= the
    # consumer start. Event ID therefore gives a dependency-safe tie-breaker.
    event_ids = sorted(provider.transfers, key=lambda i: (timings[i].start, i))
    return [t for i in event_ids for t in provider.transfers[i]]


class OnlineSDCMDurationProvider(SDCMDurationProvider):
    """Shared cache history, advanced only at committed event start times."""

    def __init__(self, backend):
        super().__init__(backend)
        self.prepared = {}
        self.last_start = float("-inf")

    def prepare(self, event):
        self.prepared[event.id] = super().estimate(event)

    def initialize_history(self):
        from core.backend.evaluation.l2_access import canonical_groups
        from core.backend.evaluation.l2_sdcm import OnlineSDCM
        config = self.arc_config.l2_model_sdcm
        transfers = [t for event in self.transfers.values() for t in event]
        groups = canonical_groups(transfers, config.effective_capacity_bytes())
        self.history = OnlineSDCM(groups, config.effective_capacity_bytes(), config.associativity)
        self.canonical_access_count = sum(len(g.accesses) for g in groups)

    def on_start(self, event, start):
        if start < self.last_start:
            raise ValueError("SDCM events must execute in nondecreasing start time")
        self.last_start = start
        accesses = []
        probabilities = []
        for transfer in self.transfers.get(event.id, ()):
            value = self.history.visit(self.history.groups[transfer.key])
            probabilities.append(value.probability if transfer.kind == "read" else None)
            accesses.append({"transfer_index": transfer.key[1], "kind": transfer.kind,
                             "bytes": value.bytes, "hit_probability": value.probability,
                             "hit_bytes": value.hit_bytes, "miss_bytes": value.bytes - value.hit_bytes})
        if accesses:
            event.attrs["_l2_probabilities"] = tuple(probabilities)
            event.attrs["_l2_accesses"] = accesses

    def estimate(self, event):
        return self.inner.estimate_prepared(event, self.prepared[event.id])
