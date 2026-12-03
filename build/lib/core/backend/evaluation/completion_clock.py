"""Exact completion membership over recyclable live-event slots.

Integers are immutable snapshots. Native bitwise union avoids Python map merges;
the audit clears retired slots from every surviving clock before reusing them.
"""
from collections.abc import Mapping


class CompletionClock(Mapping):
    __slots__ = ('bits',)

    def __init__(self, bits=0):
        self.bits = bits

    def copy(self):
        return CompletionClock(self.bits)

    def __len__(self):
        return self.bits.bit_count()

    def get(self, key, default=None):
        return 1 if self.bits & (1 << key) else default

    def __getitem__(self, key):
        if self.bits & (1 << key):
            return 1
        raise KeyError(key)

    def __iter__(self):
        remaining = self.bits
        while remaining:
            bit = remaining & -remaining
            yield bit.bit_length() - 1
            remaining ^= bit

    def add(self, slot):
        self.bits |= 1 << slot

    def merge(self, other):
        self.bits |= other.bits

    def retain(self, mask):
        self.bits &= mask
