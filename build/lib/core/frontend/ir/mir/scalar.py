"""Typed scalar execution contracts shared by MIR producers and evaluators."""
from dataclasses import dataclass
from typing import Any


def _names(values):
    if any(not isinstance(v, str) or not v.isidentifier() for v in values) or len(set(values)) != len(values):
        raise ValueError("Scalar bindings require distinct identifier names")


@dataclass(frozen=True)
class ScalarAssign:
    result: str
    expression: Any

    def __post_init__(self):
        _names((self.result,))


@dataclass(frozen=True)
class ScalarSnapshot:
    result: str
    source: str
    start: Any
    count: Any
    # When provided, start is a byte offset relative to the ABI parameter.
    source_element_bytes: int | None = None
    element_bytes: int | None = None

    def __post_init__(self):
        _names((self.result,))
        _names((self.source,))


@dataclass(frozen=True)
class ScalarCarry:
    name: str
    initial: Any
    yielded: Any
    result: str

    def __post_init__(self):
        _names((self.name,))
        _names((self.result,))


@dataclass(frozen=True)
class WhileControl:
    initial: tuple
    before_names: tuple[str, ...]
    before_count: int
    condition: Any
    forwarded: tuple
    after_names: tuple[str, ...]
    yields: tuple
    results: tuple[str, ...]
    max_iterations: int = 100000

    def __post_init__(self):
        for names in (self.before_names, self.after_names, self.results):
            _names(names)
        if len(self.initial) != len(self.before_names) or len(self.yields) != len(self.before_names):
            raise ValueError("While input/yield arity mismatch")
        if len(self.forwarded) != len(self.after_names) or len(self.forwarded) != len(self.results):
            raise ValueError("While condition/result arity mismatch")
        if type(self.before_count) is not int or self.before_count < 0:
            raise ValueError("While before_count must be nonnegative")
        if type(self.max_iterations) is not int or self.max_iterations <= 0:
            raise ValueError("While execution guard must be positive")
