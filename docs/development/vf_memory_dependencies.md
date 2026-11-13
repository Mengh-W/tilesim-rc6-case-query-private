# VF memory effects and output ordering

The DSL frontend exposes every memory read and write in a VF segment to the
existing task dependency scheduler. Register/scalar/predicate temporaries remain
internal. A memory destination must not disappear from the VF outputs merely
because a later load or layout placeholder also consumes it. In-place buffers
retain both read and write effects. Nested loops follow the same rule.

This fixes missing RAW edges from DynamicMxQuant's vector computations to FP4 and
scale stores, plus WAR edges protecting the reused output buffers. It also
preserves dependencies through the intermediate maximum-exponent UB buffer.
Memory regions retain their existing shapes, offsets, aliases and core scope.
No bandwidth, instruction count, latency or case-dependent correction is added.

Tests: `tests/ut/core/frontend/dsl/test_vf_memory_dependencies.py` uses one AIV,
two UB buffers and two loop iterations with fixed default event durations. It
checks producer RAW, input in-place updates, nested VF loops, placeholder uses,
and buffer reuse WAR. These tests check scheduling causality, not silicon timing.

The frozen 65-case report replay uses the existing 950PR_9579 configuration,
128 MiB / 24-way L2, unchanged bandwidths and 50% write hit assumption. Every
DynamicMxQuant output and data-dependency edge is audited from the actual
scheduled trace. Hardware and original no-contention references stay frozen.

Layout-only `LOAD_LAYOUT`/`STORE_LAYOUT` placeholders do not add memory
accesses. The existing predicate-store placeholders `PSTU`/`VSTAS` write their
first memory operand, as specified by predicate lowering. The frontend gathers
reads, writes and loop contexts in one walk; read and write contexts remain
separate even for the same buffer. No scheduler-side operator dispatch is added.

With `bound_memory_regions=True`, fixed positive-divisor modulo expressions
are enclosed using Python integer semantics, including negative dividends and
cycle crossings. Unsupported or unresolved expressions retain conservative
regions. Tests exercise disjoint and overlapping slots through the real DSL
and event evaluator with fixed unit durations.
