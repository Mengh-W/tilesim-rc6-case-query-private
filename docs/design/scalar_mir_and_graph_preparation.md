# Scalar MIR and event graph preparation

HiVM owns its calling convention and VF intrinsic lowering in
`core/frontend/adaptor/hivm/vf_lowering.py`. The common adaptor converter accepts
already lowered `MirOp` nodes; it does not dispatch on a private HiVM attribute.

Scalar execution uses the immutable contracts in `core/frontend/ir/mir/scalar.py`:

- `ScalarAssign(result, expression)` assigns after its event is consumed.
- `ScalarSnapshot(result, source, start, count)` takes an immutable array slice,
  rejecting missing input and invalid bounds rather than accepting a short slice.
- `ScalarCarry(name, initial, yielded, result)` defines a counted loop recurrence.
- `WhileControl` defines initial/before/forwarded/after/yield/result bindings.
  Binding arities and identifiers are checked at construction. `WhileOp` retains
  the `ForOp` structural base for tree traversal, but its numeric bounds have no
  execution meaning. Memory slices must adjust `control.before_count`.

The common walker executes these contracts identically for ordinary execution
and memory-only replay. HiVM's temporary parser dictionaries are normalized
before leaving its adaptor. SSBuffer address spaces and directed MIX flags
remain HiVM-specific protocols in the cooperative executor.

HiVM global/local COPY lowering supplies `valid_shape` from the logical shared
memory view. The cost provider and L2 collector consume that explicit extent.
The plain COPY costmodel no longer takes the smaller of unequal allocations;
its existing destination/scalar-address convention is retained for other callers.

`GraphEventEvaluator` owns event preparation, dependency frontiers and the
chronological scheduling pass. `SDCMEventEvaluator` and `CopyOverlapEvaluator`
are separate specializations; COPY scheduling does not inherit L2 policy.
Existing SDCM profiling keys are mapped at the SDCM boundary.

The MIX memory audit periodically retains clocks only for future dependency
roots, and stamps for those roots plus unsuperseded indexed memory accesses.
Clock components with no live stamp/tail are removed. Roots include pipeline
frontiers, sync tokens, per-task readers/writers and SSBuffer cell dependencies.
The collection interval is at least 256 events and grows with the live set.
This bounds obsolete history, not genuinely live independent hazards: disjoint
accesses or outstanding signals may legitimately require growing state. ISSUE
edges never prove completion; missing completion clocks are an error.

Integer address casts preserve wraparound semantics. Affine folding removes a
modulo only when inclusive variable bounds prove a single quotient across the
entire expression range. VF loop trip counts supply those bounds when known;
unknown and wrapping ranges remain unresolved rather than being guessed.
