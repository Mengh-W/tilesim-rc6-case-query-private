## Summary

Add an online RC6 Case-query path to TileSim THEO for the four MoE Fusion
operators (V2/V3 Dispatch/Combine).

A caller supplies a new Case through `input_dict.rc6_case_query.case`. TileSim
validates the trained domain, automatically generates the RC6 40 physical +
8 communication features using the port of `fit_rc4.py::physical()`, invokes
the frozen RC6 1.0.0 `RC6Model.predict_case()`, and returns Stage 1 and Stage 2
predictions in the normal TileSim API response.

No historical `physical_feature_ledger.csv` or caller-generated feature rows
are required.

## Public query example

```python
result = op_latency_predict({
    "op_name": "MoeDistributeDispatchV3",
    "backend_type": "theo",
    "target": {"type": "builtin", "arch": "950DT_9582"},
    "input_dict": {
        "rc6_case_query": {
            "case": {
                "case_id": "new-v3-dispatch-ep2-b48",
                "family": "V3",
                "P": 2, "B": 48, "H": 4096, "K": 4,
                "E": 14, "N": 48, "dtype": "BF16", "G": 96
            }
        }
    },
    "extra_param": {"rc6_latency_target": "critical"}
})
```

## Design decisions

- Reuse the exact frozen RC6 model/runtime/schema artifacts from
  `RC6_NONNEGATIVE_RELEASE_1.0.0`; verify their SHA256 before inference.
- Keep one production feature generator: the RC4 physical formula port from
  the L2 Final implementation. Do not use the second bundle's independent
  `case_feature_generator.py`.
- Preserve V2 `E` as Missing-E in RC6 metadata: supplied Case `E` is used only
  for Case/TopK validation. V3 keeps the actual `E`.
- Preserve the actual fitted metadata semantics for `q`: all 100 V2 training
  rows use `q=1`, including BF16/BF16; V3 rows use `q=0`.
- Require `AIV=48`, target `950DT_9582`, one of the seven trained domains,
  uniform per-rank batches, balanced contiguous rank-to-node placement, and
  expected uniform routing.
- Reject unsupported route matrices, nonzero Ps/shared experts, GroupSend,
  unsupported EP/topology, and unknown metadata rather than silently
  extrapolating.
- Do not mix the 278-case precomputed release catalog into this online query
  endpoint. It is a separate precomputed result source, not the same
  Case-to-feature calculation.
- The returned RC6 result does not claim native DSL/MIR/VF feature parity.
  That is a separate workstream.

## Supported domains

- V2 Dispatch EP16 / EP32
- V2 Combine EP32
- V3 Dispatch EP2 / EP4
- V3 Combine EP2 / EP4

## Documentation

- `docs/rc6_case_query.md`: implementation and API contract.
- `docs/rc6_case_query_zh.md`: Chinese usage guide and Case field semantics.
- `docs/rc6_case_query_test_report_20261202.md`: test matrix, exact results,
  limitations, and full-suite caveat.
- `docs/rc6_case_query_delivery.md`: delivery scope and provenance.

## Validation

- RC6 Case Query + CLI tests: `25 passed`.
- Full THEO UT directory: `27 passed`.
- New Case CLI query: PASS; V3 Dispatch EP2 B48 example returns Mean
  `36.681799 us`, Persistent `37.313041 us`, Critical `37.499677 us`.
- RC4 formula replay: 278 cases, 13,344 generated rows, 40+8 features,
  `physical()` AST maximum absolute difference `0.0`, 278/278 RC6 predictions.
- Case adapter parity: 278/278 cases, 13,344 generated rows, zero metadata,
  feature-row, Stage 1, or Stage 2 prediction mismatches against the frozen
  278-case input metadata path.
- Full repository UT/ST CI is not claimed as passed locally: the full UT run
  was blocked by missing optional `pygad` and timed out; target CI remains the
  final gate. Details are in the test report.
- All RC6 integration checks are software-only; no NPU is required.

## Scope

This PR completes the RC6 Case-level online inference feature in TileSim.
It does not claim full Ascend C source → DSL → MIR → TileOp/VF → RC6 feature
parity, compiler/ELF validation, or complete A5 DSL Skill acceptance.
