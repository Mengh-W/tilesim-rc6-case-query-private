# RC6 Case Query 1.0.0 Delivery Notes

## Baseline

The source snapshot and patch are based on the exact uploaded TileSim archive:

- `tilesim-master (1).zip`
- SHA256: `42b1ae7ce4e2b7dfd398c4fdf46a63d07b3602365fb9c513d109864854d60fe5`
- ZIP Git archive commit marker: `449c220340cce5ccc71cab13932764225c9db47f`
- The archive contains no `.git` directory. The patch is generated against the
  exact extracted file tree; before updating the PR, compare the patch against
  the current branch and verify the upstream base.

## Delivered

- Four THEO Fusion operator registrations: V2/V3 Dispatch/Combine.
- Frozen model/runtime/schema artifacts with SHA256 verification; coefficient
  payload hash remains identical to the original release. Model provenance path
  keys are normalized for public distribution.
- Per-domain training-support profile derived from 242 training-split metadata
  rows; out-of-range cases are reported but inference remains available.
- Strict new-Case metadata adapter and one RC4 formula-port feature generator.
- Public `op_latency_predict()` path using `input_dict.rc6_case_query.case`.
- CLI `scripts/query_rc6_case.py`.
- Seven-domain examples, tests, and model provenance documents.
- Chinese user guide: `rc6_case_query_zh.md`.
- Test and validation report: `rc6_case_query_test_report_20261202.md`.
- A separate validation-evidence bundle contains the supplied `fit_rc4.py`
  source and metadata snapshots plus the 278-case parity scripts/results; it is
  not part of the upstream PR patch.

## Verification

- Case Query + CLI tests: 31 passed (5.78 s).
- Full `tests/ut/ops/theo` directory: 33 passed (5.08 s).
- `replay.py`: 278 cases; 13,344 generated features; `physical()` AST parity
  maximum absolute difference 0.0.
- `verify_case_adapter_278.py`: 278/278; zero metadata, feature, Stage 1, or
  Stage 2 prediction mismatches against the frozen input metadata path.
- Nine new-Case queries: 9/9 inference PASS; the per-domain training-support
  diagnostic identifies 7 marginal-OOD cases and 2 marginal-in-range cases.
  All values are model predictions, not hardware measurements.
- 278-case formula replay and adapter parity were rerun after review fixes:
  278/278, 13,344 generated feature rows, zero mismatch, AST max absolute
  difference 0.0.
- Offline wheel build: PASS; the wheel contains the training-support profile.
- Full repository UT/ST CI is not claimed as passed; the local full UT run was
  blocked by missing optional `pygad` and timed out. See the test report.
- No NPU experiment is required for this software integration.

## Important model contract

- V2 input Case `E` is required for Case validation but intentionally omitted
  from RC6 metadata, matching all 100 V2 training rows.
- V2 RC6 `q=1` for all trained categories, including BF16/BF16.
- V3 RC6 `q=0`.
- AIV is fixed at 48.
- Route counts are expected-uniform, not measured exact routes.
- The API only returns RC6-predicted latency components; generic TileSim fields
  not produced by RC6 remain unavailable and are marked accordingly.
- `native_dsl_feature_parity_certified=false`.

## PR boundary

The PR completes online Case-to-RC6 inference. Full Ascend C DSL/MIR/VF feature
parity remains a separate follow-up and must not be represented as complete.

The model's fitted Stage 1/Stage 2 coefficient payload is unchanged. Absolute
server paths in the model provenance keys were normalized to logical dataset
paths for public distribution; the bundled model JSON hash therefore differs
from the original release JSON hash. Both hashes and the unchanged coefficient
payload hash are recorded in the runtime provenance.
