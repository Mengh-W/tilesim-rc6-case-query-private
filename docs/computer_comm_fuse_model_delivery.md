> 本文为先前版本历史记录；当前整改版的基线、接口限制和实际测试结果见 [合入整改报告](computer_comm_fuse_model_review_hardening.md)。

# Computer-Comm-Fuse-Model Case Query 1.0.0 Delivery Notes

## Baseline

- Source archive: user-supplied TileSim repository snapshot.
- Archive SHA256: `6b72ad37d759afe6f99c74978b005be3b3db559e69f1fbee55044bf0925ee2de`.
- Expected branch base reported in the delivery conversation:
  `ee5f068e5652bcd25a54cefc375f9ddebc258321`.
- The uploaded ZIP contains no `.git` metadata, so the archive itself cannot
  independently prove that commit. The update patch is generated against the
  uploaded source tree; the user's local Git branch must verify the expected
  base commit and run `git apply --check` before applying it.
- Generated `build/lib` and `tilesim.egg-info` snapshots are not included in
  the clean source delivery. They are build outputs, not the authoritative
  package source; the PR patch does not rewrite the pre-existing generated
  build snapshot.

## Delivered

- Four THEO Fusion operator registrations: V2/V3 Dispatch/Combine.
- Product-facing module, classes, functions, artifact names, API keys, CLI,
  examples, tests and documentation use `computer_comm_fuse_model` /
  `Computer-Comm-Fuse-Model`; no legacy API alias is retained.
- Frozen model/runtime/schema artifacts keep SHA256 verification. The Stage 1
  and Stage 2 coefficient payload hash is unchanged; model/schema/runtime file
  hashes are recalculated because the product identity and source code names
  changed.
- Per-domain training-support profile derived from 242 training-split metadata
  rows; out-of-range cases are reported but inference remains available.
- Strict new-Case metadata adapter and one RC4 formula-port feature generator.
- Public `op_latency_predict()` path using `input_dict.computer_comm_fuse_model.case`.
- CLI `scripts/query_computer_comm_fuse_model.py`.
- Seven-domain examples, tests, and model provenance documents.
- Chinese user guide: `computer_comm_fuse_model_zh.md`.
- Test and validation report: `computer_comm_fuse_model_test_report_20261203.md`.
- A separate validation-evidence bundle contains the supplied `fit_rc4.py`
  source and metadata snapshots plus the 278-case parity scripts/results; it is
  not part of the upstream PR patch.

## Naming and API migration

The old version-coded package and request fields are replaced by:

- Package: `ops.theo.common.computer_comm_fuse_model`
- Request: `input_dict.computer_comm_fuse_model.case`
- Target selector: `extra_param.computer_comm_fuse_model_latency_target`
- Response metadata: `tiling_info.computer_comm_fuse_model`
- CLI: `scripts/query_computer_comm_fuse_model.py`

This is an intentional pre-merge API rename. Callers using the former
version-coded request key must update to the names above. The immutable
`provenance/original_model_release/` archive is retained as source evidence;
its internal historical labels and hashes are not active package, API or CLI
identifiers.

## Verification

- Case Query + CLI tests after rename: 31 passed (8.75 s).
- Full `tests/ut/ops/theo` directory after rename: 33 passed (8.43 s).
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
- Offline wheel build: PASS; SHA256 `82f81ac3070ee7ae01f949feddf86af8660ce63a878e82e7a9d008750568c59b`; the wheel contains the renamed module, all model JSON artifacts, training-support profile and provenance files.
- Full repository UT/ST CI is not claimed as passed; the local full UT run was
  blocked by missing optional `pygad` and timed out. See the test report.
- No NPU experiment is required for this software integration.

## Important model contract

- V2 input Case `E` is required for Case validation but intentionally omitted
  from Computer-Comm-Fuse-Model metadata, matching all 100 V2 training rows.
- V2 Computer-Comm-Fuse-Model `q=1` for all trained categories, including BF16/BF16.
- V3 Computer-Comm-Fuse-Model `q=0`.
- AIV is fixed at 48.
- Route counts are expected-uniform, not measured exact routes.
- The API only returns Computer-Comm-Fuse-Model-predicted latency components; generic TileSim fields
  not produced by Computer-Comm-Fuse-Model remain unavailable and are marked accordingly.
- `native_dsl_feature_parity_certified=false`.

## PR boundary

The PR completes online Case-to-Computer-Comm-Fuse-Model inference. Full Ascend C DSL/MIR/VF feature
parity remains a separate follow-up and must not be represented as complete.

The model's fitted Stage 1/Stage 2 coefficient payload is unchanged. Absolute
server paths in the model provenance keys were normalized to logical dataset
paths for public distribution; the bundled model JSON hash therefore differs
from the original release JSON hash. Both hashes and the unchanged coefficient
payload hash are recorded in the runtime provenance.


## Hardware parameter adjustment update (2026-12-03)

The delivery now includes `hardware_calibration.py`. It reads the selected
TileSim hardware profile and applies first-order Stage 1 multipliers for the
local MTE2 GM→UB share, local MTE3 UB→GM share, and nominal AIV clock scaling
for Scalar/Vector. Stage 2 is recomputed from the adjusted Stage 1 values.
The fitted coefficient payload is unchanged. The bundled reference profile
returns identity factors; a custom profile must retain `spec_name: 950DT_9582`.
This is a config-relative estimate, not a new hardware measurement. See
`computer_comm_fuse_model_hardware_calibration.md` for formulas and exclusions.


## Source-derived DSL update (2026-12-03)

Current THEO integration requires native DSL lowering and MIR verification, then
binds the tensor signature to the frozen formula-based predictor. The new
experimental ENG wrappers are not registered; A2/A3 remains on its original
implementation. This is a partial source model, not full A5 Skill acceptance.
The latest validation is 55 THEO tests and 30 paired API queries with exact
parity; three shared regression tests fail due to missing pygad. See
[DSL integration](computer_comm_fuse_model_dsl_integration_20261203.md).
