# Release Notes — RC6 Nonnegative Stage2 1.0.0

## 2026-11-30 — Initial formal nonnegative release

- Frozen model version: `RC6_FINAL_NONNEG_STAGE2`.
- Stage 1 four-pipeline NNLS coefficients verified nonnegative.
- Stage 2 all nine scale-target models refitted with `scipy_nnls_augmented_ridge`; all coefficients including intercept constrained nonnegative.
- Final target-wise architecture: `M4_PARTIAL_POOL` for Mean, Persistent and Critical.
- Added full coefficient CSVs, nonnegative audit, feature-order schema, nested CV evidence, historical holdout evidence and all-scale runtime evidence.
- Excluded the older unconstrained/original Stage2 exporter from the release to avoid accidental use.

## Explicit limits

- Historical holdout has 36 Cases and is Single-scale only.
- All-scale runtime coverage is not equivalent to all-scale holdout accuracy.
- Original training inputs are referenced by SHA256 but are not bundled.
- No NPU or network was used in the recorded fit/runtime validation.
