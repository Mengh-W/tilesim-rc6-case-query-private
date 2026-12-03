# Computer-Comm-Fuse-Model Hardware Parameter Adjustment

## 1. Scope

This layer adapts the frozen two-stage fitted model to the selected TileSim
hardware configuration. It does not refit, rewrite, or mutate the Stage 1 / Stage
2 coefficient artifact. Instead, it derives four effective Stage 1 pipeline
multipliers from TileSim's existing `ArcConfig` and passes the adjusted Stage 1
values into the original Stage 2 inference.

The current fitted-model reference remains `950DT_9582`, with 48 active AIVs in
the training metadata. Other SKU names remain rejected. A custom TileSim YAML
may be used for controlled what-if analysis only if it retains
`spec_name: 950DT_9582`.

## 2. Adjustment equations

For each Stage 1 target `mean`, `persistent`, and `critical`, the fitted
prediction for pipeline `p` is multiplied by an effective hardware factor:

\[
\widehat t'_{p,k}=\widehat t_{p,k}\,f_p,
\qquad k\in\{mean,persistent,critical\}.
\]

The same adjusted Stage 1 matrix is then used to recompute Stage 2. The
original Stage 1 and Stage 2 coefficient arrays are unchanged.

### MTE2 local GM-to-UB share

TileSim's `ArcConfig.performance.predict_bandwidth()` evaluates the reference
and selected `GM -> UB` curves for the Case's `local_input_bytes` per AIV, using
48 active AIVs. Let

- \(\rho_2\) be `local_input_bytes` divided by the sum of
  `local_input_bytes` and the three `window_*_bytes` fields;
- \(r_2=T^{target}_{GM\to UB}/T^{reference}_{GM\to UB}\), using the same
  transfer size and active core count.

Then

\[
f_{MTE2}=1+\rho_2(r_2-1).
\]

Only the local input share is adjusted. Window traffic is not assigned a
GM-to-UB path by this layer.

### MTE3 local UB-to-GM share

Let \(\rho_3\) be `local_output_bytes` divided by the sum of
`local_output_bytes` and the three `send_*_bytes` fields. Let
\(r_3=T^{target}_{UB\to GM}/T^{reference}_{UB\to GM}\), evaluated at the
same per-AIV byte count and 48 active AIVs. Then

\[
f_{MTE3}=1+\rho_3(r_3-1).
\]

Only the local output share is adjusted. Inter-/intra-rank sends are not
reinterpreted as local UB-to-GM transfers.

### Scalar and Vector clock factor

The Stage 1 Scalar and Vector durations use the nominal AIV clock ratio as a
first-order approximation:

\[
f_{Scalar}=f_{Vector}=
\frac{f^{reference}_{AIV}}{f^{target}_{AIV}}.
\]

This is a frequency-based approximation, not a new instruction-level A5
calibration.

## 3. Runtime behavior

The default selector is enabled:

```python
"extra_param": {
    "computer_comm_fuse_model_latency_target": "critical",
    "computer_comm_fuse_model_hardware_calibration": True,
}
```

Set `computer_comm_fuse_model_hardware_calibration` to `False` to obtain the
unadjusted fitted-model reference prediction. The response exposes both
`stage1_uncalibrated_us` and adjusted `stage1_us`, plus
`hardware_calibration.factors` and the bandwidth/clock evidence used to derive
them.

For CLI use, `--no-hardware-calibration` disables the adjustment. A custom
same-SKU profile can be passed using `--hardware-config <yaml>` instead of
`--arch`.

## 4. Reference-profile behavior

With the bundled `950DT_9582` profile, reference and target configuration are
the same. All four factors are exactly 1.0, so the existing fitted-model output
is preserved. This is an intentional identity baseline, not evidence that the
hardware adjustment improves prediction accuracy.

A custom same-SKU profile with changed AIV clock or local bandwidth curves can
produce non-identity factors. Such a result is a TileSim-config-relative
what-if estimate; it is not a new hardware measurement and must be validated
against profiling before being treated as calibrated accuracy.

## 5. Explicit exclusions

This layer does not adjust:

- Remote Window, HCCL, inter-rank or inter-node communication;
- AIC/Cube execution;
- L2 hit rate, L2 capacity, UB capacity thresholds or cache residency;
- contention, scheduling, Task count, tiling changes or algorithm branches;
- A5 instruction timing beyond the nominal AIV clock ratio.

The `950DT_9582` bandwidth source document records extrapolated curves for
several paths. The adjustment therefore inherits those source limitations.
It does not certify cross-SKU prediction or replace native DSL workload
accounting.

## 6. Validation requirements

The focused tests check:

1. The bundled reference profile yields identity factors and preserves the
   existing fitted prediction.
2. Hardware calibration can be disabled and compared against the reference.
3. MTE2/MTE3 local-byte weighting and AIV-clock factors follow the equations.
4. Stage 2 is recomputed after Stage 1 adjustment.
5. The frozen coefficient payload hash remains unchanged.
