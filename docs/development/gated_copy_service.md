# COPY service for gated quantized completion curves

The calibrated `percore_gated_quantized_latency_v1` completion formula is

    T(D) = q * ceil(D/q) / B + delay(D)
    delay(D) = (t0 + A * (1-exp(-D/s))) / (1+(D/k)^p)

(times in ns, D/q in bytes, B in decimal GB/s). The fading delay can make
completion decrease as payload grows. The old D-vs-D/2 secant therefore
became nonpositive and fell back to the entire completion time as pipeline
service. This incorrectly classified the delay as serialized payload work.

For this explicit curve family, service now uses only the quantized transfer
term. The original completion prediction and configuration stay unchanged;
the evaluator retains `completion - service` as request delay. This is a
model decomposition, not a new hardware measurement of issue latency.

The same rule covers direct curves, uniform per-core tables/core groups and
homogeneous gated curve tables. Service-bandwidth interpolation follows the
existing per-core bandwidth interpolation, then applies bandwidth scaling.
Instruction-specific curves keep their dispatch. GM reads with a HIT/MISS
probability blend the branch services by that probability. Other curve
families retain the previous secant approximation and fallback.

UB writes still split their bytes across HIT and MISS branches with the
configured fraction, query each branch, and wait for both; shared HBM and
local caps still apply. No operator names, sizes, or fitted correction factors
appear in the implementation.

Validation conditions: synthetic model-only size/quantization boundaries,
core interpolation, scale, instruction dispatch and read probability controls;
three independent writes on one AIV with a dependent consumer; the native
950PR 56-AIV descending HIT curve. Whole-operator replay freezes config,
inputs, tiling, work/core mapping, hardware references, and baseline results.
The reproduction report retains all 65 attempts, including known failures.
