# Microarchitecture Performance Models

## Purpose

TileSim separates hardware primitive performance from TileOp semantics:

```text
TileOp implementation
  -> typed hardware request
  -> core/arch/performance model
  -> typed prediction (latency, cycles, bandwidth)
```

TileOp code decides which hardware operation is required and composes pipeline
stages. It does not contain fitted equations or read equation-specific fields.
The microarchitecture layer owns model functions and interprets calibrated
parameters.

## Layout

| Location | Responsibility |
| --- | --- |
| `core/arch/performance/bandwidth.py` | Physical memory-path request, prediction, and bandwidth models. |
| `core/arch/performance/cube.py` | Cube request, engineering/steady-state prediction, and pipeline models. |
| `core/arch/performance/vector.py` | Vector intrinsic request, repeat prediction, and fallback table lookup. |
| `core/config/arc_config/910B3/bandwidth_910B3.yaml` | 910B3 calibrated bandwidth paths. |
| `core/config/arc_config/910B3/cube_910B3.yaml` | 910B3 calibrated Cube/MMAD pipeline parameters. |
| `core/config/arc_config/910B3/vec_910B3.yaml` | 910B3 calibrated vector intrinsic parameters. |

Public architecture code imports from `core.arch`. There is no legacy
`arc_spec` entrypoint. All bundled architectures use the same typed predictor
interface; table-backed profiles are ordinary registered performance models.

All bundled architectures require `performance_models`. It can point to one
combined YAML file or to separated `bandwidth` / `cube` / `vector` YAML files.
CSV tables used by 910B1 and 950PR_9599 are loaded as parameters for
`table_per_core_bandwidth_v1`; they are not a separate execution path.

## Bandwidth

`BandwidthRequest` describes a physical transfer. For a matrix copy, `burst`
is the row count and `burst_len` is one row in bytes. The configured model also
receives core count and stride fields, so a future calibrated model can use
them without changing TileOp APIs.

910B3 uses `percore_piecewise_hill_peak_v1`:

1. Select the fitted parameter row by participating core count.
2. Use a Hill curve for the middle-size region.
3. Use measured `Vmax` after `knee_99pct_bytes`.

The result includes aggregate effective bandwidth in `B/us`, request latency
in `us`, and aggregate bytes. Multiple requests are evaluated sequentially and
return a latency-weighted aggregate bandwidth.

Cache state is resolved before prediction. The bandwidth model sees only a
physical route: a cache miss uses `GM->...`, while a cache hit uses `L2->...`.
There is no HIT/MISS switch in the performance function.

## Cube

`CubeRequest` contains `(M, K, N)` and dtype. Physical
fractal shapes are configuration data. Dtype-specific effective work, such as
FP32 requiring two work units per physical `16x8x16` fractal, is interpreted by
the model rather than exposed as another user parameter.

910B3 uses one pipeline `period` and calibrated tail-cycle ranges. Pipeline
condition logic belongs to the model implementation; YAML contains no
enable/disable rules. Engineering and theoretical evaluators call the same
Cube predictor; any evaluator-specific approximation belongs in the evaluator,
not in `CubeRequest`.

## Vector

`VectorRequest` describes one intrinsic, dtype, cycle type, and repeat count.
For 910B3, calibrated vector compute cycles use repeat-aware models such as:

```text
linear_repeat_v1: cycles = startup_cycles + repeat * cycles_per_beat
exp_fill_v1:      cycles = c0 + cs * repeat + cf * exp(-repeat / tau)
```

Instructions not covered by the 910B3 vector micro-benchmark fall back to the
existing intrinsic CSV tables. This fallback is explicit in `910B3.yaml`.

## Adding A Model

1. Define a typed request only when the hardware primitive needs new inputs.
2. Add a small prediction function selected by `model_name`.
3. Add calibrated parameters and select the model name in the architecture
   performance YAML.
4. Make the TileOp construct the request; do not import model-specific config
   keys into TileOp code.
5. Add unit tests for units, parameter loading, boundary segments, and a TileOp
   delegation test.

An architecture may reuse an existing model function with different parameters,
or select another registered function without changing TileOp implementations.
