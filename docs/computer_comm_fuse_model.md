# TileSim Computer-Comm-Fuse-Model Fusion Case Query

## 1. Purpose

TileSim THEO accepts a new MoE Fusion Case, constructs the frozen Computer-Comm-Fuse-Model input
features automatically, calls the released Computer-Comm-Fuse-Model 1.0.0 two-stage fitted model,
and returns the selected E2E latency together with all Stage 1 and Stage 2
targets.

The caller does **not** need to provide `physical_feature_ledger.csv` or the
40 physical + 8 communication feature rows.

This endpoint has one explicit behavior: the caller supplies a Case object,
TileSim generates its features, and `ComputerCommFuseModel.predict_case()` runs at request
time. The historical 278-case prediction catalog is intentionally not mixed
into this API because it is a separate precomputed result product and is not
numerically interchangeable with this online Case-to-feature path.

## 2. End-to-end path

```text
New Fusion Case JSON
        |
        v
TileSim op_latency_predict()
        |
        v
Registered THEO operator
  (V2/V3 Dispatch/Combine)
        |
        v
Strict Case/domain/topology validator
        |
        v
RC4 fit_rc4.py physical() feature port
        |
        +--> 40 physical features
        +--> 8 communication features
        |
        v
Frozen Computer-Comm-Fuse-Model 1.0.0 ComputerCommFuseModel.predict_case()
        |
        +--> Stage 1: MTE2 / MTE3 / Scalar / Vector
        +--> Stage 2: Mean / Persistent / Critical
        |
        v
TileSim OperatorResult + tiling_info.computer_comm_fuse_model
```

The fitted Stage 1/Stage 2 coefficient payload and feature schema are retained
from the original model release. Provenance path keys are normalized for public
distribution, and the runtime's schema-validation stdout prints are removed;
neither change alters the fitted coefficients or inference formula. The adapter
does not refit the model.

## 3. Public API

```python
from api.operator_api.op_latency_predict import op_latency_predict

request = {
    "op_name": "MoeDistributeDispatchV3",
    "backend_type": "theo",
    "target": {"type": "builtin", "arch": "950DT_9582"},
    "input_dict": {
        "computer_comm_fuse_model": {
            "case": {
                "case_id": "new-v3-dispatch-ep2-b48",
                "family": "V3",
                "P": 2,
                "B": 48,
                "H": 4096,
                "K": 4,
                "E": 14,
                "N": 48,
                "dtype": "BF16",
                "G": 96
            }
        }
    },
    "extra_param": {"computer_comm_fuse_model_latency_target": "critical"}
}

result = op_latency_predict(request)
print(result["latency"])
print(result["tiling_info"]["computer_comm_fuse_model"]["stage1_us"])
print(result["tiling_info"]["computer_comm_fuse_model"]["e2e_us"])
```

The equivalent CLI query is:

```bash
python scripts/query_computer_comm_fuse_model.py \
  --op MoeDistributeDispatchV3 \
  --case-json examples/computer_comm_fuse_model/new_v3_dispatch_ep2_b48.json \
  --target critical
```

For a concise response, append `--summary-only`. Use
`--include-feature-ledger` only when debugging the generated 48 rows.

## 4. Case contract

### Required fields

| Field | Meaning | Rule |
|---|---|---|
| `P` / `ep` | Expert-parallel rank count | Must match one of the seven trained domains |
| `B` / `batch` or `tokens_per_rank` | Per-rank token count | Positive and uniform across ranks |
| `H` / `hidden` | Hidden dimension | Positive integer |
| `K` / `top_k` | Top-K | Positive integer, `K <= E` |
| `E` / `experts` | Total experts | Required for Case validation; must be divisible by `P` |
| `N` / `aiv` | Active AIV count | Must equal 48 |
| `dtype` | Activation dtype | `BF16` or `FP16`; V2 auto-generation is BF16-only |

If `tokens_per_rank` is supplied, it must contain exactly `P` equal positive
integers. If `B` is also supplied, it must equal every entry. If `G` is
supplied, it must equal `sum(tokens_per_rank)`; an independent global-batch
override is rejected.

`node_ids` is optional. If omitted, TileSim derives the trained balanced,
contiguous rank-to-node placement. If supplied, it must have balanced rank
counts and contiguous node blocks. Supplied `nodes` and `node_scale` must
agree with the selected trained domain.

### Frozen Computer-Comm-Fuse-Model domains

| Operator | P / EP | Node scale | Nodes | Computer-Comm-Fuse-Model domain |
|---|---:|---|---:|---|
| V2 Dispatch | 16 | double | 2 | `V2_D16_DISPATCH` |
| V2 Dispatch | 32 | four | 4 | `V2_D32_DISPATCH` |
| V2 Combine | 32 | four | 4 | `V2_C32_COMBINE` |
| V3 Dispatch | 2 | single | 1 | `V3_SINGLE_DISPATCH_EP2` |
| V3 Dispatch | 4 | single | 1 | `V3_SINGLE_DISPATCH_EP4` |
| V3 Combine | 2 | single | 1 | `V3_SINGLE_COMBINE_EP2` |
| V3 Combine | 4 | single | 1 | `V3_SINGLE_COMBINE_EP4` |

The only supported target is `950DT_9582` in the current release.

### Metadata semantics that must not be changed

- **V2 `E`:** the Case must supply `E` so that `K <= E` and `E % P == 0`
  can be validated. However, all 100 V2 training metadata rows have `E`
  missing. TileSim therefore intentionally passes `E=None` to Computer-Comm-Fuse-Model for V2,
  preserving the trained Missing-E fallback. The response provenance records
  this distinction.
- **V3 `E`:** the V3 training metadata contains real `E`; TileSim passes the
  supplied expert count through to Computer-Comm-Fuse-Model.
- **AIV:** all 278 training metadata rows use `N=48`; other values are rejected.
- **`q` is not a synonym for the `quantized` contract flag:** all 100 V2 training
  metadata rows use `q=1`, including the BF16/BF16 category; all V3 rows use
  `q=0`. TileSim preserves this family-specific fitted-feature value.
- **Global batch:** `G` is derived from `sum(tokens_per_rank)` and cannot be
  independently overridden.
- **Quant/dtype categories:** V2 unquantized and V3 categories are bound to
  the frozen training schema, not guessed from arbitrary strings.

### Quantized V2

Non-default V2 quant/dtype categories require exact frozen categorical
metadata under `model_metadata`. The `quantized` flag must agree with the
operator-side quant category; V2's fitted `q` feature remains 1 in both the
default BF16 and non-default categories:

```json
{
  "case_id": "new-v2-dispatch-ep16-int8",
  "family": "V2",
  "P": 16,
  "B": 8,
  "H": 4096,
  "K": 2,
  "E": 64,
  "N": 48,
  "dtype": "BF16",
  "quantized": true,
  "model_metadata": {
    "quant": "('int8', 'bf16')",
    "dtype": "('DT_BF16;INT32;DT_UNDEFINED;DT_UNDEFINED;DT_UNDEFINED', 'INT8;FLOAT;INT32;INT64;INT32;INT32')",
    "dx": 1,
    "do": 1,
    "q": 1,
    "scale_bytes": 0
  }
}
```

Do not replace these category strings with informal labels. The frozen model
uses literal categorical one-hot names. Quantized V3 is not part of the
current training coverage.

### Rejected inputs

The current Computer-Comm-Fuse-Model training contract does not support nonzero `Ps`,
`shared_experts`, GroupSend, nonuniform per-rank batches, unbalanced or
interleaved rank-to-node placement, unsupported EP/node-scale combinations,
or arbitrary measured route matrices. These inputs fail closed rather than
silently producing a prediction.

### Training-support diagnostics

Every prediction includes `tiling_info.computer_comm_fuse_model.training_support`. The check uses the
242 training-split metadata rows (not validation/test rows) and performs
per-domain univariate numeric min/max checks plus exact membership checks for
the trained `quant` and `dtype` categories. It does not block inference.

Possible statuses are:

- `MARGINAL_IN_RANGE`: checked metadata fields are within the corresponding
  domain's training min/max bounds and categorical values were observed.
- `MARGINAL_OOD`: one or more checked fields are outside those bounds or use an
  unseen category. The model prediction is still returned and explicitly
  marked as extrapolation.

This is a marginal diagnostic only: it does not detect unseen combinations
inside individual feature ranges, and `MARGINAL_IN_RANGE` is not an accuracy
guarantee. Missing model metadata is not checked; in particular, V2 `E` remains
missing in the fitted model metadata and is not incorrectly treated as an OOD
feature. The profile is bundled as
`ops/theo/common/computer_comm_fuse_model/model/training_support.json` and SHA256-verified.

## 5. Feature-generation semantics

The single production generator is
`ops/theo/common/computer_comm_fuse_model/feature_generator.py`. Its physical formulas are a
direct port of `fit_rc4.py::physical(c, comm)` and preserve the source's two
passes:

1. `physical(case, False)`;
2. `physical(case, True)`, with last-write-wins merging for duplicate physical
   feature keys.

The generated ledger contains 40 physical feature rows and 8 communication
feature rows. Structural zeros represent absent feature keys in the original
operator-specific branch; they are not measured zero work.

The communication features use:

- expected uniform route counts from `fit_rc4.py`;
- balanced contiguous rank placement;
- `intra_peers` carried by the MTE3 physical row and checked by Computer-Comm-Fuse-Model runtime.

An exact runtime route matrix is not consumed by this model. The result
therefore represents the Computer-Comm-Fuse-Model trained expected-route scenario, not a prediction
conditioned on a measured or skewed routing assignment.

The response includes the generator source hash, feature-ledger hash,
feature counts, metadata bindings, topology assumptions, and
`native_dsl_feature_parity_certified=false`.

## 6. Output semantics

- `latency`: the selected Stage 2 E2E prediction in microseconds.
- `tiling_info.computer_comm_fuse_model.stage1_us`: all four Stage 1 pipelines (`mte2`, `mte3`,
  `scalar`, `vec`) for `mean`, `persistent`, and `critical`.
- `tiling_info.computer_comm_fuse_model.e2e_us`: all three Stage 2 targets.
- `tiling_info.computer_comm_fuse_model.selected_latency_target`: the target used for `latency`.
- `tiling_info.computer_comm_fuse_model.feature_generation`: provenance for new-Case inference.
- `kernel_launch_overhead`: zero; TileSim does not append a generic launch term
  to the already-calibrated Computer-Comm-Fuse-Model E2E duration.
- Compute workload, GM volume, memory volume, and non-Computer-Comm-Fuse-Model component fields are
  not predicted by Computer-Comm-Fuse-Model. TileSim's generic response schema currently serializes
  some of these as numeric `0` or empty objects by default; the
  `response_metric_availability` map marks them as unavailable, not measured
  zero-work/zero-byte values.

A new-Case response is an online model prediction, not a new profiling
measurement. Historical Computer-Comm-Fuse-Model validation accuracy does not establish accuracy
for every possible out-of-distribution Case.

## 7. Source-derived DSL front-end integration (2026-12-03)

All four THEO operators lower a source-derived, partial A5 DSL to TS-MIR,
run the native MIR verifier, and bind resolved tensor shapes/dtypes to the
unchanged RC4 feature generator. Unsupported source branches or MIR failures
are rejected. The frozen predictor remains the only returned E2E latency
source; raw instruction counts are not substituted for its fitted proxies.
See [current DSL integration and validation](computer_comm_fuse_model_dsl_integration_20261203.md)
for source evidence, branch scope, incomplete ENG validation and reproducible tests.

## 8. Scope boundary

This delivery completes **Computer-Comm-Fuse-Model Case-level online inference inside TileSim**:
Case metadata → automatic RC4 feature generation → frozen Computer-Comm-Fuse-Model inference →
TileSim result.

It does not claim complete Ascend C source → DSL → MIR → TileOp/VF → Computer-Comm-Fuse-Model
feature parity, compiler/ELF validation, or full A5 Skill acceptance. Native
DSL/VF workload extraction is a separate workstream and is not substituted
for the Computer-Comm-Fuse-Model fitted features in this release.

The precomputed 278-case release catalog is not routed through this endpoint.
This avoids presenting catalog predictions and online Case-to-feature
predictions as though they were the same calculation.

## 9. Verification

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q tests/ut/ops/theo/test_computer_comm_fuse_model.py

PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q tests/ut/ops/theo/test_computer_comm_fuse_model_cli.py

python scripts/query_computer_comm_fuse_model.py \
  --op MoeDistributeDispatchV3 \
  --case-json examples/computer_comm_fuse_model/new_v3_dispatch_ep2_b48.json \
  --target critical --summary-only
```

The tests exercise all seven trained domains, V2 Missing-E and q semantics,
quantized V2 categorical binding, target selection, and fail-closed validation.
A supplemental validation evidence bundle records the 278-case adapter
parity run: generated metadata, all 40+8 features, and all Stage 1/Stage 2
predictions matched the frozen input metadata path with zero mismatches.
These are software checks; no NPU is required.

## 10. TileSim hardware parameter adjustment

The fitted coefficients remain frozen. By default, the adapter derives four
Stage 1 pipeline multipliers from the selected TileSim `ArcConfig` and then
recomputes Stage 2 from the adjusted Stage 1 matrix. The bundled
`950DT_9582` profile is the model reference and therefore produces identity
factors; a custom same-SKU profile can be used for controlled hardware
what-if analysis. Cross-SKU prediction remains unsupported.

The adjustment covers only the local GM→UB share of MTE2, the local UB→GM
share of MTE3, and the nominal AIV clock ratio for Scalar/Vector. Remote
Window/HCCL paths, AIC/Cube, cache capacity and instruction-level A5 timing are
not adjusted. These factors are TileSim-config-relative estimates, not new
hardware measurements. See
[Hardware Parameter Adjustment](computer_comm_fuse_model_hardware_calibration.md)
for equations, controls and limitations.
