# Validation Workflow For Ascend C A2/A3

## L0-L6 Order

Validate in this order. Do not skip to latency while earlier layers are wrong.

| Level | Question | Evidence |
|---|---|---|
| L0 case | Are source, TileSim, and profiling running the same case? | shape, dtype, layout, attrs, branch, tiling key |
| L1 core/tiling | Are blockDim, active cores, tile sizes, and loop counts aligned? | host tiling, wrapper symbols, TileSim summary, profile metadata |
| L2 task/topology | Do tasks/stages, CV groups, lanes, pipes, and dependencies match? | TileSim SubTaskGraph/trace, source `taskId`/flags, CAModel timeline |
| L3 instruction count | Are simulated instruction/TileOp counts explainable from source? | TileSim op counts, CAModel instruction counts, source lowering |
| L4 data volume | Are bytes per memory path aligned? | TileSim transfer csv, msprof memory csv, CAModel instruction/data fields |
| L5 pipe time | Are per-pipeline times reasonable after L0-L4 match? | raw per-pipe csv, de-overlapped CAModel intervals, TileSim pipeline csv |
| L6 E2E | Is end-to-end latency/overlap reasonable? | kernel latency, Chrome trace, resource busy/idle, wait cycles |

Correctness-sensitive layers are L0-L4 plus dependency direction. Timing layers are L5-L6 and usually belong to TileOp costmodel, microarchitecture config, or eval overlap modeling.

## Dependency Validation

Check two layers:

1. Local TileSim DAG:
   - graph is acyclic;
   - every `pop` has a matching prior `push`;
   - producer and consumer token domains match;
   - RAW/WAR/WAW directions are correct;
   - resource serialization does not introduce false cross-CV dependency.

2. CAModel/source comparison when possible:
   - compare SetFlag/WaitFlag and pipeline order with source;
   - compare event intervals only after stripping unrelated scalar/prologue where needed;
   - if CAModel lacks explicit dependency edges, compare implied order from pipeline intervals and instruction sequence.

If CAModel cannot expose a dependency relation directly, mark it `source-backed local check only`, not `PASS against CAModel`.

## Raw Data First

Prefer raw data:

- TileSim: `machine_trace.json`, `chrome_trace.json`, summary JSON/CSV, pipeline CSV.
- msprof op: raw pipeline utilization/memory CSV and run metadata.
- CAModel: `trace.json`, `visualize_data.bin`, instruction dumps/summaries, simulator logs.

Do not base conclusions only on a human-written summary. Summaries can be used as an index, not the sole evidence.

## Core Count Pitfalls

- Device maximum cores, launched blockDim, and active compute cores are different quantities.
- For mixed CV kernels, `MixBlockDim` may correspond to AIC count for pure AIC behavior or AIV count for vector-dominant launch depending on the source/runtime contract. Confirm from host tiling and profile metadata.
- Do not compare TileSim full-grid traces to CAModel `<<<1>>>` single-block traces unless the purpose is explicitly single-block validation.
- If profile only captured one block, either run TileSim in matching single-block mode or recollect profile with real blockDim.

## Timing Pitfalls

- CAModel visible interval may include scalar/prologue/epilogue before TileSim's first modeled TileOp.
- CAModel per-pipeline union time can include overlap. For single-pipeline duration comparison, de-overlap intervals carefully.
- MTE2/MTE3/FIXPIPE timing should not be calibrated before bytes and instruction counts match.
- If data volume matches but time does not, check bandwidth curve, cache/L2 hit assumptions, issue interval, outstanding depth, and fence behavior.
- If VEC count/data match but time does not, check the CCE intrinsic sequence and micro-benchmark curve before changing operator DSL.

## Issue Report Template

```text
Case:
  source:
  tilesim:
  profile:
Architecture:
  product/source_arch_tag/tilesim_arch:
L0:
L1:
L2:
L3:
L4:
L5:
L6:
First failed layer:
Likely owner:
  [ ] DSL/source
  [ ] wrapper/tiling/core mapping
  [ ] eval/dependency
  [ ] TileOp lowering
  [ ] TileOp costmodel
  [ ] profiling artifact
  [ ] unsupported behavior
Next action:
```
