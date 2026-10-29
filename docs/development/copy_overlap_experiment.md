# COPY request/service overlap

COPY overlap is enabled by default in `EvalConfig`, `OperatorExtraParam`, and
operators that omit extra parameters. Set `copy_overlap=False` to reproduce
completion-serialized scheduling. It works with SDCM, L2 off, manual role/global
HIT configuration, and local occupancy modes off/record/enforce. SDCM's own
configuration validity checks still apply.

The scheduler covers COPY, DATA_COPY, DATA_COPY_PAD, FIXPIPE and LOAD_DATA on
all configured physical paths, including instruction-specific bandwidth
curves. It does not require an exact measured N: the bandwidth predictor's
existing interpolation applies. This does not invent missing curves or extend
core counts outside a bandwidth model's supported domain. Local-to-local
requests retain the existing core_count=1 timing convention.

## Approximate service split

For a physical bandwidth request with burst length L and completion T:

- Evaluate T_full using the original request and T_half with length floor(L/2).
  Burst count, strides, core count, instruction and cache probability are kept.
- Estimate S = (T_full - T_half) / (1 - floor(L/2)/L).
- Clamp positive S to T_full. For L<=1 or a nonpositive/nonfinite increment,
  keep the entire completion time as service.
- Delay = T_full - S. For affine T = startup + bytes/bandwidth this removes
  startup exactly; for nonlinear, quantized or nonmonotonic curves it is only
  a heuristic. No hardware issue interval is inferred from this secant.

HIT/MISS uses the current blended curve, including online SDCM probabilities.
For APIs containing multiple transfers, split each physical request while
retaining other instruction costs. Without physical bandwidth descriptors
(e.g. a vector COPY fallback), retain full time as service. A single isolated
COPY retains its original completion time; enabling overlap does not guarantee
speedup for a particular path or size. The curve parameters themselves are
unchanged.

The half-size query may be outside a fit's measured size range, just as other
uses of that fit may extrapolate. Neither split is independently calibrated.

## Scheduling and accounting

Only same-resource order edges between transfer events become issue edges,
released at predecessor start. RAW, WAR, WAW, explicit sync and channel edges
still release at completion. Each resource has a FIFO service calendar,
preserving completion order. SET_FLAG conservatively waits for its completion
frontier. HiVM flags with explicit source/destination pipelines keep their
existing pipeline-scoped completion edges; managed cross-core channels also
retain their dedicated dependencies. They do not acquire a whole-task fence.
Local capacity enforcement delays issue until space is available;
ready consumers can release space before declaring a capacity deadlock.

Issue interval is zero; in-flight capacity is unbounded. Shared contention is
represented only by the configured static core-count curve, not a dynamic
arbiter. These approximations are intentionally retained. SDCM still updates
cache history atomically at issue. Overlap forces full-core chronological
scheduling, disabling critical-core-only evaluation and subtask profile replay;
large simulations may consume more CPU time and memory.

Trace `start/end` denote request issue/completion and may overlap.
`copy_pipeline` records delay, queue wait, service start/end and service time.
Pipeline component totals and `cycles` count service time (using the original
costmodel's clock conversion), not hardware PMU measurements. Do not sum
request lifetimes to obtain busy time. `tuning_result.copy_overlap` records the
approximation, scope and accounting conventions.

## Validation

Regression tests cover all transfer API opcodes, multiple paths, instruction
curves, interpolated core counts, blended HIT/MISS, bandwidth scale, default
on and explicit off, SDCM/non-SDCM, all local occupancy modes, capacity release,
RAW/WAR/WAW, partial destination overlap, FIFO and completion barriers/flags.
Real VfSimulator FA tests check physical bytes, compute stages and dependency
release boundaries with default overlap enabled.

Install the current VFSim package as described in
[the HiVM dependency guide](../../third_party/patches/README_HiVM.md),
then run from the TileSim repository with the same Python environment:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest -q \
  tests/ut/core/backend/evaluation \
  tests/ut/core/backend/tile_op_costmodel/test_copy_timing.py \
  tests/ut/ops/engineering_model/test_flash_attention_a5_functional.py
```
