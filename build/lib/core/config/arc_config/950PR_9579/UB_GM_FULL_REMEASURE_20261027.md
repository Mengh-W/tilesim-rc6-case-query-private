# UB→GM MISS full-grid huge-page calibration — 2026-10-27

This supersedes the temporary 2026-10-26 calibration that used only 32 KiB.
The old 32 KiB results/configuration and previous operator-report configurations
are retained separately. No operator case was used to fit this bandwidth curve.

## Reference and measured grid

The input is the UB→GM MISS page of `bandwidth_950pr_9579_v9.html`, SHA256
`42a3698fd5a63de9e663b6a047c799dab82a7a6f59039c2c00286af678719533`.
It has exactly 101 transfer sizes from 128 B through 212,992 B, at 29 AIV
counts: 1 and every even count from 2 through 56. All 2929 groups were
remeasured, each with the original 1 host warmup + 5 formal launches.
The 14,645 formal samples are retained. Per-launch bandwidth is calculated
first; its five-sample median is the point used for calibration, matching v9.

AIV means a physical vector execution core. All requests are AIV-only,
uint8, one aligned contiguous burst, gap=0, sequential destination progression.
The exact iteration count R for each D/N pair is copied from v9, not retuned.
Total unique output payload is at least 256 MiB over participating cores.
Per-core destination pitch is `round_up(R*D,256)+256`; target addresses do
not wrap. The final completion drain is retained; no per-copy wait was added.

## Page policy and unchanged measurement code

The reference host explicitly used ACL_MEM_MALLOC_NORMAL_ONLY; actual
historical page sizes were not queried. The whole v9 file also contains
HUGE_FIRST read routes, so it does not use a uniform NORMAL_ONLY policy; those historical actual
page sizes remain unverified.
This new host uses ACL_MEM_MALLOC_HUGE_ONLY, rounds physical allocations
to 2 MiB and at least 4 MiB, and checks every allocated page plus each tail
with aclrtPointerGetAttributes. All three allocations must return 2 MiB pages.
Logical sizes, data preparation, per-launch output sentinel, source reuse,
launch geometry and full-output byte validation remain unchanged.

`kernel.cpp` and `drain.hpp` are byte-for-byte equal to reference sources.
The original bisheng dav-c310-vec, -O2, CASE_ID=11, CACHE_CTL=4 options are
retained. The host diff adds allocation policy/rounding and page auditing.

For each launch, `b=D*R/(max_i(end_i)-min_i(start_i))` in decimal GB/s per
AIV, using the profiler-reported HWTS tick (1 ns). Total effective bandwidth
is N*b. The window contains loop issue, target completion and launch skew;
initial source loading, host operations, result readback and record writes
are outside it. It is a COPY common completion window, not MTE3 active time.
The preceding 32 KiB active-time experiment is not pooled into these data.

The original STORE cache_ctl=4, initialization and no-external-clear protocol
are retained. Raw whole-kernel local L2 write hit/miss/victim counters are
kept as reported; their ratio is not a byte-residency measurement in this mode.
Allocations are reused within a capture. No cold-TLB claim is made.

## Environment and acceptance

New data use 950PR device 1, CANN 9.1.0, shared and not frequency-locked;
v9 reference points use device 0. Device snapshots and recorded frequency
are archived. This is not a simultaneous paired test isolating page size
from device/time effects.

The original native-process, host/summary launch, Stream/Task metric, core
count, timestamp, positive write-counter and correctness checks are retained.
Every accepted group has a complete warmup plus all 5 valid formal launches
in one capture; the first complete valid group is selected. Rejected captures
are retained, without combining formal samples from different attempts.
Initial pilot/retry batches and short single-copy timeout diagnostics are
separate evidence. They are not pooled into calibration.

Captured invalid launches: 2350. The raw
failure reasons, before/after state, native profiles, output records and source
hashes are in the artifact directory. Large failed output dumps remain in the
remote directory with size/SHA256 listed in capture_audit.json; their byte
contents are not needed to replace any accepted data.

## Curve and validation

The original per-count formula is unchanged: `b=min(D/t0,B)`, returning N*b.
B is an empirical per-core plateau; t0 is an effective small-copy time in ns.
Both parameters now use all 101 measured sizes per measured N. These are
model parameters, not separately isolated silicon latency/peak specifications.

The original fitting routine is archived and reproduces all 29 v9 parameter
pairs to relative difference <3.3e-9. It minimizes soft-L1 log residuals,
f_scale=0.04, retaining every point and the original bounds. A generic seven-start
search replaces the original single start to escape flat-gradient plateau
solutions: the original median small-size time, half/twice that value, and
the first four training-size D/y times. The same rule is applied to every
count and every validation fold; held-out sizes never enter the starts. All input
sizes are multiples of 128 B, so its quantized expression equals the existing
linear/plateau runtime formula on this grid.
Five interleaved whole-size folds use the same original validation method.

Training MAPE: 2.240185%; P95: 10.080337%;
maximum: 49.901954%.
Size-fold validation MAPE: 2.297326%;
P95: 10.242262%; maximum: 49.983882%.
Configured measured points with absolute error <10%: 2781/2929.
All signed per-point residuals and raw sample ranges are retained. Regression:
894 passed, 5 skipped in 5.44s. Unit/regression checks validate software; measured-point residuals and
size-fold errors express calibration accuracy.

Unmeasured odd counts retain existing bandwidth interpolation between
neighboring measured counts. Other sizes and multi-burst/strided geometries
are not newly measured. No curve-family or operator-specific tuning was added.
Other transfer paths, HIT curves, shared-HBM quotas and memory parameters are
unchanged. The separate 950DT calibration remains frozen.

## Reproduction artifacts

Workspace-relative artifact directory: `ub_gm_full_remeasure_20261027/`.
Remote: `/home/z00835067/ub_gm_full_remeasure_20261027`.
`contract.json`, `manifest.jsonl`, original reference data, host diff, original
fit replay, source/build digests, captures and accepted/rejected samples permit
recomputation. `snapshot.json` has all accepted formal repeats, `comparison.csv`
and `predictions.json` have every observed/fitted point, and the self-contained
`REPORT_UB_GM_MISS_FULL.html` has all-size/all-count plots and coverage matrix.

For later operator replays use
`cold_l2_reproduction_20261023/configs/ub_gm_full_huge_128MiB/950PR_9579.yaml`.
The 65-operator report is unchanged until it is actually rerun with this config.
