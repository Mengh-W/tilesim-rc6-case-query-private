> Historical 32 KiB-only trial; superseded by [full-grid calibration](UB_GM_FULL_REMEASURE_20261027.md).

# UB→GM streaming write remeasurement (2026-10-26)

The UB->GM `percore_linear_plateau_v1` curve now uses measured 32 KiB
streaming-write payload bandwidth at every AIV count N=1..56. The model
formula remains `b=min(D/t0,B)`, returning N*b aggregate GB/s. This updates
only B. All 29 existing t0 values are unchanged. For the 27 newly explicit odd
counts, t0 is the harmonic interpolation of the previous neighboring t0 values,
consistent with the previous linear small-copy bandwidth slope. No operator
latencies were used for calibration.

Measurement contract:
- Ascend950PR_9579 device 1, CANN 9.1.0, 28 AIC / 56 AIV; shared and not frequency-locked.
- AIV-only pure writes, 32 KiB DataCopy operations, contiguous destination,
  256 MiB working set per participating AIV; total timed payload approximately 4 GiB.
- NORMAL cache hint and streaming working set; no external ClearL2Cache,
  matching the final HBM protocol in the reference A5 bandwidth report.
- HUGE_ONLY allocations, minimum underlying allocation 4 MiB, all queried
  pages actually 2 MiB; allocations reused across calls.
- 10 warmup + 10 formal launches per condition, rotated/reversed order;
  full raw samples retained, no removal of slow samples.
- Same-preparation background control for each N and sample. Primary active
  time is max over participating logical blocks of (MTE3 payload cycles minus
  matched background cycles) / recorded AIV frequency, then averaged over
  ten launches. Payload / average time is the reported aggregate bandwidth.
- Whole-window payload throughput from max(end)-min(start), per-core intervals,
  physical IDs and start skew retained separately. Native profiler IDs and
  get_coreid() have different encodings and are not equated.

Acceptance: all 560 formal payload samples passed native counters, output,
request-volume and clock checks. Eight complete scan groups passed on their
first attempt. Per-count population-CV <= 5% was required; maximum observed
CV was 2.239%. Two initial clock-gated pilots aborted and the subsequent
1-core pilot had 19.027% CV: these are retained diagnostics, not calibration
points. The host/runtime outer event clock check was replaced by an independent
native-core-cycle clock audit after outer duration was found to diverge from
kernel active time; the initial failure evidence is retained. Every accepted
capture verifies SYS_CNT against AIV cycles / recorded frequency (~1 GHz).

L2 write-request hits are about 50%, as in the reference streaming test. This
is request-level PMU evidence, not a proof that half of bytes terminate in L2
or a measurement of pure HBM-device byte bandwidth. The legacy path key
UB->GM/MISS now denotes this streaming-write effective bandwidth. The model's
separate fixed 50% write-byte split is unchanged. An independent endpoint
capture at N=1/56 verifies SMMU requests=hits+misses and shows reused/hot
translation, not cold-TLB behavior.

Validated new size: 32 KiB. The small-copy latency parameter is inherited,
not remeasured. Other transfer sizes retain the model's plateau extrapolation;
no new accuracy claim is made for their shape. Other paths, read curves, L2
HIT curves and shared HBM/per-core quotas are unchanged.

Artifacts (workspace-relative):
`ub_gm_miss_remeasure_20261026/` contains contract.json, source and binary,
source_manifest.json, all raw and rejected captures, selected.json,
formal_samples.json, physical_mapping.json, results.csv/results.json,
measurement_validation.json and config_update.json. The portable result is
REPORT_UB_GM_MISS.html. Remote run directory:
`/home/z00835067/ub_gm_miss_remeasure_20261026`.

The previous report configuration remains frozen. For new report simulations,
use `cold_l2_reproduction_20261023/configs/ub_gm_stream_remeasure_128MiB/950PR_9579.yaml`.
The 65-operator report has not been regenerated with this new calibration.
