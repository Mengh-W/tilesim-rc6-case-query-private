# GM stores with separate HIT and MISS curves

With `shared_hbm.write_l2_hit_probability=h`, a store of D bytes with a configured
source→L2 curve uses source→GM for `(1-h)D` and source→L2 for `hD`.
Each path is queried with its own payload,
original burst count, strides, instruction and active core count. Curve query
burst lengths round up to one byte; accounted traffic retains exact fractions.
Absent fractions create no branch. h=0 preserves the original path exactly.

Branches progress independently under the HBM and L2 write limits for the issuing
core. Only the MISS branch consumes the chip HBM budget. Completion waits for both.
Neither a full-MISS residual nor its native duration is restored after splitting.
The native join service is max(branch service); completion is max(branch complete).
For compound copies, the original internal-overlap scale and non-transfer residual
are preserved while updating the affected write costs.

The evaluator retains one common startup phase per COPY: native join completion
minus join service. This matches the uncontented completion maximum, but does not
model distinct per-branch startup windows. Busy time remains service including
contention, with common startup excluded. Trace `store_curves` records both path
costs, requested bytes and rounded curve-query bytes. This is a timing model,
not an assertion that the PMU busy window or hardware write-hit rate is identical.

UB writes with a positive hit fraction require a UB→L2 curve. On 910B1, L1
and L0C each have a separate HIT curve. On 950PR_9579, L0C has only the GM
curve, so each active FIXPIPE write branch uses the original store service time
before the scheduler applies its HBM or L2 write limit.

The 910B1 regression in `test_store_path_curves.py` checks the completion time
and HBM/L2 byte counts for a 128 KiB L1 store at 0%, 50% and 100% hits.
The synthetic tests use constant MISS20/HIT100 GB/s, chip1600,
one explicit group, disjoint stores and no startup/compute unless named.
They check 0/50/100% endpoints, slower HIT, dependency join, original descriptor
geometry, compound stores, unequal startup and odd-size conservation.
Existing write-cap tests cover one/two AIV lanes, quota recovery, independent
groups, chip caps, and L2 exclusion. These are software model tests, not hardware
calibration. AddRmsNorm replay comparisons live in the external report workspace.
