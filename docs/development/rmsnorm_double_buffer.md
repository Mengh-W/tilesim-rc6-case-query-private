# RmsNorm A5 buffer lifetimes

The implementation uses master's native VF (vector instruction function) bodies
in `ops/eng/rms_norm/a5/normal.py` and `split_d.py`. The dispatcher in `dsl.py`,
tiling decisions, predicates, arithmetic and datatype specialization stay on the
master implementation. This change describes buffer addresses and lifetimes.

NORMAL allocates two slots for X, Y and rstd. Batch
`i` addresses slot `i % 2`, using the full allocated stride even for a short
last batch. Gamma is loaded once. The partial reduction scratch is used only
inside the reduction VF; the following Newton VF consumes the sums. Neither
scratch buffer participates in DMA, so each has one slot shared across batches.

SPLIT_D rotates X, gamma, Y and rstd. The X slot follows the former-pass transfer
ordinal; the latter pass continues after the former transfers. Gamma and Y use
their own allocation sequences across chunks and rows. Reduction scratch stays
single-slot and retains its existing data dependencies.

Each VF opts into `bound_memory_regions=True`, supplied by the separate VF
memory-dependency PR. Its loop-bounded memory effects allow prefetch into an
unused slot and retain RAW (read after write), WAR (write after read) and WAW
(write after write) waits when a slot is reused. DMA output waits for the VF
that produces that output. No measured latency or report-case identifier enters
this logic.

Validation keeps input values, native instruction bodies and hardware parameters
fixed. Generic dependency tests use one AIV, three chunks, two slots and two rows
per chunk. Native tests cover NORMAL/SPLIT_D, supported dtype pairs, exact and
tail chunks, and VFSim 0.5 execution. Numerical tests obtain symbols from the
normal operator entry, run three/five rows with two rows per batch, and compare
both Y and rstd against NumPy, including slot sequence 0/1/0. These are model and
instruction checks; hardware comparison uses the separately retained captures.
