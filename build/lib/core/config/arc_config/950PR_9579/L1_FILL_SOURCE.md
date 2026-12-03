# L1 scalar initialization (2026-10-23)

HiVM `vbrc` with a scalar source and rank-one L1 destination lowers to
`set_l1_2d_<dtype>`. In AscendNPU-IR,
`bishengir/lib/Dialect/HIVM/IR/LibraryFunctionOpInterface/LibraryFunctionOpInterfaceImpl.cpp`
selects this symbol. The implementation in
`bishengir/lib/Template/lib/RegBase/Cube/compat/DMA/Cbuf/set2d.cpp`
issues one `create_cbuf_matrix` with repeat=1 and
block_number=ceil(destination_bytes/32). This is a write-only AIC L1
initialization. There is no source allocation, GM/L2 read, or AIV VEC work.

The dedicated `l1_fill_950PR_9579.json` profile was measured on A5 Ascend950PR
with CANN 9.1.0, compiled for `dav-c310-cube`. Both FP16 and BF16 instructions
were measured directly. No other architecture inherits this profile.

The profile was derived from a one-AIC probe with seven trials per block
count (1, 16, 128, 512, 1024, 2048), iteration count (1024, 65536), and
fill/empty mode. The host synchronizes before stopping its monotonic clock.
One-off probe sources and raw samples are archived separately from the
runtime repository. The original sample CSV SHA-256 digests are:

- FP16: `cc7bdece557eea1c4a5875207b6a9f600d23aac57a82a293be12aacfcc4385f3`
- BF16: `dd8bea6fc92bf5ecf168a29fef577d834adaed10ec87ba265c1dcd34dfd5dcf3`

Each CSV contains 168 measurement rows. For every size and dtype:

    latency_us = ((median(fill_65536) - median(fill_1024))
                 - (median(empty_65536) - median(empty_1024))) / 64512

The empty kernel executes the same loop and PIPE_ALL barriers. Differencing
iteration counts removes fixed launch overhead; subtracting the empty-loop
slope removes loop/barrier cost. `sys_ticks` is retained as independent raw
evidence but is not treated as core cycles or converted using an assumed clock.
All runtime API return codes are checked. The successful host uses legacy
AICUBE registration; an exploratory new-registration launch failed before
measurement and its output is not used.

The model interpolates measured points from 32 B through 64 KiB; larger fills,
other dtypes and other architectures remain unsupported. 16/32/64 KiB are measured
points. At these three sizes, FP16 costs are
0.0504211/0.0891120/0.1666538 us; BF16 costs are
0.0502857/0.0890634/0.1666661 us. The fixed 37-case inputs do not execute
L1_FILL, so their end-to-end results do not validate this instruction's cost.
Actual fill execution is covered separately by the instruction probe and smoke test.

Registry status is **approximation**, not accuracy-validated REAL. The probe
measures isolated completion latency, includes any synchronization residual
not canceled by the empty loop, and does not characterize simultaneous
multi-core contention or issue throughput. Strict costmodel-status evaluation
must reject it. Non-strict runs can execute with explicit approximation
metadata. No whole-operator profiler measurements were used to tune this model.
