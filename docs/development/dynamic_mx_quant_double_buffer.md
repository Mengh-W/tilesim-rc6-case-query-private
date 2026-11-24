# DynamicMxQuant native queue buffering

The Arch35 BF16-to-FP4 tail-axis branch has depth-two input, packed-output and
scale-output queues (`DB_BUFFER = 2` in `dynamic_mx_quant_common.h`). The model
keeps master's native VFSim 0.5 instruction bodies and tiling decisions.

Each AIV alternates between slots 0 and 1. With the tiling limit of 1480
blocks, each input slot holds 47,360 BF16 elements, and each packed Y slot
holds 23,680 bytes. Each scale slot holds 1,536 bytes after rounding the
block limit up to a multiple of 128 scales. VF and DMA use the same slot
base. For a single AIV processing [185, 512], the three scale transfers
read UB offsets 0, 1536 and 0 and copy 992, 992 and 976 bytes, respectively.
Max-exponent and reciprocal-scale scratch remain single-slot with unshifted
indices; their vector-pipeline dependencies preserve reuse ordering.

`bound_memory_regions=True` uses the separate frontend dependency fix. Adjacent
slots can overlap; reuse retains WAR/WAW waits, and output copies retain RAW
waits on their producing VF. No scheduler rule, bandwidth parameter or
shape-specific exception is added by this operator PR.

Tests use the 9579 configuration, SDCM and VFSim 0.5 with fit/fallback disabled.
One/two AIVs cover single/multiple chunks, exact/tail chunks and rank-three input.
Checks include per-copy bytes, producing VF dependencies, absent cross-slot
hazards and required same-slot hazards. Full-suite integration and the 65-case
replay are recorded separately with their source commits and dependency version.
