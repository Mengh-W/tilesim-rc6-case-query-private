---
name: a5-microapi-mapping
description: Map A5/Arch35 Ascend C RegBase helper APIs and AscendC::MicroAPI calls to TileSim VF instructions, using local ops-nn source, CANN package inspection, and CAModel traces.
---

# A5 MicroAPI Mapping Skill

Use this skill when modeling A5 / Arch35 RegBase code in TileSim and you need to decide whether a source API is a high-level helper, an AscendC MicroAPI primitive, or a VF/micro-instruction candidate.

Read the reference first:

- `docs/reference/a5_microapi_to_micro_instruction_mapping.md`

## Goal

Convert source code such as:

```cpp
LoadRegForDtype<float>(xFp32Tmp, x1Reg, preg, offset);
Mul(mul1Reg, x1Reg, rstdReg, preg);
DataCopy<T, StoreDist::DIST_PACK_B32>(dst, yReg, preg);
```

into an explicit TileSim VF sequence:

```python
T.vinst.vlds(x1Reg)
T.vinst.vmul(mul1Reg, x1Reg, rstdReg)
T.vinst.vcvt_f32_to_f16(tmpReg, yReg)
T.vinst.vsts(tmpReg)
```

or into `T.vinst.vplaceholder(...)` when the source operation is real but the current VFSim / TileSim instruction set cannot execute it.

## Evidence Order

Use evidence in this order:

1. Local operator source, especially `ops-nn/norm/**/arch35/*.h`.
2. Local shared helper source, especially `ops-nn/norm/norm_common/op_kernel/reduce_common_regbase.h`.
3. CANN package headers on the 910B3/CANN 9.0 environment.
4. CAModel `trace.json` and `*_instr_exe.csv` from `msprof op simulator --soc-version=Ascend950PR_9599`.
5. Public web material, preferably official HiAscend docs. Treat public material as supporting evidence, not as final mapping proof.

Do not invent a final micro-instruction mapping from an API name alone when CAModel or CANN headers disagree or are missing.

## Classification Rules

- `RegTensor`, `MaskReg`, `LoadDist`, `StoreDist`, `MaskPattern`, `MemType`, and `AscendC::MicroAPI::*` indicate MicroAPI / RegBase code.
- `__VEC_SCOPE__` usually marks a VF region.
- `LoadRegForDtype`, `StoreRegForDtype`, `CalculateSquareReduceSum`, `DichotomyAdd`, and similar operator-local functions are helper APIs. Inline them before modeling.
- `LocalTensor`, `GlobalTensor`, `DataCopyPad`, queues, `EnQue`, and `DeQue` indicate normal Ascend C / TileOp-level code unless the function enters `__VEC_SCOPE__` and uses RegTensor.
- Mask setup is normally metadata. Only model it as a placeholder if CAModel shows a separate instruction or if dependency reasoning needs it.

## Mapping Workflow

1. Locate the source block and copy its absolute path and line range into the modeling note.
2. Resolve all `using` declarations and helper definitions.
3. Inline helper APIs until the body consists of MicroAPI calls and control flow.
4. Map known MicroAPI calls using `docs/reference/a5_microapi_to_micro_instruction_mapping.md`.
5. For each unsupported-but-mapped call, add `T.vinst.vplaceholder(..., source_op="<target micro instruction>", source_api="<original MicroAPI/helper>", reason="...")`.
6. Run or request CAModel collection with the `aclnn-camodel-trace-910b3` skill.
7. Compare instruction count, data volume, lane/core placement, and dependency shape before looking at time.
8. Update the mapping reference if a new MicroAPI mapping is confirmed.

## 910B3 / A5 CAModel Collection

For CAModel trace collection, use the local skill:

- `.trae/skills/aclnn-camodel-trace-910b3/SKILL.md`

Hard requirements:

- Run on the 910B3 Linux environment only as a host.
- Use A5 target `Ascend950PR_9599`.
- Use `msprof op simulator`, not plain `msprof op`.
- Trust the run only if `simulator/trace.json`, `simulator/visualize_data.bin`, and non-empty `*_instr_exe.csv` exist.

Typical remote search commands for CANN headers:

```bash
export CANN_HOME=${CANN_HOME:-<cann_install_root>}
source "$CANN_HOME/set_env.sh"
export ARCH=aarch64-linux

find "$CANN_HOME" -name 'kernel_operator*.h' -o -name '*micro*api*.h' -o -name '*reg*.h'
grep -R "namespace MicroAPI" "$CANN_HOME/include" "$CANN_HOME/$ARCH/include" 2>/dev/null | head -50
grep -R "LoadDist::DIST_\\|StoreDist::DIST_" "$CANN_HOME/include" "$CANN_HOME/$ARCH/include" 2>/dev/null | head -100
grep -R "RegTensor\\|MaskReg\\|ReduceSum" "$CANN_HOME/include" "$CANN_HOME/$ARCH/include" 2>/dev/null | head -100
```

If the include search is sparse, inspect the implementation tree directly:

```bash
find "$CANN_HOME/$ARCH/asc/impl/micro_api" -maxdepth 3 -type f | sort | head -120
grep -R "LoadDist::DIST_\\|StoreDist::DIST_" "$CANN_HOME/$ARCH/asc/impl/micro_api" 2>/dev/null | head -120
grep -R "namespace MicroAPI" "$CANN_HOME/$ARCH/asc/impl/micro_api" 2>/dev/null | head -80
```

Known useful CANN 9.0 paths observed on the 910B3 host:

- `$CANN_HOME/$ARCH/tikcpp/tikcfw/kernel_operator.h`
- `$CANN_HOME/$ARCH/asc/impl/micro_api/kernel_micro_datacopy_intf_impl.h`
- `$CANN_HOME/$ARCH/asc/impl/micro_api/dav_m510/kernel_micro_datacopy_load_impl.h`
- `$CANN_HOME/$ARCH/asc/impl/micro_api/dav_m510/kernel_micro_datacopy_store_impl.h`
- `$CANN_HOME/$ARCH/asc/impl/micro_api/dav_m510/kernel_micro_vec_binary_impl.h`
- `$CANN_HOME/$ARCH/asc/impl/micro_api/dav_m510/kernel_micro_vec_unary_impl.h`
- `$CANN_HOME/$ARCH/asc/impl/micro_api/dav_m510/kernel_micro_vec_reduce_impl.h`

If the environment uses local expect helpers:

```bash
expect "$CONNECT_SERVER_EXPECT" "<remote command>"
expect "$CONNECT_SERVER_SCP_FROM" <remote_path> <local_path>
```

## TileSim Output Rules

- Use `T.vinst.*` for executable VF instructions supported by `core/common/vinst.py`.
- Use `T.vinst.vplaceholder` for unsupported source VF operations.
- Preserve both target and source names in placeholder metadata. `source_op` is the target micro instruction or instruction sequence name; `source_api` is the original CANN MicroAPI/helper. Also keep useful config such as `dist`, `dtype`, `mask`, or `target_sequence`.
- Do not silently replace BF16 with FP16 without a note. If VFSim lacks BF16, either use placeholder or explicitly mark the approximation.
- Do not model helper APIs as one opaque event when their bodies are available.
- Treat `ReduceSum(dst, src, mask)` in current AddRMSNorm A5 as `VCADD`, not as a placeholder. `ReduceSumWithDataBlock` and `PairReduceSum` are different APIs (`VCGADD` / `VCPADD`) and must not be conflated with normal `ReduceSum`.
- Keep `Sqrt` as placeholder until TileSim/VFSim supports `VSQRT`, even though CANN A5 default MicroAPI lowers it to `vsqrt`; record it as `source_op="VSQRT", source_api="Sqrt"`.
- Preserve `LoadDist` / `StoreDist` for `VLDS/VSTS`; do not silently collapse `DIST_BRC_B32`, `DIST_UNPACK_B16`, `DIST_PACK_B32`, or `DIST_FIRST_ELEMENT_B32` into ordinary load/store without metadata. Record them as `source_op="VLDS_DIST_*"` / `source_op="VSTS_DIST_*"` with `source_api` and `dist`.

## Minimum Deliverable

For each mapped source region, provide:

- Source path and line range.
- Helper expansion summary.
- TileSim VF DSL snippet.
- Mapping table with `source API`, `TileSim VInst`, `confidence`, and `CAModel evidence`.
- List of placeholders and why they remain placeholders.
