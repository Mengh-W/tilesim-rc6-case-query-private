---
name: a5-microapi-mapping
description: Map A5/Arch35 Ascend C RegBase helper APIs and AscendC::MicroAPI calls to TileSim VF instructions, using local ops-nn source, CANN package inspection, and CAModel traces.
---

# A5 MicroAPI mapping

Start from an A5/Arch35 kernel source branch and target SoC. Produce a mapping for the exact dtype, helper overload, mask, layout and vector length exercised by the case.

1. Find the kernel entry, `__VEC_SCOPE__`, included helper definitions and selected CANN implementation. Inline local helpers such as `LoadRegForDtype` until the register operations, loop counts, predicates and memory accesses are visible. Distinguish ordinary Ascend C tensor movement outside the VF from RegTensor loads and stores.
2. For each operation, record the source API, instruction form, operands, memory region, predicate, and expected count. Check the operator's explicit DSL and the public API handler independently. For example, AddRMSNorm's explicit VF uses `T.vinst.vsqrt` while `lower_reg_sqrt` emits a placeholder for its FP16/FP32 branch. [Mapping table and source evidence](../../reference/a5_microapi_to_micro_instruction_mapping.md)
3. Use an existing instruction form for explicit VF and retain the actual dtype and load/store distribution. Identify unsupported forms in the resulting MIR/VF segment and record their original API, target micro-instruction and impact on timing. Reusing an API-backed TileOp requires checking the handler selected for that architecture.
4. Where available, compare the same source branch with the installed CANN headers and CAModel for the target SoC. Match instruction counts, data volume, lanes and dependencies before interpreting component cycles. Record the kernel revision, case, CANN version, target SoC and the artifacts used for each conclusion. The collection host may have a different SoC from the simulator target.

Use the [A5 operator modeling workflow](../ascend-c-a5-operator-modeling/SKILL.md) for the complete kernel and the [API handler workflow](../ascend_c_api_tileop_costmodel/SKILL.md) when implementing a reusable Ascend C API costmodel.
