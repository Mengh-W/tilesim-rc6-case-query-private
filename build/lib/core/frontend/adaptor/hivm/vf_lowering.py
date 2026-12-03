"""HiVM-only VF calling convention and intrinsic lowering to canonical MIR."""
from __future__ import annotations
import re
from typing import Any
from core.common.entity import DType, MemLoc
from core.common.vinst import VInst
from core.frontend.ir.mir.core import MirOp, Value
from core.frontend.ir.mir.effects import Effect
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp, VfSegment
from core.frontend.adaptor.mir_utils import OpNode, TensorRef, tensor_to_region, _value_from_obj, _expr_to_obj, _mem_loc, _dtype, RangeRef

def _hivm_vf_dtype(type_text: str | None, fallback: str | None = None) -> str | None:
    """Map an MLIR scalar/vector spelling to TileSim's dtype spelling."""
    matches = re.findall(r'bf16|f\d+|i\d+', type_text or "")
    raw = matches[-1] if matches else fallback
    return {
        "f16": "float16",
        "float16": "float16",
        "f32": "float32",
        "float32": "float32",
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "i1": "bool",
        "bool": "bool",
        "i8": "int8",
        "int8": "int8",
        "i16": "int16",
        "int16": "int16",
        "i32": "int32",
        "int32": "int32",
    }.get(raw, raw)


def _annotate_hivm_vf_value(
    value: Value,
    type_text: str | None,
    *,
    is_memory: bool = False,
    fallback_dtype: str | None = None,
) -> None:
    """Attach the explicit dtype/storage contract required by VFSim."""
    dtype = _hivm_vf_dtype(type_text, fallback_dtype)
    if dtype:
        # HiVM lowers local buffers through opaque byte pointers (often
        # memref<?xi8>/!llvm.ptr). For load/store operands the intrinsic suffix
        # is the semantic element type and must override that carrier type.
        if is_memory and fallback_dtype:
            value.attrs["dtype"] = _hivm_vf_dtype(None, fallback_dtype)
        else:
            value.attrs.setdefault("dtype", dtype)
    if is_memory or (type_text and ("memref<" in type_text or "!llvm.ptr" in type_text)):
        value.attrs.pop("storage", None)
        value.attrs.setdefault("mem_loc", MemLoc.UB)
    elif type_text and "vector<" in type_text:
        value.attrs.pop("storage", None)
        vector_shape = re.search(r"vector<(\d+)x", type_text)
        if vector_shape:
            value.attrs.setdefault("shape", [int(vector_shape[1])])
        value.attrs.setdefault("mem_loc", MemLoc.REG)
    elif type_text:
        value.attrs.pop("mem_loc", None)
        value.attrs.setdefault("storage", "Scalar")


def _hivm_vf_value_contract(
    type_text: str | None,
    *,
    is_memory: bool = False,
    fallback_dtype: str | None = None,
) -> tuple[str | None, MemLoc | None, str | None]:
    """Return the semantic dtype and storage required by one intrinsic use."""
    dtype = _hivm_vf_dtype(type_text, fallback_dtype)
    if is_memory and fallback_dtype:
        dtype = _hivm_vf_dtype(None, fallback_dtype)
    if is_memory or (type_text and ("memref<" in type_text or "!llvm.ptr" in type_text)):
        return dtype, MemLoc.UB, None
    if type_text and "vector<" in type_text:
        return dtype, MemLoc.REG, None
    if type_text:
        return dtype, None, "Scalar"
    return dtype, None, None


def _hivm_vf_contract_conflicts(
    value: Value,
    type_text: str | None,
    *,
    is_memory: bool = False,
    fallback_dtype: str | None = None,
) -> bool:
    """Detect an SSA spelling reused in a disjoint HiVM region.

    A5 outlined VF functions may restart numeric SSA names in nested regions.
    Reusing one ``Value`` object after the semantic dtype/storage changes makes
    VFSim see a load from a register or a compute instruction on UB memory.
    """
    dtype, mem_loc, storage = _hivm_vf_value_contract(
        type_text, is_memory=is_memory, fallback_dtype=fallback_dtype,
    )
    attrs = value.attrs
    existing_dtype = attrs.get("dtype")
    if dtype and existing_dtype and _hivm_vf_dtype(None, str(existing_dtype).lower()) != dtype:
        return True
    existing_mem_loc = attrs.get("mem_loc")
    if isinstance(existing_mem_loc, str):
        existing_mem_loc = MemLoc.from_str(existing_mem_loc)
    if mem_loc is not None:
        if attrs.get("storage") is not None:
            return True
        if existing_mem_loc is not None and existing_mem_loc is not mem_loc:
            return True
    if storage is not None:
        if existing_mem_loc is not None:
            return True
        if attrs.get("storage") not in (None, storage):
            return True
    return False


def _resolve_hivm_vf_value(
    value_by_name: dict[str, Value],
    versions: dict[str, int],
    raw_name: str,
    type_text: str | None,
    *,
    is_memory: bool = False,
    fallback_dtype: str | None = None,
) -> Value:
    """Resolve one raw SSA name to a typed value, splitting shadowed uses."""
    value = value_by_name.get(raw_name)
    if value is None:
        value = Value(name=raw_name)
        value_by_name[raw_name] = value
    elif _hivm_vf_contract_conflicts(
        value, type_text, is_memory=is_memory, fallback_dtype=fallback_dtype,
    ):
        version = versions.get(raw_name, 0) + 1
        versions[raw_name] = version
        value = Value(
            name=f"{raw_name}__vf{version}",
            origin_name=value.origin_name or raw_name,
        )
        value_by_name[raw_name] = value
    _annotate_hivm_vf_value(
        value, type_text, is_memory=is_memory, fallback_dtype=fallback_dtype,
    )
    return value


def _hivm_vf_formal_memory(tensor: TensorRef, dynamic_shape: dict[str, Any]) -> dict:
    """Bind a VF formal view to its caller's UB allocation and byte origin."""
    from core.frontend.adaptor.hivm.vf_address import _op
    if _mem_loc(tensor.mem_loc) in {MemLoc.UB, MemLoc.L1, MemLoc.L0A, MemLoc.L0B, MemLoc.L0C}:
        from core.frontend.adaptor.hivm.local_address import descriptor, formal_memory
        return formal_memory(descriptor(tensor))
    # A rank-only reshape preserves the caller's byte origin. Walk the
    # storage view, not the reshaped logical offsets (which may have rank 1).
    while tensor.dependency_tensor is not None:
        tensor = tensor.dependency_tensor
    region = tensor_to_region(tensor, dynamic_shape)
    base = tensor
    while base.raw_tensor is not None:
        base = base.raw_tensor
    offset = 0
    if any(item != 0 for item in region.offsets):
        if len(region.offsets) != len(base.shape):
            raise ValueError(f"Cannot resolve VF formal view strides for {tensor.name}")
        stride = 1
        for index, dimension in zip(reversed(region.offsets), reversed(base.shape)):
            offset = _op(offset, "+", _op(index, "*", stride))
            size = dimension.shape() if isinstance(dimension, RangeRef) else dimension
            stride = _op(stride, "*", _expr_to_obj(size, dynamic_shape))
    return {"root": region.base, "byte_offset": _op(offset, "*", _dtype(base.dtype).size)}


def _lower_hivm_vf_call(node: OpNode, dynamic_shape: dict[str, Any]) -> MirOp:
    """Lower an outlined HiVM VF call to the shared ``ts.vf`` IR."""
    config = dict(node.attrs["_hivm_vf_call"])
    values = [_value_from_obj(obj, dynamic_shape) for obj in node.inputs]
    raw_instructions = config.pop("_vf_instructions", [])
    formals = config.pop("_vf_formals", [])
    formal_types = config.pop("_vf_formal_types", [])
    scalar_bindings = config.pop("_vf_scalar_bindings", {})
    register_liveins = ",".join(v.name for v, typ in zip(values, formal_types) if "vector<" in typ)
    if register_liveins:
        config["register_liveins"] = register_liveins
    formal_effects = config.pop('_vf_memory_effects', None)
    formal_memory = {
        formal: _hivm_vf_formal_memory(obj, dynamic_shape)
        for formal, obj in zip(formals, node.inputs) if isinstance(obj, TensorRef)
    }
    value_by_name = dict(zip(formals, values))
    value_versions: dict[str, int] = {}
    repeated_body = []
    from core.frontend.adaptor.hivm.vf_semantics import HiVMVfSemantics, deduplicate_constant_pge
    semantics = HiVMVfSemantics(raw_instructions)
    predicate_setup_values = set()
    align_dtypes: dict[str, str] = {}
    align_memory: dict[str, Value] = {}
    for raw in raw_instructions:
        inst = VInst.from_str(raw["inst"])
        operand_types = raw.get("operand_types", [])
        result_types = raw.get("result_types", [])
        operands = []
        for operand_index, name in enumerate(raw["operands"]):
            is_memory = (
                (inst in {VInst.VLDS, VInst.VLDSX2, VInst.VLDAS, VInst.VLDUS} and operand_index == 0)
                or (inst in {VInst.VSTS, VInst.VSTUS, VInst.PSTU, VInst.VSTAS, VInst.VSSTB} and operand_index == 1)
            )
            operand_type = operand_types[operand_index] if operand_index < len(operand_types) else None
            value = _resolve_hivm_vf_value(
                value_by_name,
                value_versions,
                name,
                operand_type,
                is_memory=is_memory,
                fallback_dtype=raw.get("dtype"),
            )
            descriptor = raw.get("memory_operands", {}).get(name)
            if is_memory and descriptor:
                root = value_by_name.get(descriptor["root"])
                binding = formal_memory.get(descriptor["root"])
                value.attrs["storage_object_id"] = binding["root"] if binding else ((root.origin_name or root.name) if root else descriptor["root"])
                if binding and binding.get("root_is_expr"):
                    value.attrs["vf_storage_expr"] = binding["root"]
                # Preserve byte offsets independently of the instruction's element form.
                bits = re.search(r"\d+", str(raw.get("dtype") or "f32"))
                itemsize = max(1, int(bits[0]) // 8) if bits else 4
                offset = descriptor["byte_offset"]
                if isinstance(offset, str):
                    offset = re.sub(r"\bvf_formal_[A-Za-z0-9_]+\b",
                                    lambda m: f"({scalar_bindings[m[0]]})" if m[0] in scalar_bindings else m[0], offset)
                from core.frontend.adaptor.hivm.vf_address import _op
                if binding:
                    offset = _op(binding["byte_offset"], "+", offset)
                element_offset = _op(offset, "//", itemsize)
                value.attrs["shape"] = [1]
                value.attrs["region"] = {"offsets": [element_offset], "storage_shape": [1]}
                value.attrs["vf_byte_offset"] = offset
            operands.append(value)
        results = []
        for result_index, name in enumerate(raw["results"]):
            result_type = result_types[result_index] if result_index < len(result_types) else None
            result = _resolve_hivm_vf_value(
                value_by_name,
                value_versions,
                name,
                result_type,
                fallback_dtype=raw.get("dtype"),
            )
            results.append(result)
        src = [
            operand for name, operand in zip(raw["operands"], operands)
            if operand.name not in predicate_setup_values
        ]
        dst = results
        if inst in {VInst.VLDS, VInst.VLDSX2} and operands:
            src = [operands[0]]
        elif inst is VInst.VLDAS:
            src, dst = operands[:1], results[:1]
        elif inst is VInst.VLDUS:
            # Data and alignment state are VF dependencies. The post pointer is
            # an address expression, not a vector register produced by a load.
            src, dst = operands[:2], results[:2]
        elif inst in {VInst.VSTS, VInst.VSTUS, VInst.PSTU, VInst.VSSTB} and len(operands) >= 2:
            src = [operands[0]]
            dst = [operands[1]]
        elif inst is VInst.VEXPDIF:
            src = operands[:2]
        elif inst is VInst.VSTAS and len(operands) >= 2:
            src = []
            dst = [operands[1]]
        elif inst in {VInst.VDUP, VInst.VBR}:
            # A5 emits repeat/control scalars after the duplicated value.
            # VFSim models those through the instruction form, not as data
            # dependencies (and otherwise treats the last scalar as a mask).
            src = src[:1]
        elif inst in {
            VInst.VCVT_F32_TO_F16,
            VInst.VCVT_F32_TO_BF16,
            VInst.VCVT_F16_TO_F32,
            VInst.VCVT_BF16_TO_F32,
            VInst.VCVT_S32_TO_U8,
            VInst.VCVT_F32_TO_S32,
            VInst.VCVT_S32_TO_F32,
        }:
            # Conversion intrinsics carry rounding/stride controls after the
            # source vector; the canonical VF instruction has one data input.
            src = src[:1]
        elif inst is VInst.VMASK:
            predicate_setup_values.update(result.name for result in results)
        inst_config = {"source_op": raw["raw_name"],
                       "hivm_operands": ", ".join(raw["operands"]),
                       "hivm_operand_types": ", ".join(operand_types),
                       "hivm_result_types": ", ".join(result_types)}
        if inst is VInst.VLDAS:
            inst_config["form"] = "b8"
        elif inst is VInst.VLDUS:
            inst_config["form"] = {"f32": "fp32", "f16": "fp16", "i32": "b32"}.get(raw.get("dtype"), raw.get("dtype"))
        elif inst is VInst.PSTU:
            inst_config["form"] = raw["raw_name"].rsplit(".", 1)[-1]
        if inst in {VInst.VSTUS, VInst.PSTU, VInst.VSTAS}:
            state_index = 3 if inst is VInst.VSTUS else (2 if inst is VInst.PSTU else 0)
            state = raw["operands"][state_index]
            inst_config.update(align_state_id=state,
                               align_state_operation="append" if inst in {VInst.VSTUS, VInst.PSTU} else "consume")
            if inst in {VInst.VSTUS, VInst.PSTU}:
                align_dtypes[state] = "i8" if inst is VInst.PSTU else raw.get("dtype")
                align_memory[state] = dst[0]
            else:
                memory_value = align_memory.get(state)
                if memory_value is not None:
                    # VSTAS flushes the state built by VSTUS/PSTU. It is not a
                    # new allocation merely because the LLVM post pointer differs.
                    dst[0].attrs["storage_object_id"] = memory_value.attrs.get("storage_object_id", memory_value.origin_name or memory_value.name)
                dtype = align_dtypes.get(state)
                if dtype:
                    dst[0].attrs["dtype"] = _hivm_vf_dtype(None, dtype)
                    inst_config["form"] = {"f32": "fp32", "f16": "fp16", "bf16": "bf16", "i8": "b8"}.get(dtype, dtype)
        # Narrow integer and BF16 forms must not borrow unrelated timing.
        # The backend capability check reports missing forms explicitly.
        if inst is VInst.VPLACEHOLDER:
            inst_config["reason"] = "unsupported_hivm_regbase_intrinsic"
        inst, src, dst, inst_config, accesses = semantics.lower(raw, inst, operands, results, src, dst, inst_config)
        repeat = max(0, int(raw.get("repeat", 1)))
        loop_path = tuple(
            (str(item[0]), max(0, int(item[1])))
            for item in raw.get("loop_path", [])
        )
        repeated_body.append((
            repeat,
            loop_path,
            VfInstOp(inst=inst, src=src, dst=dst, config=inst_config, memory_accesses=accesses),
        ))

    semantics.finish(repeated_body)
    body = []
    # Rebuild structured loops from their lexical paths.  CFG loops retain
    # the legacy contiguous-repeat grouping by receiving a synthetic path.
    stack: list[tuple[tuple[str, int], list]] = []
    active_path: tuple[tuple[str, int], ...] = ()
    for item_index, (repeat, structured_path, inst_op) in enumerate(repeated_body):
        if repeat == 0 or any(count == 0 for _, count in structured_path):
            continue
        desired_path = structured_path
        if not desired_path and repeat > 1:
            # Consecutive CFG instructions with the same repeat belong to one
            # recovered basic-block loop.  The run start makes disjoint loops
            # with the same trip count distinct.
            previous = repeated_body[item_index - 1] if item_index else None
            if previous and not previous[1] and previous[0] == repeat:
                desired_path = active_path
            else:
                desired_path = ((f"cfg_{item_index}", repeat),)

        common = 0
        while (
            common < len(active_path)
            and common < len(desired_path)
            and active_path[common] == desired_path[common]
        ):
            common += 1
        stack = stack[:common]
        active_path = active_path[:common]
        parent_body = stack[-1][1] if stack else body
        for loop_id, count in desired_path[common:]:
            loop_body: list = []
            parent_body.append(VfLoopOp(
                count=count,
                body=loop_body,
                name=f"hivm_vf_loop_{loop_id}",
            ))
            stack.append(((loop_id, count), loop_body))
            active_path += ((loop_id, count),)
            parent_body = loop_body
        (stack[-1][1] if stack else body).append(inst_op)

    if not body and config.get('reason'):
        body = [VfInstOp(
            inst=VInst.VPLACEHOLDER,
            src=list(values),
            dst=list(values),
            config={
                "source_op": config["source_op"],
                "callee": config["callee"],
                "reason": config["reason"],
            },
        )]
    deduplicate_constant_pge(body)
    segment = VfSegment(body=body, config=config)
    effects = []
    for formal, obj in zip(formals, node.inputs):
        if not isinstance(obj, TensorRef):
            continue
        region = tensor_to_region(obj, dynamic_shape)
        accesses = formal_effects.get(formal, []) if formal_effects is not None else ['read', 'write']
        if 'read' in accesses and 'write' in accesses:
            effects.append(Effect.read_write(region))
        elif 'read' in accesses:
            effects.append(Effect.read(region))
        elif 'write' in accesses:
            effects.append(Effect.write(region))
    if not formals:
        effects = [Effect.read_write(tensor_to_region(obj, dynamic_shape))
                   for obj in node.inputs if isinstance(obj, TensorRef)]
    if not body:
        effects = []  # A known empty VF must not manufacture memory hazards.
    return MirOp(
        op="ts.vf",
        inputs=values,
        outputs=list(values),
        attrs={"_vf_root": segment, "_vf_config": config},
        effects=effects,
    )
