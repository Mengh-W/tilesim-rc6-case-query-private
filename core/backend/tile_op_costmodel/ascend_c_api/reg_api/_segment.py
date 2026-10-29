# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Finalize source-level Reg API templates as typed backend VF programs."""

from core.backend.vf_costmodel.entity import (
    VfInstEntity, VfLoopEntity, VfMembarEntity, VfSegmentEntity, VfStorageKind, VfValueEntity,
)
from core.common.entity import DType, MemLoc
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp, VfMembarOp, VfSegment


def lower_segment(segment: VfSegment, dtype: DType) -> VfSegmentEntity:
    from core.backend.vf_costmodel.predicate_lowering import lower_compare_predicates
    segment = lower_compare_predicates(segment)
    values = {}
    scalar_values = {}
    initializers = {}
    identities = {}

    def operand(value):
        attrs = value.attrs
        mask = attrs.get("reg_kind") == "MaskReg"
        scalar = attrs.get("storage") == "Scalar" or attrs.get("reg_kind") == "ScalarReg"
        storage = (VfStorageKind.PREDICATE_REGISTER if attrs.get("storage") == "PredicateRegister" else
                   VfStorageKind.SCALAR if scalar else
                   VfStorageKind.UB if attrs.get("mem_loc") is MemLoc.UB else
                   VfStorageKind.REGISTER)
        value_dtype = "bool" if mask else attrs.get("vf_dtype", attrs["dtype"].desc.lower())
        shape = tuple(attrs.get("shape", ()))
        offsets = tuple((attrs.get("region") or {}).get("offsets") or ()) if storage is VfStorageKind.UB else ()
        storage_shape = tuple(attrs.get("storage_shape") or ()) if storage is VfStorageKind.UB else ()
        storage_id = attrs.get("storage_object_id", value.name) if storage is VfStorageKind.UB else None
        byte_base = attrs.get("byte_base") if storage is VfStorageKind.UB else None
        key = (value.name, storage, value_dtype, shape, offsets, storage_shape, storage_id, byte_base)
        if key in identities:
            return identities[key]
        name = value.name
        if name in values:
            name = f"{name}_{storage.value.lower()}_{value_dtype}"
        if name in values:
            name = f"{name}_{len(values)}"
        identities[key] = name
        values[name] = VfValueEntity(
            name, storage, value_dtype, shape,
            storage_object_id=storage_id,
            offsets=offsets,
            storage_shape=storage_shape,
        )
        if scalar and "value" in attrs:
            scalar_values[name] = attrs["value"]
        if "initializer" in attrs:
            initializers[name] = attrs["initializer"]
        return name

    def lower(node):
        if isinstance(node, VfMembarOp):
            return VfMembarEntity(node.barrier)
        if isinstance(node, VfLoopOp):
            return VfLoopEntity(node.count, node.unroll, [lower(child) for child in node.body], node.name)
        if not isinstance(node, VfInstOp):
            raise TypeError(f"Unsupported Reg API node: {type(node).__name__}")
        config = dict(node.config or {})
        from dataclasses import replace
        src = [operand(v) for v in node.src]
        dst = [operand(v) for v in node.dst]
        names = {v.name: name for v, name in zip(node.src + node.dst, src + dst)}
        accesses = tuple(replace(a, value_id=names[a.value_id]) for a in node.memory_accesses)
        return VfInstEntity(node.inst.mnemonic, src, dst, config, memory_accesses=accesses)

    body = [lower(node) for node in segment.body]
    attrs = dict(segment.config)
    if initializers:
        attrs.update({f"value_initializer_{name}": value for name, value in initializers.items()})
    if scalar_values:
        attrs.update({f"scalar_value_{name}": value for name, value in scalar_values.items()})
    return VfSegmentEntity(body=body, attrs=attrs, dtype=dtype.desc.lower(), values=values)
