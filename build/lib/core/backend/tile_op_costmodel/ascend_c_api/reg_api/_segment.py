# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Build backend VF segments without importing frontend IR.

Operand naming follows the Reg API finalizer: identical views share an ID,
while different views with the same requested name receive distinct IDs.
"""
from dataclasses import replace
from typing import Any
from core.backend.vf_costmodel.predicate_lowering import lower_compare_predicates

from core.backend.vf_costmodel.entity import (
    VfInstEntity, VfLoopEntity, VfMembarEntity, VfNodeEntity,
    VfSegmentEntity, VfStorageKind, VfValueEntity,
)

_UNSET = object()


class VfSegmentBuilder:
    """Own operand registration and metadata for one complete VF segment."""

    def __init__(self):
        self._values: dict[str, VfValueEntity] = {}
        self._identities: dict[tuple, str] = {}
        self._metadata: dict[str, Any] = {}
        self._byte_bases: dict[str, Any] = {}
        self._requested_names: dict[str, str] = {}

    def operand(
        self, value: VfValueEntity, *, byte_base=None,
        scalar_value=_UNSET, initializer=_UNSET,
    ) -> VfValueEntity:
        if scalar_value is not _UNSET and value.storage is not VfStorageKind.SCALAR:
            raise ValueError("Only scalar operands may have a scalar initial value")
        # byte_base participates in view identity even though the VFSim value
        # contract represents addresses using storage identity and offsets.
        key = (value.value_id, value.storage, value.dtype, value.shape,
               value.offsets, value.storage_shape, value.storage_object_id, byte_base,
               repr(scalar_value) if scalar_value is not _UNSET else None,
               repr(initializer) if initializer is not _UNSET else None)
        if key in self._identities:
            return self._values[self._identities[key]]
        name = value.value_id
        if name in self._values:
            name = f"{name}_{value.storage.value.lower()}_{value.dtype}"
        if name in self._values:
            name = f"{name}_{len(self._values)}"
        self._identities[key] = name
        self._values[name] = replace(value, value_id=name)
        self._byte_bases[name] = byte_base
        self._requested_names[name] = value.value_id
        if scalar_value is not _UNSET:
            self._metadata[f"scalar_value_{name}"] = scalar_value
        if initializer is not _UNSET:
            self._metadata[f"value_initializer_{name}"] = initializer
        return self._values[name]

    def byte_base(self, value: VfValueEntity):
        return self._byte_bases[value.value_id]

    def update_operand(self, value: VfValueEntity, **fields) -> VfValueEntity:
        """Apply the existing templates' view/type adjustments to a registered operand."""
        updated = replace(self._values[value.value_id], **fields)
        self._values[value.value_id] = updated
        for key in [key for key, name in self._identities.items() if name == value.value_id]:
            del self._identities[key]
        key = (self._requested_names[value.value_id], updated.storage, updated.dtype,
               updated.shape, updated.offsets, updated.storage_shape,
               updated.storage_object_id, self._byte_bases[value.value_id],
               repr(self._metadata["scalar_value_" + value.value_id])
               if "scalar_value_" + value.value_id in self._metadata else None,
               repr(self._metadata["value_initializer_" + value.value_id])
               if "value_initializer_" + value.value_id in self._metadata else None)
        self._identities[key] = value.value_id
        return updated

    def build(self, body: list[VfNodeEntity], *, dtype: str, attrs=None) -> VfSegmentEntity:
        self._validate_operands(body)
        values = {}
        names = {}
        identities = {}
        metadata = {}

        def operand(value_id):
            if value_id in names:
                return names[value_id]
            value = self._values[value_id]
            requested = self._requested_names[value_id]
            key = (requested, value.storage, value.dtype, value.shape, value.offsets,
                   value.storage_shape, value.storage_object_id, self._byte_bases[value_id])
            if key in identities:
                names[value_id] = identities[key]
                return names[value_id]
            name = requested
            if name in values:
                name = f"{name}_{value.storage.value.lower()}_{value.dtype}"
            if name in values:
                name = f"{name}_{len(values)}"
            names[value_id] = identities[key] = name
            values[name] = replace(value, value_id=name)
            for prefix in ("scalar_value_", "value_initializer_"):
                if prefix + value_id in self._metadata:
                    metadata[prefix + name] = self._metadata[prefix + value_id]
            return name

        def lower(node):
            if isinstance(node, VfLoopEntity):
                return replace(node, body=[lower(child) for child in node.body])
            if isinstance(node, VfMembarEntity):
                return node
            src = [operand(value_id) for value_id in node.src]
            dst = [operand(value_id) for value_id in node.dst]
            accesses = tuple(replace(access, value_id=names[access.value_id])
                             for access in node.memory_accesses)
            return replace(node, src=src, dst=dst, attrs=dict(node.attrs), memory_accesses=accesses)

        lowered = [lower(node) for node in body]
        return lower_compare_predicates(VfSegmentEntity(
            body=lowered, dtype=dtype, values=values,
            attrs={**(attrs or {}), **metadata},
        ))

    def _validate_operands(self, nodes: list[VfNodeEntity]) -> None:
        for node in nodes:
            if isinstance(node, VfLoopEntity):
                self._validate_operands(node.body)
            elif isinstance(node, VfInstEntity):
                for value_id in (*node.src, *node.dst):
                    if value_id not in self._values:
                        raise ValueError(f"VF operand {value_id!r} has not been registered")
            elif not isinstance(node, VfMembarEntity):
                raise TypeError(f"Expected a backend VF node, got {type(node).__name__}")
