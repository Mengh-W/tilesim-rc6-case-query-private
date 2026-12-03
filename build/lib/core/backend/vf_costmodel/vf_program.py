# Copyright (c) Huawei Technologies Co., Ltd. 2026- 2026. All rights reserved.
"""提供当前模块的相关实现。"""
from __future__ import annotations

from dataclasses import asdict
import math
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.backend.vf_costmodel.dtype_fallback import apply_fp16_dtype_fallback, dtype_fallback_records
from core.backend.vf_costmodel.entity import (
    VfInstEntity,
    VfLoopEntity,
    VfMembarEntity,
    VfNodeEntity,
    VfSegmentEntity,
    VfStorageKind,
    VfValueEntity,
)
from core.common.entity import CoreUnit, MemLoc, VfMemoryAccess
from core.arch.config import ArcConfig
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp, VfMembarOp, VfNode, VfSegment

if TYPE_CHECKING:
    from core.backend.tile_op_costmodel.entity import TileOpLatency

_DTYPE_ALIASES = {
    "float32": "fp32",
    "fp32": "fp32",
    "float16": "fp16",
    "fp16": "fp16",
    "bfloat16": "bf16",
    "bf16": "bf16",
    "int64": "s64",
    "s64": "s64",
    "uint64": "u64",
    "u64": "u64",
    "int32": "s32",
    "s32": "s32",
    "int16": "s16",
    "i16": "s16",
    "s16": "s16",
    "int8": "s8",
    "s8": "s8",
    "uint32": "u32",
    "u32": "u32",
    "uint16": "u16",
    "ui16": "u16",
    "u16": "u16",
    "uint8": "u8",
    "u8": "u8",
    "bool": "bool",
}

_DEFAULT_VFSIM_MAX_LATENCY_US = 20_000.0


def _normalize_dtype(dtype: Any) -> str:
    """规范化dtype相关内容。"""
    if dtype is None:
        return "fp32"
    key = str(getattr(dtype, "desc", getattr(dtype, "name", dtype))).lower()
    if key not in _DTYPE_ALIASES:
        raise ValueError(f"Unsupported VF dtype: {dtype!r}")
    return _DTYPE_ALIASES[key]


class _OperandRegistry:
    """Record input operand names and their explicit type information."""

    def __init__(self) -> None:
        self.values: dict[str, VfValueEntity] = {}

    def register_value(self, value: Any) -> str:
        name = value.name
        if not isinstance(name, str) or not name:
            raise ValueError("VF operand requires a non-empty input name")
        attrs = value.attrs
        storage = attrs.get("storage")
        mem_loc = attrs.get("mem_loc")
        if isinstance(mem_loc, str):
            mem_loc = MemLoc.from_str(mem_loc)
        if storage is not None:
            storage = VfStorageKind(storage)
            # REG identifies the register location; explicit storage selects
            # the vector or predicate bank. Never infer predicates from names/bool.
            compatible_register = mem_loc is MemLoc.REG and storage in (
                VfStorageKind.REGISTER, VfStorageKind.PREDICATE_REGISTER,
            )
            if mem_loc is not None and not compatible_register and storage is not VfStorageKind.from_mem_loc(mem_loc):
                raise ValueError(f"VF operand {name!r} has conflicting storage metadata")
        elif mem_loc is not None:
            storage = VfStorageKind.from_mem_loc(mem_loc)
        else:
            raise ValueError(f"VF operand {name!r} is missing explicit storage")
        dtype = attrs.get("dtype")
        if dtype is None:
            raise ValueError(f"VF operand {name!r} is missing dtype")
        offsets = tuple((attrs.get("region") or {}).get("offsets") or ())
        if "vf_byte_offset" in attrs:
            # Event binding resolves outer-loop terms. Remove exact byte/element
            # divisions now so VFSim receives affine local-loop expressions.
            from core.common.affine_expr import fold_affine_expr
            offsets = tuple(fold_affine_expr(offset) for offset in offsets)
        entry = VfValueEntity(
            value_id=name,
            storage=storage,
            dtype=_normalize_dtype(dtype),
            shape=tuple(attrs.get("shape") or ()),
            storage_object_id=attrs.get("storage_object_id", value.origin_name or name) if storage is VfStorageKind.UB else None,
            offsets=offsets if storage is VfStorageKind.UB else (),
            storage_shape=tuple((attrs.get("region") or {}).get("storage_shape") or ()) if storage is VfStorageKind.UB else (),
        )
        existing = self.values.get(name)
        if existing is not None and existing != entry:
            raise ValueError(f"Conflicting VF operand metadata for {name!r}")
        self.values[name] = entry
        return name


def _resolve_dtype(segment: VfSegment) -> str:
    """解析dtype相关内容。"""
    for node in segment.body:
        dtype = _first_dtype(node)
        if dtype is not None:
            return _normalize_dtype(dtype)
    return "fp32"


def _first_dtype(node: VfNode) -> Any:
    """处理 `_first_dtype` 的职责。"""
    if isinstance(node, VfInstOp):
        if node.inst.is_placeholder:
            return None
        for value in list(node.src) + list(node.dst):
            if hasattr(value, "attrs"):
                dtype = value.attrs.get("dtype")
                if (dtype is not None and _normalize_dtype(dtype) != "bool"
                        and value.attrs.get("storage") not in (
                            VfStorageKind.SCALAR, VfStorageKind.PREDICATE_REGISTER,
                        )):
                    return dtype
    elif isinstance(node, VfLoopOp):
        for child in node.body:
            dtype = _first_dtype(child)
            if dtype is not None:
                return dtype
    return None


def _frontend_node_to_entity(node: VfNode, registry: _OperandRegistry) -> VfNodeEntity | None:
    """处理 `_frontend_node_to_entity` 的职责。"""
    if isinstance(node, VfInstOp):
        if node.inst.is_placeholder:
            return VfInstEntity(
                name=node.inst.mnemonic, src=[v.name for v in node.src],
                dst=[v.name for v in node.dst], attrs=dict(node.config or {}),
            )
        return VfInstEntity(
            name=node.inst.mnemonic,
            src=[registry.register_value(s) for s in node.src],
            dst=[registry.register_value(d) for d in node.dst],
            attrs=dict(node.config or {}),
            memory_accesses=tuple(node.memory_accesses),
        )
    if isinstance(node, VfMembarOp):
        return VfMembarEntity(node.barrier)
    if isinstance(node, VfLoopOp):
        if isinstance(node.count, int | float) and node.count <= 0:
            return None
        body = [_frontend_node_to_entity(child, registry) for child in node.body]
        body = [child for child in body if child is not None]
        if not body:
            return None
        return VfLoopEntity(
            count=node.count,
            unroll=max(1, int(node.unroll)),
            body=body,
            name=node.name,
        )
    raise TypeError(f"Unsupported VF IR node: {type(node).__name__}")


def vf_segment_to_entity(segment: VfSegment) -> VfSegmentEntity:
    """处理 `vf_segment_to_entity` 的职责。"""
    from core.backend.vf_costmodel.predicate_lowering import lower_compare_predicates
    segment = lower_compare_predicates(segment)
    registry = _OperandRegistry()
    body = [_frontend_node_to_entity(node, registry) for node in segment.body]
    return VfSegmentEntity(
        body=[node for node in body if node is not None],
        attrs=dict(segment.config or {}),
        dtype=_resolve_dtype(segment),
        values=registry.values,
    )


def _entity_node_to_vfsim(node: VfNodeEntity, values: dict[str, VfValueEntity]):
    """处理 `_entity_node_to_vfsim` 的职责。"""
    from vfsimulator import VfSimInst, VfSimLoop

    if isinstance(node, VfInstEntity):
        # A5 ``pge`` is retained as VMASK in TileSim VF IR so the HiVM text is
        # represented faithfully. The bundled vfsimulator ISA models data-path
        # instructions only and has no VMASK form, so predicate construction is
        # omitted at this boundary rather than causing every A5 VF to fail.
        if node.name == "VPLACEHOLDER":
            if node.attrs.get("reason") in {
                "unsupported_hivm_regbase_intrinsic", "outlined_hivm_vf_body_not_present_in_dump",
            }:
                raise ValueError(f"Unsupported HiVM intrinsic: {node.attrs.get('source_op', 'unknown')}")
            return None
        if node.name == "VMASK":
            return None
        for value_id in node.src + node.dst:
            if value_id not in values:
                raise ValueError(f"VF operand {value_id!r} has no matching typed value")
        reserved = {"memory_accesses", "memory_access", "address_state_id", "update_mode",
                    "post_update_delta_bytes", "post_update", "update"} & node.attrs.keys()
        if reserved:
            raise ValueError(f"VF address fields {sorted(reserved)} must use structured memory_accesses, not attrs/config")
        extra = {}
        if node.memory_accesses:
            from vfsimulator import VfSimMemoryAccess
            if any(not isinstance(a, VfMemoryAccess) for a in node.memory_accesses):
                raise TypeError("memory_accesses must contain VfMemoryAccess objects")
            extra["memory_accesses"] = tuple(VfSimMemoryAccess(**asdict(a)) for a in node.memory_accesses)
        return VfSimInst(
            op=node.name,
            src=list(node.src),
            dst=list(node.dst),
            form=node.attrs.get("form"),
            config={k: v for k, v in node.attrs.items() if k != "form"} or None,
            **extra,
        )
    if isinstance(node, VfMembarEntity):
        from vfsimulator import VfSimMembar
        return VfSimMembar(barrier=node.barrier.value)
    if isinstance(node, VfLoopEntity):
        if isinstance(node.count, int | float) and node.count <= 0:
            return None
        body = [_entity_node_to_vfsim(child, values) for child in node.body]
        body = [child for child in body if child is not None]
        if not body:
            return None
        return VfSimLoop(
            count=node.count,
            unroll=max(1, int(node.unroll)),
            body=body,
            name=node.name,
        )
    raise TypeError(f"Unsupported backend VF node: {type(node).__name__}")


def _collect_placeholders(nodes: list[VfNodeEntity], *, loop_stack: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """收集placeholders相关内容。"""
    placeholders: list[dict[str, Any]] = []
    for node in nodes:
        if isinstance(node, VfInstEntity) and node.name == "VPLACEHOLDER":
            config = dict(node.attrs or {})
            item = {
                "inst": node.name,
                "source_op": config.get("source_op", "unknown"),
                "reason": config.get("reason", "not_supported_by_vfsimulator"),
                "loop_stack": list(loop_stack),
            }
            for key, value in config.items():
                if key not in item:
                    item[key] = value
            placeholders.append(item)
        elif isinstance(node, VfLoopEntity):
            name = node.name or "loop"
            placeholders.extend(_collect_placeholders(node.body, loop_stack=(*loop_stack, name)))
    return placeholders


def _ensure_entity(segment: VfSegment | VfSegmentEntity) -> VfSegmentEntity:
    """确保entity相关内容。"""
    if isinstance(segment, VfSegmentEntity):
        return segment
    return vf_segment_to_entity(segment)


def collect_vf_placeholders(segment: VfSegment | VfSegmentEntity) -> list[dict[str, Any]]:
    """收集vf placeholders相关内容。"""
    entity = _ensure_entity(segment)
    return _collect_placeholders(entity.body)


def vf_ir_to_vfsim_program(segment: VfSegment | VfSegmentEntity):
    """Construct the VFSim program object directly from backend entities."""
    from vfsimulator import VfSimProgram, VfSimValue, StorageKind

    entity = _ensure_entity(segment)
    values = {}
    for name, value in entity.values.items():
        if name != value.value_id:
            raise ValueError(f"VF operand {name!r} has no matching typed value")
        values[name] = VfSimValue(
            value_id=name, storage=StorageKind(value.storage.value), dtype=value.dtype,
            shape=value.shape, storage_object_id=value.storage_object_id, offsets=value.offsets,
            storage_shape=value.storage_shape,
        )
    body = [_entity_node_to_vfsim(node, entity.values) for node in entity.body]
    body = [node for node in body if node is not None]
    config = dict(entity.attrs or {})
    has_barrier = config.pop("has_barrier", True)
    config.pop("vf_id", None)
    config.pop("vfsim_out_dir", None)
    config.pop("vfsim_dump_trace_path", None)
    config["has_barrier"] = bool(has_barrier)
    return apply_fp16_dtype_fallback(VfSimProgram(
        body=body,
        values=values,
        dtype=entity.dtype,
        params={},
        config=config,
    ))


def _validate_hivm_dataflow(program):
    """Reject broken adapter dataflow; let VFSim resolve opcode timing support.

    An absent catalog entry is not a reason to reject the whole VF: VFSim can
    accept explicit forms and use its own default timing parameters. Predicate
    roles for such opcodes must likewise be left to the backend.
    """
    if (program.config or {}).get("source_op") != "hivm.vector_function":
        return
    from vfsimulator.api.common.instruction_catalog import DEFAULT_INSTRUCTION_CATALOG

    def visit(nodes):
        for node in nodes:
            if hasattr(node, "body"):
                yield from visit(node.body)
            elif hasattr(node, "op"):
                yield node

    instructions = list(visit(program.body))
    defined = {value for node in instructions for value in node.dst}
    liveins = set((program.config or {}).get("register_liveins", "").split(","))
    for node in instructions:
        spec = DEFAULT_INSTRUCTION_CATALOG.lookup(node.op)
        ignores_mask = spec is not None and any(
            p.direction.value == "ignore" and p.kind.value == "predicate"
            for p in spec.operands
        )
        for index, name in enumerate(node.src):
            value = program.values[name]
            if value.storage.value != "Register" or name in defined or name in liveins:
                continue
            if value.dtype == "bool" and (spec is None or (ignores_mask and index == len(node.src) - 1)):
                continue
            raise ValueError(f"HiVM VF dataflow has no producer for {name} consumed by {node.op}")


def predict_vf_latency(
    segment: VfSegmentEntity,
    arc_config: ArcConfig,
    *,
    model: str = "mainline",
    out_dir: str | Path = "output/vfsimulator",
    dump_trace_path: str | Path | None = None,
) -> TileOpLatency:
    """处理 `predict_vf_latency` 的职责。"""
    from core.backend.tile_op_costmodel.entity import TileOpLatency

    if not segment.body:
        return TileOpLatency(latency=0.0, cycles=0, unit_latency={})

    max_latency_us = float(
        (segment.attrs or {}).get("vfsim_max_latency_us", _DEFAULT_VFSIM_MAX_LATENCY_US)
    )
    if not math.isfinite(max_latency_us) or max_latency_us <= 0:
        raise ValueError("vfsim_max_latency_us must be a finite positive value")

    try:
        from vfsimulator import predict_from_program
    except ImportError as exc:
        raise ImportError(
            "vfsimulator package is required for the VF costmodel. "
            "Install the vfsimulator wheel into the TileSim Python environment."
        ) from exc

    program = vf_ir_to_vfsim_program(segment)
    _validate_hivm_dataflow(program)
    program.params = dict(program.params or {})
    program.params["max_cycles"] = max(1, math.ceil(max_latency_us * arc_config.clock_freq))
    resolved_out_dir = Path(out_dir)
    if not resolved_out_dir.is_absolute():
        resolved_out_dir = Path.cwd() / resolved_out_dir
    # VFSim 0.4 reports instruction fallbacks in its output file.
    # The output directory can be reused, so remove only the previous warning snapshot.
    warning_path = resolved_out_dir / "model_warnings.json"
    warning_path.unlink(missing_ok=True)
    result = predict_from_program(
        program,
        out_dir=str(resolved_out_dir),
        model=model,
        dump_trace_path=str(dump_trace_path) if dump_trace_path is not None else None,
    )
    cycles = int(result["cycles"])
    dtype_fallbacks = dtype_fallback_records(program)
    metadata = {"vf_dtype_fallbacks": dtype_fallbacks} if dtype_fallbacks else {}
    raw = result.get("raw", {})
    warnings = list(raw.get("instruction_fallback_warnings", []))
    if "instruction_fallback_warnings" not in raw and warning_path.is_file():
        warnings = list(json.loads(warning_path.read_text(encoding="utf-8")).get("instruction_fallback_warnings", []))
    def implicit_masks(nodes):
        for node in nodes:
            if hasattr(node, 'body'):
                yield from implicit_masks(node.body)
            elif (getattr(node, 'config', None) or {}).get('hivm_materialized_implicit_mask'):
                yield {'kind': 'implicit_predicate_materialization', 'op': node.op,
                       'reason': 'VFSim requires an explicit all-true mask for an unpredicated HiVM instruction'}
    warnings.extend(implicit_masks(program.body))
    if warnings:
        metadata["vf_backend_warnings"] = warnings
    if cycles <= 0:
        return TileOpLatency(latency=0.0, cycles=0, unit_latency={}, metadata=metadata)
    cost = cycles / arc_config.clock_freq
    return TileOpLatency(latency=cost, cycles=cycles, unit_latency={CoreUnit.VEC: cost}, metadata=metadata)


def predict_vf_latency_from_ir(
    segment: VfSegment,
    arc_config: ArcConfig,
    **kwargs,
) -> TileOpLatency:
    """处理 `predict_vf_latency_from_ir` 的职责。"""
    return predict_vf_latency(vf_segment_to_entity(segment), arc_config, **kwargs)
