# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Physical GM access descriptions shared by SDCM collection and replay.

Ranges are byte intervals within an allocation, never hardware cache lines.
Instruction geometry determines the bytes transferred; MIR identifies the address.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, replace
from itertools import product
import math

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.backend.evaluation.l2_sdcm import AccessGroup, CacheAccess


class UnsupportedL2Access(ValueError):
    pass


class SDCMCostModelError(UnsupportedL2Access):
    """Costmodel failures are not an L2 capability fallback condition."""


@dataclass(frozen=True)
class L2Transfer:
    key: tuple[int, int]
    kind: str
    storage: tuple
    spans: tuple[tuple[int, int], ...]
    geometry: tuple
    dst_mem: MemLoc | None = None

    @property
    def bytes(self):
        return sum(end - start for start, end in self.spans)


_SUPPORTED = {TileOpCode.COPY, TileOpCode.DATA_COPY, TileOpCode.DATA_COPY_PAD, TileOpCode.FIXPIPE}
_CONTROL = {
    TileOpCode.SET_L2_CACHE_HINT, TileOpCode.DATA_CACHE_CLEAN_AND_INVALID,
    TileOpCode.SET_ATOMIC_ADD, TileOpCode.SET_ATOMIC_MAX, TileOpCode.SET_ATOMIC_MIN,
}
# Bound expansion independently of tensor byte size, without per-byte/line iteration.
MAX_CANONICAL_ACCESSES = 1_000_000
# A whole HiVM run can contain more blocks than a single transfer may expand.
# QKV has ~2.43M boundary intervals; this is a software resource guard, not
# SDCM capacity or a cache-line size. Keep reference storage separately bounded.
MAX_CANONICAL_BLOCKS = 4_000_000
# Separate allocation and pointer-reference guards: interning must not permit
# quadratic prefix geometries to consume unbounded partition tuple storage.
MAX_CANONICAL_REFERENCES = 8_000_000


def validate_l2_event(event):
    if event.op_code in _CONTROL:
        raise UnsupportedL2Access(f"SDCM event {event.id}: unsupported cache/atomic control {event.op_code.value}")


def _integer(value, name, *, positive=False):
    if type(value) is not int or value < (1 if positive else 0):
        raise UnsupportedL2Access(f"unresolved or invalid {name}: {value!r}")
    return value


def _dtype_size(region):
    dtype = region.dtype if isinstance(region.dtype, DType) else DType.from_str(str(region.dtype).upper())
    return dtype.size


def _storage(region, event):
    attrs = region.attrs
    if "gm_address_error" in attrs:
        raise UnsupportedL2Access(attrs["gm_address_error"])
    if "gm_selection" in attrs:
        raise UnsupportedL2Access("unresolved GM descriptor selection")
    if "gm_allocation" in attrs:
        allocation = attrs["gm_allocation"]
        if not isinstance(allocation, str) or not allocation:
            raise UnsupportedL2Access("invalid GM allocation identity")
        return ("hivm_gm", allocation)
    if attrs.get("cache_nested_slice"):
        raise UnsupportedL2Access("nested slices require a composed physical address")
    if "workspace" not in attrs:
        return (region.storage_key,)
    slot = attrs.get("workspace_slot")
    if slot is None:
        raise UnsupportedL2Access("workspace physical slot is unknown; provide gm_slot or workspace_slot")
    _integer(slot, "workspace_slot")
    return (attrs["workspace"], attrs.get("cache_cv_group"), slot)


def _address(region):
    elem = _dtype_size(region)
    if "gm_allocation" in region.attrs:
        base = _integer(region.attrs.get("gm_byte_offset"), "GM byte offset")
        base += _integer(region.attrs.get("gm_base_offset", 0), "GM allocation base offset")
        strides = tuple(_integer(x, "GM byte stride", positive=True) for x in region.attrs.get("byte_strides", ()))
        if len(strides) != len(region.sizes):
            raise UnsupportedL2Access("GM descriptor rank mismatch")
        return base, strides, elem
    offsets = tuple(_integer(x, "GM offset") for x in region.offsets)
    if region.layout not in (None, "ND", "ROW_MAJOR", "row_major") and not {"byte_strides", "physical_strides"}.intersection(region.attrs):
        raise UnsupportedL2Access(f"unknown physical layout {region.layout}")
    if "physical_strides" in region.attrs:
        strides = tuple(_integer(x, "physical stride", positive=True) * elem for x in region.attrs["physical_strides"])
    elif "byte_strides" in region.attrs:
        strides = tuple(_integer(x, "byte stride", positive=True) for x in region.attrs["byte_strides"])
    else:
        raw = region.attrs.get("raw_shape")
        if raw is None:
            if len(offsets) == 1:
                strides = (elem,)
            elif not any(offsets):
                raw = region.sizes
            else:
                raise UnsupportedL2Access("multidimensional GM offset requires raw_shape or byte_strides")
        if raw is not None and not raw and offsets == (0,):
            strides = (elem,)
        elif raw is not None:
            raw = tuple(_integer(x, "raw_shape", positive=True) for x in raw)
            strides = tuple(math.prod(raw[i+1:]) * elem for i in range(len(raw)))
    if len(strides) != len(offsets):
        raise UnsupportedL2Access("GM address rank does not match storage strides")
    base = sum(x * s for x, s in zip(offsets, strides))
    return base, strides, elem


def _normalize_spans(spans):
    result = []
    for start, end in sorted(spans):
        if start < 0 or end < start:
            raise UnsupportedL2Access("invalid physical byte interval")
        if end == start:
            continue
        if result and start < result[-1][1]:
            raise UnsupportedL2Access("overlapping bursts within one transfer are unsupported")
        if result and start == result[-1][1]:
            result[-1] = (result[-1][0], end)
        else:
            result.append((start, end))
    return tuple(result)


def _rows(base, count, width, pitch):
    if count > MAX_CANONICAL_ACCESSES:
        raise UnsupportedL2Access("SDCM row expansion exceeds access budget")
    return [(base + i * pitch, base + i * pitch + width) for i in range(count)]


def _plain_spans(event, region, descriptor, base, strides, elem):
    count = _integer(descriptor["bytes"], "COPY bytes")
    shape = tuple(event.attrs.get("valid_shape") or region.sizes)
    shape = tuple(_integer(x, "COPY shape") for x in shape)
    steps = tuple(region.attrs.get("cache_slice_steps", (1,) * len(shape)))
    if len(shape) != len(strides) or math.prod(shape) * elem != count:
        if math.prod(region.sizes) == 1 and all(x == 1 for x in steps):
            return [(base, base + count)]
        raise UnsupportedL2Access("COPY extent does not match GM geometry")
    steps = tuple(_integer(x, "slice step", positive=True) for x in steps)
    if len(steps) != len(shape) or any(x != 1 for x in steps):
        raise UnsupportedL2Access("stepped DSL slice extents are unsupported; use an explicitly strided tensor view")
    # Coalesce physically contiguous suffix axes before enumerating rows.
    suffix_bytes = elem
    axis = len(shape)
    while axis and strides[axis - 1] == suffix_bytes:
        axis -= 1
        suffix_bytes *= shape[axis]
    rows = math.prod(shape[:axis])
    if rows > MAX_CANONICAL_ACCESSES:
        raise UnsupportedL2Access("SDCM strided expansion exceeds access budget")
    return [(base + sum(i*s for i, s in zip(index, strides)),
             base + sum(i*s for i, s in zip(index, strides)) + suffix_bytes)
            for index in product(*(range(n) for n in shape[:axis]))]


def extract_l2_transfers(event, metadata, attrs=None):
    """Validate all GM effects and translate known instruction geometry."""
    validate_l2_event(event)
    attrs = attrs or event.attrs
    reads = event.attrs.get("_input_regions") or event.reads
    writes = event.attrs.get("_output_regions") or event.writes
    descriptors = [d for d in metadata.get("transfer_instructions", ())
                   if "GM" in {d.get("src_mem"), d.get("dst_mem")}]
    has_gm = any(r.mem_loc == MemLoc.GM for r in [*reads, *writes])
    # Sync/descriptor operations that do not move data are harmless, apart from
    # cache controls rejected above. Composite GM operations need explicit lowering.
    if not descriptors and not has_gm:
        return ()
    if not descriptors and event.op_code == TileOpCode.COPY:
        gm_regions = [r for r in [*reads, *writes] if r.mem_loc == MemLoc.GM]
        if gm_regions and all(0 in r.sizes for r in gm_regions):
            # A masked empty tail issues no DMA and must not warm the cache.
            return ()
    if event.op_code not in _SUPPORTED or not descriptors:
        raise UnsupportedL2Access(f"SDCM event {event.id} ({event.op_code.value}): GM transfer has no physical description")
    transfers = []
    try:
        for index, desc in enumerate(descriptors):
            if desc["src_mem"] == "GM" and desc["dst_mem"] == "GM":
                raise UnsupportedL2Access("GM-to-GM transfer is unsupported")
            read = desc["src_mem"] == "GM"
            regions = [r for r in (reads if read else writes) if r.mem_loc == MemLoc.GM]
            if len(regions) != 1:
                raise UnsupportedL2Access("hidden or ambiguous GM allocation")
            region = regions[0]
            if event.attrs.get("hivm_gm_address_required") and not {"gm_allocation", "gm_address_error"}.intersection(region.attrs):
                raise UnsupportedL2Access("HiVM GM operand is missing its explicit physical descriptor")
            physical_attrs = dict(region.attrs)
            if attrs.get("gm_allocation") is not None:
                if "workspace" not in physical_attrs:
                    raise UnsupportedL2Access("gm_allocation requires a workspace operand")
                physical_attrs["workspace"] = attrs["gm_allocation"]
            slot = attrs.get("gm_slot")
            if slot is None:
                slot = attrs.get("workspace_slot")
            # A transfer can involve two pipe operands with different slots.
            # Each fixed GM operand already carries its own physical address.
            if slot is not None and not physical_attrs.get("fixed_slots"):
                physical_attrs["workspace_slot"] = slot
            if attrs.get("gm_strides") is not None:
                physical_attrs["physical_strides"] = attrs["gm_strides"]
            region = replace(region, attrs=physical_attrs)
            storage = _storage(region, event)
            base, strides, elem = _address(region)
            byte_count = _integer(desc["bytes"], "transfer bytes")
            instruction = desc["instruction"]
            if instruction in {"plain_copy", "plain_fixpipe"}:
                spans = _plain_spans(event, region, desc, base, strides, elem)
            elif "ndNum" in desc:
                n = _integer(desc["nValue"], "nValue")
                d = _integer(desc["dValue"], "dValue")
                nd = _integer(desc["ndNum"], "ndNum")
                pitch = _integer(desc["srcDValue"], "srcDValue") * elem
                nd_pitch = _integer(desc["srcNdMatrixStride"], "srcNdMatrixStride") * elem
                if nd * n > MAX_CANONICAL_ACCESSES:
                    raise UnsupportedL2Access("SDCM ND expansion exceeds access budget")
                spans = [span for matrix in range(nd) for span in _rows(base + matrix*nd_pitch, n, d*elem, pitch)]
            elif event.op_code == TileOpCode.FIXPIPE or "cal_n" in desc or "m" in desc:
                if attrs.get("format", "ROW_MAJOR") != "ROW_MAJOR" or attrs.get("is_channel_split", False):
                    raise UnsupportedL2Access("Fixpipe requires ordinary ROW_MAJOR GM output")
                if attrs.get("nd_num", 1) != 1:
                    raise UnsupportedL2Access("multi-matrix Fixpipe GM addresses are not exposed")
                n = desc.get("cal_n", desc.get("n"))
                m = desc.get("m_size", desc.get("m"))
                if n * m * elem != byte_count:
                    raise UnsupportedL2Access("Fixpipe padded tail has no explicit GM extent")
                column = sum(x.get("cal_n", 0) for x in descriptors[:index])
                pitch = desc.get("dst_stride", attrs.get("dst_stride", n)) * elem
                spans = _rows(base + column*elem, m, n*elem, pitch)
            else:
                blocks = _integer(desc["blockCount"], "blockCount")
                if blocks == 0:
                    spans = []
                else:
                    if byte_count % blocks:
                        raise UnsupportedL2Access("nonintegral bytes per burst")
                    width = byte_count // blocks
                    # A5 lowering exposes the complete byte pitch, including
                    # burst length. Its legacy src/dstStride fields can still
                    # be in 32-byte API units even for an ALIGN instruction.
                    pitch_key = "srcStrideBytes" if read else "dstStrideBytes"
                    if pitch_key in desc:
                        pitch = _integer(desc[pitch_key], "GM byte pitch")
                    else:
                        unit = 1 if "ALIGN" in instruction.upper() else 32
                        stride = _integer(desc.get("srcStride" if read else "dstStride", 0), "GM stride") * unit
                        pitch = width + stride
                    delta = _integer(desc.get("gm_offset_bytes", 0), "GM instruction offset")
                    if len(descriptors) > 1 and "gm_offset_bytes" not in desc:
                        raise UnsupportedL2Access("multiple GM transfers require explicit instruction offsets")
                    spans = _rows(base + delta, blocks, width, pitch)
            spans = _normalize_spans(spans)
            if sum(b-a for a,b in spans) != byte_count:
                raise UnsupportedL2Access("physical intervals disagree with lowered byte count")
            geometry = tuple(sorted((k, repr(v)) for k, v in desc.items() if k != "l2_hit_probability"))
            transfers.append(L2Transfer((event.id, index), "read" if read else "write", storage, spans, geometry,
                                        MemLoc.from_str(desc["dst_mem"])))
    except (KeyError, TypeError, ValueError) as exc:
        raise UnsupportedL2Access(f"SDCM event {event.id} ({event.op_code.value}): {exc}") from exc
    return tuple(transfers)


def canonical_groups(transfers, capacity_bytes):
    """Partition overlapping physical ranges consistently across the whole run."""
    boundaries = {}
    for transfer in transfers:
        bounds = boundaries.setdefault(transfer.storage, set())
        for start, end in transfer.spans:
            bounds.update((start, end))
    boundaries = {key: sorted(value) for key, value in boundaries.items()}
    groups = []
    total = 0
    partitions = {}
    atoms = {}
    references = 0
    for transfer in transfers:
        if transfer.bytes > capacity_bytes:
            raise UnsupportedL2Access(f"SDCM event {transfer.key[0]}: atomic transfer exceeds effective capacity")
        partition_key = (transfer.storage, transfer.spans)
        if partition_key in partitions:
            # Reuse immutable geometry, but retain every dynamic access group.
            groups.append(AccessGroup(transfer.key, transfer.kind, partitions[partition_key]))
            continue
        bounds = boundaries[transfer.storage]
        accesses = []
        for start, end in transfer.spans:
            lo, hi = bisect_left(bounds, start), bisect_left(bounds, end)
            references += hi - lo
            if references > MAX_CANONICAL_REFERENCES:
                raise UnsupportedL2Access(f"SDCM event {transfer.key[0]}: canonical reference storage exceeds budget")
            for i in range(lo, hi):
                size = bounds[i+1] - bounds[i]
                if size > capacity_bytes:
                    raise UnsupportedL2Access(f"SDCM event {transfer.key[0]}: canonical block exceeds effective capacity")
                atom_key = (transfer.storage, bounds[i], bounds[i+1])
                atom = atoms.get(atom_key)
                if atom is None:
                    total += 1
                    if total > MAX_CANONICAL_BLOCKS:
                        raise UnsupportedL2Access(f"SDCM event {transfer.key[0]}: distinct physical blocks exceed access budget")
                    atom = atoms[atom_key] = CacheAccess(atom_key, size)
                accesses.append(atom)
        partitions[partition_key] = tuple(accesses)
        groups.append(AccessGroup(transfer.key, transfer.kind, partitions[partition_key]))
    return groups
