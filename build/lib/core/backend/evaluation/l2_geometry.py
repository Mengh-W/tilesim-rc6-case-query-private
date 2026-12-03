# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Exact compact partitions for regular strided physical footprints.

Rectangles live in byte-address space, not tensor coordinates. Each atom is an
always-coaccessed set of byte intervals; holes are never counted as traffic.
"""
import math
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass

from core.backend.evaluation.l2_access import UnsupportedL2Access, MAX_CANONICAL_BLOCKS, MAX_CANONICAL_REFERENCES
from core.backend.evaluation.l2_sdcm import AccessGroup, CacheAccess


@dataclass(frozen=True)
class StridedSpans:
    start: int
    width: int
    pitch: int
    count: int

    def __len__(self):
        return self.count

    def __iter__(self):
        for i in range(self.count):
            start = self.start + i * self.pitch
            yield start, start + self.width


def compact_spans(spans):
    if isinstance(spans, StridedSpans) or len(spans) < 2:
        return spans
    start, end = spans[0]
    width, pitch = end - start, spans[1][0] - start
    if pitch > width and all(a == start + i * pitch and b-a == width for i,(a,b) in enumerate(spans)):
        return StridedSpans(start, width, pitch, len(spans))
    return spans


def interval_storage(spans):
    return 1 if isinstance(spans, StridedSpans) else len(spans)


def interval_widths(spans):
    if isinstance(spans, StridedSpans):
        yield spans.width
    else:
        for a,b in spans:
            yield b-a


def rectangular_groups(transfers, capacity_bytes):
    """Return exact groups, or None when geometry needs the general partitioner.

    A common pitch per allocation permits exact 2D boundary splitting. Adjacent
    rows in a cell are coaccessed by every transfer and may share one history key.
    """
    per_storage = defaultdict(list)
    for t in transfers:
        per_storage[t.storage].append(t)
    rectangles = {}
    bounds = {}
    strided_storage = set()
    for storage, items in per_storage.items():
        pitches = {t.spans.pitch for t in items if isinstance(t.spans, StridedSpans)}
        if len(pitches) > 1:
            return None
        if pitches:
            strided_storage.add(storage)
        pitch = next(iter(pitches)) if pitches else 1
        rows, cols = set(), set()
        for t in items:
            spans = t.spans
            if isinstance(spans, StridedSpans):
                r,c = divmod(spans.start,pitch)
                if c + spans.width > pitch:
                    return None
                rect=(r,r+spans.count,c,c+spans.width)
            elif len(spans)==1:
                a,b=spans[0]
                r,c=divmod(a,pitch)
                if c+(b-a)<=pitch:
                    rect=(r,r+1,c,c+b-a)
                elif c==0 and (b-a)%pitch==0:
                    rect=(r,r+(b-a)//pitch,0,pitch)
                else:
                    return None
            else:
                return None
            if (rect[1]-rect[0])*(rect[3]-rect[2]) > capacity_bytes:
                raise UnsupportedL2Access('atomic transfer exceeds effective capacity')
            rectangles[t.key]=rect
            rows.update(rect[:2]);cols.update(rect[2:])
        bounds[storage]=(sorted(rows),sorted(cols))
    atoms, partitions, groups = {}, {}, []
    references=0
    unit=0
    for t in transfers:
        rect=rectangles[t.key]
        key=(t.storage,rect)
        accesses=partitions.get(key)
        if accesses is None:
            rows,cols=bounds[t.storage]
            lo,hi=bisect_left(rows,rect[0]),bisect_left(rows,rect[1])
            left,right=bisect_left(cols,rect[2]),bisect_left(cols,rect[3])
            references+=(hi-lo)*(right-left)
            if references>MAX_CANONICAL_REFERENCES:
                raise UnsupportedL2Access('partition budget: rectangle references')
            accesses=[]
            for i in range(lo,hi):
                for j in range(left,right):
                    atom_key=(t.storage,i,j)
                    atom=atoms.get(atom_key)
                    if atom is None:
                        if len(atoms)>=MAX_CANONICAL_BLOCKS:
                            raise UnsupportedL2Access('partition budget: rectangle atoms')
                        size=(rows[i+1]-rows[i])*(cols[j+1]-cols[j])
                        unit=math.gcd(unit,cols[j+1]-cols[j] if t.storage in strided_storage else size)
                        atom=atoms[atom_key]=CacheAccess(atom_key,size)
                    accesses.append(atom)
            accesses=partitions[key]=tuple(accesses)
        groups.append(AccessGroup(t.key,t.kind,accesses))
    return groups, unit
