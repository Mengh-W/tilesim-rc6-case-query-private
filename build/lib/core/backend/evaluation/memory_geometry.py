"""Dependency footprints in allocation-relative bytes for explicit GM views.

Logical tensor extents stay unchanged for cost and transfer accounting. Unknown
geometry remains conservative; no contiguous layout is invented for a view.
"""
from itertools import product
from math import prod
from core.common.entity import DType


def gm_spans(region):
    attrs = region.attrs
    offset = attrs.get('gm_byte_offset')
    base = attrs.get('gm_base_offset', 0)
    strides = tuple(attrs.get('byte_strides', ()))
    shape = region.sizes
    if ('gm_address_error' in attrs or type(offset) is not int or type(base) is not int
            or len(strides) != len(shape)
            or any(type(v) is not int for v in (*shape, *strides))
            or any(v < 0 for v in shape)):
        return None
    if 0 in shape:
        return ()
    try:
        dtype = region.dtype if isinstance(region.dtype, DType) else DType.from_str(str(region.dtype).upper())
        width = dtype.size
    except (ValueError, AttributeError, KeyError):
        return None
    offset += base
    axis = len(shape)
    while axis and strides[axis - 1] == width:
        axis -= 1
        width *= shape[axis]
    # A resource guard, not a hardware parameter. Large irregular footprints
    # remain unknown instead of assuming their holes are disjoint.
    if prod(shape[:axis]) > 65536:
        return None
    spans = sorted((offset + sum(i*s for i, s in zip(index, strides)),
                    offset + sum(i*s for i, s in zip(index, strides)) + width)
                   for index in product(*(range(n) for n in shape[:axis])))
    merged = []
    for lo, hi in spans:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return tuple(merged)


def spans_overlap(a, b):
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = a[i]; other_lo, other_hi = b[j]
        if lo < other_hi and other_lo < hi:
            return True
        if hi <= other_hi:
            i += 1
        else:
            j += 1
    return False


def spans_cover(outer, inner):
    i = 0
    for lo, hi in inner:
        while i < len(outer) and outer[i][1] <= lo:
            i += 1
        if i == len(outer) or outer[i][0] > lo or outer[i][1] < hi:
            return False
    return True
