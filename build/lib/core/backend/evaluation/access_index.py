"""Conservative interval candidates for dependency footprints.

An augmented treap avoids scanning disjoint output tiles. Exact geometry checks
remain the caller's responsibility; unknown or incompatible views stay conservative.
"""
from collections.abc import MutableMapping
from dataclasses import dataclass


def _bounds(region):
    if 'gm_dependency_spans' in region.attrs:
        spans = region.attrs['gm_dependency_spans']
        if spans is None or not spans:
            return None
        return 'bytes', ((spans[0][0], spans[-1][1]),)
    view = region.attrs.get('hivm_dependency_view', {'offsets':region.offsets, 'sizes':region.sizes})
    offsets, sizes = view['offsets'], view['sizes']
    if not sizes or len(offsets) != len(sizes) or any(type(x) is not int for x in (*offsets, *sizes)):
        return None
    if any(size <= 0 for size in sizes):
        return None
    return ('axes', len(sizes)), tuple((offset, offset + size) for offset, size in zip(offsets, sizes))


@dataclass
class _Node:
    order: tuple
    end: int
    key: object
    priority: int
    left: object = None
    right: object = None
    max_end: int = 0
    size: int = 1


def _update(n):
    if n:
        n.size = 1 + (n.left.size if n.left else 0) + (n.right.size if n.right else 0)
        n.max_end = max(n.end, n.left.max_end if n.left else n.end, n.right.max_end if n.right else n.end)
    return n


def _merge(a, b):
    if not a or not b:
        return a or b
    if a.priority < b.priority:
        a.right = _merge(a.right, b)
        return _update(a)
    b.left = _merge(a, b.left)
    return _update(b)


def _split(n, order):
    if n is None:
        return None, None
    if n.order < order:
        n.right, right = _split(n.right, order)
        return _update(n), right
    left, n.left = _split(n.left, order)
    return left, _update(n)


def _remove(n, order):
    if n.order == order:
        return _merge(n.left, n.right)
    if order < n.order:
        n.left = _remove(n.left, order)
    else:
        n.right = _remove(n.right, order)
    return _update(n)


def _query(n, lo, hi):
    if n is None or n.max_end <= lo:
        return
    yield from _query(n.left, lo, hi)
    if n.order[0] < hi:
        if n.end > lo:
            yield n.key
        yield from _query(n.right, lo, hi)


def _rank(node, value, *, inclusive=False):
    """Count endpoints below a bound in logarithmic expected time."""
    count = 0
    while node:
        if node.order[0] < value or (inclusive and node.order[0] == value):
            count += 1 + (node.left.size if node.left else 0)
            node = node.right
        else:
            node = node.left
    return count


class AccessIndex(MutableMapping):
    """Map exact footprint keys to accesses with an overlap candidate index."""
    def __init__(self):
        self.data = {}
        self.entries = {}
        self.roots = {}
        self.unknown = set()
        self.serial = 0

    def __getitem__(self, key):
        return self.data[key]

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)

    def __delitem__(self, key):
        entry = self.entries.pop(key)
        if entry is None:
            self.unknown.remove(key)
        else:
            domain, orders = entry
            for axis, (start, end) in enumerate(orders):
                starts, ends = self.roots[domain][axis]
                self.roots[domain][axis] = (_remove(starts, start), _remove(ends, end))
            if self.roots[domain][0][0] is None:
                del self.roots[domain]
        del self.data[key]

    def __setitem__(self, key, value):
        if key in self.data:
            del self[key]
        self.data[key] = value
        bounds = _bounds(value.region)
        if bounds is None:
            self.entries[key] = None
            self.unknown.add(key)
            return
        domain, intervals = bounds
        self.serial += 1
        # SplitMix64 gives reproducible priorities even for monotonic addresses.
        priority = (self.serial + 0x9e3779b97f4a7c15) & ((1 << 64)-1)
        priority = ((priority ^ (priority >> 30)) * 0xbf58476d1ce4e5b9) & ((1 << 64)-1)
        priority = ((priority ^ (priority >> 27)) * 0x94d049bb133111eb) & ((1 << 64)-1)
        priority ^= priority >> 31
        roots = self.roots.setdefault(domain, [(None, None) for _ in intervals])
        orders = []
        for axis, (lo, hi) in enumerate(intervals):
            start, end = (lo, self.serial), (hi, self.serial)
            pair = []
            for tree, order in zip(roots[axis], (start, end)):
                node = _Node(order, hi, key, priority, max_end=hi)
                left, right = _split(tree, order)
                pair.append(_merge(_merge(left, node), right))
            roots[axis] = tuple(pair)
            orders.append((start, end))
        self.entries[key] = (domain, orders)

    def candidates(self, region):
        bounds = _bounds(region)
        if bounds is None:
            yield from self.data.items()
            return
        domain, intervals = bounds
        for key in self.unknown:
            yield key, self.data[key]
        for other, roots in self.roots.items():
            if other != domain:
                keys = self._keys(roots[0][0])
            else:
                # Count overlap on every axis without enumerating candidates.
                # A region must overlap on all axes, so any one is conservative.
                counts = [_rank(starts, hi) - _rank(ends, lo, inclusive=True)
                          for (starts, ends), (lo, hi) in zip(roots, intervals)]
                axis = min(range(len(counts)), key=counts.__getitem__)
                if counts[axis] == 0:
                    continue
                keys = _query(roots[axis][0], *intervals[axis])
            for key in keys:
                yield key, self.data[key]

    @staticmethod
    def _keys(node):
        if node:
            yield from AccessIndex._keys(node.left)
            yield node.key
            yield from AccessIndex._keys(node.right)
