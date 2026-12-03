"""HiVM GM descriptors. Logical tensor regions remain dependency-only views."""
from __future__ import annotations
import re
from core.common.entity import MemLoc


def expr(op, a, b):
    if isinstance(a, int) and isinstance(b, int):
        return a + b if op == '+' else a * b
    if op == '+' and a == 0: return b
    if op == '+' and b == 0: return a
    if op == '*' and (a == 0 or b == 0): return 0
    if op == '*' and a == 1: return b
    if op == '*' and b == 1: return a
    return f'(({a}) {op} ({b}))'


def strides_for(shape, element_bytes):
    strides = []
    stride = element_bytes
    for size in reversed(shape):
        strides.append(stride)
        stride = expr('*', stride, size)
    return list(reversed(strides))


def descriptor(tensor):
    current = tensor
    while current is not None:
        if current.physical_address is not None:
            return current.physical_address
        current = current.raw_tensor
    return {'gm_address_error': f'no physical descriptor for {tensor.name}'}


def map_descriptor(view, transform):
    if 'gm_selection' in view:
        condition, yes, no = view['gm_selection']
        return {'gm_selection': (condition, map_descriptor(yes, transform), map_descriptor(no, transform))}
    if 'gm_address_error' in view:
        return dict(view)
    return transform(view)


def root_descriptor(tensor, memref, allocation, resolve, binding=None):
    elem = tensor.dtype.size
    result = {'gm_allocation': allocation, 'gm_parameter': tensor.name, 'gm_byte_offset': 0,
              'gm_parameter_view_offset': 0,
              'byte_strides': strides_for(tensor.shape, elem)}
    if binding is not None:
        if not isinstance(binding, dict) or not isinstance(binding.get('allocation'), str):
            raise ValueError('gm_allocations entries require allocation and optional byte_offset/byte_strides')
        result['gm_allocation'] = binding['allocation']
        # The allocation's aligned pointer may itself begin inside a runtime buffer.
        result['gm_base_offset'] = binding.get('byte_offset', 0)
        if 'byte_strides' in binding:
            result['byte_strides'] = list(binding['byte_strides'])
    layout = re.search(r'strided<\[([^]]*)\](?:,\s*offset:\s*([^>]+))?>', memref)
    if layout:
        tokens = [s.strip() for s in layout.group(1).split(',') if s.strip()]
        offset = (layout.group(2) or '0').strip()
        if '?' in tokens or offset == '?':
            return dict(result, gm_address_error=f'missing runtime strided descriptor for {tensor.name}')
        result.update(gm_byte_offset=expr('*', resolve(offset), elem),
                      byte_strides=[expr('*', resolve(s), elem) for s in tokens])
    elif 'affine_map<' in memref or re.search(r'#(?!hivm\.address_space\b)[\w.]+', memref):
        return dict(result, gm_address_error=f'unsupported root layout for {tensor.name}')
    if binding is not None and 'byte_strides' in binding:
        result['byte_strides'] = list(binding['byte_strides'])
    return result


def reinterpret(source, offset, strides, elem):
    def apply(v):
        return dict(v, gm_byte_offset=expr('*', offset, elem),
                    byte_strides=[expr('*', s, elem) for s in strides])
    # reinterpret replaces layout even if the source's dynamic layout was unknown;
    # allocation/pointer identity must still have been recorded by the caller.
    return map_descriptor(source, apply)


def subview(source, offsets, steps, keep):
    def apply(v):
        strides = v['byte_strides']
        if len(strides) != len(offsets) or len(steps) != len(offsets):
            return {'gm_address_error': 'subview physical rank mismatch'}
        offset = v['gm_byte_offset']
        for index, stride in zip(offsets, strides): offset = expr('+', offset, expr('*', index, stride))
        return dict(v, gm_byte_offset=offset,
                    byte_strides=[expr('*', strides[i], steps[i]) for i in keep])
    return map_descriptor(source, apply)


def reshape(source, groups, shape, collapse):
    def apply(v):
        old = v['byte_strides']
        try:
            if collapse:
                strides = [old[g[-1]] for g in groups]
            else:
                strides = [0] * len(shape)
                for stride, group in zip(old, groups):
                    for i in reversed(group):
                        strides[i] = stride
                        stride = expr('*', stride, shape[i])
            return dict(v, byte_strides=strides)
        except IndexError:
            return {'gm_address_error': 'reshape physical rank mismatch'}
    return map_descriptor(source, apply)


def select(condition, yes, no):
    a, b = descriptor(yes), descriptor(no)
    if a == b: return dict(a)
    if isinstance(condition, (bool, int)): return dict(a if condition else b)
    return {'gm_selection': (condition, a, b)}
