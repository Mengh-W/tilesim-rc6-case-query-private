"""Physical local-memory views shared by dependency binding and VF arguments.

Offsets/strides are bytes. Conditional roots are selected at execution time;
SSA names are never used as a substitute allocation for arith.select.
"""
from core.common.entity import DType
from .gm_address import expr, strides_for


def map_view(view, transform):
    if 'selection' in view:
        cond, yes, no = view['selection']
        return {'selection': (cond, map_view(yes, transform), map_view(no, transform))}
    return transform(dict(view))


def descriptor(tensor):
    physical = tensor.physical_address or {}
    if 'hivm_local_view' in physical:
        return physical['hivm_local_view']
    if tensor.dependency_tensor is not None:
        return descriptor(tensor.dependency_tensor)
    if tensor.raw_tensor is not None:
        view = descriptor(tensor.raw_tensor)
        if tensor.offsets is not None:
            def rebase(parent):
                if len(tensor.offsets) != len(parent['strides']):
                    raise ValueError('Local view explicit offsets have inconsistent rank')
                offset = 0
                for index, stride in zip(tensor.offsets, parent['strides']):
                    offset = expr('+', offset, expr('*', index, stride))
                return dict(parent, byte_offset=offset, shape=list(tensor.shape))
            return map_view(view, rebase)
        return view
    dtype = tensor.dtype if isinstance(tensor.dtype, DType) else DType.from_str(str(tensor.dtype).upper())
    strides = strides_for(tensor.shape, dtype.size)
    offset = 0
    for index, stride in zip(tensor.offsets or [0] * len(strides), strides):
        offset = expr('+', offset, expr('*', index, stride))
    return {'root': tensor.origin_name or tensor.name, 'byte_offset': offset,
            'strides': strides, 'shape': list(tensor.shape)}


def select(condition, yes, no):
    a, b = descriptor(yes), descriptor(no)
    if a == b:
        return a
    if isinstance(condition, (bool, int)):
        return a if condition else b
    return {'selection': (condition, a, b)}


def subview(source, offsets, sizes, steps, keep):
    def apply(view):
        strides = view['strides']
        if not len(strides) == len(offsets) == len(sizes) == len(steps):
            raise ValueError('Local subview physical rank mismatch')
        offset = view['byte_offset']
        for index, stride in zip(offsets, strides):
            offset = expr('+', offset, expr('*', index, stride))
        return dict(view, byte_offset=offset,
                    strides=[expr('*', strides[i], steps[i]) for i in keep],
                    shape=[sizes[i] for i in keep])
    return map_view(source, apply)


def reshape(source, groups, shape, collapse):
    def apply(view):
        old = view['strides']
        if collapse:
            from core.common.affine_expr import fold_affine_expr
            strides = []
            for group in groups:
                # Unit dimensions have no varying coordinate. Their stride is
                # irrelevant, including a padded outer stride on [1, tail].
                active = [i for i in group if view['shape'][i] != 1]
                for left, right in zip(active, active[1:]):
                    expected = expr('*', old[right], view['shape'][right])
                    if fold_affine_expr(old[left]) != fold_affine_expr(expected):
                        raise ValueError('Cannot prove contiguous local collapse_shape')
                strides.append(old[active[-1] if active else group[-1]])
        else:
            strides = [0] * len(shape)
            for stride, group in zip(old, groups):
                for i in reversed(group):
                    strides[i] = stride
                    stride = expr('*', stride, shape[i])
        return dict(view, strides=strides, shape=list(shape))
    return map_view(source, apply)


def formal_memory(view):
    if 'selection' in view:
        cond, yes, no = view['selection']
        a, b = formal_memory(yes), formal_memory(no)
        root_a = a['root'] if a.get('root_is_expr') else repr(a['root'])
        root_b = b['root'] if b.get('root_is_expr') else repr(b['root'])
        return {'root': f'({root_a} if {cond} else {root_b})', 'root_is_expr': True,
                'byte_offset': f"({a['byte_offset']} if {cond} else {b['byte_offset']})"}
    return {'root': view['root'], 'root_is_expr': view.get('root_is_expr', False),
            'byte_offset': view['byte_offset']}


def scalar_components(view):
    """Flatten a local pointer into expressions suitable for SSA loop carries."""
    if 'selection' in view:
        cond, yes, no = view['selection']
        a, b = scalar_components(yes), scalar_components(no)
        if a.keys() != b.keys():
            raise ValueError('Local loop carry branches have incompatible ranks')
        return {k: a[k] if a[k] == b[k] else f'({a[k]} if {cond} else {b[k]})' for k in a}
    return {'root': view['root'] if view.get('root_is_expr') else repr(view['root']),
            'byte_offset': view['byte_offset'],
            **{f'stride_{i}': x for i, x in enumerate(view['strides'])},
            **{f'shape_{i}': x for i, x in enumerate(view['shape'])}}


def carried_view(components, rank):
    return dict(root=components['root'], root_is_expr=True,
                byte_offset=components['byte_offset'],
                strides=[components[f'stride_{i}'] for i in range(rank)],
                shape=[components[f'shape_{i}'] for i in range(rank)])
