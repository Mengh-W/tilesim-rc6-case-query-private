"""Small helpers for expansion output specs."""


def output_shape(node, idx=0, fallback=None):
    shapes = getattr(node, "output_shapes", []) or []
    if idx < len(shapes):
        return tuple(shapes[idx])
    return tuple(fallback) if fallback is not None else None


def output_dtype(node, idx=0, fallback=None):
    dtypes = getattr(node, "output_dtypes", []) or []
    if idx < len(dtypes):
        return dtypes[idx]
    return fallback


def input_shape(node, idx=0, fallback=None):
    shapes = getattr(node, "input_shapes", []) or []
    if idx < len(shapes):
        return tuple(shapes[idx])
    return tuple(fallback) if fallback is not None else None


def input_dtype(node, idx=0, fallback=None):
    dtypes = getattr(node, "input_dtypes", []) or []
    if idx < len(dtypes):
        return dtypes[idx]
    return fallback


def normalize_dims(dim, rank):
    if dim is None:
        return tuple(range(rank))
    dims = (dim,) if isinstance(dim, int) else tuple(dim)
    return tuple(d + rank if d < 0 else d for d in dims)


def reduced_shape(shape, dim=None, keepdim=True):
    shape = list(shape)
    dims = normalize_dims(dim, len(shape))
    if keepdim:
        for d in dims:
            shape[d] = 1
        return tuple(shape)
    for d in sorted(dims, reverse=True):
        shape.pop(d)
    return tuple(shape)
