"""Decode HiVM strided metadata using the existing physical view descriptors."""
from core.common.entity import MemLoc
from core.common.static_expr import eval_static_expr
from core.frontend.adaptor.mir_utils import TensorRef
from core.frontend.adaptor.hivm import gm_address, local_address


def _elements(value, itemsize):
    """MLIR metadata is in elements; physical descriptors are in bytes."""
    if isinstance(value, int):
        if value % itemsize:
            raise ValueError('Strided metadata is not aligned to its element type')
        return value // itemsize
    expression = f'(({value}) // {itemsize})'
    try:
        return eval_static_expr(expression)
    except (ValueError, TypeError, NameError):
        return expression


def extract_metadata(tensor, base_name):
    """Return a rank-zero allocation view plus offset, sizes and element strides."""
    itemsize = tensor.dtype.size
    base = TensorRef(base_name, [], tensor.dtype, tensor.mem_loc)
    if tensor.mem_loc == MemLoc.GM:
        view = gm_address.descriptor(tensor)

        def components(current):
            if 'gm_selection' in current:
                condition, yes, no = current['gm_selection']
                a, b = components(yes), components(no)
                if len(a) != len(b):
                    raise ValueError('Selected GM metadata has incompatible ranks')
                return [x if x == y else f'({x} if {condition} else {y})' for x, y in zip(a, b)]
            if 'gm_address_error' in current:
                raise ValueError(current['gm_address_error'])
            return [current['gm_byte_offset'], *current['byte_strides']]

        values = components(view)
        base.physical_address = gm_address.map_descriptor(
            view, lambda current: dict(current, gm_byte_offset=0, byte_strides=[]))
        offset, strides = values[0], values[1:]
        sizes = list(tensor.shape)
    else:
        view = local_address.descriptor(tensor)
        values = local_address.scalar_components(view)
        sizes = [values[f'shape_{i}'] for i in range(len(tensor.shape))]
        strides = [values[f'stride_{i}'] for i in range(len(tensor.shape))]
        offset = values['byte_offset']
        base.physical_address = {'hivm_local_view': local_address.map_view(
            view, lambda current: dict(current, byte_offset=0, shape=[], strides=[]))}
    if len(strides) != len(sizes):
        raise ValueError('Strided metadata descriptor rank mismatch')
    return base, _elements(offset, itemsize), sizes, [_elements(s, itemsize) for s in strides]
