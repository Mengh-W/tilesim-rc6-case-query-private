"""Architecture-independent MatMul parameter aliases and conflict rules."""

def normalize_matmul_input(op_input):
    """Normalize native transpose aliases without mutating the caller's payload."""
    result = dict(op_input)
    for section in ('extra_param', 'input_dict'):
        if not op_input.get(section):
            continue
        values = {key.lower(): value for key, value in op_input[section].items()}
        for canonical, alias in (('transpose_x1', 'transpose_a'), ('transpose_x2', 'transpose_b')):
            if alias in values:
                value = values.pop(alias)
                if canonical in values and (type(value) is not type(values[canonical]) or value != values[canonical]):
                    raise ValueError(f'Conflicting {canonical} and {alias}')
                values[canonical] = value
        result[section] = values
    return result
