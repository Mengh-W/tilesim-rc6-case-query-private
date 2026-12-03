"""Bit-width-aware scalar integer casts for the 64-bit Ascend index ABI."""
import re


def integer_cast_expr(op, value, line):
    signature = re.search(r':\s*(i\d+|index)\s+to\s+(i\d+|index)(?:\s|$)', line)
    if signature is None:
        raise ValueError(f'Unsupported HiVM scalar cast: {line}')
    source, target = signature.groups()
    src = 64 if source == 'index' else int(source[1:])
    dst = 64 if target == 'index' else int(target[1:])
    if min(src, dst) <= 0:
        raise ValueError(f'Invalid HiVM integer width: {line}')
    if (op == 'arith.trunci' and src <= dst
            or op in {'arith.extsi', 'arith.extui'} and src >= dst):
        raise ValueError(f'Invalid HiVM cast widths: {line}')
    if op.startswith('arith.index_cast') and (source == 'index') == (target == 'index'):
        raise ValueError(f'Index cast requires exactly one index type: {line}')
    if op in {'arith.extui', 'arith.index_castui'}:
        return f'(({value}) % {1 << min(src, dst)})'
    # A signless integer is stored in signed canonical form here. An unsigned
    # extension recovers its bit pattern through modulo, rather than int().
    bits = dst if op == 'arith.trunci' else min(src, dst)
    sign = 1 << (bits - 1)
    return f'((({value}) + {sign}) % {1 << bits} - {sign})'


def integer_operation_expr(op, operands, line):
    """Lower signless scalar integer arithmetic to one bit-width-aware expression.

    Lambda parameters bind each operand once, avoiding exponential duplication
    of dynamic SSA expressions. Invalid shifts/division produce an explicit
    execution error instead of a fabricated loop bound.
    """
    name = op.removeprefix('arith.')
    supported = {'cmpi', 'addi', 'subi', 'muli', 'mulsi', 'andi', 'ori', 'xori',
                 'divsi', 'divui', 'remsi', 'remui', 'minsi', 'minui', 'maxsi',
                 'maxui', 'shli', 'shrsi', 'shrui', 'ceildivsi', 'ceildivui', 'floordivsi'}
    if name not in supported:
        return None
    match = re.search(r':\s*(i\d+|index)\s*(?:loc\(.*\))?$', line.strip())
    if match is None or len(operands) != 2:
        raise ValueError(f'Unsupported scalar integer operation: {line}')
    bits = 64 if match[1] == 'index' else int(match[1][1:])
    if bits <= 0:
        raise ValueError(f'Invalid integer width: {line}')
    modulus, sign = 1 << bits, 1 << (bits - 1)
    unsigned = lambda x: f'(({x}) % {modulus})'
    signed = lambda x: f'((({x}) + {sign}) % {modulus} - {sign})'
    a, b = (unsigned('a'), unsigned('b')) if name.endswith('ui') else (signed('a'), signed('b'))
    if name == 'cmpi':
        pred = re.search(r'arith\.cmpi\s+(\w+),', line)
        operators = {'eq':'==','ne':'!=','slt':'<','sle':'<=','sgt':'>','sge':'>=',
                     'ult':'<','ule':'<=','ugt':'>','uge':'>='}
        if pred is None or pred[1] not in operators:
            raise ValueError(f'Unsupported integer predicate: {line}')
        a,b = (unsigned('a'),unsigned('b')) if pred[1].startswith('u') else (signed('a'),signed('b'))
        body = f'{a} {operators[pred[1]]} {b}'
    elif name in {'minsi','minui','maxsi','maxui'}:
        body = f'({a} if {a} {"<" if name.startswith("min") else ">"} {b} else {b})'
    elif name in {'divsi','remsi','ceildivsi','floordivsi'}:
        # Python // rounds down; MLIR divsi rounds toward zero. No float conversion.
        quotient = f'((-(-a // b)) if (a < 0) != (b < 0) else (a // b))'
        # For opposite signs ceil(a/b) == -floor(-a/b).
        value = {'divsi':quotient, 'remsi':f'(a - ({quotient}) * b)',
                 'ceildivsi':'-((-a) // b)', 'floordivsi':'a // b'}[name]
        body = f'(lambda a,b: (1 // 0) if b == 0 or (a == {-sign} and b == -1) else {value})({a}, {b})'
    elif name in {'divui','remui','ceildivui'}:
        body = f'{a} // {b}' if name == 'divui' else (f'{a} % {b}' if name == 'remui' else f'-((-{a}) // {b})')
    elif name in {'shli','shrsi','shrui'}:
        shift = unsigned('b')
        value = f'{a} {"<<" if name == "shli" else ">>"} {shift}'
        body = f'({signed(value)} if {shift} < {bits} else (1 // 0))' if name == 'shli' else f'({value} if {shift} < {bits} else (1 // 0))'
    else:
        operator = {'addi':'+','subi':'-','muli':'*','mulsi':'*','andi':'&','ori':'|','xori':'^'}[name]
        body = signed(f'a {operator} b')
    return f'(lambda a,b: {body})(({operands[0]}), ({operands[1]}))'
