"""Translate scalar affine-map expressions without losing integer semantics."""
import re


def affine_expr_to_python(expression: str, bindings: dict[str, str]) -> str:
    tokens = re.findall(r'ceildiv|floordiv|mod|[ds]\d+|\d+|[()+*\-]', expression)
    if ''.join(tokens) != re.sub(r'\s+', '', expression):
        raise ValueError(f'Unsupported scalar affine expression: {expression}')
    index = 0

    def atom():
        nonlocal index
        if index >= len(tokens):
            raise ValueError(f'Incomplete affine expression: {expression}')
        token = tokens[index]
        index += 1
        if token == '-':
            return f'(-{atom()})'
        if token == '(':
            value = expr(0)
            if index >= len(tokens) or tokens[index] != ')':
                raise ValueError(f'Unbalanced affine expression: {expression}')
            index += 1
            return value
        if token in bindings:
            return f'({bindings[token]})'
        if token.isdigit():
            return token
        raise ValueError(f'Unbound affine operand {token}: {expression}')

    precedence = {'+': 1, '-': 1, '*': 2, 'floordiv': 2, 'ceildiv': 2, 'mod': 2}

    def expr(minimum):
        nonlocal index
        left = atom()
        while index < len(tokens) and precedence.get(tokens[index], -1) >= minimum:
            op = tokens[index]
            index += 1
            right = expr(precedence[op] + 1)
            if op == 'ceildiv':
                # ceil(a/b) = -floor(-a/b), also for negative a.
                left = f'(-((-({left})) // ({right})))'
            else:
                left = f'({left} { {"floordiv": "//", "mod": "%"}.get(op, op)} {right})'
        return left

    result = expr(0)
    if index != len(tokens):
        raise ValueError(f'Unexpected affine suffix: {expression}')
    return result
