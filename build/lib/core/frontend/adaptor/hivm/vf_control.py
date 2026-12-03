"""Resolve supported VF control flow before collecting executable intrinsics.

Unknown control flow is rejected, never flattened or costed as one iteration.
This normalization does not introduce a second IR.
"""
import re
from core.common.static_expr import eval_static_expr
from .scalar_cast import integer_cast_expr, integer_operation_expr


def normalize_control(lines, bindings=None):
    from .hivm_parser import parse_for_loop, _vector_function_loop_repeats
    recovered_cfg = _vector_function_loop_repeats(lines)
    def visit(lines, inherited):
        constants = dict(inherited)
        output = []
        i = 0
        while i < len(lines):
            line = lines[i]
            loop = parse_for_loop(lines, i)
            if loop:
                def bound(token):
                    try:
                        return int(token) if not token.startswith('%') else constants[token]
                    except (ValueError, KeyError):
                        raise ValueError(f'Unresolved HiVM VF loop bound: {token}; bind scalar call arguments before lowering') from None
                lb, ub, step = map(bound, (loop.lower_bound, loop.upper_bound, loop.step))
                if step <= 0:
                    raise ValueError('HiVM VF scf.for requires a positive step')
                if ub > lb:
                    # Give downstream loop/address recovery literal bounds.
                    header = line
                    for token, value in zip((loop.lower_bound, loop.upper_bound, loop.step), (lb, ub, step)):
                        if token.startswith('%'):
                            header = re.sub(re.escape(token) + r'(?![\w.#-])', str(value), header)
                    output.append(header)
                    nested = dict(constants)
                    for name in (loop.iter_var, *loop.iter_args):
                        nested.pop(name, None)
                    output.extend(visit(lines[i+1:loop.end_line_idx], nested))
                    output.append(lines[loop.end_line_idx])
                i = loop.end_line_idx + 1
                continue
            branch = re.search(r'\bscf\.if\s+(%[\w.#-]+|true|false)\b', line)
            if branch:
                cond = {'true': True, 'false': False}.get(branch[1], constants.get(branch[1]))
                if cond is None:
                    raise ValueError(f'Unresolved HiVM VF branch condition: {branch[1]}')
                if '=' in line.split('scf.if')[0]:
                    raise ValueError('HiVM VF result-producing scf.if is not supported')
                depth, otherwise, end = 1, None, None
                for j in range(i+1, len(lines)):
                    candidate = lines[j]
                    if depth == 1 and re.match(r'\s*}\s*else\s*{', candidate):
                        otherwise = j
                    depth += candidate.count('{') - candidate.count('}')
                    if depth == 0:
                        end = j
                        break
                if end is None:
                    raise ValueError('Unterminated HiVM VF branch')
                chosen = lines[i+1:otherwise if otherwise is not None else end] if cond else (lines[otherwise+1:end] if otherwise is not None else [])
                output.extend(visit(chosen, constants))
                i = end+1
                continue
            # CFG conditionals need their own control-flow recovery. Do not
            # silently turn them into an unconditional instruction stream.
            cfg_branch = re.search(r'\b(?:cf|llvm)\.cond_br\b', line)
            cfg_target = re.search(r'\b(?:cf|llvm)\.cond_br\s+%[\w.#-]+,\s*(\^[\w.$-]+)\s*,', line)
            if (cfg_branch and (cfg_target is None or cfg_target[1] not in recovered_cfg)) or re.search(r'\b(?:scf\.(?:while|index_switch)|cf\.switch|llvm\.switch)\b', line):
                raise ValueError(f'Unsupported HiVM VF control flow: {line.strip()}')
            match = re.match(r'\s*(%[\w.#-]+)\s*=\s*(.*)', line)
            if match:
                name, expr = match.groups()
                const = re.match(r'(?:arith.constant|llvm.mlir.constant)\s*\(?\s*(-?\d+|true|false)', expr)
                if const:
                    constants[name] = {'true':True, 'false':False}.get(const[1], None)
                    if constants[name] is None:
                        constants[name] = int(const[1])
                else:
                    operands = re.findall(r'%[\w.#-]+', expr)
                    op = expr.split()[0] if expr.split() else ''
                    if operands and all(v in constants for v in operands) and op.startswith('arith.'):
                        if op in {'arith.trunci','arith.extsi','arith.extui','arith.index_cast','arith.index_castui'}:
                            value = integer_cast_expr(op, constants[operands[0]], expr)
                        else:
                            value = integer_operation_expr(op, [str(constants[v]) for v in operands], expr)
                        if value is not None:
                            constants[name] = eval_static_expr(value)
            output.append(line)
            i += 1
        return output
    constants = {k:v for k,v in (bindings or {}).items() if type(v) in (int,bool)}
    return visit(lines, constants)
