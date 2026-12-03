# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Normalize supported while regions to cost-only counted work, preserving the API."""
import re
from dataclasses import dataclass, field

from core.common.log_format import logging

logger = logging.getLogger(__name__)
_SSA = r'%[\w]+(?:#\d+)?'
_TYPE = r'tensor<[^<>]+>|[if]\d+'
_HEADER = re.compile(r'^\s*(?:(%\w+)(?::(\d+))?\s*=\s*)?scf\.while\s*\((.*?)\)\s*:\s*\((.*?)\)\s*->\s*\((.*?)\)\s*\{')


def _definitions(lines):
    return {m[1]: m[2] for line in lines
            if (m := re.match(r'\s*(%\w+)\s*=\s*(.*)', line))}


def _integer(name, definitions, bindings, seen=()):
    """Resolve an integer expression, leaving explicit runtime state as SSA leaves."""
    if name in seen:
        raise ValueError(f'Cannot resolve TTIR while scalar {name}')
    if name in bindings:
        value = bindings[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f'TTIR while requires an integer input_dict binding for {name}')
        return value
    expression = definitions.get(name, '')
    if expression == 'tilesim.runtime':
        return name
    constant = re.match(r'arith.constant\s+(-?\d+)\s*:\s*i\d+', expression)
    if constant:
        return int(constant[1])
    binary = re.match(r'arith\.(addi|subi|muli|minsi|maxsi|andi)\s+(%\w+),\s*(%\w+)', expression)
    if binary:
        left = _integer(binary[2], definitions, bindings, (*seen, name))
        right = _integer(binary[3], definitions, bindings, (*seen, name))
        if isinstance(left, str) or isinstance(right, str):
            op = {'addi': '+', 'subi': '-', 'muli': '*', 'andi': '&'}.get(binary[1])
            return f'({left} {op} {right})' if op else f"{binary[1][:-2]}({left}, {right})"
        return {'addi': lambda: left + right, 'subi': lambda: left - right,
                'muli': lambda: left * right, 'andi': lambda: left & right, 'minsi': lambda: min(left, right),
                'maxsi': lambda: max(left, right)}[binary[1]]()
    cast = re.match(r'arith\.(?:extsi|extui|index_cast)\s+(%\w+)', expression)
    if cast:
        return _integer(cast[1], definitions, bindings, (*seen, name))
    raise ValueError(f'TTIR while requires input_dict binding or a supported scalar expression for {name}')


def _trip_count(start, bound, step, predicate):
    if isinstance(start, str) or isinstance(bound, str):
        if predicate not in ('slt', 'sle', 'sgt', 'sge'):
            raise NotImplementedError('Runtime TTIR while bounds require a signed ordered comparison')
        if predicate in ('slt', 'sle') and step > 0:
            return f'max(0, (({bound}) - ({start}) + {int(predicate == "sle") + step - 1}) // {step})'
        if predicate in ('sgt', 'sge') and step < 0:
            return f'max(0, (({start}) - ({bound}) + {int(predicate == "sge") - step - 1}) // {-step})'
        raise NotImplementedError('TTIR while requires a progressing constant step')
    if predicate.startswith('u') and (start < 0 or bound < 0):
        raise NotImplementedError('Unsigned TTIR while with negative bounds')
    predicate = predicate.removeprefix('s').removeprefix('u')
    if predicate in ('lt', 'le'):
        if step <= 0:
            raise NotImplementedError('TTIR while requires a positive step for an increasing counter')
        return max(0, (bound - start + (predicate == 'le') + step - 1) // step)
    if predicate in ('gt', 'ge'):
        if step >= 0:
            raise NotImplementedError('TTIR while requires a negative step for a decreasing counter')
        return max(0, (start - bound + (predicate == 'ge') - step - 1) // -step)
    if predicate == 'ne' and step and (bound - start) % step == 0 and (bound - start) // step >= 0:
        return (bound - start) // step
    raise NotImplementedError(f'Cannot derive a terminating TTIR while for predicate {predicate}')


def _counter_count(condition, before, after, carried, initial, forwarded, after_args, yielded, outer, bindings):
    definitions = {**outer, **_definitions(before)}
    comparison = re.match(r'arith.cmpi\s+(\w+),\s*(%\w+),\s*(%\w+)\s*:\s*i\d+', definitions.get(condition, ''))
    if not comparison:
        return None
    predicate, left, right = comparison.groups()
    if left not in carried and right in carried:
        left, right = right, left
        predicate = {'slt': 'sgt', 'sle': 'sge', 'sgt': 'slt', 'sge': 'sle',
                     'ult': 'ugt', 'ule': 'uge', 'ugt': 'ult', 'uge': 'ule', 'ne': 'ne'}.get(predicate, '')
    if left not in carried:
        return None
    index = carried.index(left)
    if left not in forwarded:
        raise NotImplementedError('TTIR while counter must be forwarded to the after region')
    argument = after_args[forwarded.index(left)]
    after_definitions = _definitions(after)
    update = re.match(r'arith\.(addi|subi)\s+(%\w+),\s*(%\w+)', after_definitions.get(yielded[index], ''))
    if not update:
        raise NotImplementedError('TTIR while counter must have a fixed add/sub step')
    opcode, a, b = update.groups()
    if opcode == 'addi' and b == argument:
        a, b = b, a
    if a != argument:
        raise NotImplementedError('TTIR while update is not an induction step')
    step = _integer(b, {**definitions, **after_definitions}, bindings)
    if not isinstance(step, int):
        raise NotImplementedError('TTIR while requires a constant induction step')
    if opcode == 'subi':
        step = -step
    # Bounds and steps may not depend on changing loop-carried state.
    for name in carried + after_args:
        definitions.pop(name, None)
    return _trip_count(_integer(initial[index], outer, bindings),
                       _integer(right, definitions, bindings), step, predicate)


def _reduction_uses(lines, result, opcode):
    for position, line in enumerate(lines):
        if re.match(r'\s*' + re.escape(result) + r'\s*=\s*"tt.reduce"', line):
            body = []
            for item in lines[position + 1:]:
                if item.strip().startswith('})'):
                    break
                body.append(item)
            operations = re.findall(r'%\w+\s*=\s*([\w.]+)', '\n'.join(body))
            return operations == [opcode]
    return False


def _nms_count(condition, before, after, carried, initial, forwarded, after_args, yielded, types, outer, bindings):
    """Recognize an alive-mask reduction and monotone selected-index removal."""
    before_defs, after_defs = _definitions(before), _definitions(after)
    comparison = re.match(r'arith.cmpi\s+(?:sgt|ugt|ne),\s*(%\w+),\s*(%\w+)\s*:\s*i\d+', before_defs.get(condition, ''))
    if not comparison or _integer(comparison[2], outer, bindings) != 0:
        return None
    reduction = re.match(r'"tt.reduce"\((%\w+)\)', before_defs.get(comparison[1], ''))
    if not reduction or not _reduction_uses(before, comparison[1], 'arith.addi'):
        return None
    converted = re.match(r'arith.extui\s+(%\w+)\s*:\s*tensor<\d+xi1>', before_defs.get(reduction[1], ''))
    if not converted or converted[1] not in carried:
        return None
    position = carried.index(converted[1])
    shape = re.fullmatch(r'tensor<(\d+)xi1>', types[position])
    if not shape or converted[1] not in forwarded:
        return None
    mask = after_args[forwarded.index(converted[1])]

    def conjunction_leaves(name):
        match = re.match(r'arith.andi\s+(%\w+),\s*(%\w+)', after_defs.get(name, ''))
        return conjunction_leaves(match[1]) + conjunction_leaves(match[2]) if match else [name]

    leaves = conjunction_leaves(yielded[position])
    if mask not in leaves:
        return None
    index = None
    for name in leaves:
        compare = re.match(r'arith.cmpi\s+ne,\s*(%\w+),\s*(%\w+)', after_defs.get(name, ''))
        if not compare:
            continue
        for candidate, selected_splat in [(compare[1], compare[2]), (compare[2], compare[1])]:
            if not outer.get(candidate, '').startswith('tt.make_range'):
                continue
            splat = re.match(r'tt.splat\s+(%\w+)', after_defs.get(selected_splat, ''))
            select_reduce = re.match(r'"tt.reduce"\((%\w+)\)', after_defs.get(splat[1], '')) if splat else None
            select = re.match(r'arith.select\s+(%\w+),\s*(%\w+),', after_defs.get(select_reduce[1], '')) if select_reduce else None
            if select and select[2] == candidate and mask in conjunction_leaves(select[1]) and _reduction_uses(after, splat[1], 'arith.minsi'):
                index = candidate
    if index is None:
        return None
    capacity = int(shape[1])
    count = capacity
    initial_compare = re.match(r'arith.cmpi\s+(?:slt|ult),\s*(%\w+),\s*(%\w+)', outer.get(initial[position], ''))
    if initial_compare and initial_compare[1] == index:
        range_start = re.search(r'start\s*=\s*(\d+)', outer[index])
        splat = re.match(r'tt.splat\s+(%\w+)', outer.get(initial_compare[2], ''))
        dense = re.match(r'arith.constant\s+dense<(-?\d+)>', outer.get(initial_compare[2], ''))
        if range_start and (splat or dense):
            try:
                limit = _integer(splat[1], outer, bindings) if splat else int(dense[1])
                count = min(capacity, max(0, limit - int(range_start[1])))
            except ValueError:
                # Static mask capacity remains a conservative candidate bound.
                if splat and splat[1] in bindings:
                    raise
    logger.warning(
        'TTIR scf.while NMS data-dependent loop: using maximum %d body iterations '
        '(alive-mask capacity %d), assuming each iteration removes at least one candidate; '
        'actual iterations may be smaller. This is a worst-case iteration estimate, not measured latency.',
        count, capacity)
    return count


@dataclass(frozen=True)
class LoweredTTIR:
    text: str
    # One entry per generated line; synthetic statements have no source line.
    source_lines: tuple[int | None, ...]
    # Frontend metadata keyed by generated SSA names, consumed before MIR lowering.
    scalar_carries: dict = field(default_factory=dict)
    scalar_assignments: dict = field(default_factory=dict)


def lower_while_loops(text, bindings=None) -> LoweredTTIR:
    """Normalize while regions and retain their original one-based source lines."""
    bindings = {'%' + key.lstrip('%'): value for key, value in (bindings or {}).items()}
    lines = text.splitlines()
    result, index, serial = [], 0, 0
    source_lines = []
    scalar_carries, scalar_assignments = {}, {}
    while index < len(lines):
        header = _HEADER.match(lines[index])
        if not header:
            result.append(lines[index])
            source_lines.append(index + 1)
            index += 1
            continue
        result_name, _, pairs_text, input_types, output_types = header.groups()
        pairs = re.findall(r'(%\w+)\s*=\s*(%\w+)', pairs_text)
        carried, initial = [p[0] for p in pairs], [p[1] for p in pairs]
        types, result_types = re.findall(_TYPE, input_types), re.findall(_TYPE, output_types)
        depth, split, end = 1, None, None
        for cursor in range(index + 1, len(lines)):
            line = lines[cursor]
            if 'scf.while' in line:
                raise NotImplementedError('Nested scf.while is not supported yet')
            if depth == 1 and re.match(r'\s*}\s*do\s*{', line):
                split = cursor
            depth += line.count('{') - line.count('}')
            if depth == 0:
                end = cursor; break
        if split is None or end is None:
            raise ValueError('Malformed scf.while before/after regions')
        before, after = lines[index + 1:split], lines[split + 1:end]
        condition_line = next((line for line in before if re.match(r'\s*scf.condition', line)), '')
        condition_match = re.search(r'scf.condition\((%\w+)\)\s*(.*?)\s*:', condition_line)
        block = next((line for line in after if line.lstrip().startswith('^bb')), '')
        after_args = re.findall(r'(%\w+)\s*:', block)
        yield_line = next((line for line in reversed(after) if re.match(r'\s*scf.yield', line)), '')
        yielded = re.findall(_SSA, yield_line.split(' : ')[0])
        if not condition_match or len(yielded) != len(carried) or len(types) != len(carried):
            raise NotImplementedError('Unsupported scf.while carried-value signature')
        condition, forwarded_text = condition_match.groups()
        forwarded = re.findall(_SSA, forwarded_text)
        if len(after_args) != len(forwarded) or len(result_types) != len(forwarded):
            raise NotImplementedError('Unsupported scf.while condition forwarding')
        outer = _definitions(result)
        count = _counter_count(condition, before, after, carried, initial, forwarded, after_args, yielded, outer, bindings)
        if count is None:
            count = _nms_count(condition, before, after, carried, initial, forwarded, after_args, yielded, types, outer, bindings)
        if count is None:
            raise NotImplementedError('TTIR scf.while has no recognized finite counter or NMS candidate bound')
        prefix = f'%tilesim_while_{serial}_'
        while prefix in text:
            serial += 1; prefix = f'%tilesim_while_{serial}_'
        serial += 1
        slots = [prefix + f'carry_{i}' for i in range(len(carried))]

        def renamed(region, aliases, suffix):
            mapping = {name: prefix + suffix + name[1:] for name in _definitions(region)}
            mapping.update(aliases)
            rename = lambda value: re.sub(_SSA, lambda m: mapping.get(m[0], m[0]), value)
            return [rename(line) for line in region], rename

        before_sources = [i + 1 for i in range(index + 1, split)
                          if lines[i] != condition_line]
        after_sources = [i + 1 for i in range(split + 1, end)
                         if lines[i] != block and lines[i] != yield_line]
        before_body = [line for line in before if line != condition_line]
        after_body = [line for line in after if line != block and line != yield_line]
        before_body, before_name = renamed(before_body, dict(zip(carried, slots)), 'before_')
        after_body, after_name = renamed(after_body, dict(zip(after_args, map(before_name, forwarded))), 'after_')
        exit_body, exit_name = renamed([line for line in before if line != condition_line], dict(zip(carried, slots)), 'exit_')
        alias = lambda dest, source, dtype: f'    {dest} = tilesim.alias {source} : {dtype}'
        scalar_slots = {slot for slot, dtype in zip(slots, types) if re.fullmatch(r'i\d+', dtype)}
        # Scalar loop state is a MIR carry, never a recursively expanded alias.
        # Tensor aliases remain dependency-only cost-model events.
        result.extend((f'    {slot} = tilesim.runtime' if slot in scalar_slots else alias(slot, source, dtype))
                      for slot, source, dtype in zip(slots, initial, types))
        source_lines.extend([None] * len(slots))
        runtime_defs = {slot: 'tilesim.runtime' for slot in scalar_slots}
        body_defs = {**outer, **runtime_defs, **_definitions(before_body), **_definitions(after_body)}
        scalar_carries[prefix + 'iteration'] = [
            (slot, _integer(source, outer, bindings), _integer(after_name(value), body_defs, bindings), slot)
            for slot, source, value, dtype in zip(slots, initial, yielded, types) if slot in scalar_slots
        ]
        result.extend([f'    {prefix}zero = arith.constant 0 : i64',
                       f'    {prefix}one = arith.constant 1 : i64',
                       (f'    {prefix}bound = tilesim.runtime' if isinstance(count, str) else
                        f'    {prefix}bound = arith.constant {count} : i64'),
                       f'    scf.for {prefix}iteration = {prefix}zero to {prefix}bound step {prefix}one {{'])
        if isinstance(count, str):
            scalar_assignments[prefix + 'bound'] = count
        source_lines.extend([None] * 4)
        result.extend(before_body + after_body)
        source_lines.extend(before_sources + after_sources)
        # scf.yield updates carried values simultaneously (including swaps).
        snapshots = [prefix + f'yield_{i}' for i in range(len(carried))]
        tensor_updates = [(slot, temp, value, dtype) for slot, temp, value, dtype in zip(slots, snapshots, yielded, types) if slot not in scalar_slots]
        result.extend(alias(temp, after_name(value), dtype) for slot, temp, value, dtype in tensor_updates)
        result.extend(alias(slot, temp, dtype) for slot, temp, value, dtype in tensor_updates)
        result.append('    }')
        source_lines.extend([None] * (2 * len(tensor_updates) + 1))
        # A terminating while evaluates its before region once more, including K=0.
        result.extend(exit_body)
        source_lines.extend(before_sources)
        if result_name:
            replacements = {}
            for number, (value, dtype) in enumerate(zip(forwarded, result_types)):
                old = f'{result_name}#{number}' if len(result_types) > 1 else result_name
                replacement = prefix + f'result_{number}'
                replacements[old] = replacement
                if re.fullmatch(r'i\d+', dtype):
                    exit_defs = {**outer, **runtime_defs, **_definitions(exit_body)}
                    scalar_assignments[replacement] = _integer(exit_name(value), exit_defs, bindings)
                    result.append(f'    {replacement} = tilesim.runtime')
                else:
                    result.append(alias(replacement, exit_name(value), dtype))
                source_lines.append(None)
            for cursor in range(end + 1, len(lines)):
                lines[cursor] = re.sub(_SSA, lambda m: replacements.get(m[0], m[0]), lines[cursor])
        index = end + 1
    return LoweredTTIR('\n'.join(result), tuple(source_lines), scalar_carries, scalar_assignments)
