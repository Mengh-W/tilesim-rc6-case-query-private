"""Read the selected TTIR entry, source positions, and scoped SSA types."""
import re
import struct


class UndefinedSSA(ValueError):
    """An operation reads an SSA value outside its defining scope."""


class UnsupportedTTIR(ValueError):
    """Valid syntax whose execution semantics are not supported by this reader."""


class UnsupportedWhile(UnsupportedTTIR):
    """The selected entry requires engineering while-loop lowering."""


_SSA = r'%[\w.$-]+(?:#\d+)?'
_RESULT = _SSA + r'(?::\d+)?'
_QUOTED = r'"(?:\\.|[^"\\])*"'


def _without_line_comments(text):
    """Blank comments while preserving quoted strings and source coordinates."""
    if '//' not in text:
        return text
    return re.sub(_QUOTED + r'|(//[^\n]*)',
                  lambda match: ' ' * len(match[0]) if match[1] else match[0], text)


def _balanced_end(text, start):
    """Find a delimiter's end while ignoring strings and comments."""
    pairs = {'(': ')', '[': ']', '{': '}', '<': '>'}
    stack = []
    for match in re.finditer(_QUOTED + r'|//[^\n]*|->|.', text[start:], re.S):
        token = match[0]
        if token in pairs:
            stack.append(pairs[token])
        elif token in pairs.values():
            if not stack or stack.pop() != token:
                raise ValueError('Unbalanced TTIR delimiter')
            if not stack:
                return start + match.end()
    raise ValueError('Unclosed TTIR delimiter')


def _top_level_parts(text, separator=','):
    """Split an assembly list without splitting nested types or attributes."""
    start, i, parts = 0, 0, []
    while i < len(text):
        if text[i] == '"':
            match = re.match(_QUOTED, text[i:])
            if not match:
                raise ValueError('Unclosed TTIR string')
            i += match.end()
        elif text[i] in '([{<':
            i = _balanced_end(text, i)
        elif text.startswith(separator, i):
            parts.append(text[start:i].strip())
            i += len(separator)
            start = i
        else:
            i += 1
    parts.append(text[start:].strip())
    return parts


def _type_list(text):
    text = text.strip()
    if text.startswith('('):
        return _type_list(text[1:_balanced_end(text, 0)-1])
    result = []
    for part in _top_level_parts(text):
        if part.startswith('<tensor<'):
            result.append('!tt.ptr' + part[:_balanced_end(part, 0)])
            continue
        match = re.match(r'(?:tensor|!tt\.ptr|[!#][\w.]+)<|(?:bf\d+|[if]\d+|index)\b', part)
        if not match:
            continue
        result.append(part[:_balanced_end(part, match.end()-1)] if part[match.end()-1] == '<' else match[0])
    return result


def _result_names(text):
    names = []
    for name, count in re.findall(r'(' + _SSA + r')(?::(\d+))?', text):
        names.extend([f'{name}#{i}' for i in range(int(count))] if count else [name])
    return names


def _typed_arguments(text):
    args = []
    for part in _top_level_parts(text):
        match = re.match(r'(' + _SSA + r')\s*:\s*(.*)', part, re.S)
        if not match or not (types := _type_list(match[2])):
            raise ValueError('Expected a typed TTIR argument')
        args.append(dict(id=match[1], spelling=match[1], type=types[0]))
    return args


def _constant_value(raw, typ):
    if raw in ('true', 'false'):
        return raw == 'true'
    if raw.startswith('['):
        return dict(dense=raw)
    dtype = re.search(r'(bf16|f16|f32|f64|i\d+|index)(?:[,>]|$)', typ)[1]
    if raw.lower().startswith('0x') and dtype.startswith(('f', 'bf')):
        if dtype == 'bf16':
            return struct.unpack('!f', (int(raw, 16) << 16).to_bytes(4, 'big'))[0]
        code, width = {'f16': ('!e', 2), 'f32': ('!f', 4), 'f64': ('!d', 8)}[dtype]
        return struct.unpack(code, int(raw, 16).to_bytes(width, 'big'))[0]
    value = float(raw) if dtype.startswith(('f', 'bf')) else int(raw, 0)
    if dtype == 'f32':
        value = struct.unpack('!f', struct.pack('!f', value))[0]
    return value


def _lookup_value(symbols, name):
    try:
        return symbols[name]
    except KeyError:
        raise UndefinedSSA('Undefined SSA value ' + name) from None


def _source_attributes(name, text, result_types):
    attrs = {key: int(value) for key, value in re.findall(r'\b(axis|start|end)\s*=\s*(-?\d+)', text)}
    if name in ('tt.load','tt.store'):
        boundary=re.search(r'boundaryCheck\s*=\s*array<i32:\s*([^>]+)>',text)
        if boundary:attrs['boundary_check']=[int(x) for x in boundary[1].split(',')]
        padding=re.search(r'padding\s*=\s*(\d+)',text)
        if padding:attrs['padding']=int(padding[1])
    if name == 'tensor.extract_slice':
        groups=re.findall(r'\[([^\]]*)\]',text)
        if len(groups)!=3:
            raise ValueError('extract_slice requires offsets/sizes/strides')
        attrs.update({k:[int(v) if re.fullmatch(r'-?\d+',v.strip()) else v.strip() for v in g.split(',')]
                      for k,g in zip(('offsets','sizes','strides'),groups)})
    if name == 'tt.clampf':
        policy = re.search(r'\bpropagateNan\s*=\s*(\w+)', text)
        attrs['propagate_nan'] = policy[1] if policy else ('invalid' if 'propagateNan' in text else 'none')
    if name in ('tt.get_program_id', 'tt.get_num_programs'):
        axis = re.search(r'tt\.get_\w+\s+([xyz])\s*:', text)
        if axis:
            attrs['axis'] = 'xyz'.index(axis[1])
    if name == 'arith.constant':
        value = re.search(r'(?:arith.constant\s+|\bvalue\s*=\s*)(?:dense<([^>]+)>|([^\s:,}]+))', text)
        if not value:
            raise ValueError('Unsupported constant representation')
        attrs['constant'] = _constant_value(value[1] if value[1] is not None else value[2], result_types[0])
    if name in ('arith.cmpi', 'arith.cmpf'):
        pred = re.search(r'arith.cmp[if]\s+(\w+)', text) or re.search(r'predicate\s*=\s*(?:#[\w.]+<)?(\w+)', text)
        if not pred:
            raise ValueError('Missing comparison predicate')
        attrs['predicate'] = pred[1]
    flags = re.search(r'(?:fastmath|overflow|rounding)\s*(?:=\s*)?(?:<[^>]+>|#[\w.]+<[^>]+>)', text)
    if flags:
        attrs['arithmetic_flags'] = flags[0]
    rounding = re.search(r'rounding\w*\s*=\s*([^,}>]+)', text)
    if rounding:
        attrs['rounding'] = rounding[1].strip()
    if name == 'tt.load' and 'volatile' in text:
        attrs['volatile'] = True
    if name == 'tt.extern_elementwise':
        attrs.update((key, value[1:-1]) for key, value in
                     re.findall(r'\b(symbol|libname|libpath)\s*=\s*(' + _QUOTED + ')', text))
        pure = re.search(r'\bpure\s*=\s*(true|false)\b', re.sub(_QUOTED, '', text))
        attrs['pure'] = pure is not None and pure[1] == 'true'
    return attrs


def _body_statements(text, offset=0):
    """Normalize physical lines for the existing line-oriented parsers."""
    text = _without_line_comments(text)
    start, i = 0, 0
    while i < len(text):
        char = text[i]
        if char == '"':
            match = re.match(_QUOTED, text[i:])
            if not match:
                raise ValueError('Unclosed TTIR string')
            i += match.end()
            continue
        prefix = text[start:i].strip()
        if char in '([<' and not (char == '<' and i and text[i-1] == '-'):
            i = _balanced_end(text, i)
            continue
        structural = char == '{' and (re.search(r'\bscf\.(for|if|while)\b', prefix) or prefix == 'else')
        if char == '{' and not structural:
            i = _balanced_end(text, i)
            continue
        next_assignment = char == '%' and re.match(_SSA + r'\s*=', text[i:])
        next_operation = (not i or text[i-1].isspace()) and re.match(r'(?:tt|func|arith|math)\.[\w.]+\b', text[i:])
        complete = ':' in prefix or prefix.startswith(('tt.return', 'func.return'))
        if prefix and complete and (next_assignment or next_operation) and not re.search(r'\bscf\.', prefix):
            yield text[start:i].strip(), offset+start+len(text[start:i])-len(text[start:i].lstrip())
            start = i
        if structural or char == '}':
            end = i+1
            loc = re.match(r'\s*loc\(', text[end:])
            if loc:
                end = _balanced_end(text, end+loc.end()-1)
            yield text[start:end].strip(), offset+start+len(text[start:end])-len(text[start:end].lstrip())
            start = i = end
            continue
        if char == '\n':
            piece = text[start:i].strip()
            bare_op = re.fullmatch(r'(?:' + _SSA + r'\s*=\s*)?[\w.]+', piece)
            continuation = piece.endswith((',', ':', '=', '->')) or bare_op and piece not in ('tt.return', 'func.return')
            if piece and not continuation:
                yield piece, offset+start+len(text[start:i])-len(text[start:i].lstrip())
                start = i+1
            elif not piece:
                start = i+1
        i += 1
    if text[start:].strip():
        yield text[start:].strip(), offset+start+len(text[start:])-len(text[start:].lstrip())


def _entry_source(text, entry, context):
    functions = {}
    for match in re.finditer(r'\b(?:tt|func)\.func\s+(?:(public|private)\s+)?@([\w.$-]+)\s*\(', text):
        end = _balanced_end(text, match.end()-1)
        args = _typed_arguments(text[match.end():end-1]) if text[match.end():end-1].strip() else []
        body = end
        while body < len(text):
            brace = text.find('{', body)
            if brace < 0:
                raise ValueError('Missing function body')
            if re.search(r'attributes\s*$', text[body:brace]):
                body = _balanced_end(text, brace)
                continue
            break
        functions[match[2]] = dict(arguments=args, private=match[1] == 'private', start=brace+1,
                                   end=_balanced_end(text, brace)-1, header=text[match.start():brace])
    if entry is None:
        public = [name for name, fn in functions.items() if not fn['private']]
        if len(public) != 1:
            raise ValueError('Specify entry for a module with multiple/no public functions')
        entry = public[0]
    if entry not in functions:
        raise ValueError('Unknown entry: ' + entry)
    fn = functions[entry]
    statements = list(_body_statements(text[fn['start']:fn['end']], fn['start']))
    header = fn['header'].replace('\n', ' ') + '{'
    lines = ['module {', header] + [s.replace('\n', ' ') for s, _ in statements] + ['}', '}']
    source = {}
    for index, (_, position) in enumerate(statements, 2):
        source[index] = dict(canonical_line=text.count('\n', 0, position)+1,
                             column=position-text.rfind('\n', 0, position))
    target = re.search(r'#hacc.target<"([^"]+)">', text)
    context.update(entry=entry, arguments=fn['arguments'], source=source, lines=lines,
                   target=target[1] if target else None, controls=[],
                   locations=dict(re.findall(r'(?m)^(#loc\w*)\s*=\s*(.+)$', text)))
    return '\n'.join(lines)


def _operation_attributes(statement, source, symbols):
    """Preserve source operands and attributes omitted by the tensor projection."""
    match = re.match(r'(?:(' + _RESULT + r'(?:\s*,\s*' + _RESULT + r')*)\s*=\s*)?("?[\w.]+"?)(.*)', statement, re.S)
    if not match:
        return None
    result_names = _result_names(match[1] or '')
    name, tail = match[2].strip('"'), match[3]
    if not '.' in name or name == 'scf.yield':
        return None
    region = []
    if name in ('tt.reduce', 'tt.scan'):
        region_start = tail.find('({')
        if region_start < 0:
            raise ValueError('Reduction requires an explicit combiner')
        region_end = _balanced_end(tail, region_start)
        body = tail[region_start+2:region_end-2]
        block = re.search(r'\^\w+\s*\(', body)
        if not block:
            raise ValueError('Reduction requires block arguments')
        block_end = _balanced_end(body, block.end()-1)
        arguments = _typed_arguments(body[block.end():block_end-1])
        local = dict(symbols)
        for arg in arguments:
            arg['id'] = f'{result_names[0]}/{arg["id"]}'
            local[arg['spelling']] = arg
        children = []
        content = body[block_end:].lstrip().removeprefix(':')
        # Region operations are separated by their SSA assignment or terminator.
        parts = re.split(r'(?=' + _SSA + r'\s*=|\btt\.(?:reduce|scan)\.return\b)', content)
        for part in parts:
            if not part.strip():
                continue
            child = _operation_attributes(part.strip(), source, local)
            if child:
                children.append(child)
        region = [[dict(arguments=arguments, operations=children)]]
        tail = tail[:region_start] + tail[region_end:]
    colon_parts = _top_level_parts(tail, ':')
    operands_text = colon_parts[0]
    signature = ':'.join(colon_parts[1:]) if len(colon_parts) > 1 else ''
    arrows = _top_level_parts(signature, '->')
    types = _type_list(arrows[-1])
    if len(arrows) == 1:
        types = _type_list(re.split(r'\s+(?:to|into)\s+', signature)[-1])
        if name == 'tt.load':
            typ = types[0]
            types = ([typ[len('!tt.ptr<'):-1]] if typ.startswith('!tt.ptr<') else
                     [re.sub(r'!tt\.ptr<([^,<>]+)(?:,\s*\d+)?>', r'\1', typ)])
        elif name in ('arith.cmpi', 'arith.cmpf'):
            types = [re.sub(r'(?:bf\d+|[if]\d+)(?=[,>]|$)', 'i1', types[0])]
        elif name == 'arith.select':
            types = types[-1:]
        elif name == 'arith.constant' and not types and re.search(r'\b(true|false)\b', tail):
            types = ['i1']
        elif name == 'tensor.extract' and types:
            types = [re.sub(r'^tensor<(?:\d+x)*([^,>]+).*$', r'\1', types[0])]
        else:
            types = types[:max(1, len(result_names))]
    operands = []
    unquoted = re.sub(_QUOTED, '', operands_text)
    for operand in re.findall(_SSA, unquoted):
        operands.append(dict(_lookup_value(symbols, operand)))
    if len(result_names) != len(types) and result_names:
        raise ValueError('Result signature mismatch: ' + statement)
    results = []
    for result, typ in zip(result_names, types):
        if result in symbols:
            raise ValueError('Duplicate SSA definition ' + result)
        value = dict(id=result, spelling=result, type=typ)
        symbols[result] = value
        results.append(value)
    location = dict(source)
    loc = re.search(r'\bloc\((.*)\)\s*$', tail)
    if loc:
        location['mlir'] = loc[1]
    attributes = _source_attributes(name, name + tail, types)
    return dict(name=name, operands=operands, results=results, attributes=attributes,
                location=location, regions=region)


def _record_control(line, index, symbols, scopes, context):
    """Record scalar scope transitions while the existing extractor walks lines."""
    if line.startswith(('tt.func', 'func.func')):
        return True
    if line.startswith(('tt.return', 'func.return')):
        context['controls'].append(dict(kind='return', line=index))
        return True
    if re.search(r'\bscf\.while\b', line):
        raise UnsupportedWhile('scf.while requires control-flow scheduling')
    if re.search(r'\bscf\.if\b', line):
        condition = re.search(r'scf\.if\s+(' + _SSA + ')', line)[1]
        names = _result_names(line[:line.index('scf.if')])
        types = _type_list(line.split('->', 1)[1].split('{')[0]) if '->' in line else []
        if len(names) != len(types):
            raise ValueError('Conditional result signature mismatch')
        control = dict(kind='branch', line=index, condition=dict(_lookup_value(symbols, condition)),
                       results=[dict(id=n, spelling=n, type=t) for n,t in zip(names,types)],
                       location=context['source'][index])
        scopes.append((dict(symbols), control))
        context['controls'].append(control)
        return True
    if line.startswith('else'):
        prior = context['controls'][-1]
        if prior['kind'] != 'exit' or prior['loop']['kind'] != 'branch':
            raise ValueError('else without matching scf.if')
        control = prior['loop']
        control['then_end'] = control['end_line']
        control['then_yielded'] = control.pop('yielded', [])
        control['else_line'] = index
        scopes.append((dict(symbols), control))
        return True
    if line.startswith('^'):
        label = re.match(r'\^(\w+)\s*:', line)
        if not label:
            raise ValueError('CFG block arguments require explicit edge operands')
        context['controls'].append(dict(kind='label', label=label[1], line=index))
        return True
    if line.startswith(('cf.br ', 'cf.cond_br ')):
        targets = re.findall(r'\^(\w+)', line)
        conditional = line.startswith('cf.cond_br ')
        if len(targets) != (2 if conditional else 1) or re.search(r'\^\w+\(',line):
            raise ValueError('Unsupported CFG edge operands')
        control = dict(kind='jump', targets=targets, line=index, location=context['source'][index])
        if conditional:
            control['condition'] = dict(_lookup_value(symbols, re.search(_SSA, line)[0]))
        context['controls'].append(control)
        return True
    if 'scf.for' in line:
        match = re.search(r'scf\.for\s+(' + _SSA + r')\s*=\s*(' + _SSA + r')\s+to\s+(' + _SSA + r')\s+step\s+(' + _SSA + r')', line)
        if not match:
            raise ValueError('Unsupported loop header: ' + line)
        outer = dict(symbols)
        operands = [dict(_lookup_value(symbols, name)) for name in match.groups()[1:]]
        induction = dict(id=f'loop{index}/{match[1]}', spelling=match[1], type=operands[0]['type'])
        symbols[match[1]] = induction
        carried = []
        for target, source in re.findall(r'(' + _SSA + r')\s*=\s*(' + _SSA + r')', line[match.end():]):
            operand = _lookup_value(outer, source)
            operands.append(dict(operand))
            arg = dict(id=f'loop{index}/{target}', spelling=target, type=operand['type'])
            symbols[target] = arg
            carried.append(arg)
        names = _result_names(line[:line.index('scf.for')])
        control = dict(kind='enter', line=index, operands=operands, induction=induction,
                       carried=carried, results=[dict(id=n, spelling=n, type=a['type']) for n, a in zip(names, carried)],
                       location=context['source'][index])
        scopes.append((outer, control))
        context['controls'].append(control)
        return True
    if line.startswith('scf.yield'):
        scopes[-1][1]['yielded'] = [dict(_lookup_value(symbols, n)) for n in re.findall(_SSA, line)]
        return True
    if line.startswith('}'):
        if scopes:
            outer, control = scopes.pop()
            control['end_line'] = index
            context['controls'].append(dict(kind='exit', line=index, loop=control))
            symbols.clear()
            symbols.update(outer)
            for result in control['results']:
                symbols[result['spelling']] = result
        return True
    return False


def _region_parts(lines, start):
    """Separate a generic region's header, body and signature across physical or normalized lines."""
    statement = lines[start]
    region = re.search(r'\(\s*\{', statement)
    if region is None:
        raise ValueError('Missing TTIR region')
    consumed = 0
    while True:
        try:
            end = _balanced_end(statement, region.start())
            break
        except ValueError:
            consumed += 1
            if start + consumed >= len(lines):
                raise ValueError('Unclosed TTIR region') from None
            statement += '\n' + lines[start + consumed]
    return statement[:region.start()], statement[region.start():end], statement[end:], consumed
