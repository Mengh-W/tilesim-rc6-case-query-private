# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Recover VF-local UB allocation identity and byte offsets from MLIR descriptors.

This pass does not assign latency or invent addresses for unsupported expressions.
Loop indices use the same zero-based names as the reconstructed VF loops.
"""
import re
from dataclasses import dataclass, replace
from .affine_expr import affine_expr_to_python
from .hivm_parser import _VF_SSA_TOKEN, _split_top_level_csv, parse_for_loop


from core.common.affine_expr import fold_affine_expr as _fold


def _op(a, op, b):
    return _fold(f'({a}) {op} ({b})')


def _bytes(typ):
    matches = re.findall(r'bf16|[fi]\d+', typ)
    return max(1, int(re.search(r'\d+', matches[-1])[0]) // 8) if matches else None


@dataclass(frozen=True)
class _View:
    root: str
    offset: int | str = 0  # bytes relative to the formal's aligned pointer
    itemsize: int = 1
    shape: tuple = ()
    strides: tuple = ()


def vector_pointer_descriptors(lines, formals=(), affine_maps=None):
    """Return pointer -> {root, byte_offset}, preserving unresolved symbols.

    ``lines`` must already have lexically scoped SSA names. Memref descriptor
    [1] is its aligned pointer; [2] is an element offset and is added only at
    the GEP. Reinterpret offsets replace, rather than add to, descriptor offset.
    """
    affine_maps = affine_maps or {}
    bounds = {}
    def _fold(value):
        from core.common.affine_expr import fold_affine_expr
        return fold_affine_expr(value, bounds=bounds)
    def _op(a, op, b):
        return _fold(f'({a}) {op} ({b})')
    views, pointers, scalars, structs = {}, {}, {}, {}
    loop_ends, replacements = {}, {}
    def scalar(token):
        token = token.strip()
        return scalars.get(token, _fold(token) if not token.startswith('%') else
                           'unresolved_' + re.sub(r'\W', '_', token.lstrip('%')))
    def view_type(root, typ):
        match = re.search(r'memref<([^,>]+)', typ)
        if not match:
            return _View(root)
        dims = match[1].split('x')[:-1]
        shape = tuple(int(d) if d.isdigit() else scalar(d) for d in dims)
        strides, stride = [], 1
        for dim in reversed(shape):
            strides.insert(0, stride); stride = _op(stride, '*', dim)
        explicit = re.search(r'strided<\[([^]]*)\]', typ)
        if explicit:
            strides = [scalar(item) for item in _split_top_level_csv(explicit[1])]
        return _View(root, itemsize=_bytes(match[1]) or 1, shape=shape, strides=tuple(strides))
    for name, typ, *_ in formals:
        if 'memref<' in typ:
            views[name] = view_type(name, typ)
        elif 'vector<' not in typ:
            scalars[name] = 'vf_formal_' + name.lstrip('%')
    for index, line in enumerate(lines):
        if index in loop_ends:
            loop, iv, carries, trip = loop_ends[index]
            # Only the region's final yield belongs to this loop.
            tail = next((s.strip() for s in reversed(loop.body_lines)
                         if s.strip() not in ('', '}')), '')
            yielded = re.findall(_VF_SSA_TOKEN, tail.split(':', 1)[0]) if tail.startswith('scf.yield') else []
            for slot, (arg, initial, symbol) in carries.items():
                value = pointers.get(yielded[slot]) if slot < len(yielded) else None
                delta = _op(value.offset, '-', symbol) if value and value.root == initial.root else None
                # A non-linear recurrence or changing root must remain unresolved.
                valid = delta is not None and symbol not in str(delta) and iv not in str(delta)
                if valid:
                    replacements[symbol] = _op(initial.offset, '+', _op(iv, '*', delta))
                    final = replace(initial, offset=_op(initial.offset, '+', _op(trip, '*', delta)))
                else:
                    final = replace(initial, offset='unresolved_loop_result_' + arg.lstrip('%').replace('.', '_'))
                if trip == 0:
                    final = initial
                if slot < len(loop.result_vars):
                    pointers[loop.result_vars[slot]] = final
        loop = parse_for_loop(lines, index)
        if loop:
            iv = f'hivm_vf_loop_{index}'
            scalars[loop.iter_var] = _op(scalar(loop.lower_bound), '+', _op(iv, '*', scalar(loop.step)))
            carries = {}
            for slot, (arg, init) in enumerate(zip(loop.iter_args, loop.iter_arg_inits)):
                if init in views: views[arg] = views[init]
                if init in pointers:
                    symbol = f'unresolved_pointer_carry_{index}_{slot}'
                    carries[slot] = (arg, pointers[init], symbol)
                    pointers[arg] = replace(pointers[init], offset=symbol)
            lb, ub, step = scalar(loop.lower_bound), scalar(loop.upper_bound), scalar(loop.step)
            trip = max(0, (ub - lb + step - 1) // step) if all(isinstance(v, int) for v in (lb, ub, step)) and step > 0 else f'max(0, (({ub}) - ({lb}) + ({step}) - 1) // ({step}))'
            if isinstance(trip, int) and trip > 0:
                bounds[iv] = (0, trip - 1)
            loop_ends[loop.end_line_idx] = (loop, iv, carries, trip)
            continue
        definition = re.match(r'\s*(.*?)\s*=\s*(.*)', line)
        if not definition or not definition[1].startswith('%'):
            continue
        names = []
        for item in definition[1].split(','):
            item = item.strip()
            multi = re.fullmatch(r'(%[\w.-]+):(\d+)', item)
            names.extend([f'{multi[1]}#{i}' for i in range(int(multi[2]))] if multi else [item])
        name, expr = names[0], definition[2]
        constant = re.match(r'(?:llvm.mlir.constant|arith.constant)\s*\(?\s*(-?\d+)', expr)
        if constant:
            scalars[name] = int(constant[1]); continue
        integer_cast = re.match(r'(llvm\.(?:sext|zext|trunc)|arith\.(?:index_castui|index_cast|extsi|extui|trunci))\s+(%[\w.#-]+)', expr)
        if integer_cast:
            from .scalar_cast import integer_cast_expr
            from core.common.static_expr import eval_static_expr
            op = {'llvm.sext':'arith.extsi', 'llvm.zext':'arith.extui', 'llvm.trunc':'arith.trunci'}.get(integer_cast[1], integer_cast[1])
            value = integer_cast_expr(op, scalar(integer_cast[2]), expr)
            try:
                value = eval_static_expr(value)
            except (ValueError, TypeError, NameError):
                pass  # Keep the exact expression for later runtime binding.
            scalars[name] = _fold(value)
            continue
        cast = re.match(r'(?:builtin.unrealized_conversion_cast|llvm.bitcast)\s+(%[\w.#-]+)', expr)
        if cast:
            source = cast[1]
            if source in views: views[name] = views[source]
            if source in pointers: pointers[name] = pointers[source]
            if source in scalars: scalars[name] = scalars[source]
            continue
        binary = re.match(r'(?:llvm|arith)\.(add[i]?|sub[i]?|mul[i]?|udiv|sdiv)\s+(%[\w.#-]+),\s*(%[\w.#-]+)', expr)
        if binary:
            scalars[name] = _op(scalar(binary[2]), {'add':'+','sub':'-','mul':'*','udi':'//','sdi':'//'}[binary[1][:3]], scalar(binary[3])); continue
        affine = re.match(r'affine.apply\s+(#[\w.-]+)\((.*?)\)(?:\[(.*?)\])?', expr)
        if affine and affine[1] in affine_maps:
            signature, body = affine_maps[affine[1]].split('->', 1)
            actuals = [s.strip() for group in affine.groups()[1:] if group for s in group.split(',')]
            bindings = dict(zip(re.findall(r'\b[ds]\d+\b', signature), [str(scalar(s)) for s in actuals]))
            scalars[name] = _fold(affine_expr_to_python(body.strip(), bindings)); continue
        extract = re.match(r'memref.extract_strided_metadata\s+(%[\w.#-]+)\s*:\s*(.*?)\s*->', expr)
        if extract:
            source = extract[1]
            view = views.setdefault(source, view_type(source, extract[2]))
            views[name] = replace(view, offset=0, shape=(), strides=())
            vals = [_op(view.offset, '//', view.itemsize), *view.shape, *view.strides]
            scalars.update(zip(names[1:], vals)); continue
        reinterpret = re.match(r'memref.reinterpret_cast\s+(%[\w.#-]+)\s+to offset:\s*\[([^]]+)\], sizes:\s*\[([^]]*)\], strides:\s*\[([^]]*)\]', expr)
        if reinterpret and reinterpret[1] in views:
            view = views[reinterpret[1]]
            shape = tuple(scalar(x) for x in _split_top_level_csv(reinterpret[3]))
            strides = tuple(scalar(x) for x in _split_top_level_csv(reinterpret[4]))
            views[name] = replace(view, offset=_op(scalar(reinterpret[2]), '*', view.itemsize), shape=shape, strides=strides); continue
        subview = re.match(r'memref.subview\s+(%[\w.#-]+)\[([^]]*)\]\s*\[([^]]*)\]\s*\[([^]]*)\]', expr)
        if subview and subview[1] in views:
            view = views[subview[1]];offset = view.offset
            indices = _split_top_level_csv(subview[2]); steps = _split_top_level_csv(subview[4])
            if len(indices) != len(view.strides): continue
            for i, stride in zip(indices, view.strides): offset = _op(offset, '+', _op(_op(scalar(i), '*', stride), '*', view.itemsize))
            views[name] = replace(view, offset=offset, shape=tuple(scalar(x) for x in _split_top_level_csv(subview[3])), strides=tuple(_op(scalar(s), '*', t) for s,t in zip(steps,view.strides))); continue
        cast = re.match(r'memref.cast\s+(%[\w.#-]+)',expr)
        if cast and cast[1] in views: views[name] = views[cast[1]]; continue
        extract = re.match(r'llvm.extractvalue\s+(%[\w.#-]+)\[(\d+)\]', expr)
        if extract:
            source, slot = extract[1], int(extract[2])
            if source in views:
                v = views[source]
                if slot in (0,1): pointers[name] = replace(v, offset=0)
                elif slot == 2: scalars[name] = _op(v.offset, '//', v.itemsize)
            elif source in structs and slot in structs[source]:
                pointers[name] = structs[source][slot]
            continue
        gep = re.match(r'llvm.getelementptr(?:\s+inbounds)?\s+(%[\w.#-]+)\[([^]]+)\].*?,\s*(bf16|[fi]\d+)\s*(?:loc\(.*)?$', expr)
        if gep and gep[1] in pointers:
            indices = _split_top_level_csv(gep[2])
            if len(indices) == 1:
                v = pointers[gep[1]]
                pointers[name] = replace(v, offset=_op(v.offset, '+', _op(scalar(indices[0]), '*', _bytes(gep[3]))))
            continue
        # The regbase intrinsics take BYTE increments (CANN's typed wrappers
        # multiply the element count before calling the builtin). PSTU has no
        # explicit increment: it packs a 256-bit predicate to 16/8 bytes.
        post = re.search(r'"hivm_regbaseintrins.intr.hivm.(pstu\.[^" ]+|vstus\.post\.[^" ]+|vldus\.post\.[^" ]+)"\(([^)]*)\)', expr)
        if post:
            opcode = post[1]
            operands = re.findall(_VF_SSA_TOKEN, post[2])
            is_load = opcode.startswith('vldus.')
            pointer_index, result_index = (0, 2) if is_load else (1, 1)
            if len(operands) > pointer_index and operands[pointer_index] in pointers:
                source = pointers[operands[pointer_index]]
                if opcode.startswith('pstu.'):
                    increment = 256 // int(opcode.rsplit('b', 1)[1]) if opcode in {'pstu.b16', 'pstu.b32'} else 'unresolved_post_update_' + name.lstrip('%').replace('.', '_')
                elif len(operands) > 2:
                    increment = scalar(operands[2])
                else:
                    continue
                structs[name] = {result_index: replace(source, offset=_op(source.offset, '+', increment))}
    def resolve_offset(offset):
        # Outer carries can occur inside an inner recurrence. Substitute to a
        # fixed point, bounded by the number of lexically nested bindings.
        for _ in range(len(replacements) + 1):
            updated = re.sub(r'\b[a-zA-Z_]\w*\b', lambda m: '(' + str(replacements[m[0]]) + ')' if m[0] in replacements else m[0], str(offset))
            updated = _fold(updated)
            if updated == offset: break
            offset = updated
        return offset
    result = {name: {'root':v.root,'byte_offset':resolve_offset(v.offset)} for name,v in pointers.items()}
    result.update({name:{'root':v.root,'byte_offset':v.offset} for name,v in views.items()})
    return result
