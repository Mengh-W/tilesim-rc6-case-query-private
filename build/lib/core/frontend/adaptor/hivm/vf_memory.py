"""Conservative formal-buffer effects for outlined HiVM vector functions."""
import re

from .hivm_parser import _scope_vector_function_lines, _VF_SSA_TOKEN, parse_for_loop


def vector_memory_effects(body_lines, formals):
    """Return formal -> read/write, or None for unresolved pointer provenance.

    Track whole-buffer aliases, including post-store pointer results and loop
    carries. An unknown initial pointer may be discarded at a loop result only
    when the loop is proven to execute; loop arguments still include the initial
    value, so a first-iteration read cannot accidentally be declared safe.
    """
    lines = _scope_vector_function_lines(body_lines)
    aliases = {}
    constants = {}
    accesses = []
    effects = {name: set() for name in formals}
    for line in lines:
        constant = re.search(r'(%[\w.-]+)\s*=\s*(?:arith.constant\s+|llvm.mlir.constant\()(-?\d+)', line)
        if constant:
            constants[constant.group(1)] = int(constant.group(2))
        definition = re.match(r'\s*(%[\w.-]+(?::\d+)?(?:\s*,\s*%[\w.-]+(?::\d+)?)*)\s*=\s*(.*)', line)
        name = None
        if definition:
            name = re.findall(_VF_SSA_TOKEN, definition.group(1))[0]
            expression = definition.group(2)
            alias = re.match(r'(?:memref\.(?:extract_strided_metadata|reinterpret_cast|subview|collapse_shape|expand_shape|cast)|builtin\.unrealized_conversion_cast|llvm\.(?:bitcast|extractvalue|getelementptr))\s+(' + _VF_SSA_TOKEN + ')', expression)
            if alias:
                aliases[name] = [alias.group(1)]
        intrinsic = re.search(r'"hivm_regbaseintrins\.intr\.hivm\.([^\"]+)"\(([^)]*)\)', line)
        if not intrinsic:
            continue
        opcode, args = intrinsic.groups()
        operands = re.findall(_VF_SSA_TOKEN, args)
        if opcode.startswith('vld'):
            index, access = 0, 'read'
            if name and opcode.startswith('vldus.post') and operands:
                aliases[name] = [operands[0]]
        elif opcode.startswith(('vst', 'pstu')):
            index, access = 1, 'write'
            # Post stores return alignment state and the updated destination
            # pointer. Extracts of that state retain the same buffer provenance.
            if name and opcode.startswith(('vstus.post', 'pstu')) and len(operands) > 1:
                aliases[name] = [operands[1]]
        else:
            signature = line[intrinsic.end():].split('->')[0]
            if '!llvm.ptr' in signature or 'memref<' in signature:
                return None
            continue
        if len(operands) <= index:
            return None
        accesses.append((operands[index], access))

    def integer(value):
        try:
            return int(value)
        except (ValueError, TypeError):
            return constants.get(value)

    for index in range(len(lines)):
        loop = parse_for_loop(lines, index)
        if loop is None or not loop.iter_args:
            continue
        depth, yielded = 0, []
        for line in loop.body_lines:
            if depth == 0 and line.strip().startswith('scf.yield'):
                yielded = re.findall(_VF_SSA_TOKEN, line.split(':', 1)[0])
            depth += line.count('{') - line.count('}')
        lower, upper, step = map(integer, (loop.lower_bound, loop.upper_bound, loop.step))
        nonempty = (lower is not None and upper is not None and step is not None
                    and step > 0 and upper > lower)
        for arg, initial, result, final in zip(loop.iter_args, loop.iter_arg_inits, loop.result_vars, yielded):
            aliases[arg] = [initial, final]
            aliases[result] = [final] if nonempty else [initial, final]

    def roots(value, visiting):
        if value in effects:
            return {value}
        if value in visiting:
            return set()
        if value not in aliases:
            return None
        result = set()
        for source in aliases[value]:
            found = roots(source, visiting | {value})
            if found is None:
                return None
            result.update(found)
        return result

    for pointer, access in accesses:
        buffers = roots(pointer, set())
        if not buffers:
            return None
        for buffer in buffers:
            effects[buffer].add(access)
    return {name: sorted(accesses) for name, accesses in effects.items()}
