"""Instruction-local fp16 timing fallback; never rewrite operand geometry."""
import re
import json


_DTYPE_FORM = re.compile(r'(?:bf16|(?:fp|f|b|s|i|u|int|uint)\d+)\Z')


def apply_fp16_dtype_fallback(program):
    """Annotate known instructions whose data form alone is unsupported.

    Supported forms, unknown opcodes, conversion modes and malformed operands
    remain subject to the normal VFSim handling/validation. This mutates only
    the newly constructed VFSim instruction objects, not TileSim's VF IR.
    """
    from vfsimulator.api.common.instruction_catalog import DEFAULT_INSTRUCTION_CATALOG
    records = []

    def inferred_form(node, spec):
        if getattr(node, "form", None) is not None:
            return node.form
        if spec.fixed_form or spec.form_rule.value == 'conversion':
            return None
        # Match VFSim's typed-data role precedence for an implicit form.
        inputs = [p for p in spec.operands if p.direction.value == 'input']
        outputs = [p for p in spec.operands if p.direction.value == 'output']
        operands = list(zip(outputs, node.dst)) + list(zip(inputs, node.src))
        for role in ('memory', 'destination', 'source'):
            for operand, name in operands:
                value = program.values.get(name)
                if (operand.role.value == role and value is not None
                        and value.storage.value in ('UB', 'Register') and value.dtype != 'bool'):
                    form = value.dtype
                    if form not in spec.forms:
                        form = {'bf16': 'b16', 'int32': 'b32', 'uint32': 'b32'}.get(form, form)
                    return form
        return None

    def visit(nodes, path):
        for index, node in enumerate(nodes):
            location = f'{path}[{index}]'
            if hasattr(node, 'body'):
                visit(node.body, location + '.body')
                continue
            if not hasattr(node, 'op'):
                continue
            spec = DEFAULT_INSTRUCTION_CATALOG.lookup(node.op)
            if spec is None or spec.form_rule.value == 'conversion':
                continue
            form = inferred_form(node, spec)
            allowed = set(spec.forms) | set(spec.specializations)
            if (form is None or form in allowed or not _DTYPE_FORM.fullmatch(form)
                    or 'fp16' not in allowed):
                continue
            record = {'op': spec.opcode, 'requested_form': form, 'used_form': 'fp16',
                      'instruction_path': location, 'reason': 'unsupported_dtype_form'}
            node.form = 'fp16'
            node.config = {**(getattr(node, 'config', None) or {}),
                           'tilesim_dtype_fallback': form + '->fp16'}
            records.append(record)

    visit(program.body, 'body')
    if records:
        program.config = {**(program.config or {}), 'vf_dtype_fallbacks_json': json.dumps(records, sort_keys=True)}
    return program


def dtype_fallback_records(program):
    # Canonical VF source/config annotations permit JSON scalars only.
    return json.loads((program.config or {}).get('vf_dtype_fallbacks_json', '[]'))
