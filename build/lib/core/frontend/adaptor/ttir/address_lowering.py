"""Fold affine address-only vector expressions without folding resident data."""
from core.common.tile_op_enum import TileOpCode


def fold_address_vectors(events, properties, control_roots=()):
    producers, forms, candidates = {}, {}, set()
    arithmetic = {TileOpCode.ADD, TileOpCode.SUB, TileOpCode.MUL,
                  TileOpCode.ADDS, TileOpCode.SUBS, TileOpCode.MULS}
    for event in events:
        outputs = event.output_tensors or []
        if len(outputs) != 1:
            continue
        name = outputs[0].name
        if event.raw_inst_name in ('tt.load', 'tt.store'):
            # Only actual scalar loads are uniform by construction. Observed
            # equal values in a vector input are not a compiler proof.
            if event.raw_inst_name == 'tt.load' and properties.get(name, {}).get('block_shape') == []:
                forms[name] = 'uniform'
            continue
        producers[name] = event
        prop = properties.get(name, {})
        dtype = prop.get('source_dtype', '')
        if not dtype.startswith('int'):
            continue
        code = event.attrs.get('op_code')
        args = [forms.get(t.name) for t in event.input_tensors or []]
        form = None
        if prop.get('block_shape') == []:
            form = 'uniform'
        elif code is TileOpCode.RANGE:
            form = 'lanes'
        elif code is TileOpCode.VEC_DUP:
            form = 'constant'
        elif code is TileOpCode.BROADCAST and len(args) == 1:
            form = args[0]
        elif code is TileOpCode.CAST and len(args) == 1:
            # Retain lane-dependent casts of runtime arithmetic: narrowing or
            # sign extension after overflow need not preserve affine strides.
            source_dtype = properties.get(event.input_tensors[0].name, {}).get('source_dtype', '')
            widening = source_dtype.startswith('int') and int(dtype[3:]) >= int(source_dtype[3:])
            if args[0] in ('constant', 'lanes') and widening:
                form = args[0]
        elif code in arithmetic and args and all(args):
            if code is not TileOpCode.MUL or 'constant' in args:
                if all(a == 'constant' for a in args):
                    form = 'constant'
                elif all(a in ('constant', 'lanes') for a in args):
                    form = 'lanes'
                elif all(a in ('constant', 'uniform') for a in args):
                    form = 'uniform'
                else:
                    form = 'affine'
        if form:
            forms[name] = form
            if prop.get('block_shape') and not (form == 'uniform' and code in arithmetic):
                candidates.add(name)

    def closure(roots):
        seen, pending = set(), list(roots)
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            if name in producers:
                pending.extend(t.name for t in producers[name].input_tensors or [])
        return seen

    address_roots = [t.name for e in events for t in e.attrs.get('address_reads', [])]
    candidates &= closure(address_roots)
    # Any use in retained computation or stored data keeps the full vector
    # producer, even if the same value also participates in an address.
    roots = set(producers) - candidates
    roots.update(control_roots)
    roots.update(t.name for e in events if e.raw_inst_name == 'tt.store' for t in e.input_tensors or [])
    removed = candidates - closure(roots)

    def frontier(tensor):
        if tensor.name not in removed:
            return [tensor]
        return [t for src in producers[tensor.name].input_tensors or [] for t in frontier(src)]

    for event in events:
        reads = [t for src in event.attrs.get('address_reads', []) for t in frontier(src)]
        event.attrs['address_reads'] = list({t.name: t for t in reads}.values())
    events[:] = [e for e in events if not any(t.name in removed for t in e.output_tensors or [])]
