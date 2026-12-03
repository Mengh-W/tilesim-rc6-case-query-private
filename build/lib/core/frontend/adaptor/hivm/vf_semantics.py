"""Translate HiVM state and predicate operands to the VFSim 0.3 contract.

Mode numbers follow HIVMAVEAttrs.td and HIVMAVEToAVEIntrin.cpp. Alignment
containers are dependencies, never vector data or an instruction data form.
"""
import re

from core.common.entity import VfMemoryAccess
from core.common.vinst import VInst
from core.frontend.adaptor.hivm.vf_address import _op


_FORMS = {'f16': 'fp16', 'f32': 'fp32', 'i32': 'int32', 'bf16': 'bf16'}
_DTYPES = {'fp16': 'float16', 'fp32': 'float32', 'int32': 'int32',
           'b16': 'uint16', 'b32': 'uint32', 'bf16': 'bfloat16'}
_PATTERNS = {0: 'ALL', 1: 'VL1', 2: 'VL2', 3: 'VL3', 4: 'VL4',
             5: 'VL8', 6: 'VL16', 7: 'VL32', 8: 'VL64', 9: 'VL128',
             10: 'M3', 11: 'M4', 12: 'H', 13: 'Q', 15: 'ALLF'}


class HiVMVfSemantics:
    def __init__(self, instructions):
        self.states = {}
        self.load_forms = {}
        self.store_forms = {}
        self.predicates = {}
        for raw in instructions:
            if raw['inst'] == 'VLDUS':
                state = raw['operands'][1]
                if len(raw['results']) > 1:
                    self.states[raw['results'][1]] = state
        for raw in instructions:
            if raw['inst'] == 'VLDUS':
                self.load_forms[self.state(raw['operands'][1])] = _FORMS.get(raw['dtype'], raw['dtype'])

    def state(self, name):
        seen = set()
        while name in self.states and name not in seen:
            seen.add(name)
            name = self.states[name]
        return name

    @staticmethod
    def memory(value, form):
        """Retype a view without changing its physical byte address."""
        value.attrs['dtype'] = _DTYPES[form]
        size = 2 if form in {'fp16', 'b16', 'bf16'} else 4
        if 'vf_byte_offset' in value.attrs:
            value.attrs['region'] = {'offsets': [_op(value.attrs['vf_byte_offset'], '//', size)],
                                     'storage_shape': [1]}
        return value

    def lower(self, raw, inst, operands, results, src, dst, config):
        config = dict(config)
        accesses = ()
        constants = raw.get('operand_constants', [])
        masks = [v for v, typ in zip(operands, raw.get('operand_types', [])) if 'xi1>' in typ]
        for v, typ in zip(operands + results, raw.get('operand_types', []) + raw.get('result_types', [])):
            if 'xi1>' in typ:
                self.predicates[v.name] = v
        if inst is VInst.VMASK:
            bits = int(re.search(r'\.b(8|16|32)', raw['raw_name'])[1])
            if raw['raw_name'].startswith('pge.'):
                if not constants or constants[0] not in _PATTERNS:
                    raise ValueError('HiVM PGE requires a resolved pattern constant')
                pattern = _PATTERNS[constants[0]]
                if pattern in {'H', 'Q'}:
                    pattern = 'VL' + str(2048 // bits // (2 if pattern == 'H' else 4))
                inst, src, dst = VInst.from_str(f'PSET_B{bits}'), [], results[:1]
                config.update(pattern='PAT_' + pattern, form=f'b{bits}')
            else:
                inst, src, dst = VInst.PLT, operands[:1], results
                config['form'] = f'b{bits}'
        elif inst is VInst.MOVVP:
            # The second scalar selects a vector part; it is not a data input.
            bits = {'int16': 16, 'int32': 32}.get(operands[0].attrs.get('dtype'))
            if bits is None or len(constants) != 2 or constants[1] not in range(bits):
                raise ValueError('MOVVP requires a resolved valid vector-part selector')
            src = operands[:1]
            config.update(form=f'b{bits}', part=str(constants[1]))
        elif inst is VInst.VCI:
            # HIVMAVEToAVEIntrin: 0=increase, 1=decrease. The latter is
            # not declared by the VFSim 0.3 index_generate signature.
            if raw['dtype'] != 'i32' or len(constants) != 2 or constants[1] != 0:
                raise ValueError('VCI requires a resolved increase direction (0)')
            src = operands[:1]
            config.update(form='int32', order='INC_ORDER')
        elif inst is VInst.VLDSX2:
            if raw['dtype'] != 'f32' or len(constants) < 4 or constants[2] != 19:
                raise ValueError('VLDSX2 requires proven FP32 DINTLV_B32 (mode 19)')
            if constants[1] != 0 or constants[3] != 0:
                raise ValueError('VLDSX2 nonzero offset/POST_UPDATE requires explicit address lowering')
            inst = VInst.VLDS
            config.update(form='fp32', catalog_mode='DINTLV_B32')
            accesses = (VfMemoryAccess(src[0].name, 'read',
                                      offset=(src[0].attrs.get('region') or {}).get('offsets', [0])[0], span=128),)
        elif inst in {VInst.VLDAS, VInst.VLDUS}:
            state = self.state(raw['results'][0] if inst is VInst.VLDAS else raw['operands'][1])
            form = self.load_forms.get(state)
            if form not in {'fp16', 'fp32', 'int32'}:
                raise ValueError(f'Cannot determine VLDAS/VLDUS data form for {state}')
            src = [self.memory(operands[0], form)]
            dst = [] if inst is VInst.VLDAS else results[:1]
            config.update(form=form, align_state_id=state,
                          align_state_operation='load_init' if inst is VInst.VLDAS else 'load_use')
        elif inst in {VInst.VSTUS, VInst.PSTU, VInst.VSTAS}:
            state = config['align_state_id']
            if inst is VInst.PSTU:
                self.store_forms[state] = config['form']
            elif inst is VInst.VSTUS:
                self.store_forms[state] = _FORMS.get(raw['dtype'], raw['dtype'])
            form = self.store_forms.get(state)
            if form not in _DTYPES:
                raise ValueError(f'Cannot determine aligned-store form for {state}')
            # A flush is a view of the same allocation, not an i8 payload.
            dst = [self.memory(dst[0], form)]
            config['form'] = form
            if inst is VInst.PSTU:
                delta = 16 if form == 'b16' else 8
                size = 2 if form == 'b16' else 4
                offset = (dst[0].attrs.get('region') or {}).get('offsets', [0])[0]
                accesses = (VfMemoryAccess(dst[0].name, 'write', offset=offset, span=delta // size,
                            address_state_id='hivm_pstu_' + state, update_mode='post_update',
                            post_update_delta_bytes=delta),)
        # Keep explicit execution masks instead of erasing their producers.
        from vfsimulator.api.common.instruction_catalog import DEFAULT_INSTRUCTION_CATALOG
        spec = DEFAULT_INSTRUCTION_CATALOG.lookup(inst.mnemonic)
        if spec:
            predicate_inputs = [p for p in spec.operands if p.direction.value == 'input' and p.kind.value == 'predicate']
            if predicate_inputs:
                data_src = [v for v in src if v.name not in {m.name for m in masks}]
                src = data_src + masks
                if len(masks) != len(predicate_inputs):
                    # Missing predicates are accepted only for an explicitly
                    # unmasked instruction. Its all-true mask is added in finish.
                    if masks or inst in {VInst.VSEL, VInst.PAND, VInst.POR, VInst.PSTU}:
                        raise ValueError(f'{inst.mnemonic}: incomplete HiVM predicate operands')
                    config['hivm_implicit_all_mask'] = True
        return inst, src, dst, config, accesses

    def finish(self, repeated):
        """Install typed masks once all shared values have been resolved."""
        from core.frontend.ir.mir.core import Value
        from core.frontend.ir.vf.vf_ir import VfInstOp
        expanded = []
        available = []
        for repeat, path, node in repeated:
            if node.config.pop('hivm_implicit_all_mask', False):
                # HiVM unpredicated instruction semantics, not an unresolved mask.
                dtype = next((str(v.attrs.get('dtype')) for v in node.dst + node.src
                              if v.attrs.get('dtype') != 'bool'), 'float32')
                bits = 8 if '8' in dtype else (16 if '16' in dtype else 32)
                mask = next((v for p, b, v in reversed(available) if b == bits and tuple(path[:len(p)]) == tuple(p)), None)
                if mask is None:
                    mask = Value('__hivm_all_' + str(len(expanded)), attrs={'dtype': 'bool', 'storage': 'PredicateRegister'})
                    expanded.append((repeat, path, VfInstOp(VInst.from_str(f'PSET_B{bits}'), dst=[mask],
                        config={'form': f'b{bits}', 'pattern': 'PAT_ALL', 'hivm_materialized_implicit_mask': True})))
                    available.append((path, bits, mask))
                node.src.append(mask)
            if node.inst.mnemonic.startswith('PSET_') and node.config.get('pattern') == 'PAT_ALL':
                available.append((path, int(node.config['form'][1:]), node.dst[0]))
            expanded.append((repeat, path, node))
        for value in self.predicates.values():
            value.attrs.update(dtype='bool', storage='PredicateRegister')
        repeated[:] = expanded


def deduplicate_constant_pge(body):
    """Reuse equal PGE results within one straight-line VF scope.

    Run after loop reconstruction so removing nodes cannot join separate CFG
    repeat groups. Do not hoist constants or merge across loop/barrier boundaries.
    Only single-definition names are eligible; dynamic predicates remain intact.
    """
    from collections import Counter
    from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp

    definitions = Counter()

    def count(nodes):
        for node in nodes:
            if isinstance(node, VfLoopOp):
                count(node.body)
            elif isinstance(node, VfInstOp):
                definitions.update(value.name for value in node.dst)

    count(body)

    def rewrite(nodes, inherited_aliases):
        aliases = dict(inherited_aliases)
        available = {}
        result = []
        for node in nodes:
            if isinstance(node, VfLoopOp):
                rewrite(node.body, aliases)
                available.clear()
            elif isinstance(node, VfInstOp):
                node.src = [aliases.get(value.name, value) for value in node.src]
                config = node.config or {}
                if (node.inst.mnemonic in {'PSET_B8', 'PSET_B16', 'PSET_B32'}
                        and str(config.get('source_op', '')).startswith('pge.')
                        and config.get('pattern') in {'PAT_' + p for p in _PATTERNS.values()}
                        and not node.src and not node.memory_accesses
                        and len(node.dst) == 1
                        and definitions[node.dst[0].name] == 1):
                    key = (node.inst.mnemonic, config.get('form'), config['pattern'])
                    if key in available:
                        aliases[node.dst[0].name] = available[key]
                        continue
                    available[key] = node.dst[0]
            else:
                available.clear()
            result.append(node)
        nodes[:] = result

    rewrite(body, {})
