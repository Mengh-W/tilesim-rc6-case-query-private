"""Complete the FP16/FP32 Ascend C Compare predicate chain for VFSim."""
from copy import deepcopy
from dataclasses import replace

from core.common.entity import DType, VfMemoryAccess
from core.common.vinst import VInst
from core.frontend.ir.vf.vf_ir import VfLoopOp
from core.backend.vf_costmodel.entity import VfLoopEntity, VfSegmentEntity, VfStorageKind


def lower_compare_predicates(segment):
    if isinstance(segment, VfSegmentEntity):
        return _lower_entity_compare_predicates(segment)
    if (segment.config or {}).get('source_api') not in {'Compare', 'CompareScalar'}:
        return segment

    def walk(nodes, loop=None):
        for node in nodes:
            if isinstance(node, VfLoopOp):
                yield from walk(node.body, node)
            else:
                yield node, loop

    comparisons = [n for n, _ in walk(segment.body)
                   if (n.config or {}).get('source_api') in {'Reg::Compare', 'Reg::CompareScalar'}]
    if not comparisons or any(n.src[0].attrs.get('dtype') not in {DType.FP16, DType.FP32}
                              for n in comparisons):
        return segment
    segment = deepcopy(segment)
    dtype = comparisons[0].src[0].attrs['dtype']
    bits = dtype.size * 8
    form = f'b{bits}'
    packed_dtype = DType.INT16 if bits == 16 else DType.INT32
    delta = 16 if bits == 16 else 8
    for node, loop in walk(segment.body):
        cfg = node.config or {}
        api = cfg.get('source_api')
        for value in node.src + node.dst:
            if value.attrs.get('reg_kind') == 'MaskReg':
                value.attrs.update(dtype='bool', storage='PredicateRegister')
        if api == 'Reg::UpdateMask':
            node.inst = VInst.PLT
            cfg.update(form=form)
        elif api == 'Reg::CreateMask':
            node.inst = VInst.from_str(f'PSET_B{bits}')
            cfg.update(form=form, pattern='PAT_' + cfg.get('mask_pattern', 'ALL'))
        elif api in {'Reg::Compare', 'Reg::CompareScalar'}:
            node.inst = VInst.from_str(('VCMPS_' if api.endswith('Scalar') else 'VCMP_') + cfg['compare_mode'])
            cfg['form'] = 'fp16' if bits == 16 else 'fp32'
        elif cfg.get('source_op') == 'PSTU':
            memory, predicate, state, address = node.src
            # Existing output is an opaque byte buffer. Retype the view, not
            # the allocation or the payload byte count.
            memory.attrs['dtype'] = packed_dtype
            memory.attrs['vf_dtype'] = f'uint{bits}'
            memory.attrs['shape'] = [max(1, int((segment.config or {})['cal_count']) // 8 // packed_dtype.size)]
            node.inst, node.src, node.dst = VInst.PSTU, [predicate], [memory]
            cfg.update(form=form, align_state_id=state.name, align_state_operation='append')
            offset = f'{loop.name} * {delta // packed_dtype.size}' if loop is not None else 0
            node.memory_accesses = (VfMemoryAccess(memory.name, 'write', offset=offset, span=delta // packed_dtype.size,
                                   address_state_id=address.name, update_mode='post_update',
                                   post_update_delta_bytes=delta),)
        elif cfg.get('source_op') == 'VSTAS':
            memory, state = node.src[:2]
            node.inst, node.src, node.dst = VInst.VSTAS, [], [memory]
            cfg.update(form=form, align_state_id=state.name, align_state_operation='consume')
        else:
            continue
        cfg.pop('reason', None)
        node.config = cfg
    return segment


def _lower_entity_compare_predicates(segment):
    if segment.attrs.get('source_api') not in {'Compare', 'CompareScalar'}:
        return segment

    def walk(nodes, loop=None):
        for node in nodes:
            if isinstance(node, VfLoopEntity):
                yield from walk(node.body, node)
            else:
                yield node, loop

    comparisons = [node for node, _ in walk(segment.body)
                   if node.attrs.get('source_api') in {'Reg::Compare', 'Reg::CompareScalar'}]
    if not comparisons or any(segment.values[node.src[0]].dtype not in {'fp16', 'fp32'}
                              for node in comparisons):
        return segment
    segment = deepcopy(segment)
    bits = 16 if segment.values[comparisons[0].src[0]].dtype == 'fp16' else 32
    form = f'b{bits}'
    size = bits // 8
    delta = 16 if bits == 16 else 8
    for node, loop in walk(segment.body):
        cfg = node.attrs
        api = cfg.get('source_api')
        for value_id in node.src + node.dst:
            value = segment.values[value_id]
            if value.storage is VfStorageKind.REGISTER and value.dtype == 'bool':
                segment.values[value_id] = replace(value, storage=VfStorageKind.PREDICATE_REGISTER)
        if api == 'Reg::UpdateMask':
            node.name = VInst.PLT.mnemonic
            cfg.update(form=form)
        elif api == 'Reg::CreateMask':
            node.name = VInst.from_str(f'PSET_B{bits}').mnemonic
            cfg.update(form=form, pattern='PAT_' + cfg.get('mask_pattern', 'ALL'))
        elif api in {'Reg::Compare', 'Reg::CompareScalar'}:
            node.name = VInst.from_str(('VCMPS_' if api.endswith('Scalar') else 'VCMP_') + cfg['compare_mode']).mnemonic
            cfg['form'] = 'fp16' if bits == 16 else 'fp32'
        elif cfg.get('source_op') == 'PSTU':
            memory, predicate, state, address = node.src
            segment.values[memory] = replace(
                segment.values[memory], dtype=f'uint{bits}',
                shape=(max(1, int(segment.attrs['cal_count']) // 8 // size),),
            )
            node.name, node.src, node.dst = VInst.PSTU.mnemonic, [predicate], [memory]
            cfg.update(form=form, align_state_id=state, align_state_operation='append')
            offset = f'{loop.name} * {delta // size}' if loop is not None else 0
            node.memory_accesses = (VfMemoryAccess(
                memory, 'write', offset=offset, span=delta // size,
                address_state_id=address, update_mode='post_update', post_update_delta_bytes=delta,
            ),)
        elif cfg.get('source_op') == 'VSTAS':
            memory, state = node.src[:2]
            node.name, node.src, node.dst = VInst.VSTAS.mnemonic, [], [memory]
            cfg.update(form=form, align_state_id=state, align_state_operation='consume')
        else:
            continue
        cfg.pop('reason', None)
    used = {value_id for node, _ in walk(segment.body) for value_id in node.src + node.dst}
    unused = segment.values.keys() - used
    segment.values = {key: value for key, value in segment.values.items() if key in used}
    for name in unused:
        for prefix in ('scalar_value_', 'value_initializer_'):
            segment.attrs.pop(prefix + name, None)
    return segment
