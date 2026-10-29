"""Complete the FP16/FP32 Ascend C Compare predicate chain for VFSim."""
from copy import deepcopy

from core.common.entity import DType, VfMemoryAccess
from core.common.vinst import VInst
from core.frontend.ir.vf.vf_ir import VfLoopOp


def lower_compare_predicates(segment):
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
