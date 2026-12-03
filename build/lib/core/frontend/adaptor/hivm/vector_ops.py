# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower structured HiVM vector operations without discarding their operands.

Semantics follow AscendNPU-IR HIVMVectorOps.td and HIVMOps.td. Timing uses
TileOp costmodels; this is not a numerical interpreter for vector results.
"""
import re
from dataclasses import replace

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.mir_utils import OpNode, TensorRef
from . import gm_address, local_address
from .hivm_parser import extract_operand_type_pairs, parse_dtype, parse_memref, parse_operand_types

VECTOR_OPS = {
    'hivm.hir.vand', 'hivm.hir.vor', 'hivm.hir.vnot', 'hivm.hir.varange',
    'hivm.hir.vcmp', 'hivm.hir.vsel', 'hivm.hir.vgather',
    'hivm.hir.vtranspose', 'hivm.hir.vdeinterleave',
    'hivm.hir.vreduce<max_with_index_left>',
}
_COMPARE = dict(eq=TileOpCode.EQUAL, ne=TileOpCode.NOT_EQUAL,
                ge=TileOpCode.GREATER_EQUAL, gt=TileOpCode.GREATER,
                le=TileOpCode.LESS_EQUAL, lt=TileOpCode.LESS)


def register_bitcast(builder, line):
    """Register an equal-width typed alias, preserving its physical allocation."""
    match = re.fullmatch(r'(%[\w.-]+)\s*=\s*hivm\.hir\.bitcast\s+(%[\w.-]+(?:#\d+)?)\s*:\s*(.*?)\s*->\s*(memref<.*?>)(?:\s*\{.*\})?', line)
    if not match:
        raise ValueError(f'Unsupported HiVM bitcast syntax: {line}')
    name, source_name, source_type, target_type = match.groups()
    source = builder._convert_to_tensor_ir([(source_name, source_type)], line)[0]
    target = builder._parse_memref_to_tensor(target_type, name)
    source_info, target_info = parse_memref(source_type), parse_memref(target_type)
    if (source.dtype.size != target.dtype.size or source_info.shape != target_info.shape
            or (source.dtype == DType.BOOL) != (target.dtype == DType.BOOL)
            or source_info.strides != target_info.strides or source_info.offset != target_info.offset
            or source.mem_loc != target.mem_loc):
        raise ValueError('HiVM bitcast requires equal shape, element width and memory space')
    physical = (gm_address.descriptor(source) if source.mem_loc == MemLoc.GM
                else {'hivm_local_view': local_address.descriptor(source)})
    builder.tensor_registry[name] = replace(target, shape=list(source.shape), raw_tensor=source,
        physical_address=physical, dependency_tensor=source)
    builder.tensor_source_map[name] = source_name


def _integer_attr(line, name, default):
    match = re.search(r'\b' + name + r'\s*=\s*(-?\d+)', line)
    return int(match[1]) if match else default


def lower_vector(builder, line, op_name, opcode):
    """Preserve comparison mode, gather indices, geometry and all reduce results."""
    pairs, out_pairs = extract_operand_type_pairs(line)
    outputs = builder._convert_to_tensor_ir(out_pairs, line)
    if not outputs:
        raise ValueError(f'{op_name} requires memref outputs')
    inputs, prefix = [], []
    for name, type_str in pairs:
        if not type_str:
            raise ValueError(f'{op_name} operand {name} lacks a type')
        if type_str.startswith('memref<'):
            inputs.extend(builder._convert_to_tensor_ir([(name, type_str)], line))
        else:
            # Represent scalar broadcast explicitly instead of inventing a UB
            # read from an uninitialized tensor named after the scalar SSA.
            dtype = parse_dtype(type_str)
            tensor = TensorRef(outputs[0].name + '_broadcast_' + str(len(inputs)),
                               list(outputs[0].shape), dtype, MemLoc.UB)
            value = builder.var_registry.get(name, builder._scalar_value_expr(name))
            prefix.append(OpNode(TileOpCode.VEC_DUP, [], [tensor], {'scalar': value}))
            inputs.append(tensor)
    expected_inputs = 0 if opcode == TileOpCode.RANGE else (3 if opcode == TileOpCode.SELECT else
        2 if op_name in {'hivm.hir.vand', 'hivm.hir.vor', 'hivm.hir.vcmp'} else 1)
    if len(inputs) != expected_inputs:
        raise ValueError(f'{op_name} requires {expected_inputs} inputs')
    if opcode not in {TileOpCode.DEINTERLEAVE, TileOpCode.REDUCE_MAX_WITH_INDEX} and len(outputs) != 1:
        raise ValueError(f'{op_name} requires one output')
    attrs = {}
    scratch = re.search(r'\btemp_buffer\(([^)]+)\)', line)
    if scratch:
        attrs['_hivm_vector_scratch'] = builder._convert_to_tensor_ir(
            parse_operand_types(scratch[1]), line)
    if op_name == 'hivm.hir.vcmp':
        mode = re.search(r'compare_mode\s*=\s*(?:#hivm\.compare_mode)?<([\w]+)>', line)
        mode = mode[1].lower() if mode else 'eq'
        if mode not in _COMPARE:
            raise ValueError(f'Unsupported HiVM compare mode: {mode}')
        opcode = _COMPARE[mode]
    elif op_name == 'hivm.hir.varange':
        offset = re.search(r'offset\[([^]]+)\]', line)
        attrs['start'] = builder._parse_bound(offset[1].strip()) if offset else 0
        match = re.search(r'strides\[([^]]+)\]', line)
        if not match:
            raise ValueError('HiVM varange requires strides')
        strides = [builder._parse_bound(item.strip()) for item in match[1].split(',')]
        if len(strides) != 1:
            raise NotImplementedError('HiVM varange with multiple strides cannot be represented by ts.range step')
        attrs['step'] = strides[0]
    elif op_name == 'hivm.hir.vgather':
        match = re.search(r'\bindices\(([^)]+)\)', line)
        if not match:
            raise ValueError('HiVM vgather requires indices')
        index_pairs = parse_operand_types(match[1])
        if len(index_pairs) != 1:
            raise ValueError('HiVM vgather requires exactly one index tensor')
        inputs.extend(builder._convert_to_tensor_ir(index_pairs, line))
        attrs['axis'] = _integer_attr(line, 'gather_axis', -1)
        if not -len(inputs[0].shape) <= attrs['axis'] < len(inputs[0].shape):
            raise ValueError('HiVM vgather axis outside source rank')
    elif op_name == 'hivm.hir.vtranspose':
        match = re.search(r'permutation\s*=\s*\[([^]]+)\]', line)
        if not match:
            raise ValueError('HiVM vtranspose requires permutation')
        attrs['permutation'] = [int(x.strip()) for x in match[1].split(',')]
        if sorted(attrs['permutation']) != list(range(len(inputs[0].shape))):
            raise ValueError('HiVM vtranspose permutation does not match rank')
        _check_shape(outputs[0].shape, [inputs[0].shape[i] for i in attrs['permutation']], op_name)
    elif opcode == TileOpCode.REDUCE_MAX_WITH_INDEX:
        indices = re.search(r'\bindices\(([^)]+)\)', line)
        if indices:
            index_pairs = parse_operand_types(indices[1])
            if len(index_pairs) != 1:
                raise ValueError('HiVM indexed max requires exactly one optional indices tensor')
            inputs.extend(builder._convert_to_tensor_ir(index_pairs, line))
        match = re.search(r'reduce_dims\s*=\s*\[([^]]+)\]', line)
        dims = [int(x.strip()) for x in match[1].split(',')] if match else []
        if len(dims) != 1 or not 0 <= dims[0] < len(inputs[0].shape):
            raise ValueError('HiVM indexed max requires one valid reduce dimension')
        if len(outputs) != 2 or outputs[1].dtype not in {DType.INT32, DType.INT64}:
            raise ValueError('HiVM indexed max requires value and integer index outputs')
        reduced = list(inputs[0].shape)
        reduced[dims[0]] = 1
        expected = reduced if len(outputs[0].shape) == len(reduced) else [x for i, x in enumerate(reduced) if i != dims[0]]
        _check_shape(outputs[0].shape, expected, op_name)
        _check_shape(outputs[1].shape, outputs[0].shape, op_name)
        attrs.update(axis=dims[0], tie_break='left')
    elif opcode == TileOpCode.DEINTERLEAVE:
        count = _integer_attr(line, 'channel_num', 2)
        match = re.search(r'index_mode\s*=\s*<([\w]+)>', line)
        mode = match[1] if match else 'ALL_CHANNELS'
        channels = list(range(count)) if mode == 'ALL_CHANNELS' else (
            [int(mode[len('CHANNEL_'):])] if re.fullmatch(r'CHANNEL_\d+', mode) else [])
        if count < 1 or len(outputs) != len(channels) or any(c >= count for c in channels):
            raise ValueError('HiVM deinterleave channel mode/output count mismatch')
        shape = inputs[0].shape
        if not shape or (isinstance(shape[-1], int) and shape[-1] % count):
            raise ValueError('HiVM deinterleave last dimension must divide into channels')
        expected = [*shape[:-1], shape[-1] // count if isinstance(shape[-1], int) else f'({shape[-1]}) // {count}']
        for out in outputs:
            _check_shape(out.shape, expected, op_name)
        return prefix + [OpNode(opcode, inputs, [out], {'channel': channel, 'channel_count': count})
                         for out, channel in zip(outputs, channels)]
    return prefix + [OpNode(opcode, inputs, outputs, attrs)]


def _check_shape(actual, expected, operation):
    """Reject statically inconsistent geometry without guessing dynamic extents."""
    if len(actual) != len(expected) or any(
            type(a) is int and type(b) is int and a != b for a, b in zip(actual, expected)):
        raise ValueError(f'{operation} output shape {actual} does not match {expected}')
