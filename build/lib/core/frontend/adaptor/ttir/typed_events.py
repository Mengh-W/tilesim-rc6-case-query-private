# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Typed compute events for ENG; keep the legacy roofline instruction parser unchanged."""
import re
from dataclasses import dataclass
from functools import partial

from core.frontend.adaptor.ttir.events import InstEvent, TensorData
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.ttir.parser import _extract_arith_operations_as_tensor_data
from core.frontend.adaptor.ttir.source_parser import _SSA, _region_parts, _top_level_parts, _without_line_comments
from core.frontend.adaptor.ttir.structure import find_module_body_lines
from core.frontend.adaptor.ttir.tensor_parser import parse_shape_from_string
from core.frontend.adaptor.ttir.ttir_utils import data_type_mapping


@dataclass
class TypedEvent(InstEvent):
    tile_opcode: TileOpCode = TileOpCode.NULL_OP


_ELEMENTWISE = {
    'arith.addi': TileOpCode.ADD, 'arith.addf': TileOpCode.ADD,
    'arith.subi': TileOpCode.SUB, 'arith.subf': TileOpCode.SUB,
    'arith.muli': TileOpCode.MUL, 'arith.mulf': TileOpCode.MUL,
    'arith.divf': TileOpCode.DIV,
    'arith.minsi': TileOpCode.MIN, 'arith.minui': TileOpCode.MIN,
    'arith.minnumf': TileOpCode.MIN, 'arith.minimumf': TileOpCode.MIN,
    'arith.maxsi': TileOpCode.MAX, 'arith.maxui': TileOpCode.MAX,
    'arith.maxnumf': TileOpCode.MAX, 'arith.maximumf': TileOpCode.MAX,
    'arith.andi': TileOpCode.BITWISE_AND, 'arith.ori': TileOpCode.BITWISE_OR,
    # XOR is expanded into AND/OR/NOT by the MIR builder.
    'arith.xori': TileOpCode.NULL_OP,
    'math.floor': TileOpCode.FLOOR, 'math.absf': TileOpCode.ABS,
    'math.absi': TileOpCode.ABS, 'math.exp': TileOpCode.EXP,
    'math.log2': TileOpCode.LOG,
}
_CASTS = {'arith.extf', 'arith.truncf', 'arith.fptosi', 'arith.fptoui',
          'arith.sitofp', 'arith.uitofp', 'arith.extsi', 'arith.extui', 'arith.trunci'}
_PREDICATES = {
    'eq': TileOpCode.EQUAL, 'ne': TileOpCode.NOT_EQUAL,
    'slt': TileOpCode.LESS, 'ult': TileOpCode.LESS, 'olt': TileOpCode.LESS,
    'sle': TileOpCode.LESS_EQUAL, 'ule': TileOpCode.LESS_EQUAL, 'ole': TileOpCode.LESS_EQUAL,
    'sgt': TileOpCode.GREATER, 'ugt': TileOpCode.GREATER, 'ogt': TileOpCode.GREATER,
    'sge': TileOpCode.GREATER_EQUAL, 'uge': TileOpCode.GREATER_EQUAL, 'oge': TileOpCode.GREATER_EQUAL,
    'oeq': TileOpCode.EQUAL, 'one': TileOpCode.NOT_EQUAL,
    # ENG models comparison cost, not NaN-aware tensor values. Unordered
    # relational predicates use the corresponding ordered comparison cost.
    'ueq': TileOpCode.EQUAL, 'une': TileOpCode.NOT_EQUAL,
}
_TYPES = r'tensor<[^<>]+>|\b(?:bf16|[if]\d+)\b'


def _tensor(name, type_text):
    shape, dtype = ([1], type_text) if type_text in data_type_mapping else parse_shape_from_string(type_text)
    return TensorData(name, shape, data_type_mapping[dtype], 'UB', 'unknown')


def parse_typed_operation(line, event_id, *, ssa_pattern=_SSA):
    text = _without_line_comments(line).split(' loc(', 1)[0]
    match = re.match(r'\s*(%\w+)\s*=\s*([\w.]+)\s+(.*)', text)
    if not match:
        return None
    result, opcode, rest = match.groups()
    if opcode not in _ELEMENTWISE and opcode not in _CASTS | {'tt.bitcast', 'tt.gather', 'arith.cmpi', 'arith.cmpf'}:
        return None
    # Scalar arithmetic remains on the existing host/address-expression path.
    if 'tensor<' not in rest:
        return None
    *operand_parts, type_text = _top_level_parts(rest, ':')
    operands_text = ':'.join(operand_parts)
    operands = re.findall(ssa_pattern, operands_text)
    types = re.findall(_TYPES, type_text)
    attrs = {}
    if opcode in _CASTS or opcode == 'tt.bitcast':
        if len(types) != 2 or len(operands) != 1:
            raise ValueError(f'Malformed TTIR conversion: {line}')
        input_types, output_type = types[:1], types[1]
        tile_opcode = TileOpCode.CAST
        if opcode == 'tt.bitcast':
            src_shape, src_type = parse_shape_from_string(types[0])
            dst_shape, dst_type = parse_shape_from_string(types[1])
            if src_shape != dst_shape or re.search(r'\d+', src_type)[0] != re.search(r'\d+', dst_type)[0]:
                raise NotImplementedError('TTIR bitcast with different shape or bit width')
            # Bit reinterpretation changes metadata/dependencies, not numeric values.
            tile_opcode = TileOpCode.NULL_OP
    elif opcode == 'tt.gather':
        if len(types) != 3 or len(operands) != 2:
            raise ValueError(f'Malformed TTIR gather: {line}')
        input_types, output_type = types[:2], types[2]
        tile_opcode = TileOpCode.GATHER
    else:
        if len(types) != 1:
            raise ValueError(f'Malformed TTIR elementwise operation: {line}')
        input_types, output_type = [types[0]] * len(operands), types[0]
        if opcode in {'arith.cmpi', 'arith.cmpf'}:
            predicate = operands_text.split(',', 1)[0].strip()
            if predicate not in _PREDICATES:
                raise NotImplementedError(f'TTIR comparison predicate {predicate}')
            tile_opcode = _PREDICATES[predicate]
            output_type = re.sub(r'(bf16|[if]\d+)>$', 'i1>', types[0])
        else:
            tile_opcode = _ELEMENTWISE[opcode]
    return TypedEvent(event_id, [_tensor(n, t) for n, t in zip(operands, input_types)],
                      [_tensor(result, output_type)], opcode, opcode,
                      tile_opcode=tile_opcode, attrs=attrs)


def parse_typed_region(lines, start, event_id):
    header = lines[start]
    if '"tt.reduce"' not in header:
        return None
    header, body, signature, consumed = _region_parts(lines, start)
    names = re.findall(r'%\w+', header)
    operations = re.findall(r'%\w+\s*=\s*([\w.]+)', body)
    reductions = {'arith.addi': TileOpCode.REDUCE_SUM, 'arith.addf': TileOpCode.REDUCE_SUM,
                  'arith.maxsi': TileOpCode.REDUCE_MAX, 'arith.maxui': TileOpCode.REDUCE_MAX,
                  'arith.maxnumf': TileOpCode.REDUCE_MAX, 'arith.maximumf': TileOpCode.REDUCE_MAX,
                  'arith.minsi': TileOpCode.REDUCE_MIN, 'arith.minui': TileOpCode.REDUCE_MIN,
                  'arith.minnumf': TileOpCode.REDUCE_MIN, 'arith.minimumf': TileOpCode.REDUCE_MIN}
    if len(names) != 2 or len(operations) != 1 or operations[0] not in reductions:
        raise NotImplementedError('TTIR ENG requires a single-input add/min/max reduction')
    types = re.findall(_TYPES, signature.split(' loc(')[0])
    axis_match = re.search(r'axis\s*=\s*(\d+)', header)
    if len(types) != 2 or axis_match is None:
        raise ValueError('Malformed tt.reduce signature/axis')
    opcode = reductions[operations[0]]
    event = TypedEvent(event_id, [_tensor(names[1], types[0])], [_tensor(names[0], types[1])],
                       opcode.value, 'tt.' + opcode.value, tile_opcode=opcode,
                       attrs={'axis': int(axis_match[1]), 'independent_reductions': True})
    return event, consumed


def extract_engineering_events(text, lines=None, start=None, end=None):
    if lines is None:
        lines = text.strip().split('\n')
        start, end = find_module_body_lines(text)
    # Legacy ENG writes all yielded tensors to a single result, e.g. %pair for %pair#0 and %pair#1.
    operation_parser = partial(parse_typed_operation, ssa_pattern=r'%\w+')
    return _extract_arith_operations_as_tensor_data(
        text, lines, start, end, operation_parser=operation_parser, region_parser=parse_typed_region)
