"""Build calibration contracts from MIR TileOps and validate the input module."""
from copy import deepcopy
import hashlib
import json
import math
import struct

from core.common.entity import DType, MemLoc, TileFormat
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.core import IfOp, MirOp, TaskOp
from core.frontend.ir.mir.op_defs import get_op_def


SUPPORTED = {'add','sub','mul','div','max','min','exp','rsqrt','sqrt','log','abs',
             'reduce_sum','reduce_max','reduce_min','add_scalar','mul_scalar',
             'sin','cos','floor','tanh','sigmoid','compare','select','cast','clamp',
             'sub_scalar','div_scalar'}
DTYPE_BYTES = {'float32':4, 'float16':2, 'bfloat16':2, 'int32':4, 'bool':1}
CAST_PAIRS = {('float32','float16'), ('float32','bfloat16'), ('float32','int32'),
              ('float16','float32'), ('bfloat16','float32'), ('int32','float32')}
COMBINERS = {'reduce_sum': 'arith.addf', 'reduce_max': 'arith.maxnumf', 'reduce_min': 'arith.minnumf'}

OPCODES = {
    TileOpCode.RANGE:'range', TileOpCode.BROADCAST:'broadcast',
    TileOpCode.VEC_DUP:'fill', TileOpCode.BITWISE_AND:'bitwise_and',
    TileOpCode.BITWISE_OR:'bitwise_or', TileOpCode.BITWISE_NOT:'bitwise_not',
    TileOpCode.FLOOR_DIVIDE:'integer_divide', TileOpCode.REMAINDER:'remainder',
    TileOpCode.CUMSUM:'cumsum', TileOpCode.STRIDED_SLICE:'strided_slice',
    TileOpCode.GEMM:'gemm', TileOpCode.TRANSPOSE:'transpose',
    TileOpCode.CLAMP: 'clamp',
    TileOpCode.SUBS: 'sub_scalar', TileOpCode.DIVS: 'div_scalar',
    TileOpCode.RSUBS: 'sub_scalar',
    TileOpCode.ADD: 'add', TileOpCode.SUB: 'sub', TileOpCode.MUL: 'mul',
    TileOpCode.DIV: 'div', TileOpCode.MAX: 'max', TileOpCode.MIN: 'min',
    TileOpCode.EXP: 'exp', TileOpCode.RSQRT: 'rsqrt', TileOpCode.SQRT: 'sqrt',
    TileOpCode.LOG: 'log', TileOpCode.ABS: 'abs', TileOpCode.ADDS: 'add_scalar',
    TileOpCode.MULS: 'mul_scalar', TileOpCode.REDUCE_SUM: 'reduce_sum',
    TileOpCode.REDUCE_MAX: 'reduce_max', TileOpCode.REDUCE_MIN: 'reduce_min',
    TileOpCode.SIN:'sin', TileOpCode.COS:'cos', TileOpCode.FLOOR:'floor',
    TileOpCode.TANH:'tanh', TileOpCode.SIGMOID:'sigmoid',
    TileOpCode.CAST:'cast', TileOpCode.SELECT:'select',
    TileOpCode.EQUAL:'compare', TileOpCode.NOT_EQUAL:'compare',
    TileOpCode.LESS:'compare', TileOpCode.LESS_EQUAL:'compare',
    TileOpCode.GREATER:'compare', TileOpCode.GREATER_EQUAL:'compare',
}
PREDICATES = {TileOpCode.EQUAL:'oeq', TileOpCode.NOT_EQUAL:'une', TileOpCode.LESS:'olt',
              TileOpCode.LESS_EQUAL:'ole', TileOpCode.GREATER:'ogt', TileOpCode.GREATER_EQUAL:'oge'}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def fp32(value):
    return struct.unpack('!f', struct.pack('!f', value))[0]


def _operand(spec):
    if spec.get('dtype') not in DTYPE_BYTES or spec.get('layout') != 'ND' or spec.get('shape') is None:
        raise ValueError('Measured packets require a supported dtype and static contiguous layout')
    if spec.get('unresolved') or 'constant' in spec:
        raise ValueError('Unresolved/tensor constant operand')
    shape = spec['shape']
    block = spec.get('block_shape', shape)
    if block is None or any(type(d) is not int or d < 1 for d in [*shape, *block]):
        raise ValueError('Static nonempty tensor dimensions are required')
    if sum(d != 1 for d in shape) > 1:
        raise ValueError('Multiple rows are not calibrated')
    count = math.prod(shape)
    physical = math.prod(block)
    # Legacy packets use the smallest power-of-two BLOCK that covers the row.
    if physical != 1 << (count - 1).bit_length():
        raise ValueError('Uncalibrated BLOCK')
    mask = spec.get('mask') or {}
    if mask.get('kind') not in (None, 'prefix'):
        raise ValueError('Unknown mask')
    if mask.get('kind') == 'prefix' and (mask.get('elements') != count or mask.get('block') != physical):
        raise ValueError('Prefix mask does not match the logical region and BLOCK')
    result = dict(elements=count, block=physical, dtype=spec['dtype'], storage='UB')
    if spec['dtype'] == 'bool':
        result['storage_dtype'] = 'int8'
    return result


def _legacy_packet(input_specs, node):
    if node['op'] not in SUPPORTED: raise ValueError('Unsupported operation: '+node['op'])
    inputs=[_operand(input_specs[name]) for name in node['inputs']]
    output=_operand(node['output'])
    attrs=deepcopy(node.get('attrs',{}))
    op=node['op'];out=output['elements'];output_dtype=output['dtype']
    expected_arity=3 if op=='select' else 2 if op in {'add','sub','mul','div','max','min','compare'} else 1
    if len(inputs)!=expected_arity:raise ValueError('Invalid TileOp operand count')
    if op.startswith('reduce_'):
        if out!=1:raise ValueError('Single-row reduction requires one output element')
    elif expected_arity==1 and inputs[0]['elements']!=out:
        raise ValueError('Unary TileOp must preserve element count')
    dtypes=[s['dtype'] for s in inputs]
    if op=='cast':
        if (dtypes[0],output_dtype) not in CAST_PAIRS:raise ValueError('Uncalibrated cast dtype pair')
    elif op=='compare':
        if dtypes!=['float32','float32'] or output_dtype!='bool':raise ValueError('Compare requires FP32 inputs and boolean output')
    elif op=='select':
        if dtypes!=['bool','float32','float32'] or output_dtype!='float32':raise ValueError('Select requires boolean condition and FP32 values')
    elif any(t!='float32' for t in dtypes+[output_dtype]):
        raise ValueError('Arithmetic packets currently require FP32')
    if op.startswith('reduce_'):
        if attrs.get('unproven_padding') or attrs.get('combiner') != COMBINERS[op]:
            raise ValueError('Reduction padding/combiner not supported')
        if attrs.get('axis')!=0:raise ValueError('Only rank-one reduction axis 0 is supported')
        attrs={'axis':0,'neutral':0.0 if op=='reduce_sum' else '-inf' if op=='reduce_max' else '+inf'}
    elif op in ['add_scalar','mul_scalar']:
        if set(attrs)!={'value'} or not math.isfinite(attrs['value']):raise ValueError('Scalar parameter required')
        attrs={'value':fp32(attrs['value'])}
    elif op in ('sub_scalar', 'div_scalar'):
        if (set(attrs) != {'value', 'side'} or attrs['side'] not in ('left', 'right')
                or type(attrs['value']) not in (int, float) or not math.isfinite(attrs['value'])):
            raise ValueError('Scalar arithmetic requires a finite value and operand side')
        attrs = dict(value=fp32(attrs['value']), side=attrs['side'])
    elif op=='compare':
        if set(attrs)!={'predicate'} or attrs['predicate'] not in ('oeq','une','olt','ole','ogt','oge'):
            raise ValueError('Uncalibrated comparison predicate')
    elif op=='cast':
        rounding='rtz' if output_dtype=='int32' else 'rtne'
        if attrs!={'rounding':rounding}:raise ValueError('Uncalibrated cast rounding')
    elif op=='clamp':
        if set(attrs)!={'lower','upper','propagate_nan'} or attrs['propagate_nan'] not in ('none','all'):
            raise ValueError('Clamp requires bounds and an explicit NaN policy')
        if any(type(attrs[k]) not in (int,float) or not math.isfinite(attrs[k]) for k in ('lower','upper')):
            raise ValueError('Clamp requires finite numeric bounds')
        if attrs['lower'] > attrs['upper']:
            raise ValueError('Clamp lower bound exceeds upper bound')
        try:
            attrs = dict(lower=fp32(attrs['lower']), upper=fp32(attrs['upper']), propagate_nan=attrs['propagate_nan'])
        except (OverflowError, struct.error) as exc:
            raise ValueError('Clamp bounds must be representable as FP32') from exc
    elif attrs:raise ValueError('Uncalibrated arithmetic flags/attributes')
    for trans in node.get('transforms',[]):
        for t in trans['transforms']:
            if t['operation'] not in ['tt.splat','tt.broadcast','tt.expand_dims','neutral_padding_select']:
                raise ValueError('Uncalibrated tensor transform')
            if t['operation']=='neutral_padding_select' and not op.startswith('reduce_'):
                raise ValueError('Padding select must belong to reduction')
    if not op.startswith('reduce_') and any(x['elements'] not in [1,out] for x in inputs):
        raise ValueError('Unsupported broadcast shape')
    aliases=[];seen={}
    for name in node['inputs']:
        if name not in seen:seen[name]=len(seen)
        aliases.append(seen[name])
    spec=dict(op=op,inputs=inputs,input_aliases=aliases,output=output,
              attrs=attrs,boundary='retained_vf',auxiliary_policy='compiler-required-prefix-padding-copies',backend='triton_simd')
    spec['key']=digest(spec)
    return spec


def packet(inputs, node):
    """Keep existing calibration keys; extended source contracts never alias them.

    v3 describes a concrete compiler tile and all retained semantic attributes.
    It does not assert that a collector template or measured profile exists.
    """
    try:
        return _legacy_packet(inputs, node)
    except ValueError:
        if not node.get('signature'):
            raise
    supported = SUPPORTED | {'fill','range','broadcast','bitwise_and','bitwise_or','bitwise_not',
        'integer_divide','remainder','cumsum','strided_slice','gemm','transpose'}
    if node['op'] not in supported:
        raise ValueError('Unsupported exact TileOp contract: '+node['op'])
    def operand(spec):
        if spec.get('layout')!='ND' or spec.get('dtype') not in {
            'float32','float16','bfloat16','int8','int16','int32','int64','bool','float8_e4m3fn','float8_e5m2'}:
            raise ValueError('Exact packet requires a represented contiguous resident dtype')
        shape,block=spec['shape'],spec['block_shape']
        if any(type(n) is not int or n<1 for n in shape+block):
            raise ValueError('Exact packet requires static nonempty dimensions')
        return dict(shape=shape,block_shape=block,dtype=spec['dtype'],storage=spec.get('storage','UB'),mask=spec.get('mask'))
    seen={}
    result=dict(version=3,op=node['op'],inputs=[operand(inputs[n]) for n in node['inputs']],
        input_aliases=[seen.setdefault(n,len(seen)) for n in node['inputs']],output=operand(node['output']),
        attrs=deepcopy(node.get('attrs',{})),signature=deepcopy(node['signature']),
        transforms=deepcopy(node.get('transforms',[])),boundary='retained_vf',
        auxiliary_policy='explicit-mir-events',backend='triton_cube' if node['op']=='gemm' else 'triton_simd')
    result['key']=digest(result)
    return result


def _tensor_spec(operand, block_shape=None, *, cube=False):
    """Undo the adaptor's scalar/rank-one to rank-two storage normalization."""
    if operand.buffer_type not in ((MemLoc.L1, MemLoc.L0C) if cube else (MemLoc.UB,)):
        raise ValueError('Invalid memory placement for calibrated Triton compute')
    if operand.tile_format is not TileFormat.ND:
        raise ValueError('Calibrated Triton compute requires ND layout')
    shape = list(operand.shape)
    if any(type(d) is not int or d < 1 for d in shape):
        raise ValueError('Static nonempty tensor dimensions are required')
    if block_shape is None:
        # Direct DSL callers retain the documented default compiler BLOCK.
        logical = [math.prod(shape)]
        block = [1 << (logical[0]-1).bit_length()]
    else:
        block = list(block_shape)
        if any(type(d) is not int or d < 1 for d in block):
            raise ValueError('Invalid compiler BLOCK')
        if len(block) <= 1:
            if len(shape) > 2 or (len(shape) == 2 and shape[0] != 1):
                raise ValueError('Compiler rank does not match MIR shape')
            logical = [math.prod(shape)] if block else []
            if not block and math.prod(shape) != 1:
                raise ValueError('Scalar BLOCK requires one element')
        else:
            if len(block) != len(shape):
                raise ValueError('Compiler rank does not match MIR shape')
            logical = shape
        if any(b < n for b, n in zip(block, logical)):
            raise ValueError('Compiler BLOCK is smaller than the valid region')
    dtype = operand.data_type_str
    dtype = dtype if isinstance(dtype, DType) else DType.from_str(dtype)
    names = {DType.FP32: 'float32', DType.FP16: 'float16', DType.BF16: 'bfloat16',
             DType.INT32: 'int32', DType.INT16: 'int16', DType.INT8: 'int8', DType.BOOL: 'bool'}
    spec = dict(shape=logical, dtype=names.get(dtype, dtype.name.lower()), layout='ND', block_shape=block)
    if cube:
        spec['storage'] = operand.buffer_type.value
    if math.prod(logical) < math.prod(block):
        spec['mask'] = dict(elements=math.prod(logical), block=math.prod(block), kind='prefix')
    return spec


def _legacy_operation_attrs(kind, attrs, input_spec, output_spec=None, *, opcode=None):
    result = {}
    if kind == 'clamp':
        result = {key: attrs.get(key) for key in ('lower', 'upper', 'propagate_nan')}
    elif kind in ('add_scalar', 'mul_scalar', 'sub_scalar', 'div_scalar'):
        value = attrs.get('scalar')
        if value is None:
            raise ValueError('Triton scalar TileOp requires a bound scalar value')
        result['value'] = value
        if kind in ('sub_scalar', 'div_scalar'):
            result['side'] = attrs.get('scalar_side', 'left' if opcode is TileOpCode.RSUBS else 'right')
    elif kind in COMBINERS:
        axis = attrs.get('axis')
        if axis is None:
            raise ValueError('Reduction requires the MIR axis')
        if len(input_spec['shape']) == 1:
            if axis != 1:
                raise ValueError('Rank-one TTIR reduction requires MIR storage axis 1')
            axis = 0
        result.update(axis=axis, keepdims=attrs.get('keepdim', False),
                      combiner=attrs.get('reduction_combiner') or COMBINERS[kind])
        if attrs.get('reduction_padding_valid') is False:
            result['unproven_padding'] = True
    if kind=='compare':
        flags=attrs.get('arithmetic_flags') or ''
        if not flags.startswith('predicate='):raise ValueError('Comparison requires an explicit predicate')
        result['predicate']=flags.removeprefix('predicate=')
        if opcode is not None and PREDICATES.get(opcode)!=result['predicate']:
            raise ValueError('Comparison predicate conflicts with TileOp opcode')
    elif kind=='cast':
        if attrs.get('cast_kind','numeric')!='numeric':raise ValueError('Uncalibrated cast kind')
        if output_spec is None:raise ValueError('Cast requires its actual destination dtype')
        default='rtz' if output_spec['dtype']=='int32' else 'rtne'
        result['rounding']=attrs.get('round_mode','operation_default')
        if result['rounding']=='operation_default':result['rounding']=default
    if attrs.get('arithmetic_flags') and kind!='compare':
        raise ValueError('Uncalibrated arithmetic flags/attributes')
    return result


def operation_attrs(kind, attrs, input_spec, output_spec=None, *, opcode=None):
    if kind in ('fill','integer_divide','remainder'):
        value=attrs.get('scalar')
        if isinstance(value,float) and not math.isfinite(value):
            value='nan' if math.isnan(value) else '+inf' if value>0 else '-inf'
        return dict(value=value)
    try:
        return _legacy_operation_attrs(kind,attrs,input_spec,output_spec,opcode=opcode)
    except ValueError:
        if not attrs.get('ttir_signature'):
            raise
        semantic={'arithmetic_flags','cast_kind','round_mode','scalar','scalar_side','axis','keepdim',
                  'reduction_combiner','reduction_padding_valid','lower','upper','propagate_nan'}
        return {k:v for k,v in attrs.items() if v is not None and k in semantic}


def packet_for_tileop(tile_op):
    op = OPCODES[tile_op.opcode]
    if len(tile_op.o_operand) != 1:
        raise ValueError('Triton calibration requires one output')
    inputs, names, identities = {}, [], {}
    blocks = tile_op.attrs.get('input_block_shapes')
    if blocks is not None and len(blocks) != len(tile_op.i_operand):
        raise ValueError('Compiler input BLOCK count does not match MIR operands')
    for i, operand in enumerate(tile_op.i_operand):
        identity = (operand.raw_magic or operand.magic, tuple(operand.offset or ()), tuple(operand.shape))
        name = identities.setdefault(identity, 'input' + str(len(identities)))
        names.append(name)
        inputs[name] = _tensor_spec(operand, blocks[i] if blocks is not None else None, cube=op=='gemm')
    output = _tensor_spec(tile_op.o_operand[0], tile_op.attrs.get('output_block_shape'),cube=op=='gemm')
    source_dtypes=tile_op.attrs.get('ttir_operand_dtypes')
    if source_dtypes:
        for name,dtype in zip(names,source_dtypes):
            if dtype:inputs[name]['dtype']=dtype
        if source_dtypes[-1]:output['dtype']=source_dtypes[-1]
    if not names and op not in ('fill','range'):raise ValueError('Triton compute requires input operands')
    attrs = operation_attrs(op, tile_op.attrs, inputs[names[0]] if names else output, output, opcode=tile_op.opcode)
    node = dict(op=op, inputs=names, output=output, attrs=attrs)
    if tile_op.attrs.get('ttir_signature'):
        node['signature']=tile_op.attrs['ttir_signature']
    if tile_op.attrs.get('operand_transforms'):
        node['transforms'] = tile_op.attrs['operand_transforms']
    return packet(inputs, node)


def _operations(body, specialized):
    for op in body:
        if isinstance(op, TaskOp) and (not op.indices or specialized):
            yield from _operations(op.body, specialized)
        elif isinstance(op, IfOp) and specialized:
            yield from _operations(op.then_body, specialized)
            yield from _operations(op.else_body, specialized)
        elif isinstance(op, MirOp):
            yield op
        else:
            raise ValueError('Loops/spatial tasks require a calibrated execution model')


def _block_shape(value):
    attrs = value.attrs['region']['attrs']
    if 'block_shape' not in attrs:
        raise ValueError('TTIR value is missing its compiler BLOCK')
    return attrs['block_shape']


def validate_module(module):
    """Reject incomplete TTIR lowering before the scheduler prices its operations."""
    context = module.attrs.get('ttir_context', {})
    if context.get('frontend') != 'text':
        raise ValueError('Triton prediction requires TTIR semantic annotations')
    if context.get('diagnostics'):
        raise ValueError('Unsupported TTIR semantics: ' + str(context['diagnostics']))
    if len(module.funcs) != 1:
        raise ValueError('Full-kernel Triton prediction requires one entry')

    specialized = context.get('specialized', False)
    available = set()
    has_store = False
    for op in _operations(module.funcs[0].body, specialized):
        code = get_op_def(op.op).op_code
        if code is TileOpCode.COPY:
            if len(op.inputs) != 1 or len(op.outputs) != 1:
                raise ValueError('COPY requires one source and destination')
            src, dst = op.inputs[0], op.outputs[0]
            if src.attrs['shape'] != dst.attrs['shape'] or src.attrs['dtype'] != dst.attrs['dtype']:
                raise ValueError('COPY source/destination contract mismatch')
            direction = (src.attrs['mem_loc'], dst.attrs['mem_loc'])
            if direction[0] != MemLoc.GM and src.name not in available:
                raise ValueError(f'Full-kernel estimation cannot assume resident COPY source: {src.name}')
            if direction == (MemLoc.GM, MemLoc.UB):
                available.add(dst.name)
            elif direction == (MemLoc.UB, MemLoc.GM):
                has_store = True
            elif specialized and direction in ((MemLoc.UB, MemLoc.L1), (MemLoc.L0C, MemLoc.UB), (MemLoc.UB, MemLoc.UB)):
                available.add(dst.name)
            else:
                raise ValueError('Unsupported COPY direction: ' + str(direction))
            if op.attrs.get('valid_shape') not in (None, src.attrs['shape']):
                raise ValueError('COPY valid region must match the logical tensor')
            continue

        if code not in OPCODES or len(op.outputs) != 1:
            raise ValueError('Unsupported calibrated MIR operation: ' + op.op)
        if (op.attrs.get('input_block_shapes') != [_block_shape(v) for v in op.inputs]
                or op.attrs.get('output_block_shape') != _block_shape(op.outputs[0])):
            raise ValueError('Compiler BLOCK annotations do not match MIR values')
        missing = {v.name for v in op.inputs} - available
        if missing:
            raise ValueError(f'Full-kernel estimation cannot assume resident tensor arguments: {sorted(missing)}')
        available.add(op.outputs[0].name)

    if not has_store:
        raise ValueError('Full-kernel estimation requires explicit loads and stores')
