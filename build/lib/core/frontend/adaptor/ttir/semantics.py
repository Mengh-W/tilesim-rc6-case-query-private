"""Enrich parsed InstEvents with scalar, layout and dependency semantics.

This pass consumes source facts retained by the text adaptor. MIR construction,
memory placement and loop construction remain in TTIRToIrBuilder.
"""
import math
import re
import struct
from copy import deepcopy
from dataclasses import replace

from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.ttir.events import TensorData
from core.frontend.ir.mir.core import ForOp, IfOp, MirOp, SourceLoc, TaskOp
from .operations import TTIR_OPCODES
from .source_parser import UnsupportedTTIR


_HANDLERS = {}


def handles(*operations):
    """Register a semantic family without changing the traversal logic."""
    def register(method):
        for operation in operations:
            if operation in _HANDLERS:
                raise ValueError('Duplicate TTIR semantic rule: ' + operation)
            _HANDLERS[operation] = method
        return method
    return register


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return 'nan' if math.isnan(value) else '+inf' if value > 0 else '-inf'
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def address_region(expr):
    if expr.get('op') == 'argument':
        return expr['name'], 0, 0
    if expr.get('op') != 'addptr' or len(expr.get('args', [])) != 2:
        raise UnsupportedTTIR('Only a pointer argument plus constant offset/range is supported')
    name, offset, ranges = address_region(expr['args'][0])
    index = expr['args'][1]
    if index.get('op') == 'constant' and type(index.get('value')) is int:
        return name, offset + index['value'], ranges
    if index.get('op') == 'range' and index.get('start') == 0 and ranges == 0:
        return name, offset, 1
    raise UnsupportedTTIR('Unbound or noncontiguous memory address')


DTYPES = {'f32': 'float32', 'f16': 'float16', 'bf16': 'bfloat16', 'f64': 'float64',
          'f8E4M3FN': 'float8_e4m3fn', 'f8E5M2': 'float8_e5m2',
          'i1': 'bool', 'i8': 'int8', 'i16': 'int16', 'i32': 'int32', 'i64': 'int64', 'index': 'index'}
MIR_DTYPES = {'float32': DType.FP32, 'float16': DType.FP16, 'bfloat16': DType.BF16,
              'float8_e4m3fn': DType.FP8, 'float8_e5m2': DType.FP8,
              'int64': DType.INT64, 'index': DType.INT64, 'int32': DType.INT32,
              'int16': DType.INT16, 'int8': DType.INT8, 'bool': DType.BOOL}


def type_spec(typ):
    shape = []
    elem = typ
    if typ.startswith('tensor<'):
        match = re.match(r'tensor<((?:\d+x)*)(.*)>$', typ)
        if not match:
            return dict(shape=None, dtype=typ, layout='unknown', block_shape=None)
        shape = [int(x) for x in match[1].split('x') if x]
        elem = match[2].split(',')[0]
    return dict(shape=shape, dtype=DTYPES.get(elem, elem), layout='ND', block_shape=shape.copy())


def region_ops(op):
    return [x for region in op['regions'] for block in region for x in block['operations']]


def tile_shape(shape):
    """Represent scalar and vector TTIR values as single-row MIR tiles."""
    return [1, math.prod(shape)] if len(shape) <= 1 else list(shape)


def contiguous_address(address):
    """Prove a unit-stride lane range plus a uniform row displacement.

    A program-id-dependent base changes the GM tile location, not its resident
    UB layout. Strided/gather/rank-two access remains unknown.
    """
    def offset(expr):
        kind = expr.get('op')
        if kind == 'constant':
            return 0 if isinstance(expr.get('value'), (int, float)) else None
        if kind in ['argument', 'tt.get_program_id', 'tt.get_num_programs']:
            return 0
        if kind == 'range':
            return 1 if expr.get('start') == 0 else None
        parts = [offset(x) for x in expr.get('args', [])]
        if not parts or None in parts:
            return None
        if kind == 'add':
            return sum(parts) if sum(parts) <= 1 else None
        if kind in ['sub', 'mul', 'div', 'min', 'max'] and not any(parts):
            return 0
        return None

    if address.get('op') != 'addptr':
        return False
    base, displacement = address['args']
    if base.get('op') == 'argument':
        return offset(displacement) == 1
    # Strip uniform scalar pointer increments before the lane range.
    if base.get('op') == 'addptr' and offset(displacement) == 1:
        while base.get('op') == 'addptr':
            base, delta = base['args']
            if offset(delta) != 0:
                return False
        return base.get('op') == 'argument'
    return False


class EventSemantics:
    def __init__(self, events, metadata, bindings=None):
        self.events, self.metadata = events, metadata
        self.trace = []
        self.refs, self.diagnostics = {}, []
        self.input_count = self.compute_count = 0
        self.stores = []
        self.value_properties, self.regions = {}, {}
        self.env, self.loads = {}, {}
        self.bindings = dict(bindings or {})
        self.program_bindings = {}
        for name in list(self.bindings):
            match=re.fullmatch(r'(program_id|num_programs)\.([xyz])',name)
            if not match:continue
            value=self.bindings.pop(name)
            if type(value)!=int or value<(1 if match[1]=='num_programs' else 0):
                raise ValueError('Invalid program coordinate binding: '+name)
            self.program_bindings[name]=value
        for axis in 'xyz':
            pid=self.program_bindings.get('program_id.'+axis)
            count=self.program_bindings.get('num_programs.'+axis)
            if pid is not None and count is not None and pid>=count:
                raise ValueError('Program id must be smaller than num_programs on axis '+axis)
        self.context = dict(frontend='text', entry=metadata['entry'], target=metadata.get('target'))
        self.users = {}
        def record(op):
            for operand in op['operands']:
                self.users.setdefault(operand['id'], []).append(op)
            for child in region_ops(op):
                record(child)
        for event in events:
            if event.attrs.get("ttir"):
                record(event.attrs["ttir"])

    def diagnostic(self, code, op, message):
        self.diagnostics.append(dict(code=code, operation=op['name'], location=op['location'], message=message))

    def val(self, v):
        if v['id'] not in self.env:
            self.env[v['id']] = dict(kind='unresolved', spec=type_spec(v['type']), argument=v['id'])
        return self.env[v['id']]

    def set_result(self, op, value):
        for r in op['results']:
            self.env[r['id']] = deepcopy(value)

    def ref(self, value):
        if 'ref' not in value:
            value['ref'] = f'input{self.input_count}'
            self.input_count += 1
        return value['ref']

    def local(self, name, spec):
        if name not in self.refs:
            shape = spec.get('shape')
            if shape is None or any(type(d) is not int or d < 1 for d in shape):
                raise UnsupportedTTIR('Dynamic/empty tensor shape requires an execution model')
            dtype = MIR_DTYPES.get(spec['dtype'])
            if dtype is None:
                raise UnsupportedTTIR('Unsupported tensor dtype: ' + spec['dtype'])
            mask = spec.get('mask')
            self.refs[name] = TensorData(name, tile_shape(shape), dtype.name, 'UB', 'unknown')
            self.value_properties[name] = dict(block_shape=list(spec['block_shape']),source_dtype=spec['dtype'])
            if mask and mask.get('kind') == 'prefix':
                self.value_properties[name]['prefix_mask'] = True
        return self.refs[name]

    def node(self, op, code, args, attrs=None, spec=None, padding=None):
        spec = deepcopy(spec or type_spec(op['results'][0]['type']))
        names = [self.ref(a) for a in args]
        name = f'op{self.compute_count}'
        self.compute_count += 1
        attributes = {}
        if op['attributes'].get('arithmetic_flags'):
            attributes['arithmetic_flags'] = op['attributes']['arithmetic_flags']
        transforms = [dict(operand=i, transforms=deepcopy(a['transforms']))
                      for i, a in enumerate(args) if a.get('transforms')]
        if transforms:
            attributes['operand_transforms'] = transforms
        attributes.update(attrs or {})
        for a in args:
            if a['kind'] in ('unresolved', 'constant'):
                self.diagnostic('unresolved_operand', op, 'Unbound scalar/tensor constant cannot be a resident operand')
        if code is None:
            self.diagnostic('unsupported_operation', op, 'No TileSim opcode for ' + op['name'])
            code = TileOpCode.NULL_OP
        output = self.local(name, spec)
        if padding is not None:
            self.value_properties[name]['padding_value'] = json_safe(padding)
        self.event.input_tensors = [self.local(n, a['spec']) for n, a in zip(names, args)]
        self.event.output_tensors = [output]
        self.event.attrs.update(emit=True, op_code=code, attributes=attributes)
        self.set_result(op, dict(kind='tensor', ref=name, spec=spec, padding=padding))

    def memory(self, op, value, address, mask, shape):
        try:
            base, offset, _ = address_region(address)
        except UnsupportedTTIR:
            self.diagnostic('unknown_memory_address', op, 'Memory address requires indexed-access analysis')
            while address.get('op') == 'addptr':
                address = address['args'][0]
            base, offset = address.get('name', 'unknown'), 0
        width = MIR_DTYPES[value['spec']['dtype']].size
        byte_offset = offset * width
        end = byte_offset + math.prod(shape) * width
        # A static launch cannot forward an overlapping write to a subsequent load.
        if op['name'] == 'tt.store':
            self.stores.append((base, byte_offset, end))
        elif any(base == allocation and start < end and byte_offset < stop
                 for allocation, start, stop in self.stores):
            self.diagnostic('interleaved_memory_effect', op,
                            'Load overlaps a preceding store; value forwarding is required')
        self.emit_memory(op, value, base, byte_offset, mask, shape)

    def emit_memory(self, op, value, base, byte_offset, mask, shape):
        load = op['name'] == 'tt.load'
        spec, name = value['spec'], self.ref(value)
        local = self.local(name, spec)
        projected = self.event.output_tensors if load else self.event.input_tensors
        placement = projected[0].mem_loc if projected else 'UB'
        local = replace(local, mem_loc=placement, shape=tile_shape(shape))
        count = math.prod(shape)
        exact_mask = mask and mask.get('kind') == 'prefix' and mask['elements'] == count
        if mask and not exact_mask:
            self.diagnostics.append(dict(code='unknown_memory_mask', location=op['location'],
                                         message='Memory mask is not a known valid prefix'))
        if byte_offset < 0:
            raise UnsupportedTTIR('Negative GM offset is unsupported')
        self.regions.setdefault((name, placement), dict(name=name))
        if load and value.get('padding') is not None:
            self.value_properties[name]['padding_value'] = json_safe(value['padding'])
        attrs = {'valid_shape': list(local.shape)} if exact_mask else {}
        self.emit_gm_transfer(self.event, local, base, byte_offset, load=load, attrs=attrs)

    @staticmethod
    def emit_gm_transfer(event, local, allocation, byte_offset, *, load, attrs):
        gm = replace(local, mem_loc='GM', address=allocation)
        width = DType.from_str(local.d_type).size
        event.input_tensors, event.output_tensors = ([gm], [local]) if load else ([local], [gm])
        event.attrs.update(emit=True, attributes=attrs, physical_address={
            'gm_allocation': allocation,
            'gm_byte_offset': byte_offset,
            'byte_strides': [width * math.prod(local.shape[i + 1:]) for i in range(len(local.shape))],
        })

    def mask(self, value):
        if value is None:
            return None
        if value['kind'] == 'constant' and value.get('value') is True:
            return None
        if value.get('expr', {}).get('op') == 'compare':
            e = value['expr']
            a, b = e['args']
            if e['predicate'] in ['slt', 'ult'] and a.get('op') == 'range' and a['start'] == 0 and b.get('op') == 'constant':
                h = b['value']
                if isinstance(h, int) and 0 < h <= a['end']:
                    return dict(elements=h, block=a['end'], kind='prefix')
        return dict(kind='unknown', expression=value.get('expr'))

    def expr(self, v):
        if v['kind'] == 'constant':
            return dict(op='constant', value=v['value'])
        return v.get('expr', dict(op='unknown'))

    def scalar_expression(self, value):
        """Convert uniform integer expressions to the evaluator's symbol language."""
        expr = self.expr(value)
        def convert(e):
            if e['op'] == 'constant' and type(e['value']) is int:
                return e['value']
            if e['op'] in ('argument', 'induction'):
                return 'ttir_' + e['name'].lstrip('%')
            if e['op'] in ('tt.get_program_id', 'tt.get_num_programs'):
                return 'ttir_' + e['op'].removeprefix('tt.get_') + '_' + 'xyz'[e['axis']]
            symbols = {'add': '+', 'sub': '-', 'mul': '*', 'div': '//'}
            if e['op'] in symbols:
                a, b = [convert(x) for x in e['args']]
                return f'({a} {symbols[e["op"]]} {b})'
            if TTIR_OPCODES.get(e['op']) == TileOpCode.CAST and len(e['args']) == 1:
                return convert(e['args'][0])
            raise UnsupportedTTIR('Loop bound requires a bound uniform scalar')
        return convert(expr)

    def control(self, control):
        if control['kind'] in ('return', 'label'):
            return
        if control['kind'] == 'jump':
            self.diagnostics.append(dict(code='unsupported_control_flow', location=control['location'],
                message='CFG execution requires concrete launch/input specialization'))
            return
        if control['kind'] == 'branch':
            self.diagnostics.append(dict(code='unsupported_control_flow', location=control['location'],
                message='Conditional execution requires control-flow scheduling'))
            return
        if control['kind'] == 'exit':
            loop = control['loop']
            for result, yielded in zip(loop['results'], loop.get('yielded', [])):
                self.env[result['id']] = deepcopy(self.val(yielded))
            return
        args = [self.val(value) for value in control['operands']]
        induction = control['induction']
        bounds = []
        unresolved_bounds = []
        for position, (operand, value) in enumerate(zip(control['operands'][:3], args[:3])):
            try:
                bounds.append(self.scalar_expression(value))
            except UnsupportedTTIR:
                # The loop analyzer can still derive this bound from its SSA definition.
                unresolved_bounds.append(position)
                bounds.append('ttir_' + operand['spelling'].lstrip('%'))
        control['unresolved_bounds'] = unresolved_bounds
        if bounds[2] == 0:
            raise ValueError('Loop step cannot be zero')
        single = all(type(b) is int for b in bounds) and len(range(*bounds)) == 1
        control['bounds'], control['single_iteration'] = bounds, single
        self.env[induction['id']] = (dict(kind='constant', value=bounds[0], spec=type_spec(induction['type']))
            if single else dict(kind='index', expr=dict(op='induction', name=induction['spelling']), spec=type_spec(induction['type'])))
        for arg, value in zip(control['carried'], args[3:]):
            self.env[arg['id']] = deepcopy(value)
        if control['carried'] and not single:
            self.diagnostics.append(dict(code='loop_carried_value', location=control['location'],
                message='Loop-carried values require feedback scheduling'))

    def process(self, op):
        """Validate the supported signature and apply its semantic rule."""
        name, operands, results = op['name'], op['operands'], op['results']
        handler = _HANDLERS.get(name)
        binary = handler is EventSemantics.read_binary
        unary = handler is EventSemantics.read_unary
        arity = 2 if binary or name in ('arith.cmpi', 'arith.cmpf', 'tt.addptr') else (
            1 if unary or handler is EventSemantics.read_cast or name in ('tt.splat', 'tt.broadcast', 'tt.reshape', 'tt.expand_dims') else (
                3 if name == 'arith.select' else None))
        if arity is not None and (len(operands) != arity or len(results) != 1):
            raise ValueError(f'Invalid operand/result count for {name}')
        if binary or unary:
            if any(v['type'] != results[0]['type'] for v in operands):
                raise ValueError(f'Operand/result type mismatch for {name}')
        if name == 'arith.select':
            if any(v['type'] != results[0]['type'] for v in operands[1:]):
                raise ValueError('Select branches must have the result type')
            condition, output = type_spec(operands[0]['type']), type_spec(results[0]['type'])
            if condition['dtype'] != 'bool' or condition['shape'] not in ([], output['shape']):
                raise ValueError('Select condition must be scalar or a matching boolean tensor')
        args = [self.val(value) for value in operands]
        if handler is None:
            self.unknown(op, args, 'No semantic mapping registered')
        else:
            handler(self, op, args)

    @handles('tt.return', 'func.return')
    def read_returns(self, op, args):
        for value in args:
            self.ref(value)

    @handles('arith.constant')
    def read_constant(self, op, args):
        self.set_result(op, dict(kind='constant', value=op['attributes']['constant'], spec=type_spec(op['results'][0]['type'])))

    @handles('tt.make_range', 'tt.get_program_id', 'tt.get_num_programs')
    def read_index(self, op, args):
        name = op['name']
        expr = dict(op='range', start=op['attributes']['start'], end=op['attributes']['end']) if name == 'tt.make_range' else dict(op=name, axis=op['attributes']['axis'])
        if name!='tt.make_range':
            binding=name.removeprefix('tt.get_')+'.'+'xyz'[expr['axis']]
            if binding in self.program_bindings:
                self.set_result(op,dict(kind='constant',value=self.program_bindings[binding],spec=type_spec(op['results'][0]['type'])))
                return
        self.set_result(op, dict(kind='index', expr=expr, spec=type_spec(op['results'][0]['type'])))

    @handles('tt.splat', 'tt.broadcast', 'tt.expand_dims', 'tt.reshape')
    def read_transform(self, op, args):
        a = deepcopy(args[0])
        if a['kind'] in ['tensor', 'unresolved']:
            a.setdefault('transforms', []).append(dict(operation=op['name'], shape=type_spec(op['results'][0]['type'])['shape']))
        # Logical shape remains that of the source. The consumer records the
        # physical broadcast/reshape separately and validates template support.
        self.set_result(op, a)

    @handles('tt.addptr')
    def read_pointer(self, op, args):
        self.set_result(op, dict(kind='pointer', spec=type_spec(op['results'][0]['type']),
                                 expr=dict(op='addptr', args=[self.expr(a) for a in args])))

    @handles('arith.cmpi', 'arith.cmpf')
    def read_compare(self, op, args):
        name = op['name']
        pred = op['attributes']['predicate']
        if pred.isdigit():
            predicates = ('eq ne slt sle sgt sge ult ule ugt uge' if name == 'arith.cmpi' else
                          'false oeq ogt oge olt ole one ord ueq ugt uge ult ule une uno true').split()
            if int(pred) >= len(predicates):
                raise ValueError('Unknown comparison predicate')
            pred = predicates[int(pred)]
        if all(a['kind'] in ['index', 'constant'] for a in args):
            self.set_result(op, dict(kind='index', expr=dict(op='compare', predicate=pred, args=[self.expr(a) for a in args]), spec=type_spec(op['results'][0]['type'])))
        else:
            code = {'eq': TileOpCode.EQUAL, 'ne': TileOpCode.NOT_EQUAL,
                    'lt': TileOpCode.LESS, 'le': TileOpCode.LESS_EQUAL,
                    'gt': TileOpCode.GREATER, 'ge': TileOpCode.GREATER_EQUAL}.get(pred[-2:])
            self.node(op, code, args, dict(arithmetic_flags='predicate=' + pred), self.output_spec(op, args))

    @handles('tt.load')
    def read_load(self, op, args):
        spec = type_spec(op['results'][0]['type'])
        mask = self.mask(args[1] if len(args) > 1 else None)
        if mask and len(args) > 2 and args[2]['kind'] != 'constant':
            full_prefix = mask['kind'] == 'prefix' and mask['elements'] == mask['block']
            if not full_prefix:
                raise UnsupportedTTIR(f"Masked tt.load with runtime other requires a concrete launch at {op['location']}")
        if mask and mask['kind'] == 'prefix' and len(spec['shape']) == 1:
            spec['shape'] = [mask['elements']]
        if mask:
            spec['mask'] = mask
        address = self.expr(args[0])
        contiguous = contiguous_address(address)
        if not contiguous:
            spec['layout'] = 'unknown'
            self.diagnostic('unknown_layout', op, 'Memory layout is not proven contiguous')
        padding = args[2].get('value') if len(args) > 2 and args[2]['kind'] == 'constant' else None
        # Same address/mask/load contract preserves aliasing across loads.
        key = repr((address, mask, spec, padding, op['attributes']))
        if key not in self.loads:
            self.loads[key] = dict(kind='tensor', spec=spec, padding=padding)
            self.ref(self.loads[key])
        self.set_result(op, self.loads[key])
        self.memory(op, self.loads[key], address, mask, spec['shape'])
        if op['attributes'].get('volatile'):
            self.diagnostic('unsupported_memory_effect', op, 'Volatile load cannot be treated as a resident input')

    @handles('tt.store')
    def read_store(self, op, args):
        value = args[1]
        if value['kind'] == 'constant':
            value = self.materialize_store_constant(op, value)
        # A padded load can supply a full block even when it read only a prefix.
        shape = type_spec(op['operands'][1]['type'])['shape']
        mask = self.mask(args[2] if len(args) > 2 else None)
        if mask and mask['kind'] == 'prefix' and len(shape) == 1:
            shape = [mask['elements']]
        self.memory(op, value, self.expr(args[0]), mask, shape)

    def materialize_store_constant(self, op, value):
        store = self.event
        self.event = deepcopy(store)
        self.event.raw_inst_name = 'arith.constant'
        typ = op['operands'][1]['type']
        result = dict(id='store_fill', type=typ)
        # Preserve the store-fill calibration signature emitted by concrete launches.
        signature = dict(operation=op['name'], inputs=[], outputs=[typ], attributes=json_safe(op['attributes']))
        self.node(dict(op, results=[result], operands=[]), TileOpCode.VEC_DUP, [],
                  dict(scalar=value['value'], ttir_signature=signature), type_spec(typ))
        self.trace.append(self.event)
        self.event = store
        return deepcopy(self.env[result['id']])

    @handles('arith.minsi', 'arith.maxsi')
    def read_integer_extremum(self, op, args):
        name = op['name']
        if not all(a['kind'] == 'constant' and type(a.get('value')) == int for a in args):
            self.unknown(op, args, 'Integer extrema require uniform bound operands')
            return
        value=(min if name=='arith.minsi' else max)(a['value'] for a in args)
        self.set_result(op,dict(kind='constant',value=value,spec=type_spec(op['results'][0]['type'])))

    @handles('arith.addf', 'arith.subf', 'arith.mulf', 'arith.divf',
             'arith.addi', 'arith.subi', 'arith.muli', 'arith.maxnumf', 'arith.minnumf')
    def read_binary(self, op, args):
        name = op['name']
        # Fold only literal integer identities, never observations of input data.
        # Preserve floating signed-zero/NaN semantics and unknown overflow flags.
        if name in ('arith.addi', 'arith.subi', 'arith.muli') and not op['attributes']:
            neutral = 1 if name == 'arith.muli' else 0
            for i in (0, 1):
                a = args[i]
                if a['kind'] != 'constant' or type(a.get('value')) is not int:
                    continue
                if a['value'] == neutral and (i == 1 or name != 'arith.subi'):
                    self.set_result(op, args[1-i])
                    return
                if name == 'arith.muli' and a['value'] == 0:
                    self.set_result(op, dict(kind='constant', value=0,
                        spec=type_spec(op['results'][0]['type'])))
                    return
        code = TTIR_OPCODES[name]
        kind = code.name.lower()
        integers = name in ('arith.addi', 'arith.subi', 'arith.muli') and all(
            a['kind'] == 'constant' and type(a.get('value')) is int for a in args)
        scalars = all(a['kind'] == 'constant' and a['spec']['shape'] == [] and
                      isinstance(a.get('value'), float) for a in args)
        if integers or scalars:
            value = self.padding(kind, args)
            if value is not None:
                spec = type_spec(op['results'][0]['type'])
                width = re.search(r'i(\d+)(?:>|$)', op['results'][0]['type']) if integers else None
                if width:
                    bits = int(width[1])
                    value = (value + (1 << (bits-1))) % (1 << bits) - (1 << (bits-1))
                elif spec['dtype'] == 'float32':
                    value = struct.unpack('!f', struct.pack('!f', value))[0]
                self.set_result(op, dict(kind='constant', value=value, spec=spec))
                return
        if all(a['kind'] in ['index', 'constant'] for a in args) and any(a['kind'] == 'index' for a in args):
            exprs = [self.expr(a) for a in args]
            expr = dict(op=kind, args=exprs)
            # Integer identity folding makes pid=0 addressing and masks exact.
            # Do not apply these rewrites to floating point (signed zero/NaN).
            if name in ('arith.addi', 'arith.subi', 'arith.muli'):
                if args[1]['kind'] == 'constant' and args[1].get('value') == (1 if kind == 'mul' else 0):
                    expr = exprs[0]
                elif kind in ('add', 'mul') and args[0]['kind'] == 'constant' and args[0].get('value') == (1 if kind == 'mul' else 0):
                    expr = exprs[1]
            self.set_result(op, dict(kind='index', spec=type_spec(op['results'][0]['type']), expr=expr))
            return
        attrs, compute_args = {}, args
        consts = [i for i, a in enumerate(args) if a['kind'] == 'constant' and isinstance(a.get('value'), (int, float))]
        if kind in ['mul', 'add'] and len(consts) == 1:
            i = consts[0]
            code = TileOpCode.MULS if kind == 'mul' else TileOpCode.ADDS
            attrs, compute_args = dict(scalar=args[i]['value']), [args[1-i]]
        elif kind in ['sub', 'div'] and len(consts) == 1:
            i = consts[0]
            code = (TileOpCode.RSUBS if i == 0 else TileOpCode.SUBS) if kind == 'sub' else TileOpCode.DIVS
            attrs = dict(scalar=args[i]['value'], scalar_side='left' if i == 0 else 'right')
            compute_args = [args[1-i]]
        self.node(op, code, compute_args, attrs, self.output_spec(op, args), self.padding(kind, args))

    @handles('math.exp', 'math.rsqrt', 'math.sqrt', 'math.log', 'math.absf',
             'math.sin', 'math.cos', 'math.floor', 'math.tanh')
    def read_unary(self, op, args):
        code = TTIR_OPCODES[op['name']]
        self.node(op, code, args, spec=self.output_spec(op, args), padding=self.padding(code.name.lower(), args))

    @handles('tt.clampf')
    def read_clamp(self, op, args):
        policy = op['attributes'].get('propagate_nan', 'none')
        if len(args) != 3 or len(op['results']) != 1 or policy not in ('none', 'all'):
            self.unknown(op, args, 'Clamp requires three operands, one result and a known NaN policy')
            return
        x, lower, upper = args
        bounds = [v.get('value') for v in (lower, upper)]
        if any(v['kind'] != 'constant' for v in (lower, upper)) or any(
                type(v) not in (int, float) or not math.isfinite(v) for v in bounds):
            self.unknown(op, args, 'Clamp currently requires finite uniform constant bounds')
            return
        result_spec = type_spec(op['results'][0]['type'])
        if any(v['spec']['dtype'] != 'float32' for v in args) or result_spec['dtype'] != 'float32':
            self.unknown(op, args, 'Clamp currently requires FP32 operands')
            return
        if x['spec']['block_shape'] != result_spec['block_shape'] or any(
                v['spec']['block_shape'] not in ([], result_spec['block_shape']) for v in (lower, upper)):
            self.unknown(op, args, 'Clamp bound/result shape mismatch')
            return
        if bounds[0] > bounds[1]:
            self.unknown(op, args, 'Clamp lower bound exceeds upper bound')
            return
        self.node(op, TileOpCode.CLAMP, [x],
                  dict(lower=bounds[0], upper=bounds[1], propagate_nan=policy), self.output_spec(op, [x]))

    @handles('tt.extern_elementwise')
    def read_external_unary(self, op, args):
        attrs = op['attributes']
        dtype = type_spec(op['results'][0]['type'])['dtype'] if len(op['results']) == 1 else None
        code = TTIR_OPCODES.get((op['name'], attrs.get('symbol'), dtype))
        if code is None or not attrs.get('pure') or attrs.get('libname') != '' or attrs.get('libpath') != '':
            self.unknown(op, args, 'External unary intrinsic is not supported for this library/signature')
            return
        if len(args) != 1 or op['operands'][0]['type'] != op['results'][0]['type']:
            raise ValueError('External unary intrinsic requires one matching input/output type')
        self.node(op, code, args, spec=self.output_spec(op, args), padding=self.padding(code.name.lower(), args))

    @handles(*(name for name, code in TTIR_OPCODES.items() if isinstance(name, str) and code == TileOpCode.CAST))
    def read_cast(self, op, args):
        name = op['name']
        if args[0]['kind'] in ['index', 'constant'] and type_spec(op['results'][0]['type'])['dtype'].startswith('int'):
            self.set_result(op, dict(kind='index', spec=type_spec(op['results'][0]['type']), expr=dict(op=name, args=[self.expr(args[0])])))
            return
        attrs = dict(round_mode=op['attributes'].get('rounding', 'operation_default'))
        if name == 'arith.bitcast':
            attrs['cast_kind'] = 'bitcast'
        elif name in ('arith.uitofp', 'arith.fptoui', 'arith.extui'):
            attrs['cast_kind'] = 'unsigned'
        self.node(op, TileOpCode.CAST, args, attrs, self.output_spec(op, args))

    @handles('arith.select')
    def read_select(self, op, args):
        mask = self.mask(args[0])
        consumers = self.users.get(op['results'][0]['id'], [])
        neutral = args[2].get('value') if args[2]['kind'] == 'constant' else None
        source = args[1]
        matched = bool(consumers) and mask and mask['kind'] == 'prefix' and source['spec']['shape'] == [mask['elements']]
        for consumer in consumers:
            body = [x for x in region_ops(consumer) if x['name'] != 'tt.reduce.return']
            kind = self.reduction_kind(body[0]['name']) if len(body) == 1 else None
            expected = {'reduce_sum': 0, 'reduce_max': -math.inf, 'reduce_min': math.inf}.get(kind)
            matched = matched and consumer['name'] == 'tt.reduce' and kind is not None and neutral == expected
        if matched:
            prepared = deepcopy(source)
            prepared['padding'] = neutral
            prepared.setdefault('transforms', []).append(dict(operation='neutral_padding_select', shape=source['spec']['block_shape'], mask=mask, neutral=neutral))
            self.set_result(op, prepared)
            return
        self.node(op, TileOpCode.SELECT, args, spec=self.output_spec(op, args))

    @handles('tt.reduce')
    def read_reduce(self, op, args):
        body = region_ops(op)
        combine = [x for x in body if x['name'] != 'tt.reduce.return']
        axis = op['attributes']['axis']
        kind = self.reduction_kind(combine[0]['name']) if len(combine) == 1 else None
        blocks = [b for r in op['regions'] for b in r]
        valid = (len(args) == 1 and len(op['results']) == 1 and len(blocks) == 1 and kind is not None and
                 len(blocks[0]['arguments']) == 2 and len(body) == 2 and body[-1]['name'] == 'tt.reduce.return' and
                 [v['id'] for v in combine[0]['operands']] == [v['id'] for v in blocks[0]['arguments']] and
                 [v['id'] for v in body[-1]['operands']] == [v['id'] for v in combine[0]['results']])
        if not valid:
            self.unknown(op, args, 'Unsupported reduction combiner')
            return
        # Padding must be provably neutral to use a logical-H reference.
        source = args[0]
        shape, block = source['spec']['shape'], source['spec']['block_shape']
        attrs = dict(axis=1 if len(shape) == 1 else axis, keepdim=False, reduction_combiner=combine[0]['name'])
        neutral = 0 if kind == 'reduce_sum' else -math.inf if kind == 'reduce_max' else math.inf
        if shape != block and source.get('padding') != neutral:
            attrs['reduction_padding_valid'] = False
        self.node(op, TileOpCode[kind.upper()], args, attrs)

    @staticmethod
    def reduction_kind(combiner):
        """Classify the scalar combiner inside a reduction region."""
        if combiner in ('arith.addf', 'arith.addi'):
            return 'reduce_sum'
        if combiner in ('arith.maxnumf', 'arith.maximumf', 'arith.maxsi'):
            return 'reduce_max'
        if combiner in ('arith.minnumf', 'arith.minimumf', 'arith.minsi'):
            return 'reduce_min'
        return None

    @staticmethod
    def padding(kind, args):
        p = [a.get('value') if a['kind'] == 'constant' else a.get('padding') for a in args]
        if any(x is None or not isinstance(x, (float, int)) for x in p):
            return None
        try:
            if kind in ('exp', 'sqrt', 'log', 'sin', 'cos', 'floor', 'tanh'):
                return getattr(math, kind)(p[0])
            if kind == 'rsqrt':
                return 1 / math.sqrt(p[0])
            if kind == 'abs':
                return abs(p[0])
            return {'add': lambda: p[0]+p[1], 'sub': lambda: p[0]-p[1],
                    'mul': lambda: p[0]*p[1], 'div': lambda: p[0]/p[1],
                    'max': lambda: max(p), 'min': lambda: min(p)}[kind]()
        except (ValueError, ZeroDivisionError, OverflowError, KeyError):
            return None

    @staticmethod
    def output_spec(op, args):
        spec = type_spec(op['results'][0]['type'])
        candidates = [a['spec'] for a in args if a['kind'] == 'tensor']
        if candidates:
            largest = max(candidates, key=lambda s: math.prod(s['shape'] or [1]))
            if math.prod(largest['block_shape'] or [1]) == math.prod(spec['block_shape'] or [1]):
                if spec['block_shape']==largest['block_shape']:
                    spec['shape'] = largest['shape'].copy()
                spec['layout'] = largest['layout']
                if 'mask' in largest and spec['block_shape']==largest['block_shape']:
                    spec['mask'] = largest['mask']
        return spec

    def unknown(self, op, args, message):
        self.diagnostic('unsupported_operation', op, message)
        # Keep the legacy tensor/memory projection for operations without an
        # exact semantic rule. Measured cost matching rejects the diagnostic.
        self.event.attrs['emit'] = True
        operands = {v['spelling']: a for v, a in zip(op['operands'], args)}
        self.event.input_tensors = [
            replace(tensor, name=self.ref(operands[tensor.name]))
            if tensor.name in operands and operands[tensor.name]['kind'] == 'tensor' else tensor
            for tensor in self.event.input_tensors]
        for result in op['results']:
            pointer = result['type'].startswith('!tt.ptr')
            value = dict(kind='pointer' if pointer else 'tensor', ref=result['id'], spec=type_spec(result['type']),
                         expr=dict(op='unknown', name=result['id']))
            self.env[result['id']] = value
            if not pointer:
                self.local(result['id'], value['spec'])

    def initialize(self):
        used_bindings = set()
        for arg in self.metadata['arguments']:
            name = arg['spelling'].lstrip('%')
            spec = type_spec(arg['type'])
            if name in self.bindings:
                if arg['type'].startswith('!tt.ptr'):
                    raise ValueError(f'Cannot bind pointer argument {name} as a scalar')
                used_bindings.add(name)
                value = self.bindings[name]
                if spec['dtype'].startswith('int') or spec['dtype'] == 'index':
                    if type(value) is not int:
                        raise ValueError(f'Binding {name} requires an integer')
                elif spec['dtype'] == 'float32':
                    value = struct.unpack('!f', struct.pack('!f', value))[0]
                self.env[arg['id']] = dict(kind='constant', value=value, spec=spec)
            elif '!tt.ptr<' in arg['type']:
                self.env[arg['id']] = dict(kind='pointer', spec=spec, expr=dict(op='argument', name=name))
            elif arg['type'].startswith('tensor<'):
                value = dict(kind='tensor', spec=spec, padding=None)
                self.ref(value)
                self.env[arg['id']] = value
            else:
                self.env[arg['id']] = dict(kind='index' if spec['dtype'].startswith('int') or spec['dtype'] == 'index' else 'unresolved', argument=name, spec=spec, expr=dict(op='argument', name=name))
        if set(self.bindings) != used_bindings:
            raise ValueError('Unknown bindings: ' + ', '.join(sorted(set(self.bindings)-used_bindings)))

    def run(self):
        self.initialize()
        timeline = [(event.attrs['line'], 'event', event) for event in self.events]
        timeline += [(control['line'], 'control', control) for control in self.metadata['controls']]
        for _, kind, item in sorted(timeline, key=lambda row: row[0]):
            if kind == 'control':
                self.control(item)
            else:
                self.event = item
                item.attrs['emit'] = False
                self.process(item.attrs['ttir'])
                item.attrs['attributes'] = json_safe(item.attrs.get('attributes', {}))
                self.trace.append(item)
        self.events[:] = self.trace
        self.context['diagnostics'] = self.diagnostics
        return json_safe(self.context)


def unrepresented_source_types(events):
    return sorted({value['type'] for event in events
                   for value in event.attrs['ttir']['operands'] + event.attrs['ttir']['results']
                   if '!tt.ptr<' not in value['type'] and
                   (type_spec(value['type'])['dtype'] not in MIR_DTYPES or
                    type_spec(value['type'])['shape'] is None)})


def enrich_events(events, context, *, bindings=None):
    # Exact metadata is optional. Preserve the legacy projection when its types
    # cannot be represented, and make that limitation visible to cost matching.
    unknown_types = unrepresented_source_types(events)
    if unknown_types:
        execution = dict(frontend='text', entry=context['entry'], target=context.get('target'),
                         diagnostics=[dict(code='unrepresented_source_types', types=unknown_types,
                                           message='Only the legacy tensor projection is available')])
        return execution, {}, {}
    semantics = EventSemantics(events, context, bindings)
    execution = semantics.run()
    return execution, semantics.value_properties, semantics.regions


def annotate_mir(module, properties, locations):
    """Attach only missing compiler facts using existing MIR extension points."""
    def walk(body):
        for op in body:
            if isinstance(op, (TaskOp, ForOp)):
                yield from walk(op.body)
            elif isinstance(op, IfOp):
                yield from walk(op.then_body)
                yield from walk(op.else_body)
            elif isinstance(op, MirOp):
                yield op
    ops = list(walk(module.funcs[0].body))
    if len(ops) != len(locations):
        raise ValueError('Operation/location alignment changed')
    source_locations = {}
    for op, loc in zip(ops, locations):
        # Keep the input filename for source reports while attaching exact raw
        # TTIR coordinates (normalization may join several lines/statements).
        op.loc = SourceLoc(
            file=op.loc.file if op.loc is not None else None,
            line=loc.get('canonical_line', op.loc.line if op.loc is not None else None),
            column=loc.get('column'),
        )
        key = f'{op.loc.line}:{op.loc.column}' if op.loc.column is not None else str(op.loc.line)
        source_locations[key] = loc
        for value in op.inputs + op.outputs:
            if value.name in properties:
                value.attrs['region']['attrs'].update(deepcopy(properties[value.name]))
        if op.op not in ('ts.copy', 'ts.null_op') and op.outputs and all(v.name in properties for v in op.inputs + op.outputs):
            op.attrs['input_block_shapes'] = [properties[v.name]['block_shape'] for v in op.inputs]
            op.attrs['output_block_shape'] = properties[op.outputs[0].name]['block_shape']
            if module.attrs['ttir_context'].get('specialized'):
                op.attrs['ttir_operand_dtypes'] = [properties[v.name].get('source_dtype') for v in op.inputs+op.outputs]
    module.attrs['ttir_context']['source_locations'] = source_locations
