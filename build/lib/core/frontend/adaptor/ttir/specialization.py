"""Specialize parsed InstEvents for an explicitly supplied launch instance.

This is a bounded execution of the existing reader's events, not a second TTIR
parser or a timing model. Data-dependent control requires supplied tensor data;
computed values never remove the corresponding resident compute events.
"""
from copy import deepcopy
from dataclasses import replace
import math
import re
import numpy as np

from core.common.tile_op_enum import TileOpCode
from .semantics import DTYPES, EventSemantics, UnsupportedTTIR, type_spec, json_safe, region_ops, MIR_DTYPES
from .address_lowering import fold_address_vectors
from core.frontend.adaptor.ttir.events import TensorData


def pointee_dtype(typ):
    """Read the scalar pointee from a pointer or a tensor of pointers."""
    match = re.search(r'!tt\.ptr<\s*([^,>]+)', typ)
    if not match or DTYPES.get(match[1].strip()) not in MIR_DTYPES:
        raise UnsupportedTTIR('Unrepresented pointer element type: ' + typ)
    return DTYPES[match[1].strip()]


def storage_width(dtype):
    """Byte width of one element in a supplied backing allocation."""
    return MIR_DTYPES[dtype].size if dtype in MIR_DTYPES else np.dtype(dtype).itemsize


class SpecializedSemantics(EventSemantics):
    def __init__(self, events, metadata, bindings, tensor_inputs):
        super().__init__(events, metadata, bindings)
        self.tensor_inputs = deepcopy(tensor_inputs or {})
        self.steps = 0
        self.memory_serial = 0
        self.store_tiles = {}
        self.control_refs = set()
        self.context['specialized'] = True

    def known(self, value, *, location=None):
        if 'known' in value:
            return value['known']
        if value['kind'] == 'constant':
            return np.full(value['spec']['block_shape'], value['value'])
        if location is None:
            location = self.event.attrs['ttir']['location']
        argument = value.get('argument')
        name = f' for %{argument}' if argument else ''
        raise UnsupportedTTIR(f'Execution needs an explicit scalar/index tensor input{name} at {location}')

    def scalar(self, source, location):
        operand = self.val(source)
        value = self.known(operand, location=location)
        if value.size != 1:
            raise UnsupportedTTIR('Control flow requires a uniform scalar condition/bound')
        return value.item()

    def control_dependencies(self, values):
        reads = {}
        for value in values:
            reads.update(value.get('control_reads', {}))
            if value['kind'] == 'tensor' and 'ref' in value:
                reads[value['ref']] = self.local(value['ref'], value['spec'])
        self.control_refs.update(reads)
        return reads

    def local(self,name,spec):
        tensor=super().local(name,spec)
        self.regions.setdefault((name,'UB'),dict(name=name,physical_address=dict(
            hivm_dependency_view=dict(offsets=[0],sizes=[math.prod(spec['shape'] or [1])*MIR_DTYPES[spec['dtype']].size]))))
        return tensor

    def expr(self, value):
        if 'known' in value and value.get('kind') != 'pointer':
            a = np.asarray(value['known'])
            if a.size == 1:
                return dict(op='constant', value=a.item())
            return dict(op='lanes', values=a.tolist())
        return super().expr(value)

    def node(self, op, code, args, attrs=None, spec=None, padding=None):
        # Constants that remain actual resident operands need an explicit fill.
        # Scalar add/mul/sub/div continue using their existing unary forms.
        materialized = []
        original_event = self.event
        for value in args:
            if value['kind']=='index':
                value=self.materialize_index(value)
                self.event=original_event
            if value['kind'] == 'constant':
                self.event = deepcopy(original_event)
                self.event.raw_inst_name = 'arith.constant'
                fake = dict(op, results=[dict(type=op['operands'][len(materialized)]['type'], id='fill')])
                super().node(fake, TileOpCode.VEC_DUP, [], dict(scalar=value['value'],
                    ttir_signature=dict(operation='arith.constant',inputs=[],outputs=[fake['results'][0]['type']],
                                        attributes=dict(constant=json_safe(value['value'])))),
                             type_spec(fake['results'][0]['type']))
                materialized.append(deepcopy(self.env['fill']))
                self.trace.append(self.event)
                self.event = original_event
            else:
                materialized.append(value)
        attrs = dict(attrs or {})
        attrs['ttir_signature'] = dict(operation=op['name'],
            inputs=[v['type'] for v in op['operands']], outputs=[v['type'] for v in op['results']],
            attributes=json_safe(op['attributes']))
        super().node(op, code, materialized, attrs, spec, padding)
        if code is TileOpCode.GEMM:
            self.event.input_tensors=[replace(t,mem_loc='L1') for t in self.event.input_tensors]
            self.event.output_tensors=[replace(t,mem_loc='L0C') for t in self.event.output_tensors]
            for t in self.event.input_tensors+self.event.output_tensors:
                self.regions[(t.name,t.mem_loc)]=dict(name=t.name)
                self.regions[(t.name,'UB')]=dict(name=t.name)

    def materialize_index(self,value):
        """An index used as vector data must have a real producer in MIR."""
        data=self.known(value)
        recipe=value.get('recipe')
        if data.size and np.all(data==data.flat[0]):
            return dict(kind='constant',value=data.flat[0].item(),spec=value['spec'])
        if recipe is None:
            raise UnsupportedTTIR('Resident index value has no source producer')
        op,args=recipe
        name=op['name']
        mapping={'tt.make_range':TileOpCode.RANGE,'tt.splat':TileOpCode.BROADCAST,
            'tt.broadcast':TileOpCode.BROADCAST,'tt.expand_dims':TileOpCode.BROADCAST,
            'tt.reshape':TileOpCode.BROADCAST,'arith.addi':TileOpCode.ADD,
            'arith.subi':TileOpCode.SUB,'arith.muli':TileOpCode.MUL,
            'arith.andi':TileOpCode.BITWISE_AND,'arith.ori':TileOpCode.BITWISE_OR,
            'arith.extsi':TileOpCode.CAST,'arith.extui':TileOpCode.CAST,'arith.trunci':TileOpCode.CAST}
        attrs={}
        if name=='arith.cmpi':
            pred=op['attributes']['predicate']
            code={'eq':TileOpCode.EQUAL,'ne':TileOpCode.NOT_EQUAL,'lt':TileOpCode.LESS,
                  'le':TileOpCode.LESS_EQUAL,'gt':TileOpCode.GREATER,'ge':TileOpCode.GREATER_EQUAL}[pred[-2:]]
            attrs['arithmetic_flags']='predicate='+pred
        elif name=='arith.xori' and args[1]['kind']=='constant' and args[1]['value'] is True:
            code,args=TileOpCode.BITWISE_NOT,args[:1]
        elif name in ('arith.divsi','arith.remsi') and args[1]['kind']=='constant':
            code=TileOpCode.FLOOR_DIVIDE if name=='arith.divsi' else TileOpCode.REMAINDER
            attrs,args=dict(scalar=args[1]['value']),args[:1]
        else:
            code=mapping.get(name)
        if code is None:
            raise UnsupportedTTIR('Resident index producer is unsupported: '+name)
        event=self.event
        saved=deepcopy(self.env.get(op['results'][0]['id']))
        self.event=deepcopy(event)
        self.event.raw_inst_name=name
        self.node(op,code,args,attrs,value['spec'])
        result=deepcopy(self.env[op['results'][0]['id']])
        result['known']=data
        if saved is not None:self.env[op['results'][0]['id']]=saved
        self.trace.append(self.event)
        self.event=event
        return result

    def address(self, expression):
        if expression['op'] == 'argument':
            return expression['name'], np.asarray(0, dtype=np.int64)
        if expression['op'] != 'addptr':
            raise UnsupportedTTIR('Pointer allocation/offset requires concrete index inputs')
        base, offsets = self.address(expression['args'][0])
        delta = expression['args'][1]
        if delta['op'] == 'range':
            value = np.arange(delta['start'], delta['end'])
        elif delta['op'] in ('constant', 'lanes'):
            value = np.asarray(delta.get('value', delta.get('values')))
        else:
            raise UnsupportedTTIR('Memory index requires concrete launch/input bindings')
        return base, offsets + np.asarray(value, dtype=np.int64) * expression['element_bytes']

    def address_reads(self, operands):
        reads = {}
        for value in operands:
            reads.update((tensor.name, tensor) for tensor in value.get('address_reads', ()))
            if value['kind'] == 'tensor' and 'ref' in value:
                reads[value['ref']] = self.local(value['ref'], value['spec'])
        return list(reads.values())

    def process(self, op):
        name = op['name']
        args = [self.val(v) for v in op['operands']]
        spec = type_spec(op['results'][0]['type']) if op['results'] else None
        known = None
        try:
            a = [self.known(v) for v in args]
        except UnsupportedTTIR:
            a = None
        if name == 'tt.make_range':
            known = np.arange(op['attributes']['start'], op['attributes']['end'])
        elif name in ('tt.splat', 'tt.broadcast', 'tt.expand_dims', 'tt.reshape') and a is not None:
            x = np.expand_dims(a[0], op['attributes']['axis']) if name == 'tt.expand_dims' else a[0]
            known = np.reshape(x, spec['block_shape']) if name == 'tt.reshape' else np.broadcast_to(x, spec['block_shape'])
        elif a is not None and name.startswith('arith.'):
            binary = {'addi':np.add, 'subi':np.subtract, 'muli':np.multiply,
                      'addf':np.add, 'subf':np.subtract, 'mulf':np.multiply,
                      'divf':np.divide, 'minsi':np.minimum, 'maxsi':np.maximum,
                      'maxnumf':np.fmax, 'minnumf':np.fmin,
                      'andi':np.bitwise_and, 'ori':np.bitwise_or, 'xori':np.bitwise_xor}
            short = name.removeprefix('arith.')
            if short in binary:
                known = binary[short](*a)
            elif short in ('divsi','remsi'):
                if np.any(a[1] == 0):
                    raise UnsupportedTTIR('Integer division by zero in supplied execution inputs')
                q = np.abs(a[0]) // np.abs(a[1]) * np.where((a[0]<0) != (a[1]<0), -1, 1)
                known = q if short == 'divsi' else a[0] - q*a[1]
            elif short == 'select':
                known = np.where(*a)
            elif short in ('cmpi','cmpf'):
                pred = op['attributes']['predicate']
                f = {'eq':np.equal,'ne':np.not_equal,'lt':np.less,'le':np.less_equal,
                     'gt':np.greater,'ge':np.greater_equal}.get(pred[-2:])
                if f is not None:
                    operands=a
                    if short=='cmpi' and pred.startswith('u'):
                        width=MIR_DTYPES[args[0]['spec']['dtype']].size*8
                        operands=[x.astype('uint'+str(width)) for x in a]
                    known = f(*operands)
                    if short=='cmpf':
                        unordered=np.isnan(a[0])|np.isnan(a[1])
                        if pred.startswith('o'):known=known & ~unordered
                        if pred.startswith('u'):known=known | unordered
            elif short in ('extsi','extui','trunci','sitofp','uitofp','extf','truncf','fptosi'):
                dtype = spec['dtype']
                if dtype in ('int8','int16','int32','int64','float32','float16','bool'):
                    source=a[0]
                    if short in ('extui','uitofp'):
                        width=MIR_DTYPES[args[0]['spec']['dtype']].size*8
                        source=source.astype('uint'+str(width))
                    known = source.astype(dtype)
        elif a is not None and name in ('tt.reduce','tt.scan'):
            body = [x for x in region_ops(op) if not x['name'].endswith('.return')]
            if len(body) == 1:
                fn = {'arith.addi':np.sum,'arith.addf':np.sum,'arith.minsi':np.min,
                      'arith.maxsi':np.max,'arith.maxnumf':np.max,'arith.minnumf':np.min}.get(body[0]['name'])
                if name == 'tt.scan' and body[0]['name'] == 'arith.addi':
                    fn = np.cumsum
                if fn:
                    known = fn(a[0],axis=op['attributes']['axis'])
        if known is not None and spec['dtype'] in ('int8','int16','int32','int64','bool','float16','float32'):
            known=np.asarray(known).astype(spec['dtype'])
        if known is not None and name.startswith('arith.') and all(v['kind'] in ('constant','index') for v in args):
            known=np.asarray(known)
            value=dict(kind='index', known=known, spec=spec)
            value['recipe']=(deepcopy(op),deepcopy(args))
            if known.size and np.all(known==known.flat[0]):
                value.update(kind='constant',value=known.flat[0].item())
            self.set_result(op,value)
            return
        if name in ('tt.load','tt.store'):
            self.concrete_memory(op,args)
            return
        if name=='tt.bitcast' and args[0]['kind']=='pointer':
            self.set_result(op, dict(args[0], spec=spec))
            return
        if name=='tt.make_tensor_ptr':
            block_spec=type_spec(op['results'][0]['type'][len('!tt.ptr<'):-1])
            block=block_spec['shape'];rank=len(block)
            dims,strides,starts=[args[1+i*rank:1+(i+1)*rank] for i in range(3)]
            dims,strides,starts=[[int(self.known(v).item()) for v in group] for group in (dims,strides,starts)]
            coords=np.indices(block)
            delta=sum((coords[i]+starts[i])*strides[i] for i in range(rank))
            bounds=[(coords[i]+starts[i]>=0)&(coords[i]+starts[i]<dims[i]) for i in range(rank)]
            self.set_result(op,dict(kind='pointer',spec=spec,expr=dict(op='addptr', element_bytes=MIR_DTYPES[block_spec['dtype']].size,
                args=[self.expr(args[0]),dict(op='lanes',values=delta.tolist())]),boundary_masks=bounds,
                address_reads=self.address_reads(args)))
            return
        if name == 'tt.int_to_ptr':
            address = int(self.known(args[0]).item())
            for base, data in self.tensor_inputs.items():
                if not isinstance(data, dict) or 'pointer' not in data or not data.get('dtype'):
                    continue
                try:
                    width = storage_width(data['dtype'].removeprefix('torch.'))
                except TypeError:
                    continue
                if data['pointer'] <= address < data['pointer'] + math.prod(data['shape']) * width:
                    expr = dict(op='addptr', element_bytes=1, args=[
                        dict(op='argument', name=base), dict(op='constant', value=address - data['pointer']),
                    ])
                    self.set_result(op, dict(kind='pointer', spec=spec, expr=expr, address_reads=self.address_reads(args)))
                    return
            raise UnsupportedTTIR('Indirect pointer requires its backing allocation in tensor_inputs')
        extra = {'arith.divsi':TileOpCode.FLOOR_DIVIDE, 'arith.remsi':TileOpCode.REMAINDER,
                 'arith.minsi':TileOpCode.MIN,'arith.maxsi':TileOpCode.MAX,
                 'arith.andi':TileOpCode.BITWISE_AND,'arith.ori':TileOpCode.BITWISE_OR}
        if name=='tt.dot':
            if len(args)!=3 or args[2]['kind']!='constant' or args[2]['value']!=0:
                raise UnsupportedTTIR('tt.dot currently requires an explicit zero accumulator')
            self.node(op,TileOpCode.GEMM,args[:2],spec=spec)
        elif name == 'tensor.extract_slice':
            self.node(op,TileOpCode.STRIDED_SLICE,args,spec=spec)
        elif name in extra:
            code = extra[name]
            attrs = {}
            values = args
            if name in ('arith.divsi','arith.remsi'):
                if args[1]['kind'] != 'constant':
                    raise UnsupportedTTIR('Integer divisor must be a bound scalar for this TileOp')
                attrs, values = dict(scalar=args[1]['value']), args[:1]
            self.node(op,code,values,attrs,self.output_spec(op,args))
        elif name == 'arith.xori' and args[1]['kind'] == 'constant' and args[1]['value'] is True:
            self.node(op,TileOpCode.BITWISE_NOT,args[:1],spec=self.output_spec(op,args))
        elif name == 'tt.scan':
            body = [x for x in region_ops(op) if not x['name'].endswith('.return')]
            if len(body)!=1 or body[0]['name']!='arith.addi':
                raise UnsupportedTTIR('Only additive integer scan is supported')
            self.node(op,TileOpCode.CUMSUM,args,dict(axis=op['attributes']['axis']),spec)
        else:
            super().process(op)
        if name in ('tt.splat', 'tt.broadcast', 'tt.expand_dims', 'tt.reshape') and args[0]['kind'] == 'tensor':
            # The resident ref still names the source tile. Keep the typed ops
            # for consumers that need a separately materialized destination.
            self.env[op['results'][0]['id']].setdefault('view_ops', []).append(op)
        if name == 'tt.addptr':
            dtype = pointee_dtype(op['operands'][0]['type'])
            self.env[op['results'][0]['id']]['expr']['element_bytes'] = MIR_DTYPES[dtype].size
            self.env[op['results'][0]['id']]['address_reads'] = self.address_reads(args)
        if known is not None:
            for result in op['results']:
                self.env[result['id']]['known'] = np.asarray(known)
                if self.env[result['id']]['kind']=='index':
                    self.env[result['id']]['spec']=deepcopy(spec)
                    self.env[result['id']]['recipe']=(deepcopy(op),deepcopy(args))
        elif name in ('tt.get_program_id','tt.get_num_programs','arith.constant'):
            for result in op['results']:
                value = self.env[result['id']]
                if value['kind']=='constant':
                    value['known'] = self.known(value)

    def concrete_memory(self, op, args):
        # Preserve the producers of dynamic addresses and masks as memory
        # effects, separate from the bytes actually transferred by COPY.
        reads = list(args[0].get('address_reads', []))
        mask = args[1] if op['name'] == 'tt.load' and len(args) > 1 else args[2] if op['name'] == 'tt.store' and len(args) > 2 else None
        if mask is not None and mask.get('kind') == 'tensor' and 'ref' in mask:
            reads.append(self.local(mask['ref'], mask['spec']))
        first = len(self.trace)
        self._concrete_memory(op, args)
        for event in [*self.trace[first:], self.event]:
            if event.raw_inst_name in ('tt.load', 'tt.store'):
                event.attrs['address_reads'] = list({t.name: t for t in reads}.values())

    def _concrete_memory(self, op, args):
        load = op['name']=='tt.load'
        operand = op['results'][0] if load else op['operands'][1]
        spec = type_spec(operand['type'])
        base, offsets = self.address(self.expr(args[0]))
        block = spec['block_shape']
        offsets = np.broadcast_to(offsets, block or ())
        mask_arg = args[1] if load and len(args)>1 else args[2] if not load and len(args)>2 else None
        mask = np.ones(offsets.shape,dtype=bool) if mask_arg is None else np.broadcast_to(self.known(mask_arg),offsets.shape).astype(bool)
        for axis in op['attributes'].get('boundary_check',[]):
            mask=mask & args[0]['boundary_masks'][axis]
        if load and op['attributes'].get('padding')==1:
            args=[args[0],dict(kind='constant',value=True,spec=dict(shape=[],block_shape=[],dtype='bool',layout='ND')),
                  dict(kind='constant',value=0,spec=spec)] if len(args)==1 else args
        active = np.flatnonzero(mask)
        if not len(active):
            if load:
                if len(args)<3:
                    raise UnsupportedTTIR('All-masked load without a defined padding value')
                value = args[2]
                if mask_arg is not None:
                    reads = self.control_dependencies([mask_arg])
                    value = dict(value, control_reads=value.get('control_reads', {}) | reads)
                self.set_result(op, value)
            return
        if not load:
            args = list(args)
            args[1] = self.store_value(op, args[1], block, active)
            spec = deepcopy(args[1]['spec'])
        other = args[2] if load and len(args) > 2 and len(active) < mask.size else None
        runtime_other = other is not None and other['kind'] != 'constant'
        if runtime_other and 'known' not in other:
            raise UnsupportedTTIR(f"Masked tt.load requires concrete values for other at {op['location']}")
        selected = offsets.reshape(-1)[active]
        width = MIR_DTYPES[spec['dtype']].size
        irregular=(not np.array_equal(active,np.arange(len(active))) or
                   not np.array_equal(selected,selected[0]+width*np.arange(len(active))) or
                   len(block)>1 and len(active)!=math.prod(block) or
                   not load and len(active)!=math.prod(args[1]['spec']['shape'] or [1]))
        # A runtime fallback is a resident tile. Initialize the full result from
        # it before overwriting active lanes, even for a contiguous prefix.
        if irregular or runtime_other:
            self.indexed_memory(op, args, base, offsets, active, other)
            return
        offset, count = int(selected[0]), len(active)
        if offset<0:
            raise UnsupportedTTIR('Negative active memory index in supplied inputs')
        if count!=math.prod(block or [1]):
            if len(block)>1:
                raise UnsupportedTTIR('Partial multidimensional memory tile requires padding geometry')
            spec['shape']=[count]
            spec['mask']=dict(kind='prefix',elements=count,block=math.prod(block))
        prefix = dict(kind='prefix',elements=count,block=math.prod(block)) if count<math.prod(block or [1]) else None
        if load:
            padding = args[2].get('value') if len(args)>2 else None
            value = dict(kind='tensor',spec=spec,padding=padding)
            data = self.transfer_values(base, selected, spec['dtype'])
            if data is not None:
                values = np.full(block or (), 0 if padding is None else padding, dtype=data.dtype)
                values.reshape(-1)[:count]=data
                value['known']=values
            self.set_result(op,value)
            # set_result copies; use that same named resident value for memory.
            value=self.env[op['results'][0]['id']]
            # Source projection may have assigned a future GEMM consumer's L1
            # placement to the load. Keep the actual load in UB; MIR inserts
            # UB->L1 and L0C->UB transfers at the Cube operation boundary.
            self.event.output_tensors=[replace(t,mem_loc='UB') for t in self.event.output_tensors or []]
        else:
            value=args[1]
            self.transfer_values(base, selected, spec['dtype'], store=value, lanes=active)
        self.emit_memory(op, value, base, offset, prefix, spec['shape'])

    def transfer_values(self, base, byte_offsets, dtype, *, store=None, lanes=None):
        """Read or update supplied control/index data through the access's typed view."""
        data = self.tensor_inputs.get(base)
        raw = data.get('values') if isinstance(data, dict) else data
        if raw is None:
            return None
        storage_dtype = data.get('dtype') if isinstance(data, dict) else None
        if storage_dtype:
            storage_dtype = storage_dtype.removeprefix('torch.')
        else:
            argument = next(arg for arg in self.metadata['arguments'] if arg['spelling'].lstrip('%') == base)
            storage_dtype = pointee_dtype(argument['type'])
        width = MIR_DTYPES[dtype].size
        try:
            element_bytes = storage_width(storage_dtype)
        except TypeError as exc:
            raise UnsupportedTTIR('Unknown dtype for supplied tensor ' + base + ': ' + storage_dtype) from exc
        array = np.asarray(raw).reshape(-1)
        if np.any(byte_offsets < 0) or np.max(byte_offsets) + width > array.size * element_bytes:
            raise UnsupportedTTIR('Memory access exceeds supplied tensor ' + base)
        if store is not None and 'known' not in store and store['kind'] != 'constant':
            if isinstance(data, dict):
                data['values'] = None
            else:
                self.tensor_inputs.pop(base)
            return None
        if store is not None:
            values = np.broadcast_to(self.known(store), store['spec']['block_shape']).reshape(-1)[lanes]
        if dtype == storage_dtype and np.all(byte_offsets % width == 0):
            # JSON numbers carry no tensor dtype. BF16 and FP8 inputs contain
            # decoded values, all exactly representable in FP32.
            value_dtype = {'index': 'int64', 'bfloat16': 'float32',
                           'float8_e4m3fn': 'float32', 'float8_e5m2': 'float32'}.get(dtype, dtype)
            indices = byte_offsets // width
            if store is None:
                return array[indices].astype(value_dtype, copy=False)
            array = array.astype(value_dtype)
            array[indices] = values
        else:
            try:
                array = np.array(raw, dtype=storage_dtype).reshape(-1)
                access_type = np.dtype(dtype)
            except TypeError as exc:
                raise UnsupportedTTIR(f'Cannot reinterpret supplied {storage_dtype} data as {dtype}') from exc
            indices = byte_offsets[:, None] + np.arange(width)
            raw_bytes = array.view(np.uint8)
            if store is None:
                return raw_bytes[indices].reshape(-1).view(access_type)
            raw_bytes[indices] = np.ascontiguousarray(values, dtype=access_type).view(np.uint8).reshape(-1, width)
        if isinstance(data, dict):
            data['values'] = array.tolist()
        else:
            self.tensor_inputs[base] = array.tolist()

    def materialize_views(self, source, views):
        original = self.event
        value = dict(source, transforms=[]) if source.get('view_ops') else source
        for view in views:
            self.event = deepcopy(original)
            self.event.raw_inst_name = view['name']
            dest = dict(view['results'][0], id='materialized_view')
            self.node(dict(view, results=[dest]), TileOpCode.BROADCAST, [value])
            value = self.env[dest['id']]
            self.trace.append(self.event)
        self.event = original
        return value

    @staticmethod
    def padded_prefix(value):
        mask = value['spec'].get('mask') or {}
        if mask.get('kind') == 'prefix' and mask['elements'] < mask['block'] and value.get('padding') is not None:
            return mask['elements']
        return None

    def store_value(self, op, source, block, active):
        operand = op['operands'][1]
        value = self.materialize_index(source) if source['kind'] == 'index' else source
        if value['kind'] == 'constant':
            value = self.materialize_store_constant(op, value)
            return dict(value, known=np.broadcast_to(self.known(source), block))
        prefix = self.padded_prefix(value)
        needs_padding = prefix is not None and active[-1] >= prefix
        if value['kind'] != 'tensor' or (value['spec']['block_shape'] == block and not needs_padding):
            return value
        # A loop iteration can bind the same SSA name to a new producer.
        cached = self.store_tiles.get(operand['id'])
        if cached is not None and cached[0] is source:
            return cached[1]
        result = self.materialize_memory_tile(op, operand, value, writable=False)
        if 'known' in source:
            result = dict(result, known=np.broadcast_to(source['known'], block))
        self.store_tiles[operand['id']] = (source, result)
        return result

    def materialize_memory_tile(self, op, operand, source, *, writable):
        """Complete the source prefix before applying views to its logical block."""
        views = source.get('view_ops') or []
        value = source
        private = self.padded_prefix(source) is not None
        if private:
            base = views[0]['operands'][0] if views else operand
            value = self.initialize_tile(op, base, source)
        block = type_spec(operand['type'])['block_shape']
        if value['kind'] == 'tensor' and value['spec']['block_shape'] != block:
            if not views:
                views = [dict(op, name='tt.broadcast', operands=[operand], results=[operand])]
            # A shape-only view still aliases its input.
            private = private or math.prod(block) > math.prod(value['spec']['block_shape'])
            value = self.materialize_views(value, views)
        if writable and not private:
            value = self.initialize_tile(op, operand, value)
        return value

    def initialize_tile(self, op, operand, other):
        """Create a private full UB tile from a scalar, resident tile or padded prefix."""
        original = self.event
        result = dict(id='load_padding', type=operand['type'])
        spec = type_spec(operand['type'])
        self.event = deepcopy(original)
        self.event.raw_inst_name = 'arith.constant'
        fake = dict(op, name='arith.constant', operands=[], results=[result])
        prefix = self.padded_prefix(other)
        if other['kind'] == 'constant' or prefix is not None:
            scalar = other['padding'] if prefix is not None else other['value']
            self.node(fake, TileOpCode.VEC_DUP, [], dict(scalar=scalar), spec)
        else:
            fake['operands'] = [operand]
            self.node(fake, TileOpCode.COPY, [other], spec=spec)
        value = self.env[result['id']]
        self.trace.append(self.event)
        if prefix is not None:
            copy = deepcopy(original)
            copy.raw_inst_name = 'ts.copy'
            copy.attrs.update(emit=True, op_code=TileOpCode.COPY, attributes={})
            copy.input_tensors = [self.local(self.ref(other), other['spec'])]
            copy.output_tensors = [self.ub_transfer_view(value['ref'], spec['dtype'], 0, prefix)]
            self.trace.append(copy)
        self.event = original
        return dict(value, padding=other.get('value'))

    def ub_transfer_view(self, name, dtype, lane, count, address='unknown'):
        width = MIR_DTYPES[dtype].size
        view = f'{name}_transfer{self.memory_serial}'
        self.memory_serial += 1
        self.regions[(view, 'UB')] = dict(name=name, offsets=[0, lane], physical_address=dict(
            hivm_local_view=dict(root=name, byte_offset=lane*width, shape=[1, count], strides=[count*width, width])))
        return TensorData(view, [1, count], MIR_DTYPES[dtype].name, 'UB', address)

    def indexed_memory(self, op, args, base, offsets, indices, other):
        """Split an indexed transfer into exact contiguous GM/UB runs.

        Each run retains its allocation and UB byte offset, so shared dependency
        and cache analysis sees holes and overlaps rather than a dense envelope.
        """
        load = op['name'] == 'tt.load'
        original = self.event
        spec = type_spec(op['results'][0]['type']) if load else deepcopy(args[1]['spec'])
        if load:
            value = dict(kind='tensor', spec=spec)
            if other is not None:
                value = self.materialize_memory_tile(op, op['results'][0], other, writable=True)
            self.ref(value)
            self.local(value['ref'],spec)
        else:
            value=args[1]
        name=self.ref(value)
        width=MIR_DTYPES[spec['dtype']].size
        addresses=offsets.reshape(-1)[indices]
        if np.any(addresses < 0):
            raise UnsupportedTTIR('Negative active memory index')
        cuts=np.flatnonzero((np.diff(indices)!=1)|(np.diff(addresses)!=width))+1
        starts = np.r_[0, cuts]
        ends = np.r_[cuts, len(indices)]
        if len(starts) > 65536:
            raise UnsupportedTTIR('Indexed transfer exceeds 65536 contiguous runs')
        for first,last in zip(starts,ends):
            lane,offset,count=int(indices[first]),int(addresses[first]),int(last-first)
            ub = self.ub_transfer_view(name, spec['dtype'], lane, count, base)
            event=deepcopy(original)
            self.emit_gm_transfer(event, ub, base, offset, load=load, attrs={})
            self.trace.append(event)
        original.attrs['emit']=False
        self.event=original
        if load:
            data=self.transfer_values(base, addresses, spec['dtype'])
            if data is not None:
                padding = self.known(other) if other is not None else 0
                known = np.full(spec['block_shape'], padding, dtype=data.dtype)
                known.reshape(-1)[indices] = data
                value['known'] = known
            self.set_result(op,value)
        else:
            self.transfer_values(base, addresses, spec['dtype'], store=value, lanes=indices)

    def run(self):
        self.initialize()
        events={e.attrs['line']:e for e in self.events}
        controls={c['line']:c for c in self.metadata['controls']}
        labels={c['label']:c['line'] for c in controls.values() if c['kind']=='label'}
        self.event=deepcopy(self.events[0]) if self.events else None
        def execute(start, end, guards):
            pc=start
            while pc<end:
                self.steps+=1
                if self.steps>100000:
                    raise UnsupportedTTIR('Concrete TTIR execution exceeds 100000 steps')
                c=controls.get(pc)
                if c and c['kind']=='return':
                    return True
                if c and c['kind']=='jump':
                    if 'condition' in c:
                        guards = guards | self.control_dependencies([self.val(c['condition'])])
                    target=c['targets'][0 if 'condition' not in c or self.scalar(c['condition'], c['location']) else 1]
                    pc=labels[target]
                    continue
                if c and c['kind']=='enter':
                    bounds = [self.scalar(v, c['location']) for v in c['operands'][:3]]
                    loop_guards = guards | self.control_dependencies(self.val(v) for v in c['operands'][:3])
                    if any(type(v) is not int for v in bounds) or bounds[2]<=0:
                        raise UnsupportedTTIR('scf.for requires integer bounds and a positive step')
                    carried=[deepcopy(self.val(v)) for v in c['operands'][3:]]
                    for iv in range(*bounds):
                        self.env[c['induction']['id']]=dict(kind='constant',value=iv,spec=type_spec(c['induction']['type']))
                        for dst,src in zip(c['carried'],carried):self.env[dst['id']]=deepcopy(src)
                        if execute(pc+1,c['end_line'],loop_guards):return True
                        carried=[deepcopy(self.val(v)) for v in c.get('yielded',[])]
                    for dst,src in zip(c['results'],carried):
                        self.env[dst['id']] = dict(src, control_reads=loop_guards | src.get('control_reads', {}))
                    pc=c['end_line']+1
                    continue
                if c and c['kind']=='branch':
                    yes = bool(self.scalar(c['condition'], c['location']))
                    branch_guards = guards | self.control_dependencies([self.val(c['condition'])])
                    branch_end=c.get('then_end',c['end_line']) if yes else c['end_line']
                    branch_start=pc+1 if yes else c.get('else_line',c['end_line'])+1
                    if execute(branch_start,branch_end,branch_guards):return True
                    yielded=c.get('then_yielded',c.get('yielded',[])) if yes else c.get('yielded',[])
                    for dst,src in zip(c['results'],yielded):
                        value = deepcopy(self.val(src))
                        value['control_reads'] = branch_guards | value.get('control_reads', {})
                        self.env[dst['id']] = value
                    pc=c['end_line']+1
                    continue
                if pc in events:
                    self.event=deepcopy(events[pc])
                    self.event.attrs['emit']=False
                    op = self.event.attrs['ttir']
                    # A branch may yield an existing SSA value without emitting a producer.
                    # Carry that choice to its next use, including materialized fills and COPY runs.
                    reads = guards.copy()
                    for operand in op['operands']:
                        reads.update(self.val(operand).get('control_reads', {}))
                    first = len(self.trace)
                    self.process(op)
                    if self.event.attrs['emit']:self.trace.append(self.event)
                    if reads:
                        for event in self.trace[first:]:
                            event.attrs['control_reads'] = list(reads.values())
                        for result in op['results']:
                            value = self.env[result['id']]
                            value['control_reads'] = value.get('control_reads', {}) | reads
                pc+=1
            return False
        execute(0,len(self.metadata['lines']), {})
        fold_address_vectors(self.trace, self.value_properties, self.control_refs)
        self.events[:]=self.trace
        self.context['diagnostics']=self.diagnostics
        return json_safe(self.context)
