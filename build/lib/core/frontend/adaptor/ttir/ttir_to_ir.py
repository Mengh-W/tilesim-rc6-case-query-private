# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import ast
import math
import re
from copy import deepcopy
from dataclasses import replace
from itertools import product
from typing import List

from core.arch import ArchFamily
from core.common.backend_config import ResolvedBackend
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.mir_utils import (
    ForNode, IfNode, OpNode, RangeRef, TaskNode, TensorRef, VarRef, adaptor_nodes_to_mir, tensor_to_region,
)
from core.frontend.adaptor.ttir.events import TensorData
from core.frontend.adaptor.ttir.operations import ENG_OPCODES, TTIR_OPCODES
from core.frontend.adaptor.ttir.parser import extract_arith_operations_as_tensor_data
from core.frontend.adaptor.ttir.semantics import annotate_mir, enrich_events, unrepresented_source_types
from core.frontend.adaptor.ttir.source_parser import UnsupportedTTIR
from core.frontend.adaptor.ttir.specialization import SpecializedSemantics
from core.frontend.adaptor.ttir.structure import get_loop_layout
from core.frontend.adaptor.ttir.typed_events import (
    TypedEvent, extract_engineering_events, parse_typed_operation, parse_typed_region,
)
from core.frontend.adaptor.ttir.while_lowering import lower_while_loops
from core.frontend.ir.mir.core import ForOp, IfOp, MirOp, Module, SourceLoc, TaskOp
from core.frontend.ir.mir.effects import Effect
from core.frontend.ir.mir.scalar import ScalarAssign, ScalarCarry

_WHILE_HEADER = re.compile(r'(?m)^\s*(?:%[^=\n]+\s*=\s*)?scf\.while\b')


def ttir_symbol_name(name: str) -> str:
    """Map TTIR SSA names (including numeric names) to execution identifiers."""
    return "ttir_" + name.lstrip('%')


class TTIRToIrBuilder:
    def __init__(self, mlir_code: str, param, sim_config):
        self.mlir_code = mlir_code
        self.scalar_carries = {}
        self.scalar_assignments = {}
        self.param = param
        self.sim_config = sim_config
        self.task_id = 0
        self.nodes = []
        self.all_tensors = {}
        self._inst_events = []
        self._event_cursor = 0
        self.properties, self.regions, self.context, self._locations = {}, {}, {}, {}
        self._dependency_reads = {}
        self.opcodes = TTIR_OPCODES

    def _is_memloc_coretype_different(self, memloc_1, memloc_2):
        aiv_set = {'UB'}
        aic_set = {'L1', 'L0C'}
        return (memloc_1 in aiv_set and memloc_2 in aic_set) or (memloc_2 in aiv_set and memloc_1 in aic_set)

    def convert_tensor(self, tensor: TensorData, *, gm_address: dict | None = None) -> TensorRef:
        """将TensorData转换成TensorRef"""
        tensor_shape = list(tensor.shape)
        tensor_dtype = DType.from_str(tensor.d_type)
        tensor_mem_loc = MemLoc.from_str(tensor.mem_loc)
        if gm_address is not None:
            offset = gm_address['gm_byte_offset'] // tensor_dtype.size
            return TensorRef('gm_' + gm_address['gm_allocation'], tensor_shape, tensor_dtype, tensor_mem_loc,
                             offsets=[0] * (len(tensor_shape) - 1) + [offset], physical_address=gm_address)
        region = self.regions.get((tensor.name, tensor.mem_loc), {})
        return TensorRef(region.get('name', tensor.name), tensor_shape, tensor_dtype, tensor_mem_loc,
                         offsets=region.get('offsets'),physical_address=region.get('physical_address'))

    def _remove_all_tensor_versions(self, tensor_name):
        for k in list(self.all_tensors):
            if (tensor_name + "_") in k:
                self.all_tensors.pop(k)

    def _parse_tensors(self, tensors: List[TensorData], task: TaskNode = None, flush_tensor=False) -> list[TensorRef]:
        """将TensorRef生成，并根据tensor的位置来添加copy操作"""
        if tensors is None:
            return []
        ret = []
        for tensor in tensors:
            tensor_ir = self.convert_tensor(tensor)

            # TTIR会把不同mem_loc上的tensor命名成相同的名称，因此这里需要区分并创建不同的TensorRef
            if tensor.name not in self.all_tensors:
                # 没有遇到过的tensor名称，直接添加
                ret.append(tensor_ir)
                self.all_tensors[tensor.name] = tensor
            else:
                # 遇到过的tensor名称，说明该tensor是前置ttir行的输入或输出
                if flush_tensor:
                    # 当这个tensor是某行的输出tensor或者是load指令，并且之前遇到过这个名称，说明ttir重复创建了新的同名tensor，需要删除之前所有的版本
                    ret.append(tensor_ir)
                    self._remove_all_tensor_versions(tensor.name)
                    self.all_tensors[tensor.name] = tensor
                    continue
                last_same_tensor = self.all_tensors[tensor.name]  # 找到之前的同名tensor
                # ttir中真实tensor信息只在第一次出现的时候定义，因此选取last_same_tensor的信息
                last_tensor_ir = self.convert_tensor(last_same_tensor)
                if tensor.mem_loc == last_same_tensor.mem_loc:
                    ret.append(last_tensor_ir)
                    continue
                new_tensor_name = tensor.name + "_" + tensor.mem_loc
                tensor_ir.name = self.regions.get((tensor.name, tensor.mem_loc), {}).get('name', new_tensor_name)
                tensor_ir.shape = list(last_same_tensor.shape)
                tensor_ir.dtype = DType.from_str(last_same_tensor.d_type)
                ret.append(tensor_ir)
                if new_tensor_name in self.all_tensors:
                    # new_tensor_name已被创建过，说明已经在对应cache上，不需要额外操作
                    continue

                # 前置ttir行解析的tensor mem_loc不一致，并且new_tensor_name未被创建过，则创建新tensor并添加copy操作
                self.all_tensors[new_tensor_name] = tensor
                if (
                    self._is_memloc_coretype_different(tensor.mem_loc, last_same_tensor.mem_loc)
                    and self.sim_config.hardware.family is ArchFamily.A2_A3
                ):
                    # 对于A2、A3硬件，aic和aiv之间的搬运没有直接的带宽，需要经过L2，因此搬运两次
                    tensor_name_L2 = tensor.name + "_L2"
                    tensor_data_l2 = TensorData(tensor_name_L2, last_same_tensor.shape, last_same_tensor.d_type, "L2", "")
                    tensor_ir_l2 = self.convert_tensor(tensor_data_l2)
                    self.all_tensors[tensor_name_L2] = tensor_data_l2
                    op_ir_1 = OpNode(op_code=TileOpCode.COPY, inputs=[last_tensor_ir], outputs=[tensor_ir_l2])
                    op_ir_2 = OpNode(op_code=TileOpCode.COPY, inputs=[tensor_ir_l2], outputs=[tensor_ir])
                    task.body.append(op_ir_1)
                    task.body.append(op_ir_2)
                else:
                    op_ir = OpNode(op_code=TileOpCode.COPY, inputs=[last_tensor_ir], outputs=[tensor_ir])
                    task.body.append(op_ir)
        return ret

    def _str_to_expr_ir(self, expr_str: str):
        """Translate SSA references to identifiers the execution symbol environment can resolve."""
        if not isinstance(expr_str, str):
            return expr_str
        text = re.sub(r'%\w+', lambda match: ttir_symbol_name(match.group(0)), expr_str)
        expr = ast.parse(text, mode='eval').body
        if isinstance(expr, ast.Constant) and isinstance(expr.value, (int, float, bool)):
            return expr.value
        return ast.unparse(expr)

    def _add_host_op(self, task: TaskNode, for_range: VarRef):
        """让for循环中的搬入搬出操作关联循环下标，保证搬运不命中L2"""
        # NEXT -- 命中L2的逻辑需要用ttir关联到循环下标，从而算出命中率
        pos_offset = 0
        for i, op_ir in enumerate(task.body[:]):
            if isinstance(op_ir, OpNode) and op_ir.op_code == TileOpCode.COPY:
                if op_ir.inputs[0].mem_loc == MemLoc.GM:
                    null_op = OpNode(op_code=TileOpCode.NULL_OP, inputs=[for_range], outputs=op_ir.inputs)
                    task.body.insert(i + pos_offset, null_op)
                    pos_offset += 1
                elif op_ir.outputs[0].mem_loc == MemLoc.GM:
                    null_op = OpNode(op_code=TileOpCode.NULL_OP, inputs=[for_range], outputs=op_ir.outputs)
                    task.body.insert(i + pos_offset, null_op)
                    pos_offset += 1

    def _build_op_irs_from_events(self, inst_event_list, task: TaskNode):
        for inst_event in inst_event_list:
            if not inst_event.attrs.get('emit', True):
                continue
            first = len(task.body)
            self._build_event(inst_event, task)
            location = inst_event.attrs.get('ttir', {}).get('location', {})
            for node in task.body[first:]:
                self._locations[id(node)] = location
                if isinstance(node, OpNode):
                    reads = [*inst_event.attrs.get('address_reads', ()), *inst_event.attrs.get('control_reads', ())]
                    if reads:
                        self._dependency_reads[id(node)] = [
                            tensor_to_region(self.convert_tensor(t)) for t in {t.name: t for t in reads}.values()]
                    node.loc = SourceLoc(
                        str(getattr(self.param, "ttir_path", None) or "<TTIR>"),
                        getattr(inst_event, "source_line", None),
                    )

    def _build_event(self, inst_event, task):
        if inst_event.raw_inst_name == 'tilesim.runtime':
            name = inst_event.output_tensors[0].name
            if name in self.scalar_assignments:
                task.body.append(MirOp(op='ts.null_op', scalar_effect=ScalarAssign(
                    ttir_symbol_name(name), self._str_to_expr_ir(self.scalar_assignments[name]))))
            return
        gm_address = inst_event.attrs.get('physical_address')
        if inst_event.raw_inst_name == 'tt.load':
            if gm_address is not None:
                src, = inst_event.input_tensors
                dst, = inst_event.output_tensors
                gm = self.convert_tensor(src, gm_address=gm_address)
                task.body.append(OpNode(TileOpCode.COPY, [gm], [self.convert_tensor(dst)],
                                        attrs=inst_event.attrs.get('attributes')))
                self.all_tensors[dst.name] = dst
                return
            self._parse_tensors(inst_event.input_tensors, task, flush_tensor=True)
            self._parse_tensors(inst_event.output_tensors, task)
            if task.body and 'attributes' in inst_event.attrs:
                task.body[-1].attrs = dict(inst_event.attrs.get('attributes', {}))
            return
        if inst_event.raw_inst_name == 'tt.store':
            input_tensors = self._parse_tensors(inst_event.input_tensors, task)
            if gm_address is not None:
                # Use the store's UB view even if the producer loaded a shorter prefix.
                src, = input_tensors
                input_tensors = [replace(src, shape=list(inst_event.input_tensors[0].shape))]
            output_tensors = []
            for tensor in inst_event.output_tensors or []:
                tensor_ir = self.convert_tensor(tensor, gm_address=gm_address)
                if gm_address is None and (tensor.name, tensor.mem_loc) not in self.regions:
                    tensor_ir.name = f"{tensor_ir.name}_GM_STORE"
                output_tensors.append(tensor_ir)
            task.body.append(OpNode(op_code=TileOpCode.COPY, inputs=input_tensors, outputs=output_tensors,
                                    attrs=inst_event.attrs.get('attributes')))
            return
        typed = isinstance(inst_event, TypedEvent)
        op_type = (inst_event.tile_opcode if typed else
                   TileOpCode.NULL_OP if '(raw)' in inst_event.inst_name else
                   self.opcodes.get(inst_event.raw_inst_name, TileOpCode.NULL_OP))
        op_type = inst_event.attrs.get('op_code', op_type)
        attrs = {}
        if typed and 'independent_reductions' in inst_event.attrs:
            attrs.update(axis=inst_event.attrs['axis'], independent_reductions=True)
        attrs.update(inst_event.attrs.get('attributes', {}))
        if typed:
            # Explicit TTIR operand types override earlier raw-event guesses.
            for tensor in inst_event.input_tensors:
                previous = self.all_tensors.get(tensor.name)
                if previous is not None:
                    previous.shape = list(tensor.shape)
                    previous.d_type = tensor.d_type
        input_tensors = self._parse_tensors(inst_event.input_tensors, task)
        output_tensors = self._parse_tensors(inst_event.output_tensors, flush_tensor=True)
        if typed and inst_event.raw_inst_name == 'arith.xori':
            # a XOR b == (a OR b) AND NOT(a AND b); no XOR TileOp exists.
            result = output_tensors[0]
            temps = [TensorRef(f"{result.name}__xor_{suffix}", list(result.shape), result.dtype, result.mem_loc)
                     for suffix in ('or', 'and', 'not')]
            task.body.extend([
                OpNode(TileOpCode.BITWISE_OR, input_tensors, [temps[0]]),
                OpNode(TileOpCode.BITWISE_AND, input_tensors, [temps[1]]),
                OpNode(TileOpCode.BITWISE_NOT, [temps[1]], [temps[2]]),
                OpNode(TileOpCode.BITWISE_AND, [temps[0], temps[2]], output_tensors),
            ])
        else:
            task.body.append(OpNode(op_code=op_type, inputs=input_tensors, outputs=output_tensors,
                                    attrs=attrs))

    def _parse_segment_ops(self, lines: list[str], start_line: int, end_line: int) -> list[OpNode]:
        if start_line > end_line:
            return []
        seg_events = [event for event in self._inst_events
                      if start_line <= event.attrs['line'] <= end_line]
        self._event_cursor += len(seg_events)
        seg_task = TaskNode(name='ttir_segment')
        self._build_op_irs_from_events(seg_events, seg_task)
        return seg_task.body

    @staticmethod
    def _infer_loop_body_start(lines: list[str], start_line: int) -> int:
        line = lines[start_line].strip()
        if line.endswith('{'):
            return start_line + 1
        if start_line + 1 < len(lines) and lines[start_line + 1].strip().startswith('{'):
            return start_line + 2
        return start_line + 1

    def _build_body_with_loops(self, lines: list[str], all_loops: dict, loop_ids: list[int], start_line: int, end_line: int):
        body = []
        sorted_loop_ids = sorted(loop_ids, key=lambda x: all_loops[x]['start_line'])
        cursor = start_line
        for loop_id in sorted_loop_ids:
            loop = all_loops[loop_id]
            loop_start, loop_end = loop['start_line'], loop['end_line']
            if cursor <= loop_start - 1:
                body.extend(self._parse_segment_ops(lines, cursor, loop_start - 1))

            for_range = VarRef(
                name=ttir_symbol_name(loop['variable']),
                value=RangeRef(
                    start=self._str_to_expr_ir(loop['start_formula']),
                    end=self._str_to_expr_ir(loop['end_formula']),
                    step=self._str_to_expr_ir(loop['step_formula'])
                )
            )

            child_ids = loop.get('child', [])
            body_start = self._infer_loop_body_start(lines, loop_start)
            body_end = loop_end - 1
            if body_start > body_end:
                loop_body = []
            else:
                loop_body = self._build_body_with_loops(lines, all_loops, child_ids, body_start, body_end)

            control = self.controls.get(loop_start, {})
            if not child_ids and not control.get('single_iteration'):
                loop_task = TaskNode(name='ttir_leaf_loop', body=list(loop_body))
                self._add_host_op(loop_task, for_range)
                loop_body = loop_task.body

            return_value = loop.get('return_value')
            if return_value is not None:
                yield_data_list = loop.get('yield_data') or []
                yield_tensor_ir = [self.convert_tensor(self.all_tensors[yield_data])
                                   for yield_data in yield_data_list if yield_data in self.all_tensors]
                if yield_tensor_ir:
                    return_tensor_ir = TensorRef(return_value, yield_tensor_ir[0].shape, yield_tensor_ir[0].dtype,
                                                yield_tensor_ir[0].mem_loc)
                    loop_body.append(OpNode(op_code=TileOpCode.NULL_OP, inputs=yield_tensor_ir, outputs=[return_tensor_ir]))

            if control.get('single_iteration'):
                body.extend(loop_body)
            else:
                body.append(ForNode(index=for_range, body=loop_body))
            cursor = loop_end + 1

        if cursor <= end_line:
            body.extend(self._parse_segment_ops(lines, cursor, end_line))
        return body

    def _parse_ttir_nodes(self) -> list[TaskNode]:
        parsed = {}
        self._inst_events = extract_arith_operations_as_tensor_data(
            self.mlir_code, entry=getattr(self.param, 'entry', None), context=parsed,
            operation_parser=parse_typed_operation, region_parser=parse_typed_region)
        if getattr(self.param, 'grid', None) is not None:
            return self._specialize_launch(parsed)
        self.context, self.properties, self.regions = enrich_events(
            self._inst_events, parsed, bindings=getattr(self.param, 'bindings', None))
        self.mlir_code = parsed['code']
        self.controls = {control['line']: control for control in parsed['controls'] if control['kind'] == 'enter'}
        return self._build_structured_task()

    def _engineering_nodes(self, dynamic_shape):
        if (getattr(self.param, 'entry', None) is not None or getattr(self.param, 'grid', None) is not None
                or getattr(self.param, 'bindings', None) or getattr(self.param, 'tensor_inputs', None)):
            raise ValueError('For entry, grid, bindings or tensor_inputs, use predict_ttir()')
        lowered = lower_while_loops(self.mlir_code, dynamic_shape)
        if _WHILE_HEADER.search(lowered.text):
            raise NotImplementedError('Unsupported scf.while syntax after counted-loop normalization')
        self.mlir_code = lowered.text
        self.scalar_carries = lowered.scalar_carries
        self.scalar_assignments = lowered.scalar_assignments
        self._inst_events = extract_engineering_events(self.mlir_code)
        leading_lines = self.mlir_code[:len(self.mlir_code) - len(self.mlir_code.lstrip())].count('\n')
        for event in self._inst_events:
            event.attrs['line'] = event.source_line - leading_lines - 1
            event.source_line = lowered.source_lines[event.source_line - 1]
        self.controls = {}
        self.opcodes = ENG_OPCODES
        return self._build_structured_task('ttir_out_task')

    def _build_structured_task(self, name='triton_program'):
        self._event_cursor = 0
        layout = get_loop_layout(self.mlir_code, self.sim_config.aiv_core_num)
        lines = layout['lines']
        module_start, module_end = layout['module_start'], layout['module_end']
        out_task = TaskNode(name=name)
        all_loops = layout['all_loops']
        for line, control in self.controls.items():
            if line in all_loops and 'bounds' in control:
                for position, key in enumerate(('start_formula', 'end_formula', 'step_formula')):
                    # Keep the engineering loop analyzer's SSA formula when
                    # enriched semantics cannot express this integer bound.
                    if position not in control.get('unresolved_bounds', ()):
                        all_loops[line][key] = str(control['bounds'][position])
        top_level_loops = layout['top_level_loops']
        if all_loops and top_level_loops:
            out_task.body = self._build_body_with_loops(
                lines, all_loops, top_level_loops, module_start, module_end)
        else:
            out_task.body = self._parse_segment_ops(lines, module_start, module_end)
        if self._event_cursor != len(self._inst_events):
            raise ValueError('TTIR event consumption is not aligned with loop regions')
        return [out_task]

    def _specialize_launch(self, parsed):
        grid=list(self.param.grid)
        if not 1<=len(grid)<=3 or any(type(n) is not int or n<1 for n in grid):
            raise ValueError('Launch grid requires one to three positive integers')
        grid += [1]*(3-len(grid))
        if math.prod(grid)>4096:
            raise ValueError('Concrete launch specialization is limited to 4096 programs')
        task=TaskNode(name='triton_launch', indices=[VarRef('ttir_program',RangeRef(0,math.prod(grid),1))])
        diagnostics = []
        template=self._inst_events
        # x is the fastest-varying launch coordinate.
        for ordinal, (z,y,x) in enumerate(product(range(grid[2]),range(grid[1]),range(grid[0]))):
            bindings=dict(self.param.bindings)
            for axis,pid,n in zip('xyz',(x,y,z),grid):
                for key,value in (('program_id.'+axis,pid),('num_programs.'+axis,n)):
                    if key in bindings and bindings[key]!=value:
                        raise ValueError('Explicit program binding conflicts with launch grid: '+key)
                    bindings[key]=value
            events=deepcopy(template)
            unknown_types = unrepresented_source_types(events)
            if unknown_types:
                raise UnsupportedTTIR(f'Unrepresented TTIR source types: {unknown_types}')
            semantics = SpecializedSemantics(events, deepcopy(parsed), bindings, self.param.tensor_inputs)
            context = semantics.run()
            if ordinal == 0:
                self.context = context
            diagnostics.extend(dict(d, program=ordinal) for d in context['diagnostics'])
            prefix=f'p{ordinal}_'
            # Local allocations are per-program; GM allocation names stay shared.
            self.properties.update({prefix+k:v for k,v in semantics.value_properties.items()})
            for (name,mem),region in semantics.regions.items():
                value=deepcopy(region)
                if mem!='GM':value['name']=prefix+value['name']
                local=value.get('physical_address',{}).get('hivm_local_view')
                if local:local['root']=prefix+local['root']
                self.regions[(prefix+name,mem)]=value
            for event in events:
                for attr in ('input_tensors','output_tensors'):
                    setattr(event,attr,[replace(t,name=prefix+t.name) for t in getattr(event,attr) or []])
                for attr in ('address_reads', 'control_reads'):
                    if attr in event.attrs:
                        event.attrs[attr] = [replace(t, name=prefix+t.name) for t in event.attrs[attr]]
            segment=TaskNode(name=f'program_{ordinal}')
            self.all_tensors={}
            self._build_op_irs_from_events(events,segment)
            task.body.append(IfNode(f'ttir_program == {ordinal}',segment.body))
        self.context['diagnostics'] = diagnostics
        return [task]

    def parse_ttir_mir(self, dynamic_shape=None) -> Module:
        triton = self.sim_config.costmodel.is_triton
        nodes = self._parse_ttir_nodes() if triton else self._engineering_nodes(dynamic_shape)
        module = adaptor_nodes_to_mir(self.context['entry'] if triton else 'TTIR', nodes)

        def source_ops(body):
            for node in body:
                if isinstance(node, (TaskNode, ForNode)):
                    yield from source_ops(node.body)
                elif isinstance(node, IfNode):
                    yield from source_ops(node.then_body)
                    yield from source_ops(node.else_body)
                else:
                    yield node
        source_nodes = list(source_ops(nodes))
        source_iter = iter(source_nodes)

        def attach_effects(body):
            for index, op in enumerate(body):
                if isinstance(op, ForOp):
                    key = '%' + op.index.name.removeprefix('ttir_')
                    if key in self.scalar_carries:
                        body[index] = op = replace(op, scalar_carries=tuple(
                            ScalarCarry(ttir_symbol_name(name), self._str_to_expr_ir(initial),
                                        self._str_to_expr_ir(yielded), ttir_symbol_name(result))
                            for name, initial, yielded, result in self.scalar_carries[key]))
                if isinstance(op, (TaskOp, ForOp)):
                    attach_effects(op.body)
                elif isinstance(op, IfOp):
                    attach_effects(op.then_body)
                    attach_effects(op.else_body)
                elif isinstance(op, MirOp):
                    reads = self._dependency_reads.get(id(next(source_iter)), [])
                    # Keep the transfer destination last: COPY pipeline
                    # classification uses its first and last memory effects.
                    op.effects[-1:-1] = [Effect.read(region) for region in reads]
        attach_effects(module.funcs[0].body)
        if triton:
            module.attrs['ttir_context'] = self.context
            annotate_mir(module, self.properties, [self._locations.get(id(node), {}) for node in source_nodes])
        return module


def build_mir_from_ttir(mlir_code: str, param, backend_config: ResolvedBackend, dynamic_shape=None) -> Module:
    return TTIRToIrBuilder(mlir_code, param, backend_config).parse_ttir_mir(dynamic_shape)
