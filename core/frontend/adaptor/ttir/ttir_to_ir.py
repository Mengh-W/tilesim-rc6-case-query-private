# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import ast
from dataclasses import replace
import re
from typing import List

from core.arch import ArchFamily
from core.common.tile_op_enum import TileOpCode
from core.common.backend_config import ResolvedBackend
from core.frontend.adaptor.ttir.events import TensorData
from core.common.entity import DType, MemLoc
from core.frontend.adaptor.ttir.structure import find_module_body_lines, get_loop_layout
from core.frontend.adaptor.ttir.ttir_utils import init_logger
from core.frontend.ir.mir.core import Module, SourceLoc, MirOp, ForOp
from core.frontend.ir.mir.scalar import ScalarAssign, ScalarCarry
from core.frontend.adaptor.mir_utils import ForNode, OpNode, RangeRef, TaskNode, TensorRef, VarRef, adaptor_nodes_to_mir

from core.frontend.adaptor.ttir.typed_events import TypedEvent, extract_engineering_events
from core.frontend.adaptor.ttir.while_lowering import lower_while_loops

logger = init_logger()

ttir_to_tile_op = {
    'arith.addi': TileOpCode.ADD,
    'arith.addf': TileOpCode.ADD,
    'arith.muli': TileOpCode.MUL,
    'arith.cmpi': TileOpCode.NOT_EQUAL,
    'arith.cmpf': TileOpCode.GREATER_EQUAL,
    'arith.select': TileOpCode.SELECT,
    'arith.maxnumf': TileOpCode.MAX,
    'arith.divf': TileOpCode.DIV,
    'math.exp': TileOpCode.EXP,
    'arith.subf': TileOpCode.SUB,
    'tensor.insert_slice': TileOpCode.COPY,
    'tt.reduce_add': TileOpCode.REDUCE_SUM,
    'tt.reduce_max': TileOpCode.REDUCE_MAX,
    'tt.broadcast': TileOpCode.BROADCAST,
    'tt.dot': TileOpCode.GEMM,
    'tt.trans': TileOpCode.TRANSPOSE,
    'arith.mulf': TileOpCode.MUL,
    'arith.truncf': TileOpCode.CAST,
    'math.log2': TileOpCode.LOG
}


def ttir_symbol_name(name: str) -> str:
    """Map TTIR SSA names (including numeric names) to execution identifiers."""
    return "ttir_" + name.lstrip('%')


class TTIRToIrBuilder:
    def __init__(self, mlir_code: str, param, sim_config, source_lines=None, scalar_carries=None, scalar_assignments=None):
        self.mlir_code = mlir_code
        self.source_lines = source_lines
        self.scalar_carries = scalar_carries or {}
        self.scalar_assignments = scalar_assignments or {}
        self.param = param
        self.sim_config = sim_config
        self.task_id = 0
        self.nodes = []
        self.all_tensors = {}
        self._inst_events = []
        self._event_cursor = 0

    def _is_memloc_coretype_different(self, memloc_1, memloc_2):
        aiv_set = {'UB'}
        aic_set = {'L1', 'L0C'}
        return (memloc_1 in aiv_set and memloc_2 in aic_set) or (memloc_2 in aiv_set and memloc_1 in aic_set)

    def convert_tensor(self, tensor: TensorData) -> TensorRef:
        """将TensorData转换成TensorRef"""
        tensor_shape = list(tensor.shape)
        tensor_dtype = DType.from_str(tensor.d_type)
        tensor_mem_loc = MemLoc.from_str(tensor.mem_loc)
        return TensorRef(tensor.name, tensor_shape, tensor_dtype, tensor_mem_loc)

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
                tensor_ir.name = new_tensor_name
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
            before = len(task.body)
            self._build_single_inst_event(inst_event, task)
            loc = SourceLoc(str(getattr(self.param, "ttir_path", None) or "<TTIR>"),
                            getattr(inst_event, "source_line", None))
            for node in task.body[before:]:
                if isinstance(node, OpNode):
                    node.loc = loc

    def _build_single_inst_event(self, inst_event, task):
        if inst_event.raw_inst_name == 'tilesim.runtime':
            name = inst_event.output_tensors[0].name
            if name in self.scalar_assignments:
                task.body.append(MirOp(op='ts.null_op', scalar_effect=ScalarAssign(
                    ttir_symbol_name(name), self._str_to_expr_ir(self.scalar_assignments[name]))))
            return
        if inst_event.raw_inst_name == 'tt.load':
            self._parse_tensors(inst_event.input_tensors, task, flush_tensor=True)
            self._parse_tensors(inst_event.output_tensors, task)
            return
        if inst_event.raw_inst_name == 'tt.store':
            input_tensors = self._parse_tensors(inst_event.input_tensors, task)
            output_tensors = []
            for tensor in inst_event.output_tensors or []:
                tensor_ir = self.convert_tensor(tensor)
                tensor_ir.name = f"{tensor_ir.name}_GM_STORE"
                output_tensors.append(tensor_ir)
            task.body.append(OpNode(op_code=TileOpCode.COPY, inputs=input_tensors, outputs=output_tensors))
            return
        typed = isinstance(inst_event, TypedEvent)
        op_type = (inst_event.tile_opcode if typed else
                   TileOpCode.NULL_OP if '(raw)' in inst_event.inst_name else
                   ttir_to_tile_op.get(inst_event.raw_inst_name, TileOpCode.NULL_OP))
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
                                    attrs=inst_event.attrs if typed else None))

    def _parse_segment_ops(self, lines: list[str], start_line: int, end_line: int) -> list[OpNode]:
        if start_line > end_line:
            return []
        seg_event_num = len(extract_engineering_events(self.mlir_code, lines, start_line, end_line))
        seg_events = self._inst_events[self._event_cursor: self._event_cursor + seg_event_num]
        self._event_cursor += seg_event_num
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

            if not child_ids:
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

            body.append(ForNode(index=for_range, body=loop_body))
            cursor = loop_end + 1

        if cursor <= end_line:
            body.extend(self._parse_segment_ops(lines, cursor, end_line))
        return body

    def _parse_ttir_nodes(self) -> list[TaskNode]:
        # eng侧需要按module完整内容构建IR，因此使用module范围的全量event流
        if re.search(r'(?m)^\s*(?:%[^=\n]+\s*=\s*)?scf\.while\b', self.mlir_code):
            raise NotImplementedError(
                "Unsupported scf.while syntax after counted-loop normalization")
        self._inst_events = extract_engineering_events(self.mlir_code)
        if self.source_lines is not None:
            for event in self._inst_events:
                event.source_line = self.source_lines[event.source_line - 1]
        self._event_cursor = 0

        lines = self.mlir_code.strip().split('\n')
        module_start, module_end = find_module_body_lines(self.mlir_code)
        out_task = TaskNode(name='ttir_out_task')
        layout = get_loop_layout(self.mlir_code, self.sim_config.aiv_core_num)
        all_loops = layout['all_loops']
        top_level_loops = layout['top_level_loops']
        if all_loops and top_level_loops:
            out_task.body = self._build_body_with_loops(
                lines, all_loops, top_level_loops, module_start, module_end
            )
        else:
            out_task.body = self._parse_segment_ops(lines, module_start, module_end)

        # 防御性检查：确保event消费完毕
        if self._event_cursor != len(self._inst_events):
            logger.warning(f"TTIR event消费未对齐: consumed={self._event_cursor}, total={len(self._inst_events)}")
        return [out_task]

    def parse_ttir_mir(self) -> Module:
        module = adaptor_nodes_to_mir("TTIR", self._parse_ttir_nodes())
        def attach(nodes):
            for index, node in enumerate(nodes):
                if isinstance(node, ForOp):
                    carries = self.scalar_carries.get('%' + node.index.name.removeprefix('ttir_'), ())
                    nodes[index] = node = replace(node, scalar_carries=tuple(
                        ScalarCarry(ttir_symbol_name(name), self._str_to_expr_ir(initial),
                                    self._str_to_expr_ir(yielded), ttir_symbol_name(result))
                        for name, initial, yielded, result in carries))
                if hasattr(node, 'body'):
                    attach(node.body)
        for func in module.funcs:
            attach(func.body)
        return module


def build_mir_from_ttir(mlir_code: str, param, backend_config: ResolvedBackend, dynamic_shape=None) -> Module:
    lowered = lower_while_loops(mlir_code, dynamic_shape)
    ir_builder = TTIRToIrBuilder(lowered.text, param, backend_config, lowered.source_lines,
                                 lowered.scalar_carries, lowered.scalar_assignments)
    return ir_builder.parse_ttir_mir()
