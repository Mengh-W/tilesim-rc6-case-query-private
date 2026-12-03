# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""HIVM MLIR adaptor.

The production adaptor path lowers HIVM MLIR to TS-MIR directly.
"""
import re
import math

from core.frontend.adaptor.hivm.affine_expr import affine_expr_to_python
from core.frontend.adaptor.hivm.strided_metadata import extract_metadata
from core.frontend.adaptor.hivm.vector_ops import VECTOR_OPS, lower_vector, register_bitcast
from core.frontend.adaptor.hivm.vf_memory import vector_memory_effects
from core.frontend.adaptor.hivm import gm_address, local_address

from core.common.static_expr import eval_static_expr
from core.frontend.adaptor.hivm.hivm_parser import _scope_vector_function_lines
from typing import Optional

from core.common.backend_config import ResolvedBackend
from core.common.entity import DType, MemLoc, CoreType, CoreUnit
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.core import Module, SourceLoc
from core.frontend.ir.mir.effects import Effect
from core.frontend.adaptor.mir_utils import _lower_op, tensor_to_region
from core.frontend.adaptor.mir_utils import IfNode, ForNode, OpNode, RangeRef, TaskNode, TensorRef, VarRef, adaptor_nodes_to_mir
from core.frontend.adaptor.hivm.hivm_op_mapping import hivm_op_to_tileopcode, is_sync_op
from core.frontend.adaptor.hivm.hivm_parser import (
    parse_memref, parse_for_loop, parse_func_def, parse_constant,
    extract_hivm_instruction, parse_instruction_operands, parse_dtype,
    extract_operand_type_pairs, parse_arith_operation, get_arith_op_tile_code,
    parse_sync_flag_instruction, parse_vector_function_call, parse_vector_function_instructions,
    parse_function_call, ForLoopInfo, FuncInfo, FunctionCallInfo, ArithOpInfo, SyncFlagInfo
)
from core.frontend.adaptor.hivm.hivm_utils import clean_mlir_line, get_core_type_from_hivm
from core.common.log_format import logging

logger = logging.getLogger(__name__)


class _LocatedLine(str):
    """Keep original coordinates while parser helpers trim and slice lines."""
    def __new__(cls, text, source_line):
        value = super().__new__(cls, text)
        value.source_line = source_line
        return value

    def strip(self, chars=None):
        return _LocatedLine(super().strip(chars), self.source_line)


class HIVMToIrBuilder:
    """
    HIVM MLIR转换器

    解析HIVM MLIR格式，生成 adaptor parser nodes，并可直接lower到TS-MIR。
    """

    def __init__(self, mlir_code: str, param, backend_config: ResolvedBackend, *, full_grid=False):
        """
        初始化HIVM IR构建器

        Args:
            mlir_code: HIVM MLIR代码字符串
            param: 额外参数
            backend_config: 后端配置
        """
        self.mlir_code = mlir_code
        self.param = param
        self.backend_config = backend_config
        self.full_grid = full_grid
        self.nodes: list[TaskNode] = []

        # 变量注册表：存储所有定义的变量
        self.var_registry: dict[str, any] = {}  # 变量名 -> 值
        self._gm_parameter_names = set()
        self._metadata_sequence = 0
        self.tensor_registry: dict[str, TensorRef] = {}  # 张量名 -> TensorRef
        # 张量源映射：追踪张量来自哪个源张量（用于解析动态形状）
        self.tensor_source_map: dict[str, str] = {}  # 目标张量名 -> 源张量名
        # Canonical scalar expressions let equivalent dynamic synchronization
        # flags match across AIC/AIV functions even when their SSA result names
        # differ (for example ``%22`` vs ``%26`` for ``loop_index + 1``).
        self.scalar_expr_registry: dict[str, str] = {}
        self.scalar_memory = {}
        self.local_scalar_memory = {}
        self.shared_state = False
        self._cooperative_mix_entries = set()
        self.shared_pointers = {}
        self.affine_maps = dict(re.findall(r'(?m)^[ \t]*(#[\w.-]+)\s*=\s*affine_map<(.*?)>\s*$', mlir_code))
        self.tensor_data = {('%' + k.lstrip('%')): v for k,v in (getattr(param, 'tensor_data', {}) or {}).items()}

        # 当前处理的函数信息
        self.current_core_type: CoreType = CoreType.MIX
        self.current_func_name: str = ""
        self.current_func_attrs: dict = {}
        self.vector_functions: dict[str, FuncInfo] = {}
        self.functions: dict[str, FuncInfo] = {}
        self._call_sequence = 0
        self._call_stack: list[str] = []

        self.input_bindings = {}
        # 从 param.input_dict 初始化变量注册表
        if param is not None and hasattr(param, 'input_dict') and param.input_dict:
            for key, value in param.input_dict.items():
                # 确保key以%开头
                if not key.startswith('%'):
                    key = f'%{key}'
                self.var_registry[key] = value
                self.input_bindings[key] = value

    def parse_nodes(self) -> list[TaskNode]:
        """
        解析HIVM MLIR代码，生成 parser task nodes

        Returns:
            TaskNode节点列表
        """
        self.nodes = []
        lines = [_LocatedLine(clean_mlir_line(line), number)
                 for number, line in enumerate(self.mlir_code.split('\n'), 1)]
        lines = [line for line in lines if line]  # 移除空行

        functions = []
        i = 0
        while i < len(lines):
            line = lines[i]

            # 解析函数定义
            if line.startswith('func.func'):
                func_info = parse_func_def(lines, i)
                if func_info:
                    functions.append(func_info)
                    i = func_info.end_line_idx + 1
                    continue

            # 解析常量定义
            const_info = parse_constant(line)
            if const_info:
                var_name, value, dtype = const_info
                self.var_registry[var_name] = value
                i += 1
                continue

            i += 1

        # VF definitions are sibling functions in a module-scope dump. Index
        # them before parsing callers because definitions may appear in either
        # order, and do not emit them as independent hardware tasks.
        self.functions = {func.name: func for func in functions}
        self.vector_functions = {
            func.name: func for func in functions if func.attrs.get('vector_function')
        }
        entry_functions = [func for func in functions if func.attrs.get('entry')]
        if not entry_functions:
            entry_functions = [
                func for func in functions
                if func.body_lines and not func.attrs.get('vector_function')
            ]
        # A MIX launch needs directed FIFO synchronization even without SSBuffer.
        # Match both entry names and core types; an isolated or ordinary AIV entry
        # must not be replicated into two lanes merely because it uses a flag.
        mix_pairs = {}
        for entry in entry_functions:
            match = re.fullmatch(r"(.+)_mix_(aic|aiv)", entry.name)
            if match and get_core_type_from_hivm(entry.attrs) == (CoreType.AIC if match[2] == "aic" else CoreType.AIV):
                mix_pairs.setdefault(match[1], {})[match[2]] = entry.name
        self._cooperative_mix_entries = {
            name for pair in mix_pairs.values() if set(pair) == {"aic", "aiv"}
            for name in pair.values()
        }
        for func_info in entry_functions:
            if not func_info.attrs.get('vector_function') and func_info.body_lines:
                self._parse_function(func_info)

        if self.full_grid or self.backend_config.eval_config.l2_cache.shared_mode != "representative":
            for task in self.nodes:
                count = 1
                if self.full_grid:
                    count = task.attrs.get("logical_block_num")
                    if type(count) is not int or count < 1:
                        raise ValueError("Full-grid analysis requires a concrete positive logical_block_num")
                    task.attrs["hivm_full_grid"] = True
                task.indices = [*task.indices, VarRef("hivm_block_idx", RangeRef(0, count))]
                task.attrs["hivm_dynamic_block_idx"] = True
        return self.nodes

    def parse_mir(self) -> Module:
        nodes = self.parse_nodes()
        # Only this adaptor knows the source's physical local-view contract.
        # Shared TensorRef conversion must also accept RangeRef/dynamic shapes.
        from .local_address import descriptor
        def empty_copy(node):
            if not isinstance(node, OpNode) or node.op_code != TileOpCode.COPY:
                return False
            if any(key in (node.attrs or {}) for key in ('hivm_metadata_copy', 'hivm_scalar_assign')):
                return False
            tensors = [*node.inputs, *node.outputs]
            if not node.inputs or not node.outputs or not all(isinstance(t, TensorRef) for t in tensors):
                return False
            for tensor in tensors:
                try:
                    shape = [eval_static_expr(str(dim)) for dim in tensor.shape]
                except (ValueError, TypeError, NameError, SyntaxError):
                    return False
                if not all(type(dim) is int and dim >= 0 for dim in shape) or 0 not in shape:
                    return False
            return True

        def prepare(node):
            for obj in [*getattr(node, 'inputs', []), *getattr(node, 'outputs', [])]:
                if isinstance(obj, TensorRef) and obj.mem_loc in {MemLoc.UB, MemLoc.L1, MemLoc.L0A, MemLoc.L0B, MemLoc.L0C}:
                    obj.physical_address = {**(obj.physical_address or {}), 'hivm_local_view': descriptor(obj)}
            for field in ('body', 'then_body', 'else_body'):
                if hasattr(node, field):
                    setattr(node, field, [prepare(child) for child in getattr(node, field) if not empty_copy(child)])
            if isinstance(node, OpNode) and (node.attrs or {}).get('_hivm_vector_scratch'):
                scratch = node.attrs.pop('_hivm_vector_scratch')
                lowered = _lower_op(node, {})
                for tensor in scratch:
                    tensor.physical_address = {**(tensor.physical_address or {}),
                                               'hivm_local_view': descriptor(tensor)}
                    lowered.effects.append(Effect.read_write(tensor_to_region(tensor)))
                return lowered
            if isinstance(node, OpNode) and (node.attrs or {}).get('_hivm_vf_call'):
                from .vf_lowering import _lower_hivm_vf_call
                return _lower_hivm_vf_call(node, {})
            if isinstance(node, OpNode) and any(key in (node.attrs or {}) for key in ('hivm_metadata_copy', 'hivm_scalar_assign')):
                scalar_attrs = {key: node.attrs.pop(key) for key in ('hivm_metadata_copy', 'hivm_scalar_assign') if key in node.attrs}
                lowered = _lower_op(node, {})
                lowered.attrs.update(scalar_attrs)
                return lowered
            return node
        module = adaptor_nodes_to_mir("HIVM", [prepare(node) for node in nodes])
        from .scalar_mir import normalize_scalar_control
        normalize_scalar_control(module)
        return module

    def _parse_function(self, func_info: FuncInfo):
        """
        解析函数定义，生成TaskNode

        Args:
            func_info: 函数信息
        """
        self.current_func_name = func_info.name
        self.current_func_attrs = dict(func_info.attrs)
        # shared_state is the legacy cooperative-executor switch, not a test
        # that SSBuffer instructions must be present in every MIX kernel.
        self.shared_state = (func_info.name in self._cooperative_mix_entries
                             or any('!llvm.ptr<11>' in line for line in func_info.body_lines))
        self.shared_pointers = {}
        self.current_core_type = get_core_type_from_hivm(func_info.attrs)

        # 保存当前变量注册表状态（只保存 input_dict 中的值和常量）
        # 这样每个函数都能独立计算自己的变量值
        saved_var_registry = {}
        for key, value in self.var_registry.items():
            # 只保存函数参数和常量定义
            if key.startswith('%arg') or key.startswith('%c'):
                saved_var_registry[key] = value

        # 保存当前tensor注册表状态（每个函数独立处理自己的tensor）
        saved_tensor_registry = dict(self.tensor_registry)
        saved_tensor_source_map = dict(self.tensor_source_map)
        saved_scalar_expr_registry = dict(self.scalar_expr_registry)
        self.scalar_expr_registry = {}

        # 创建TaskNode
        task_name = f"{func_info.name}_task"
        task = TaskNode(name=task_name)
        task.attrs['hivm_strict_semantics'] = True
        if self.shared_state:
            task.attrs['hivm_shared_state'] = True
            task.attrs['hivm_mix_launch'] = re.sub(r'_mix_(aic|aiv)$', '', func_info.name)
            if self.current_core_type == CoreType.AIV:
                task.indices = [VarRef('hivm_sub_block_idx', RangeRef(0, self.backend_config.aiv_lanes_per_group))]

        # Hardware profiling can provide the exact launch occupancy.  Keep it
        # as task metadata: the HiVM text describes one core's program, so the
        # program itself must not be replicated merely to model aggregate GM
        # bandwidth.
        for attr_name in ("launch_aic_core_count", "launch_aiv_core_count"):
            value = getattr(self.param, attr_name, None) if self.param is not None else None
            if value is not None:
                task.attrs[attr_name] = max(0, int(value))

        # Only entry ABI parameters establish root allocation identities.
        self._gm_parameter_names = {name for name, _, _ in func_info.args}
        # 解析函数参数，创建输入张量
        for arg_name, arg_type, arg_attrs in func_info.args:
            if 'memref' in arg_type:
                tensor_ir = self._parse_memref_to_tensor(arg_type, arg_name)
                if tensor_ir:
                    self.tensor_registry[arg_name] = tensor_ir

        # 解析函数体（直接填充到 task.body，保持函数体同层级语句完整顺序）
        self.local_scalar_memory = {}
        self.scalar_memory = {k: ('hivm_data_' + k.lstrip('%'), '0', ['1']) for k in self.tensor_data}
        bindings = dict(self.input_bindings)
        body_lines = _scope_vector_function_lines(
            func_info.body_lines, scope_ifs=self.shared_state, bindings=bindings)
        self.var_registry.update(bindings)
        self._parse_function_body(body_lines, task)

        # 设置TaskNode的核类型
        task.core_type = self.current_core_type

        self.nodes.append(task)

        # 恢复变量注册表状态（为下一个函数准备）
        self.var_registry = saved_var_registry
        # 恢复tensor注册表状态（为下一个函数准备）
        self.tensor_registry = saved_tensor_registry
        self.tensor_source_map = saved_tensor_source_map
        self.scalar_expr_registry = saved_scalar_expr_registry

    def _parse_function_body(self, body_lines: list[str], task: TaskNode) -> TaskNode:
        """
        解析函数体

        Args:
            body_lines: 函数体行列表
            task: 当前TaskNode

        Returns:
            处理后的TaskNode
        """
        i = 0

        while i < len(body_lines):
            line = body_lines[i].strip()
            if self._handle_shared_instruction(line, task.body):
                i += 1
                continue
            if self._handle_scalar_store(line):
                i += 1
                continue

            logical_block = re.match(
                r'annotation\.mark\s+(%[\w.-]+)\s*\{\s*logical_block_num\s*\}',
                line,
            )
            if logical_block:
                value = self.var_registry.get(logical_block.group(1))
                if isinstance(value, (int, float)):
                    task.attrs["logical_block_num"] = max(1, int(value))
                else:
                    task.attrs["logical_block_num_expr"] = logical_block.group(1)
                i += 1
                continue

            if 'hivm.hir.get_sub_block_idx' in line:
                # A mixed AIV entry executes one vector lane per sub-block.
                # A5 exposes two AIV lanes for each AIC/CV group.
                task.attrs["uses_sub_block_idx"] = True

            vf_call = parse_vector_function_call(line)
            if vf_call:
                task.body.append(self._attribute_call(self._parse_vector_function_call(vf_call), line))
                i += 1
                continue

            function_call = parse_function_call(line)
            if function_call:
                task.body.extend(self._attribute_call(self._parse_function_call(function_call), line))
                i += 1
                continue

            # 解析常量定义
            const_info = parse_constant(line)
            if const_info:
                var_name, value, dtype = const_info
                self.var_registry[var_name] = value
                i += 1
                continue

            # 解析scf.for循环
            if re.search(r'\bscf\.while\b', line):
                while_node, while_end = self._parse_scalar_while(body_lines, i)
                task.body.append(while_node)
                i = while_end + 1
                continue

            if self._is_scf_for(line):
                for_info = parse_for_loop(body_lines, i)
                if for_info:
                    for_ir = self._parse_scf_for(for_info, task)
                    if for_ir:
                        task.body.append(for_ir)
                    i = for_info.end_line_idx + 1
                    continue

            if self._is_scf_if(line):
                if_node, end_idx = self._parse_scf_if(body_lines, i)
                if if_node:
                    task.body.append(if_node)
                    i = end_idx + 1
                    continue

            # 解析HIVM指令
            hivm_inst = extract_hivm_instruction(line)
            if hivm_inst:
                op_ir = self._parse_hivm_instruction(line)
                if op_ir:
                    task.body.extend(op_ir if isinstance(op_ir, list) else [op_ir])
                i += 1
                continue

            # 解析arith操作 (如 arith.addi, arith.muli 等)
            arith_op_info = parse_arith_operation(line)
            if arith_op_info:
                op_ir = self._parse_arith_instruction(arith_op_info)
                if op_ir:
                    task.body.extend(op_ir if isinstance(op_ir, list) else [op_ir])
                i += 1
                continue

            # 解析其他赋值语句
            if '=' in line and not line.startswith('}'):
                self._parse_assignment(line)
                i += 1
                continue

            i += 1

        return task

    def _parse_scf_for(self, for_info: ForLoopInfo, task: TaskNode) -> Optional[ForNode]:
        """
        解析scf.for循环，生成ForNode

        Args:
            for_info: 循环信息
            task: 当前TaskNode

        Returns:
            ForNode对象
        """
        # 解析循环范围
        lower_bound = self._parse_bound(for_info.lower_bound)
        upper_bound = self._parse_bound(for_info.upper_bound)
        step = self._parse_bound(for_info.step)

        # 创建循环变量
        iter_var_name = self._python_symbol(for_info.iter_var)
        range_ir = RangeRef(
            start=lower_bound,
            end=upper_bound,
            step=step
        )
        for_range = VarRef(name=iter_var_name, value=range_ir)

        # Bind loop-carried block arguments to their initial SSA values while
        # parsing the body.  This preserves tensor aliases and scalar
        # expressions used to size copies in reduction-style loops.
        saved_iter_values = {
            name: (
                self.var_registry.get(name),
                self.tensor_registry.get(name),
                self.tensor_source_map.get(name),
                self.scalar_expr_registry.get(name),
            )
            for name in for_info.iter_args
        }
        memory_initial = dict(self.local_scalar_memory)
        for cell in memory_initial:
            self.local_scalar_memory[cell] = f'{self._python_symbol(cell)}_in_{iter_var_name}'
        scalar_carries = {}
        local_carries = {}
        for iter_arg, init_value in zip(for_info.iter_args, for_info.iter_arg_inits):
            if init_value in self.scalar_expr_registry or isinstance(self.var_registry.get(init_value), (int, float)):
                scalar_carries[iter_arg] = self._scalar_value_expr(init_value)
                self.var_registry.pop(iter_arg, None)
                self.scalar_expr_registry[iter_arg] = self._python_symbol(iter_arg)
            elif init_value in self.tensor_registry and self.tensor_registry[init_value].mem_loc not in (MemLoc.GM, MemLoc.L2, MemLoc.SHM):
                initial = self.tensor_registry[init_value]
                components = local_address.scalar_components(local_address.descriptor(initial))
                # Carry pointer identity/origin, keeping layout facts available
                # for reshape proofs. Verify layout invariance at the yield.
                names = {key: f'{self._python_symbol(iter_arg)}_view_{key}'
                         if key in ('root', 'byte_offset') else value
                         for key, value in components.items()}
                local_carries[iter_arg] = (components, names, initial)
                self.tensor_registry[iter_arg] = TensorRef(
                    name=iter_arg, shape=list(initial.shape), dtype=initial.dtype, mem_loc=initial.mem_loc,
                    physical_address={'hivm_local_view': local_address.carried_view(names, len(initial.shape))})
            else:
                self._alias_ssa_value(iter_arg, init_value)

        # 解析循环体
        body = []
        i = 0
        body_lines = for_info.body_lines
        yielded_values: list[str] = []

        while i < len(body_lines):
            line = body_lines[i].strip()
            if self._handle_shared_instruction(line, body):
                i += 1
                continue
            if self._handle_scalar_store(line):
                i += 1
                continue

            yield_match = re.match(r'scf\.yield(?:\s+(.*?))?(?:\s*:\s*.*)?$', line)
            if yield_match:
                yielded_values = re.findall(
                    r'%[\w.-]+(?:#[0-9]+)?', yield_match.group(1) or ''
                )
                i += 1
                continue

            vf_call = parse_vector_function_call(line)
            if vf_call:
                body.append(self._attribute_call(self._parse_vector_function_call(vf_call), line))
                i += 1
                continue

            function_call = parse_function_call(line)
            if function_call:
                body.extend(self._attribute_call(self._parse_function_call(function_call), line))
                i += 1
                continue

            # 嵌套循环
            if re.search(r'\bscf\.while\b', line):
                while_node, while_end = self._parse_scalar_while(body_lines, i)
                body.append(while_node)
                i = while_end + 1
                continue

            if self._is_scf_for(line):
                nested_for_info = parse_for_loop(body_lines, i)
                if nested_for_info:
                    nested_for_ir = self._parse_scf_for(nested_for_info, task)
                    if nested_for_ir:
                        body.append(nested_for_ir)
                    i = nested_for_info.end_line_idx + 1
                    continue

            if self._is_scf_if(line):
                if_node, end_idx = self._parse_scf_if(body_lines, i)
                if if_node:
                    body.append(if_node)
                    i = end_idx + 1
                    continue

            # HIVM指令
            hivm_inst = extract_hivm_instruction(line)
            if hivm_inst:
                op_ir = self._parse_hivm_instruction(line)
                if op_ir:
                    body.extend(op_ir if isinstance(op_ir, list) else [op_ir])
                i += 1
                continue

            # 常量定义
            const_info = parse_constant(line)
            if const_info:
                var_name, value, dtype = const_info
                self.var_registry[var_name] = value
                i += 1
                continue

            # 解析arith操作
            arith_op_info = parse_arith_operation(line)
            if arith_op_info:
                op_ir = self._parse_arith_instruction(arith_op_info)
                if op_ir:
                    body.extend(op_ir if isinstance(op_ir, list) else [op_ir])
                i += 1
                continue

            # 其他赋值语句
            if '=' in line and not line.startswith('}'):
                self._parse_assignment(line)
                i += 1
                continue

            i += 1

        carried = []
        for arg, result, yielded in zip(for_info.iter_args, for_info.result_vars, yielded_values):
            if arg in scalar_carries:
                carried.append({'name': self._python_symbol(arg), 'init': scalar_carries[arg],
                                'yield': self._scalar_value_expr(yielded), 'result': self._python_symbol(result)})
                self.var_registry.pop(result, None)
                self.scalar_expr_registry[result] = self._python_symbol(result)
            elif arg in local_carries:
                initial, names, tensor = local_carries[arg]
                final = local_address.scalar_components(local_address.descriptor(self.tensor_registry[yielded]))
                from core.common.affine_expr import fold_affine_expr
                results = dict(initial)
                for key in names:
                    if key not in ('root', 'byte_offset'):
                        if fold_affine_expr(final[key]) != fold_affine_expr(initial[key]):
                            raise ValueError('HiVM local memref loop carry changes shape/strides')
                        continue
                    results[key] = f'{self._python_symbol(result)}_view_{key}'
                    carried.append({'name': names[key], 'init': initial[key],
                                    'yield': final[key], 'result': results[key]})
                self.tensor_registry[result] = TensorRef(
                    name=result, shape=list(tensor.shape), dtype=tensor.dtype, mem_loc=tensor.mem_loc,
                    physical_address={'hivm_local_view': local_address.carried_view(results, len(tensor.shape))})
            else:
                self._alias_ssa_value(result, yielded)

        for cell, initial in memory_initial.items():
            result = f'{self._python_symbol(cell)}_after_{iter_var_name}'
            carried.append({'name': f'{self._python_symbol(cell)}_in_{iter_var_name}', 'init': initial,
                            'yield': self.local_scalar_memory[cell], 'result': result})
            self.local_scalar_memory[cell] = result

        # Stack cells introduced inside this region do not escape the loop.
        # Keeping them here makes a following sibling loop reference an inner
        # iteration's result that was never published in its environment.
        for cell in set(self.local_scalar_memory) - set(memory_initial):
            del self.local_scalar_memory[cell]

        for name, (var_value, tensor, source, scalar_expr) in saved_iter_values.items():
            for registry, value in (
                (self.var_registry, var_value),
                (self.tensor_registry, tensor),
                (self.tensor_source_map, source),
                (self.scalar_expr_registry, scalar_expr),
            ):
                if value is None:
                    registry.pop(name, None)
                else:
                    registry[name] = value

        # 创建ForNode
        scope_id = f"for_{iter_var_name}"
        return ForNode(scope_id=scope_id, index=for_range, body=body, attrs={"hivm_scalar_carries": carried} if carried else {})

    def _parse_scf_if(self, lines: list[str], start_idx: int):
        """Parse A5 ``scf.if`` including its optional else region."""
        match = re.match(
            r'(?:(%[\w.-]+(?::\d+)?)\s*=\s*)?scf\.if\s+'
            r'(%[\w.-]+)(?:\s*->\s*\([^)]*\))?\s*\{',
            lines[start_idx].strip(),
        )
        if not match:
            return None, start_idx
        result_spec = match.group(1) or ''
        result_match = re.fullmatch(r'(%[\w.-]+)(?::(\d+))?', result_spec)
        if result_match and result_match.group(2):
            result_names = [
                f'{result_match.group(1)}#{index}'
                for index in range(int(result_match.group(2)))
            ]
        elif result_match:
            result_names = [result_match.group(1)]
        else:
            result_names = []
        condition_name = match.group(2)
        brace_count = 1
        then_lines: list[str] = []
        else_lines: list[str] = []
        current = then_lines
        end_idx = start_idx
        for idx in range(start_idx + 1, len(lines)):
            line = lines[idx]
            if brace_count == 1 and re.match(r'\s*}\s*else\s*\{\s*', line):
                current = else_lines
                continue
            brace_count += line.count('{') - line.count('}')
            if brace_count == 0:
                end_idx = idx
                break
            current.append(line)

        def parse_region(body_lines: list[str]) -> tuple[list, list[str]]:
            nodes = []
            yielded: list[str] = []
            i = 0
            while i < len(body_lines):
                line = body_lines[i].strip()
                if self._handle_shared_instruction(line, nodes):
                    i += 1
                    continue
                if self._handle_scalar_store(line):
                    i += 1
                    continue
                yield_match = re.match(r'scf\.yield(?:\s+(.*?))?(?:\s*:\s*.*)?$', line)
                if yield_match:
                    yielded = re.findall(
                        r'%[\w.-]+(?:#[0-9]+)?', yield_match.group(1) or ''
                    )
                    i += 1
                    continue
                if self._is_scf_if(line):
                    nested, nested_end = self._parse_scf_if(body_lines, i)
                    if nested:
                        nodes.append(nested)
                        i = nested_end + 1
                        continue
                if re.search(r'\bscf\.while\b', line):
                    while_node, while_end = self._parse_scalar_while(body_lines, i)
                    nodes.append(while_node)
                    i = while_end + 1
                    continue

                if self._is_scf_for(line):
                    nested_for = parse_for_loop(body_lines, i)
                    if nested_for:
                        parsed_for = self._parse_scf_for(nested_for, TaskNode(name="hivm_region"))
                        if parsed_for:
                            nodes.append(parsed_for)
                        i = nested_for.end_line_idx + 1
                        continue
                vf_call = parse_vector_function_call(line)
                if vf_call:
                    nodes.append(self._attribute_call(self._parse_vector_function_call(vf_call), line))
                    i += 1
                    continue
                function_call = parse_function_call(line)
                if function_call:
                    nodes.extend(self._attribute_call(self._parse_function_call(function_call), line))
                    i += 1
                    continue
                hivm_inst = extract_hivm_instruction(line)
                if hivm_inst:
                    op_ir = self._parse_hivm_instruction(line)
                    if op_ir:
                        nodes.extend(op_ir if isinstance(op_ir, list) else [op_ir])
                    i += 1
                    continue
                arith_op_info = parse_arith_operation(line)
                if arith_op_info:
                    op_ir = self._parse_arith_instruction(arith_op_info)
                    if op_ir:
                        nodes.extend(op_ir if isinstance(op_ir, list) else [op_ir])
                    i += 1
                    continue
                if '=' in line and not line.startswith('}'):
                    self._parse_assignment(line)
                i += 1
            return nodes, yielded

        condition = self.var_registry.get(condition_name)
        if condition is None:
            condition = self.scalar_expr_registry.get(
                condition_name, self._python_symbol(condition_name)
            )

        baseline = (
            dict(self.var_registry),
            dict(self.tensor_registry),
            dict(self.tensor_source_map),
            dict(self.scalar_expr_registry),
            dict(self.local_scalar_memory),
            dict(self.scalar_memory),
        )

        def restore_baseline() -> None:
            self.var_registry = dict(baseline[0])
            self.tensor_registry = dict(baseline[1])
            self.tensor_source_map = dict(baseline[2])
            self.scalar_expr_registry = dict(baseline[3])
            self.local_scalar_memory = dict(baseline[4])
            self.scalar_memory = dict(baseline[5])

        def capture(values: list[str]) -> list[tuple[str, object]]:
            captured: list[tuple[str, object]] = []
            for value in values:
                if value in self.var_registry:
                    captured.append(('value', self.var_registry[value]))
                elif value in self.scalar_expr_registry:
                    captured.append(('expr', self.scalar_expr_registry[value]))
                elif value in self.tensor_registry:
                    captured.append(('tensor', self.tensor_registry[value]))
                else:
                    captured.append((
                        'expr', self.scalar_expr_registry.get(value, self._python_symbol(value))
                    ))
            return captured

        then_nodes, then_yields = parse_region(then_lines)
        then_values = capture(then_yields)
        then_memory = dict(self.local_scalar_memory)
        then_metadata = dict(self.scalar_memory)
        restore_baseline()
        else_nodes, else_yields = parse_region(else_lines)
        else_values = capture(else_yields)
        else_memory = dict(self.local_scalar_memory)
        else_metadata = dict(self.scalar_memory)
        restore_baseline()
        for key in then_metadata.keys() | else_metadata.keys():
            a, b = then_metadata.get(key), else_metadata.get(key)
            selected = (a if condition else b) if isinstance(condition, (bool, int)) else (a if a == b else None)
            if selected is None:
                self.scalar_memory.pop(key, None)
            else:
                self.scalar_memory[key] = selected
        for cell in baseline[4]:
            a, b = then_memory[cell], else_memory[cell]
            self.local_scalar_memory[cell] = a if a == b else f'({a} if {condition} else {b})'

        for index, result_name in enumerate(result_names):
            then_value = then_values[index] if index < len(then_values) else None
            else_value = else_values[index] if index < len(else_values) else None
            chosen = None
            if isinstance(condition, (bool, int, float)):
                chosen = then_value if bool(condition) else else_value
            if chosen is not None:
                kind, value = chosen
                if kind == 'tensor':
                    tensor = value
                    self.tensor_registry[result_name] = TensorRef(
                        name=result_name,
                        shape=list(tensor.shape),
                        dtype=tensor.dtype,
                        mem_loc=tensor.mem_loc,
                        raw_tensor=tensor,
                    )
                elif kind == 'value':
                    self.var_registry[result_name] = value
                else:
                    self.scalar_expr_registry[result_name] = str(value)
            elif then_value is not None and else_value is not None:
                if then_value[0] == else_value[0] == 'tensor':
                    tensor = then_value[1]
                    self.tensor_registry[result_name] = TensorRef(
                        physical_address=(gm_address.select(condition, tensor, else_value[1]) if tensor.mem_loc == MemLoc.GM
                                          else {'hivm_local_view': local_address.select(condition, tensor, else_value[1])}),
                        name=result_name,
                        shape=list(tensor.shape),
                        dtype=tensor.dtype,
                        mem_loc=tensor.mem_loc,
                        raw_tensor=tensor,
                    )
                else:
                    self.scalar_expr_registry[result_name] = (
                        f'({then_value[1]} if {condition} else {else_value[1]})'
                    )
        return IfNode(
            condition=condition,
            then_body=then_nodes,
            else_body=else_nodes,
        ), end_idx

    def _parse_scalar_while(self, lines: list[str], start: int):
        """Keep pure scalar scf.while regions executable, including result tuples.

        A ForNode is used only as the adaptor's region container; its explicit
        hivm_scalar_while attribute selects condition-driven iteration in MIR.
        Memory/synchronization loops require a separate state model and fail
        explicitly rather than being flattened into one arithmetic iteration.
        """
        header = re.search(r'(%[\w.-]+)(?::(\d+))?\s*=\s*scf\.while\s*\((.*?)\)', lines[start])
        if not header:
            raise ValueError(f'Unsupported HiVM while header: {lines[start]}')
        pairs = re.findall(r'(%[\w.-]+)\s*=\s*(%[\w.-]+(?:#\d+)?)', header.group(3))
        count = int(header.group(2) or 1)
        results = [header.group(1) + (f'#{i}' if header.group(2) else '') for i in range(count)]
        initial = [self._scalar_value_expr(value) for _, value in pairs]
        before, after = [], []
        current = before
        depth = 1
        end = None
        for i in range(start + 1, len(lines)):
            line = lines[i].strip()
            if depth == 1 and re.match(r'}\s*do\s*{', line):
                current = after
                continue
            depth += line.count('{') - line.count('}')
            if depth == 0:
                end = i
                break
            current.append(line)
        if end is None:
            raise ValueError('Unterminated HiVM scf.while')
        baseline = (dict(self.var_registry), dict(self.scalar_expr_registry))
        before_names = [self._python_symbol(name) for name, _ in pairs]
        for name, _ in pairs:
            self.var_registry.pop(name, None)
            self.scalar_expr_registry[name] = self._python_symbol(name)

        def arithmetic(line, nodes):
            constant = parse_constant(line)
            if constant:
                self.var_registry[constant[0]] = constant[1]
                return
            info = parse_arith_operation(line)
            if info:
                nodes.append(self._parse_arith_instruction(info))
                return
            if line and not line.startswith('//'):
                raise ValueError(f'HiVM scalar while has unsupported operation: {line}')

        before_nodes, after_nodes = [], []
        condition, forwarded, yields = None, None, None
        after_names = None
        for line in before:
            cond = re.match(r'scf\.condition\((%[\w.-]+)\)\s*(.*?)\s*:', line)
            if cond:
                condition = self._scalar_value_expr(cond.group(1))
                forwarded = [self._scalar_value_expr(x) for x in re.findall(r'%[\w.-]+(?:#\d+)?', cond.group(2))]
            else:
                arithmetic(line, before_nodes)
        for line in after:
            block = re.match(r'\^\w+\((.*?)\):', line)
            yielded = re.match(r'scf\.yield\s+(.*?)\s*:', line)
            if block:
                names = re.findall(r'(%[\w.-]+)\s*:', block.group(1))
                after_names = [self._python_symbol(name) for name in names]
                for name in names:
                    self.var_registry.pop(name, None)
                    self.scalar_expr_registry[name] = self._python_symbol(name)
            elif yielded:
                yields = [self._scalar_value_expr(x) for x in re.findall(r'%[\w.-]+(?:#\d+)?', yielded.group(1))]
            else:
                arithmetic(line, after_nodes)
        self.var_registry, self.scalar_expr_registry = baseline
        if condition is None or forwarded is None or yields is None or after_names is None:
            raise ValueError('Incomplete HiVM scalar while regions')
        if not (len(initial) == len(before_names) == len(yields) and len(forwarded) == len(after_names) == count):
            raise ValueError('HiVM scalar while argument/result arity mismatch')
        for result in results:
            self.var_registry.pop(result, None)
            self.scalar_expr_registry[result] = self._python_symbol(result)
        key = 'while_' + self._python_symbol(header.group(1))
        spec = dict(initial=initial, before_names=before_names, condition=condition,
                    forwarded=forwarded, after_names=after_names, yields=yields,
                    results=[self._python_symbol(x) for x in results], before_count=len(before_nodes))
        return ForNode(scope_id=key, index=VarRef(name=key, value=RangeRef(start=0,end=0,step=1)),
                       body=before_nodes+after_nodes, attrs={'hivm_scalar_while':spec}), end

    @staticmethod
    def _python_symbol(name: str) -> str:
        """Convert an MLIR SSA name to a valid symbolic Python identifier."""
        symbol = name[1:] if name.startswith('%') else name
        symbol = re.sub(r'[^a-zA-Z0-9_]', '_', symbol)
        return 'ssa_' + symbol if symbol and symbol[0].isdigit() else symbol

    @staticmethod
    def _is_scf_for(line: str) -> bool:
        """Recognize plain and result-producing structured loops."""
        return bool(re.match(
            r'(?:%[\w.-]+(?::\d+)?\s*=\s*)?scf\.for\b', line.strip()
        ))

    @staticmethod
    def _is_scf_if(line: str) -> bool:
        """Recognize plain and result-producing structured branches."""
        return bool(re.match(
            r'(?:%[\w.-]+(?::\d+)?\s*=\s*)?scf\.if\b', line.strip()
        ))

    def _parse_vector_function_call(self, call_info) -> OpNode:
        """Keep an outlined A5 VF call as a first-class TileSim VF segment.

        Module-scope dumps carry sibling VF definitions. Their register-based
        intrinsic stream is attached to the call for lowering to real VF IR.
        Older function-scope dumps still use one explicit opaque placeholder.
        """
        tensors = self._convert_to_tensor_ir(call_info.args, call_info.callee)
        vf_definition = self.vector_functions.get(call_info.callee)
        scalar_constants = {}
        if vf_definition:
            for (formal, typ, _), (actual, _) in zip(vf_definition.args, call_info.args):
                if 'memref<' not in typ and 'vector<' not in typ:
                    try:
                        scalar_constants[formal] = eval_static_expr(str(self._scalar_value_expr(actual)))
                    except (ValueError, TypeError, NameError):
                        pass
        instructions = (
            parse_vector_function_instructions(vf_definition.body_lines, formals=vf_definition.args,
                                               affine_maps=self.affine_maps, scalar_bindings=scalar_constants)
            if vf_definition else []
        )
        call_attrs = {
            'callee': call_info.callee,
            'source_op': 'hivm.vector_function',
            'opaque': vf_definition is None,
            'vf_mode': self.current_func_attrs.get('vf_mode'),
            'parallel_mode': self.current_func_attrs.get('parallel_mode'),
            'has_barrier': False,
        }
        if vf_definition is not None:
            call_attrs['body_present'] = True
            call_attrs['_vf_formals'] = [arg_name for arg_name, _, _ in vf_definition.args]
            call_attrs['_vf_formal_types'] = [typ for _, typ, _ in vf_definition.args]
            call_attrs['_vf_scalar_bindings'] = {
                'vf_formal_' + formal.lstrip('%'): self._scalar_value_expr(actual)
                for (formal, typ, _), (actual, _) in zip(vf_definition.args, call_info.args)
                if 'memref<' not in typ and 'vector<' not in typ
            }
            call_attrs['_vf_memory_effects'] = vector_memory_effects(
                vf_definition.body_lines, call_attrs['_vf_formals'])
            call_attrs['_vf_instructions'] = [
                {
                    'inst': inst.inst,
                    'raw_name': inst.raw_name,
                    'operands': inst.operands,
                    'results': inst.results,
                    'operand_types': inst.operand_types,
                    'result_types': inst.result_types,
                    'dtype': inst.dtype,
                    'memory_operands': inst.memory_operands,
                    'operand_constants': inst.operand_constants,
                    'repeat': inst.repeat,
                    'loop_path': [list(item) for item in inst.loop_path],
                }
                for inst in instructions
            ]
        else:
            call_attrs['reason'] = 'outlined_hivm_vf_body_not_present_in_dump'
        effects = call_attrs.get('_vf_memory_effects')
        formals = call_attrs.get('_vf_formals', [])
        for i, tensor in enumerate(tensors):
            if effects is None or i >= len(formals) or 'write' in effects.get(formals[i], []):
                root = tensor
                while root.raw_tensor is not None:
                    root = root.raw_tensor
                self.scalar_memory.pop(root.name, None)
        return OpNode(
            op_code=TileOpCode.VF_BEGIN,
            inputs=tensors,
            outputs=tensors,
            attrs={'_hivm_vf_call': call_attrs},
        )

    def _parse_function_call(self, call_info: FunctionCallInfo) -> list[OpNode | ForNode | IfNode]:
        """Inline an ordinary call or lower a declaration through a summary.

        HiVM keeps several AIC meta-op APIs as declaration-only calls.  They
        are not scalar bookkeeping: ``nd2nz`` occupies MTE2, ``mma_tile``
        occupies MTE1/Cube and ``fixpipe`` occupies FixPipe.  Silently dropping
        these calls was the main reason AIC component predictions were zero.
        """
        callee = self.functions.get(call_info.callee)
        if callee is not None and callee.body_lines:
            return self._inline_function_call(call_info, callee)
        summary = self._external_call_summary(call_info)
        if summary is not None:
            return [summary]
        logger.warning(
            "Unsupported declaration-only HiVM call @%s in @%s; accounting "
            "for scalar dispatch instead of silently discarding it",
            call_info.callee,
            self.current_func_name,
        )
        scalar_code = (
            TileOpCode.SCALAR_AIV
            if self.current_core_type == CoreType.AIV
            else TileOpCode.SCALAR_AIC
        )
        return [OpNode(
            op_code=scalar_code,
            inputs=[],
            outputs=[],
            attrs={
                'raw_inst_name': f'call @{call_info.callee}',
                'unresolved_external_call': True,
            },
        )]

    def _inline_function_call(
        self,
        call_info: FunctionCallInfo,
        callee: FuncInfo,
    ) -> list[OpNode | ForNode | IfNode]:
        """Lexically inline a body while keeping SSA names call-site unique."""
        if call_info.callee in self._call_stack:
            raise ValueError(
                f"recursive HiVM call is unsupported: {' -> '.join(self._call_stack + [call_info.callee])}"
            )
        if len(self._call_stack) >= 16:
            raise ValueError(f"HiVM call depth exceeds 16 at @{call_info.callee}")

        self._call_sequence += 1
        prefix = f"%__hivm_call{self._call_sequence}_"
        substitutions = {
            formal_name: actual_name
            for (formal_name, _formal_type, _attrs), (actual_name, _actual_type)
            in zip(callee.args, call_info.args)
        }
        for line in callee.body_lines:
            definition = re.match(r'\s*(%[\w.-]+)(?::\d+)?\s*=', line)
            if definition and definition.group(1) not in substitutions:
                base = definition.group(1)[1:].replace('.', '_').replace('-', '_')
                substitutions[definition.group(1)] = f'{prefix}{base}'

        token_pattern = re.compile(r'%[\w.-]+(?:#[0-9]+)?')

        def rewrite(line: str) -> str:
            def replace(match: re.Match) -> str:
                token = match.group(0)
                if token in substitutions:
                    return substitutions[token]
                if '#' in token:
                    base, projection = token.rsplit('#', 1)
                    if base in substitutions:
                        return f'{substitutions[base]}#{projection}'
                return token
            return token_pattern.sub(replace, line)

        body_lines: list[str] = []
        returned_values: list[str] = []
        for raw_line in callee.body_lines:
            line = rewrite(raw_line)
            return_match = re.match(r'\s*(?:func\.)?return(?:\s+(.*?))?(?:\s*:\s*.*)?$', line)
            if return_match:
                returned_values = re.findall(
                    r'%[\w.-]+(?:#[0-9]+)?', return_match.group(1) or ''
                )
                continue
            body_lines.append(line)

        self._call_stack.append(call_info.callee)
        try:
            region = TaskNode(name=f'inline_{call_info.callee}')
            self._parse_function_body(body_lines, region)
        finally:
            self._call_stack.pop()
        for result, returned in zip(call_info.results, returned_values):
            self._alias_ssa_value(result, returned)
        return region.body

    def _alias_ssa_value(self, target: str, source: str) -> None:
        """Propagate scalar/tensor SSA values across call/yield boundaries."""
        if source in self.tensor_registry:
            tensor = self.tensor_registry[source]
            self.tensor_registry[target] = TensorRef(
                name=target,
                shape=list(tensor.shape),
                dtype=tensor.dtype,
                mem_loc=tensor.mem_loc,
                raw_tensor=tensor,
            )
            self.tensor_source_map[target] = source
        if source in self.var_registry:
            self.var_registry[target] = self.var_registry[source]
        if source in self.scalar_expr_registry:
            self.scalar_expr_registry[target] = self.scalar_expr_registry[source]
        elif source.startswith('%') and source not in self.tensor_registry and target not in self.var_registry:
            self.scalar_expr_registry[target] = self._python_symbol(source)

    def _call_tensor(
        self,
        call_info: FunctionCallInfo,
        index: int,
        shape: Optional[list[int]] = None,
    ) -> Optional[TensorRef]:
        if index >= len(call_info.args):
            return None
        name, type_str = call_info.args[index]
        tensor = self.tensor_registry.get(name)
        if shape is not None and type_str and 'memref' in type_str:
            tensor = self._create_tensor_with_shape(name, type_str, shape)
            if tensor is not None:
                self.tensor_registry[name] = tensor
        elif tensor is None and type_str and 'memref' in type_str:
            tensor = self._parse_memref_to_tensor(type_str, name)
            if tensor is not None:
                self.tensor_registry[name] = tensor
        return tensor

    def _external_call_summary(self, call_info: FunctionCallInfo) -> Optional[OpNode]:
        """Return a conservative performance summary for A5 meta-op symbols."""
        name = call_info.callee.lower()
        summary_attrs = {
            'source_op': 'hivm.external_call_summary',
            'callee': call_info.callee,
        }
        if 'nd2nz' in name:
            src = self._call_tensor(call_info, 0)
            dst = self._call_tensor(call_info, 1)
            if src is not None and dst is not None:
                return OpNode(TileOpCode.COPY, [src], [dst], summary_attrs)
        if 'fixpipe' in name:
            src = self._call_tensor(call_info, 0)
            dst = self._call_tensor(call_info, 1)
            if src is not None and dst is not None:
                return OpNode(TileOpCode.FIXPIPE, [src], [dst], summary_attrs)
        if 'mma_tile' in name or 'matmul' in name or name.startswith('mma_'):
            m = self._parse_dim_value(call_info.args[3][0] if len(call_info.args) > 3 else None)
            k = self._parse_dim_value(call_info.args[4][0] if len(call_info.args) > 4 else None)
            n = self._parse_dim_value(call_info.args[5][0] if len(call_info.args) > 5 else None)
            a = self._call_tensor(call_info, 0, [m, k])
            b = self._call_tensor(call_info, 1, [k, n])
            c = self._call_tensor(call_info, 6, [m, n])
            if a is not None and b is not None and c is not None:
                return OpNode(TileOpCode.GEMM, [a, b], [c], summary_attrs)
        if name.startswith('set_l1_2d'):
            dst = self._call_tensor(call_info, 1)
            if dst is not None and dst.mem_loc == MemLoc.L1:
                return OpNode(TileOpCode.L1_FILL, [], [dst], summary_attrs)
        return None

    def _convert_to_tensor_ir(self, var_type_pairs, line) -> list[TensorRef]:
        tensor_irs = []
        for var_name, type_str in var_type_pairs:
            if var_name in self.tensor_registry:
                tensor = self.tensor_registry[var_name]
                # Structured HiVM may reuse textual SSA names in disjoint
                # regions. The operand's explicit memref type is authoritative
                # for this use; otherwise a prior region's GM value can leak
                # into a later UB operand and manufacture a bogus GM->GM copy.
                if type_str and 'memref' in type_str:
                    typed_tensor = self._parse_memref_to_tensor(type_str, var_name)
                    if typed_tensor and (
                        tensor.mem_loc != typed_tensor.mem_loc
                        or tensor.dtype != typed_tensor.dtype
                    ):
                        tensor = typed_tensor
                        self.tensor_registry[var_name] = tensor
                tensor_irs.append(tensor)
            elif type_str and 'memref' in type_str:
                # 从类型字符串创建张量
                tensor = self._parse_memref_to_tensor(type_str, var_name)
                if tensor:
                    self.tensor_registry[var_name] = tensor
                    tensor_irs.append(tensor)
            else:
                # 创建临时张量
                temp_tensor = self._create_temp_tensor(var_name, line, is_input=True)
                if temp_tensor:
                    tensor_irs.append(temp_tensor)
        return tensor_irs

    def _attribute_call(self, nodes, line):
        number = getattr(line, "source_line", None)
        for node in nodes if isinstance(nodes, list) else [nodes]:
            if isinstance(node, OpNode) and node.loc is None and number is not None:
                node.loc = SourceLoc(str(getattr(self.param, "hivm_path", None) or "<HIVM>"), number)
        return nodes

    def _parse_hivm_instruction(self, line: str) -> Optional[OpNode]:
        node = self._parse_hivm_instruction_impl(line)
        number = getattr(line, "source_line", None)
        if number is None:
            matches = [i for i, raw in enumerate(self.mlir_code.splitlines(), 1)
                       if clean_mlir_line(raw) == str(line).strip()]
            number = matches[0] if len(matches) == 1 else None
        if number is not None:
            for item in node if isinstance(node, list) else [node]:
                if isinstance(item, OpNode):
                    item.loc = SourceLoc(str(getattr(self.param, "hivm_path", None) or "<HIVM>"), number)
        return node

    def _parse_hivm_instruction_impl(self, line: str) -> Optional[OpNode]:
        """
        解析HIVM指令，生成OpNode

        Args:
            line: HIVM指令行

        Returns:
            OpNode对象，如果指令不需要生成操作则返回None
        """
        line = line.strip()

        # 提取指令名
        hivm_inst = extract_hivm_instruction(line)
        if not hivm_inst:
            return None

        op_name, full_inst = hivm_inst

        if op_name == "hivm.hir.bitcast":
            register_bitcast(self, line)
            return None

        # 特殊处理：为运行时值的指令提供默认值
        self._handle_runtime_value_instruction(line, op_name)

        # These HiVM operations execute on the scalar/control pipeline. They
        # were previously used only for shape bookkeeping (or ignored), which
        # made scalar-bound kernels structurally impossible to model.
        scalar_hivm_ops = {
            'hivm.hir.get_block_idx',
            'hivm.hir.get_sub_block_idx',
            'hivm.hir.multi_buffer_counter',
            'hivm.hir.set_ctrl',
        }
        if op_name in scalar_hivm_ops:
            op_code = (
                TileOpCode.SCALAR_AIV
                if self.current_core_type == CoreType.AIV
                else TileOpCode.SCALAR_AIC
            )
            return OpNode(
                op_code=op_code,
                inputs=[],
                outputs=[],
                attrs={'raw_inst_name': op_name},
            )

        # 获取TileOpCode
        try:
            op_code = hivm_op_to_tileopcode(op_name)
        except ValueError:
            logger.warning("Unsupported HiVM operation %s is skipped; predicted latency is incomplete", op_name)
            return None

        if op_name in VECTOR_OPS:
            return lower_vector(self, line, op_name, op_code)

        if op_code is None:
            # 不需要生成操作的指令（如pointer_cast）
            # 但仍需注册tensor到registry
            self._handle_non_op_instruction(line, op_name)
            return None

        # 解析操作数（变量-类型对）
        input_pairs, output_pairs = extract_operand_type_pairs(line)

        # 解析属性
        _, _, attrs = parse_instruction_operands(line)

        # 特殊处理 mmadL1 操作
        if 'mmadL1' in op_name or 'batchMmadL1' in op_name:
            return self._parse_mmadL1_instruction(line, op_code, input_pairs, output_pairs, attrs)

        # 转换输入输出为TensorRef
        input_tensors = self._convert_to_tensor_ir(input_pairs, line)
        output_tensors = self._convert_to_tensor_ir(output_pairs, line)

        if op_name == 'hivm.hir.vbrc' and any(t.mem_loc == MemLoc.L1 for t in input_tensors + output_tensors):
            if len(output_tensors) != 1 or output_tensors[0].mem_loc != MemLoc.L1:
                raise ValueError('HiVM L1 vbrc requires one scalar and one L1 destination')
            if len(input_pairs) != 1 or 'memref' in input_pairs[0][1] or len(output_tensors[0].shape) != 1:
                raise ValueError('HiVM L1 fill currently supports rank-one scalar fills')
            attrs = dict(attrs or {})
            attrs['scalar'] = self._scalar_value_expr(input_pairs[0][0])
            input_tensors = []
            op_code = TileOpCode.L1_FILL

        if op_code == TileOpCode.COPY and len(input_tensors) == len(output_tensors) == 1:
            src, dst = input_tensors[0], output_tensors[0]
            shared = {MemLoc.GM, MemLoc.L2, MemLoc.SHM}
            if (src.mem_loc in shared) != (dst.mem_loc in shared):
                logical, allocation = (src, dst) if src.mem_loc in shared else (dst, src)
                # The shared-memory view is the logical payload; the local
                # allocation may include padding. Do not infer it in a costmodel.
                attrs = dict(attrs or {})
                attrs['valid_shape'] = list(logical.shape)

        # Integer metadata copied to UB may later determine a GM address.
        # Snapshot bound input values at execution of this COPY, not at parse time.
        if op_code == TileOpCode.COPY and len(input_tensors) == len(output_tensors) == 1:
            src, dst = input_tensors[0], output_tensors[0]
            if src.mem_loc == MemLoc.GM and dst.mem_loc == MemLoc.UB and src.dtype in (DType.INT32, DType.INT64) and len(src.shape) == len(dst.shape) == 1:
                physical = gm_address.descriptor(src)
                root_name = physical.get('gm_parameter')
                root = dst
                safe = True
                while root.raw_tensor is not None:
                    if not root.metadata_zero_based_view:
                        safe = False; break
                    root = root.raw_tensor
                if safe and root_name in self.tensor_data and 'gm_address_error' not in physical and 'gm_selection' not in physical and physical.get('byte_strides') == [src.dtype.size]:
                    self._metadata_sequence += 1
                    snapshot = f'hivm_metadata_snapshot_{self._metadata_sequence}'
                    # tensor_data is indexed from this ABI parameter's pointer;
                    # the cross-parameter allocation base shift belongs only to L2.
                    offset = gm_address.expr('+', physical.get('gm_parameter_view_offset', 0),
                                             physical['gm_byte_offset'])
                    source_dtype = self.tensor_registry[root_name].dtype
                    if source_dtype != src.dtype and source_dtype not in (DType.INT8, DType.UINT8):
                        raise ValueError('Unsupported control-data snapshot dtype reinterpretation')
                    attrs = dict(attrs or {})
                    attrs['hivm_metadata_copy'] = {'result': snapshot, 'source': 'hivm_data_' + root_name.lstrip('%'), 'start': str(offset), 'count': src.shape[0],
                                                   'source_element_bytes': source_dtype.size,
                                                   'element_bytes': src.dtype.size}
                    self.scalar_memory[root.name] = (snapshot, '0', ['1'])

        # 特殊处理同步指令
        if is_sync_op(op_name):
            sync_info = parse_sync_flag_instruction(line)
            if sync_info:
                return self._create_sync_op_ir(sync_info, op_name)
            # 如果解析失败，使用旧的默认方式
            config = {'sync_type': op_name}
            return OpNode(op_code=TileOpCode.BARRIER, inputs=input_tensors, outputs=output_tensors, attrs=config)

        return OpNode(op_code=op_code, inputs=input_tensors, outputs=output_tensors, attrs=attrs if attrs else None)

    def _create_set_flag(self, sync_info: SyncFlagInfo, op_name: str):
        # 格式：set_flag[<PIPE_src>, <PIPE_dst>, <EVENT_ID>]
        # 语义：当 PIPE_src 中之前的指令都执行完后，设置标志位为1
        # flag_id 由 src_pipe 和 event_id 组成（因为 wait_flag 检查的是 src_pipe 的标志）
        src_unit = self._pipe_to_core_unit(sync_info.src_pipe)
        dst_unit = self._pipe_to_core_unit(sync_info.dst_pipe)

        # 解析 event_id 的实际值
        resolved_event_id = self._resolve_event_id(sync_info.event_id)

        # flag_id 用于匹配 set/wait 对，使用 src_pipe 和解析后的 event_id
        flag_id = self._make_flag_id(sync_info.src_pipe, sync_info.event_id)

        config = {'sync_type': op_name,
                  'src_unit': src_unit,
                  'dst_unit': dst_unit,
                  'flag_id': flag_id,
                  'event_id': resolved_event_id,
                  'event_id_orig': sync_info.event_id,
                  'src_pipe': sync_info.src_pipe,
                  'dst_pipe': sync_info.dst_pipe}

        return OpNode(op_code=TileOpCode.SET_FLAG, inputs=[], outputs=[], attrs=config)

    def _create_wait_flag(self, sync_info: SyncFlagInfo, op_name: str):
        # 格式：wait_flag[<PIPE_src>, <PIPE_dst>, <EVENT_ID>]
        # 语义：当执行到 wait_flag，如果 PIPE_src 标志位为0，阻塞 PIPE_dst
        # 如果标志位为1，PIPE_dst 后续指令开始执行，同时标志位设为0
        src_unit = self._pipe_to_core_unit(sync_info.src_pipe)
        dst_unit = self._pipe_to_core_unit(sync_info.dst_pipe)

        # 解析 event_id 的实际值
        resolved_event_id = self._resolve_event_id(sync_info.event_id)

        # flag_id 用于匹配 set/wait 对，使用 src_pipe 和解析后的 event_id
        flag_id = self._make_flag_id(sync_info.src_pipe, sync_info.event_id)

        config = {'sync_type': op_name,
                  'src_unit': src_unit,
                  'dst_unit': dst_unit,
                  'flag_id': flag_id,
                  'event_id': resolved_event_id,
                  'event_id_orig': sync_info.event_id,
                  'src_pipe': sync_info.src_pipe,
                  'dst_pipe': sync_info.dst_pipe}

        return OpNode(op_code=TileOpCode.WAIT_FLAG, inputs=[], outputs=[], attrs=config)

    def _create_sync_block_set(self, sync_info: SyncFlagInfo, op_name: str):
        # 格式：sync_block_set[<CUBE/VECTOR>, <PIPE_xxx>, <PIPE_S>] flag = N
        # 语义：当本核指定pipe的操作都完成后，给对方核发送信号
        # 参数说明：
        #   - <CUBE/VECTOR>: 本核类型（CUBE=AIC, VECTOR=AIV）
        #   - <PIPE_xxx>: 要查询完成情况的流水线组件
        #   - <PIPE_S>: 不重要，对仿真无影响
        #   - flag: 用于匹配 set/wait 对的标志号（跨核共享）
        #
        # 示例：sync_block_set[<CUBE>, <PIPE_MTE2>, <PIPE_S>] flag=2
        # 含义：当本核（AIC）的 MTE2 操作都执行完后，给对方核（AIV）发送信号
        src_unit = self._pipe_to_core_unit(sync_info.src_pipe)
        dst_unit = self._pipe_to_core_unit(sync_info.dst_pipe)
        core_type_str = sync_info.core_type  # CUBE (AIC) 或 VECTOR (AIV)，表示本核类型
        pipe = sync_info.src_pipe  # 要查询的流水线组件
        flag_num = self._resolve_event_id(sync_info.flag)

        # 将字符串转换为 CoreType 枚举
        if core_type_str == 'CUBE':
            core_type = CoreType.AIC
        elif core_type_str == 'VECTOR':
            core_type = CoreType.AIV
        else:
            core_type = self.current_core_type

        # 构造 flag_id：只使用 flag_num，因为同一个 flag 跨核共享
        flag_id = f"block_{flag_num}"

        config = {'sync_type': op_name,
                  'src_unit': src_unit,
                  'dst_unit': dst_unit,
                  'flag_id': flag_id,
                  'core_type': core_type,  # 设置方的核类型
                  'flag_num': flag_num,
                  'pipe': pipe}

        return OpNode(op_code=TileOpCode.SET_FLAG, inputs=[], outputs=[], attrs=config)

    def _create_sync_block_wait(self, sync_info: SyncFlagInfo, op_name: str):
        # 格式：sync_block_wait[<CUBE/VECTOR>, <PIPE_xxx>, <PIPE_S>] flag = N
        # 语义：阻塞本核所有组件，直到收到对方核的信号
        # 参数说明：
        #   - <CUBE/VECTOR>: 本核类型（CUBE=AIC, VECTOR=AIV）
        #   - <PIPE_xxx>: 等待的数据类型（信息性，不影响仿真逻辑）
        #   - <PIPE_S>: 不重要，对仿真无影响
        #   - flag: 用于匹配 set/wait 对的标志号（跨核共享）
        #
        # 示例：sync_block_wait[<VECTOR>, <PIPE_MTE2>, <PIPE_S>] flag=2
        # 含义：阻塞本核（AIV）所有组件，直到收到对方核（AIC）的信号
        src_unit = self._pipe_to_core_unit(sync_info.src_pipe, True)
        dst_unit = self._pipe_to_core_unit(sync_info.dst_pipe)
        core_type_str = sync_info.core_type  # CUBE (AIC) 或 VECTOR (AIV)，表示本核类型
        flag_num = self._resolve_event_id(sync_info.flag)

        # 将字符串转换为 CoreType 枚举
        if core_type_str == 'CUBE':
            core_type = CoreType.AIC
        elif core_type_str == 'VECTOR':
            core_type = CoreType.AIV
        else:
            core_type = self.current_core_type

        # 构造 flag_id：只使用 flag_num，与 sync_block_set 保持一致
        flag_id = f"block_{flag_num}"

        # sync_block_wait 阻塞本核所有组件，不指定特定组件
        config = {'sync_type': op_name,
                  'src_unit': src_unit,
                  'dst_unit': dst_unit if self.shared_state else None,
                  'flag_id': flag_id,
                  'core_type': core_type,  # 等待方的核类型
                  'flag_num': flag_num}

        return OpNode(op_code=TileOpCode.WAIT_FLAG, inputs=[], outputs=[], attrs=config)

    def _create_pipe_barrier(self, sync_info: SyncFlagInfo, op_name: str):
        # 格式：pipe_barrier[<PIPE_xxx>]
        # 流水线屏障：
        # - PIPE_xxx: 等待当前核上指定组件前序完成
        # - PIPE_ALL: 等待当前核(AIC/AIV)所有组件前序完成
        pipe = sync_info.src_pipe
        barrier_units: list[CoreUnit] = []

        if pipe == 'PIPE_ALL':
            barrier_units = [u for u in CoreUnit if u.core_type == self.current_core_type]
        else:
            unit = self._pipe_to_core_unit(pipe)
            if unit is not None:
                barrier_units = [unit]
            else:
                # 未知pipe时采用保守语义，避免把屏障退化成无效指令
                logger.warning(f"Unknown pipe {pipe}, using default barrier for core type {self.current_core_type}")
                barrier_units = [u for u in CoreUnit if u.core_type == self.current_core_type]

        config = {'sync_type': op_name, 'pipe': pipe, 'barrier_units': barrier_units}

        return OpNode(op_code=TileOpCode.BARRIER, inputs=[], outputs=[], attrs=config)

    def _create_sync_op_ir(self, sync_info: SyncFlagInfo, op_name: str) -> Optional[OpNode]:
        """
        创建同步操作的OpNode

        Args:
            sync_info: 同步指令解析信息
            op_name: 操作名称

        Returns:
            OpNode对象
        """
        if sync_info.op_type == 'set_flag':
            return self._create_set_flag(sync_info, op_name)
        elif sync_info.op_type == 'wait_flag':
            return self._create_wait_flag(sync_info, op_name)
        elif sync_info.op_type == 'sync_block_set':
            return self._create_sync_block_set(sync_info, op_name)
        elif sync_info.op_type == 'sync_block_wait':
            return self._create_sync_block_wait(sync_info, op_name)
        elif sync_info.op_type == 'pipe_barrier':
            return self._create_pipe_barrier(sync_info, op_name)

        # 默认返回 BARRIER
        return OpNode(op_code=TileOpCode.BARRIER, inputs=[], outputs=[], attrs={'sync_type': op_name})

    def _pipe_to_core_unit(self, pipe: str, other_core_type: bool = False) -> Optional[CoreUnit]:
        """
        将HIVM流水线名称转换为CoreUnit枚举值

        Args:
            pipe: 流水线名称 (如 PIPE_M, PIPE_V, PIPE_MTE2, PIPE_S)
            other_core_type: 是否用对方核类型去查找

        Returns:
            CoreUnit枚举值
        """
        # 流水线到CoreUnit的映射
        # AIC流水线
        aic_pipe_mapping = {
            'PIPE_M': CoreUnit.CUBE,
            'PIPE_MTE1': CoreUnit.AIC_MTE1,
            'PIPE_MTE2': CoreUnit.AIC_MTE2,
            'PIPE_MTE3': CoreUnit.AIC_MTE3,
            'PIPE_FIX': CoreUnit.AIC_FIXPIPE,
            'PIPE_FIXPIPE': CoreUnit.AIC_FIXPIPE,
            'PIPE_S': CoreUnit.AIC_SCALAR,  # AIC Scalar 组件
        }

        # AIV流水线
        aiv_pipe_mapping = {
            'PIPE_V': CoreUnit.VEC,
            'PIPE_MTE2': CoreUnit.AIV_MTE2,
            'PIPE_MTE3': CoreUnit.AIV_MTE3,
            'PIPE_S': CoreUnit.AIV_SCALAR,  # AIV Scalar 组件
        }

        # 根据当前核类型选择映射
        if self.current_core_type == CoreType.AIC:
            return aic_pipe_mapping.get(pipe) if other_core_type is False else aiv_pipe_mapping.get(pipe)
        elif self.current_core_type == CoreType.AIV:
            return aiv_pipe_mapping.get(pipe) if other_core_type is False else aic_pipe_mapping.get(pipe)
        else:
            # 尝试从两个映射中查找
            if pipe in aic_pipe_mapping:
                return aic_pipe_mapping[pipe]
            if pipe in aiv_pipe_mapping:
                return aiv_pipe_mapping[pipe]
            return None

    def _resolve_event_id(self, event_id: str) -> str:
        """
        解析 event_id 为实际值

        Args:
            event_id: 事件ID，可能是 <EVENT_ID0> 格式或变量名 %17 格式

        Returns:
            解析后的事件ID字符串，如 "EVENT_ID0"
        """
        # 清理尖括号
        clean_id = event_id.strip('<>')

        # 如果已经是 EVENT_IDx 格式，直接返回
        if clean_id.startswith('EVENT_ID'):
            return clean_id

        # 如果是变量名（如 %17），尝试从 var_registry 获取值
        if clean_id.startswith('%'):
            if clean_id in self.var_registry:
                value = self.var_registry[clean_id]
                if isinstance(value, int):
                    return f"EVENT_ID{value}"
            if clean_id in self.scalar_expr_registry:
                return self.scalar_expr_registry[clean_id]
            # 无法解析，返回原始变量名（后续可能需要动态处理）
            return clean_id

        return clean_id

    def _make_flag_id(self, src_pipe: str, event_id: str) -> str:
        """
        构造flag_id，用于匹配set_flag和wait_flag对

        Args:
            src_pipe: 源流水线（标志位所属的流水线）
            event_id: 事件ID

        Returns:
            flag_id字符串
        """
        # 解析 event_id 为实际值
        resolved_event_id = self._resolve_event_id(event_id)
        if str(resolved_event_id).startswith('EVENT_ID'):
            return f"{src_pipe}_{resolved_event_id}"
        return repr(src_pipe + '_EVENT_ID%d') + ' % (' + str(resolved_event_id) + ')'

    def _handle_runtime_value_instruction(self, line: str, op_name: str) -> None:
        """
        处理产生运行时值的指令，为它们提供默认值

        Args:
            line: 指令行
            op_name: 操作名称
        """
        # 检查是否是产生运行时值的指令
        runtime_value_ops = [
            'hivm.hir.get_block_idx',
            'hivm.hir.get_sub_block_idx',
        ]

        if op_name in runtime_value_ops:
            # 提取结果变量名
            # 格式: %2 = hivm.hir.get_block_idx -> i64
            match = re.match(r'(%\w+)\s*=\s*', line)
            if match:
                var_name = match.group(1)
                # 为运行时值提供默认值 0
                # 用户可以通过 input_dict 覆盖这些值
                if op_name == 'hivm.hir.get_block_idx' and (self.full_grid or self.backend_config.eval_config.l2_cache.shared_mode != "representative"):
                    self.var_registry.pop(var_name, None)
                    self.scalar_expr_registry[var_name] = 'hivm_block_idx'
                elif self.shared_state and op_name == 'hivm.hir.get_sub_block_idx':
                    self.var_registry.pop(var_name, None)
                    self.scalar_expr_registry[var_name] = 'hivm_sub_block_idx'
                elif var_name not in self.var_registry:
                    self.var_registry[var_name] = 0

    def _handle_non_op_instruction(self, line: str, op_name: str) -> None:
        """
        处理不需要生成操作的指令（如pointer_cast）

        这些指令虽然不生成操作，但需要注册tensor信息以便后续指令引用

        Args:
            line: 指令行
            op_name: 操作名称
        """
        # 处理 pointer_cast 指令
        if op_name == 'hivm.hir.pointer_cast':
            # 格式: %var = hivm.hir.pointer_cast(...) : memref<...>
            match = re.match(r'(%\w+)\s*=\s*hivm\.hir\.pointer_cast\s*\([^)]*\)\s*:\s*', line)
            if match:
                var_name = match.group(1)
                # 使用 _extract_memref 来正确提取嵌套的 memref
                memref_str = self._extract_memref(line)
                if memref_str:
                    tensor_ir = self._parse_memref_to_tensor(memref_str, var_name)
                    if tensor_ir:
                        self.tensor_registry[var_name] = tensor_ir

    def _parse_mmadL1_instruction(self, line: str, op_code: TileOpCode,
                                  input_pairs: list, output_pairs: list,
                                  attrs: dict) -> Optional[OpNode]:
        """
        特殊解析 mmadL1 指令

        mmadL1 格式:
        hivm.hir.mmadL1 {...} ins(%a, %b, %init_cond, %real_m, %real_k, %real_n : ...)
                         outs(%c : ...)

        输入矩阵A和B是分块格式（4D），实际矩阵维度由 real_m, real_k, real_n 指定
        """
        # 提取矩阵输入 (前两个)
        a_var, a_type = input_pairs[0] if len(input_pairs) > 0 else (None, None)
        b_var, b_type = input_pairs[1] if len(input_pairs) > 1 else (None, None)

        # 提取维度参数 (第4, 5, 6个输入)
        # real_m, real_k, real_n
        real_m_var = input_pairs[3][0] if len(input_pairs) > 3 else None
        real_k_var = input_pairs[4][0] if len(input_pairs) > 4 else None
        real_n_var = input_pairs[5][0] if len(input_pairs) > 5 else None

        # 解析维度值
        m = self._parse_dim_value(real_m_var)
        k = self._parse_dim_value(real_k_var)
        n = self._parse_dim_value(real_n_var)

        # 创建矩阵A (m x k)
        a_tensor = None
        if a_var and a_type and 'memref' in a_type:
            a_tensor = self._create_tensor_with_shape(a_var, a_type, [m, k])
            if a_tensor:
                self.tensor_registry[a_var] = a_tensor

        # 创建矩阵B (k x n)
        b_tensor = None
        if b_var and b_type and 'memref' in b_type:
            b_tensor = self._create_tensor_with_shape(b_var, b_type, [k, n])
            if b_tensor:
                self.tensor_registry[b_var] = b_tensor

        # 创建输出矩阵C (m x n)
        c_var, c_type = output_pairs[0] if output_pairs else (None, None)
        c_tensor = None
        if c_var and c_type and 'memref' in c_type:
            c_tensor = self._create_tensor_with_shape(c_var, c_type, [m, n])
            if c_tensor:
                self.tensor_registry[c_var] = c_tensor

        input_tensors = [t for t in [a_tensor, b_tensor] if t is not None]
        output_tensors = [c_tensor] if c_tensor else []

        return OpNode(op_code=op_code, inputs=input_tensors, outputs=output_tensors, attrs=attrs if attrs else None)

    def _parse_dim_value(self, var_name: str) -> int | str:
        """解析维度值"""
        if not var_name:
            raise ValueError('HiVM matrix operation is missing an explicit dimension')

        # 格式: %c64 -> 64
        match = re.match(r'%c(\d+)$', var_name)
        if match:
            return int(match.group(1))

        # 从变量注册表查找
        if var_name in self.var_registry:
            val = self.var_registry[var_name]
            if isinstance(val, int):
                return val

        return self._parse_bound(var_name)

    def _create_tensor_with_shape(self, var_name: str, memref_str: str, shape: list[int]) -> Optional[TensorRef]:
        """使用指定形状创建张量"""
        try:
            memref_info = parse_memref(memref_str)
            shape_ir = list(shape)
            source = self.tensor_registry.get(var_name)
            # Compute M/K/N are not storage coordinates. Keep the original
            # selected-bank view (including its rank) for RAW/WAR/WAW analysis.
            # Only equal-size, equal-dtype local views establish this equivalence.
            same_storage = (
                source is not None and source.mem_loc in {MemLoc.L1, MemLoc.L0A, MemLoc.L0B, MemLoc.L0C}
                and source.mem_loc == memref_info.mem_loc and source.dtype == memref_info.dtype
                and all(isinstance(d, int) and d >= 0 for d in [*source.shape, *shape_ir])
                and math.prod(source.shape) == math.prod(shape_ir)
            )
            return TensorRef(
                name=var_name,
                shape=shape_ir,
                dtype=memref_info.dtype,
                mem_loc=memref_info.mem_loc,
                raw_tensor=source if same_storage else None,
                dependency_tensor=source if same_storage else None,
            )
        except Exception:
            return None

    def _parse_memref_to_tensor(self, memref_str: str, name: str) -> Optional[TensorRef]:
        """
        从memref类型字符串创建TensorRef

        Args:
            memref_str: memref类型字符串
            name: 张量名称

        Returns:
            TensorRef对象
        """
        memref_info = parse_memref(memref_str)

        # 转换形状
        shape_ir = []
        for dim_idx, dim in enumerate(memref_info.shape):
            if isinstance(dim, int):
                shape_ir.append(dim)
            elif dim == '?':
                # A type-level dynamic dimension is not a tile extent. Keep
                # it unresolved until a view/binding supplies its real value.
                shape_ir.append(f'hivm_dim_{self._python_symbol(name)}_{dim_idx}')
            else:
                # 解析为整数
                shape_ir.append(int(dim))

        tensor = TensorRef(name=name, shape=shape_ir, dtype=memref_info.dtype, mem_loc=memref_info.mem_loc)
        if tensor.mem_loc == MemLoc.GM:
            launch = re.sub(r'_mix_(aic|aiv)$', '', self.current_func_name)
            binding = (getattr(self.param, 'gm_allocations', {}) or {}).get(name.lstrip('%'))
            tensor.physical_address = gm_address.root_descriptor(
                tensor, memref_str, f'{launch}:{name}', self._parse_bound, binding)
            if name not in self._gm_parameter_names:
                tensor.physical_address = {'gm_address_error': f'unknown GM allocation producer for {name}'}
        return tensor

    def _parse_bound(self, bound_str: str) -> int | str:
        """
        解析循环边界表达式

        Args:
            bound_str: 边界表达式字符串

        Returns:
            整数值或str
        """
        bound_str = bound_str.strip()

        # 尝试解析为整数常量
        if bound_str.startswith('%c') and '_i' in bound_str:
            # 格式: %c2048_i32 或 %c-1_i64
            match = re.match(r'%c(-?\d+)_i\d+', bound_str)
            if match:
                return int(match.group(1))

        # 尝试从变量注册表获取
        if bound_str in self.var_registry:
            value = self.var_registry[bound_str]
            if isinstance(value, (int, float)):
                return int(value)
            # 如果是表达式，需要进一步解析
            if isinstance(value, str):
                # 尝试解析常量表达式
                if value.isdigit() or (value.startswith('-') and value[1:].isdigit()):
                    return int(value)

        if bound_str in self.scalar_expr_registry:
            return self.scalar_expr_registry[bound_str]

        # 处理 %argN 格式的变量引用 - 这是函数参数
        if bound_str.startswith('%arg'):
            # Loop-carried SSA values are evaluated later by EventEvaluator.
            return self._python_symbol(bound_str)

        # Keep arbitrary computed SSA values evaluable by the event builder.
        # Real A5 dumps predominantly use numeric SSA names, but named values
        # (for example ``%tile_count``) are legal and occur after canonicalize.
        if bound_str in self.scalar_expr_registry:
            return self.scalar_expr_registry[bound_str]

        # 处理 %N 格式的计算结果引用 (如 %6, %7)
        if bound_str.startswith('%') and bound_str[1:].lstrip('-').isdigit():
            # 这是前序计算的结果，查找其值
            if bound_str in self.var_registry:
                value = self.var_registry[bound_str]
                if isinstance(value, (int, float)):
                    return int(value)
            if bound_str in self.scalar_expr_registry:
                return self.scalar_expr_registry[bound_str]
            return self._python_symbol(bound_str)

        # 尝试直接解析为整数
        try:
            return int(bound_str)
        except ValueError:
            pass

        # Never leak MLIR's leading ``%`` into a Python expression.
        return self._python_symbol(bound_str)

    def _handle_shared_instruction(self, line: str, nodes: list) -> bool:
        """Preserve SSBuffer loads as snapshots and stores as ordered effects."""
        if not self.shared_state:
            return False
        constant = re.match(r'(%[\w.-]+)\s*=\s*llvm\.mlir\.constant\((-?\d+)\s*:\s*i\d+\)', line)
        if constant:
            self.var_registry[constant.group(1)] = int(constant.group(2))
            return True
        pointer = re.match(r'(%[\w.-]+)\s*=\s*llvm\.inttoptr\s+(%[\w.-]+).*to\s*!llvm\.ptr<11>', line)
        if pointer:
            self.shared_pointers[pointer.group(1)] = self._scalar_value_expr(pointer.group(2))
            return True
        load = re.match(r'(%[\w.-]+)\s*=\s*llvm\.load\s+volatile\s+(%[\w.-]+)\s*:\s*!llvm\.ptr<11>\s*->\s*i(\d+)', line)
        store = re.match(r'llvm\.store\s+volatile\s+(%[\w.-]+(?:#\d+)?),\s*(%[\w.-]+)\s*:\s*i(\d+),\s*!llvm\.ptr<11>', line)
        if load or store:
            match = load or store
            pointer_name = match.group(2)
            if pointer_name not in self.shared_pointers:
                raise ValueError(f'Unresolved SSBuffer pointer {pointer_name}: {line}')
            spec = dict(kind='load' if load else 'store', address=self.shared_pointers[pointer_name], width=int(match.group(3)))
            if load:
                result = self._python_symbol(match.group(1))
                self.var_registry.pop(match.group(1), None)
                self.scalar_expr_registry[match.group(1)] = result
                spec['result'] = result
            else:
                spec['value'] = self._scalar_value_expr(match.group(1))
            nodes.append(OpNode(TileOpCode.SCALAR_AIV if self.current_core_type == CoreType.AIV else TileOpCode.SCALAR_AIC,
                                attrs={'raw_inst_name': 'llvm.' + spec['kind'], 'hivm_ssbuffer': spec}))
            return True
        if '!llvm.ptr<11>' in line and ('llvm.load' in line or 'llvm.store' in line or 'llvm.inttoptr' in line):
            raise ValueError(f'Unsupported SSBuffer instruction: {line}')
        return False

    def _handle_scalar_store(self, line: str) -> bool:
        match = re.match(r'memref\.store\s+(%[\w.-]+(?:#\d+)?),\s*(%[\w.-]+)\[([^]]*)\].*:\s*memref<(?:1x)?i\d+>', line)
        if match and (not match.group(3).strip() or self._parse_bound(match.group(3)) == 0):
            self.local_scalar_memory[match.group(2)] = self._scalar_value_expr(match.group(1))
            return True
        return False

    def _parse_assignment(self, line: str):
        """
        解析赋值语句，更新变量注册表

        Args:
            line: 赋值语句行
        """
        line = line.strip()
        metadata = re.match(
            r'(.+?)\s*=\s*memref\.extract_strided_metadata\s+(%[\w.-]+(?:#\d+)?)\s*:', line)
        if metadata:
            names = []
            for result in metadata[1].split(','):
                match = re.fullmatch(r'\s*(%[\w.-]+)(?::(\d+))?\s*', result)
                if not match:
                    raise ValueError(f'Malformed extract_strided_metadata results: {line}')
                names.extend([f'{match[1]}#{i}' for i in range(int(match[2]))]
                             if match[2] else [match[1]])
            source = self.tensor_registry.get(metadata[2])
            if source is None:
                raise ValueError(f'Unknown extract_strided_metadata source: {metadata[2]}')
            base, offset, sizes, strides = extract_metadata(source, names[0])
            values = [offset, *sizes, *strides]
            if len(names) != len(values) + 1:
                raise ValueError(f'extract_strided_metadata result count does not match rank: {line}')
            self.tensor_registry[names[0]] = base
            source_memory = self.scalar_memory.get(metadata[2])
            if source_memory is not None:
                # The rank-zero base starts at the underlying data origin.
                # View offset/strides travel through the separate metadata results.
                self.scalar_memory[names[0]] = (source_memory[0], '0', [])
            for name, value in zip(names[1:], values):
                self.var_registry.pop(name, None)
                self.scalar_expr_registry.pop(name, None)
                if type(value) is int:
                    self.var_registry[name] = value
                else:
                    self.scalar_expr_registry[name] = str(value)
            return

        # 匹配 %var = expr 格式
        match = re.match(r'(%\w+)\s*=\s*(.+)$', line)
        if match:
            var_name = match.group(1)
            expr = match.group(2).strip()

            if expr.startswith('memref.load'):
                load = re.match(r'memref\.load\s+(%[\w.-]+)\[([^]]*)\]', expr)
                if load and load.group(1) in self.local_scalar_memory:
                    self.var_registry.pop(var_name, None)
                    self.scalar_expr_registry[var_name] = self.local_scalar_memory[load.group(1)]
                    return
                if load and load.group(1) in self.scalar_memory:
                    base, offset, strides = self.scalar_memory[load.group(1)]
                    indices = [self._scalar_value_expr(x.strip()) for x in load.group(2).split(',') if x.strip()]
                    address = offset + ''.join(f' + ({i}) * ({s})' for i,s in zip(indices,strides))
                    self.var_registry.pop(var_name, None)
                    self.scalar_expr_registry[var_name] = f'{base}[{address}]'
                return
            if expr.startswith('memref.reinterpret_cast'):
                view = re.match(r'memref\.reinterpret_cast\s+(%[\w.-]+(?:#\d+)?)\s+to offset:\s*\[([^]]*)\].*?strides:\s*\[([^]]*)\]', expr)
                if view and view.group(1) in self.scalar_memory:
                    base = self.scalar_memory[view.group(1)][0]
                    self.scalar_memory[var_name] = (base, self._scalar_value_expr(view.group(2)), [self._scalar_value_expr(x.strip()) for x in view.group(3).split(',') if x.strip()])

            # 如果变量已经有值（由 _parse_arith_instruction 计算），跳过
            if var_name in self.var_registry and isinstance(self.var_registry[var_name], (int, float)):
                return

            # 处理运行时值指令（如 get_block_idx）
            if 'hivm.hir.get_block_idx' in expr or 'hivm.hir.get_sub_block_idx' in expr:
                # 为运行时值提供默认值 0
                self.var_registry[var_name] = 0
                return

            if 'memref.subview' in expr:
                self._handle_memref_subview(var_name, expr)

            elif 'memref.collapse_shape' in expr or 'memref.expand_shape' in expr:
                self._handle_memref_reshape(var_name, expr)

            # 处理memref.view等操作
            elif 'memref.view' in expr:
                self._handle_memref_view(var_name, expr)

            # 处理memref.reinterpret_cast - 需要从sizes或目标memref中提取形状
            elif 'memref.reinterpret_cast' in expr:
                self._handle_memref_reinterpret_cast(var_name, expr)

            # 处理memref.cast - 需要从源memref获取形状，而不是目标memref的动态形状
            elif 'memref.cast' in expr:
                self._handle_memref_cast(var_name, expr)

            # 处理pointer_cast
            elif 'pointer_cast' in expr:
                memref_match = re.search(r'memref<[^>]+>', expr)
                if memref_match:
                    tensor_ir = self._parse_memref_to_tensor(memref_match.group(0), var_name)
                    if tensor_ir:
                        self.tensor_registry[var_name] = tensor_ir

            # 处理算术运算 - 由 _parse_arith_instruction 处理，这里不再重复处理

    def _handle_memref_view(self, var_name: str, expr: str) -> None:
        """Rebase a byte buffer without losing its allocation identity."""
        match = re.match(r'memref\.view\s+(%[\w.-]+)\s*\[([^]]+)\]\s*\[([^]]*)\]', expr)
        memrefs = self._extract_memrefs(expr)
        if match is None or len(memrefs) != 2:
            raise ValueError(f'Unsupported memref.view: {expr}')
        src_var = match.group(1)
        source = self.tensor_registry.get(src_var)
        if source is None:
            source = self._parse_memref_to_tensor(memrefs[0], src_var)
        target = self._parse_memref_to_tensor(memrefs[-1], var_name)
        if source is None or target is None or len(source.shape) != 1 or source.dtype.size != 1:
            raise ValueError(f'memref.view requires a one-dimensional byte buffer: {expr}')
        if source.mem_loc != target.mem_loc:
            raise ValueError(f'memref.view cannot change address space: {expr}')
        sizes = [self._parse_bound(x.strip()) for x in match.group(3).split(',') if x.strip()]
        shape = list(parse_memref(memrefs[-1]).shape)
        if shape.count('?') != len(sizes):
            raise ValueError(f'memref.view dynamic size count mismatch: {expr}')
        dynamic = iter(sizes)
        target.shape = [next(dynamic) if dim == '?' else dim for dim in shape]
        shift = self._parse_bound(match.group(2).strip())
        strides = gm_address.strides_for(target.shape, target.dtype.size)
        if target.mem_loc == MemLoc.GM:
            def rebase(view):
                # view changes the aligned pointer; a later reinterpret_cast
                # replaces its element offset but must retain this byte shift.
                base = gm_address.expr('+', view.get('gm_base_offset', 0), view['gm_byte_offset'])
                return dict(view, gm_base_offset=gm_address.expr('+', base, shift),
                            gm_byte_offset=0, byte_strides=strides,
                            gm_parameter_view_offset=gm_address.expr('+',
                                gm_address.expr('+', view.get('gm_parameter_view_offset', 0),
                                                view['gm_byte_offset']), shift))
            target.physical_address = gm_address.map_descriptor(gm_address.descriptor(source), rebase)
        else:
            target.physical_address = {'hivm_local_view': local_address.map_view(
                local_address.descriptor(source), lambda view: dict(view,
                    byte_offset=gm_address.expr('+', view['byte_offset'], shift),
                    strides=strides, shape=list(target.shape)))}
        target.raw_tensor = source
        self.tensor_source_map[var_name] = src_var
        self.tensor_registry[var_name] = target

    def _handle_memref_subview(self, var_name: str, expr: str) -> None:
        """Preserve a subview's bounded tile shape instead of expanding ``?`` to 1024."""
        match = re.search(
            r'memref\.subview\s+(%[\w.-]+)\s*\[([^\]]*)\]\s*'
            r'\[([^\]]*)\]\s*\[([^\]]*)\]',
            expr,
        )
        if not match:
            return
        src_var = match.group(1)
        memrefs = self._extract_memrefs(expr)
        src_tensor = self.tensor_registry.get(src_var)
        if src_tensor is None and memrefs:
            src_tensor = self._parse_memref_to_tensor(memrefs[0], src_var)
        if src_tensor is None:
            return

        size_tokens = [token.strip() for token in match.group(3).split(',')]
        shape = []
        for index, token in enumerate(size_tokens):
            resolved = self._parse_bound(token)
            fallback = src_tensor.shape[index] if index < len(src_tensor.shape) else 1
            shape.append(resolved)
        physical = None
        if src_tensor.mem_loc == MemLoc.GM:
            keep = list(range(len(shape)))
            target_shape = list(parse_memref(memrefs[-1]).shape)
            if len(target_shape) < len(shape):
                # Drop only unit dimensions, in the order specified by result rank.
                keep = []
                j = 0
                for i, dim in enumerate(shape):
                    if j < len(target_shape) and (target_shape[j] == '?' or target_shape[j] == dim):
                        keep.append(i); j += 1
                    elif dim != 1:
                        raise ValueError(f'Cannot prove rank-reduced GM subview: {expr}')
                if j != len(target_shape):
                    raise ValueError(f'GM subview rank reduction mismatch: {expr}')
            physical = gm_address.subview(gm_address.descriptor(src_tensor),
                [self._parse_bound(x.strip()) for x in match.group(2).split(',')],
                [self._parse_bound(x.strip()) for x in match.group(4).split(',')], keep)
            shape = [shape[i] for i in keep]
        if src_tensor.mem_loc != MemLoc.GM:
            offsets = [self._parse_bound(x.strip()) for x in match.group(2).split(',')]
            steps = [self._parse_bound(x.strip()) for x in match.group(4).split(',')]
            target_shape = list(parse_memref(memrefs[-1]).shape)
            keep, j = [], 0
            for i, dim in enumerate(shape):
                if j < len(target_shape) and (target_shape[j] == '?' or target_shape[j] == dim):
                    keep.append(i)
                    j += 1
                elif dim != 1:
                    raise ValueError(f'Cannot prove rank-reduced local subview: {expr}')
            if j != len(target_shape):
                raise ValueError(f'Local subview rank reduction mismatch: {expr}')
            physical = {'hivm_local_view': local_address.subview(
                local_address.descriptor(src_tensor), offsets, shape, steps, keep)}
            shape = [shape[i] for i in keep]
        zero_view = all(self._parse_bound(x.strip()) == 0 for x in match.group(2).split(',')) and all(self._parse_bound(x.strip()) == 1 for x in match.group(4).split(','))
        self.tensor_source_map[var_name] = src_var
        self.tensor_registry[var_name] = TensorRef(
            physical_address=physical,
            metadata_zero_based_view=zero_view,
            # A bounded zero-origin subview remains inside the selected bank.
            # Keep the whole parent footprint conservatively; do not invent
            # a tighter cross-rank footprint for partial or strided views.
            dependency_tensor=src_tensor if (zero_view and src_tensor.mem_loc == MemLoc.UB
                                             and src_tensor.dependency_tensor is not None) else None,
            name=var_name,
            shape=shape,
            dtype=src_tensor.dtype,
            mem_loc=src_tensor.mem_loc,
            raw_tensor=src_tensor,
        )

    def _handle_memref_reshape(self, var_name: str, expr: str) -> None:
        """Derive reshape extents from source dimensions and reassociation."""
        match = re.search(r'memref\.(?:collapse_shape|expand_shape)\s+(%[\w.-]+)', expr)
        if not match:
            return
        src_var = match.group(1)
        src_tensor = self.tensor_registry.get(src_var)
        memrefs = self._extract_memrefs(expr)
        target = self._parse_memref_to_tensor(memrefs[-1], var_name) if memrefs else None
        if target is None:
            return
        if src_tensor is not None:
            groups_match = re.search(r'\[\[(.*?)\]\]', expr)
            if groups_match is None:
                raise ValueError(f'Missing reshape reassociation: {expr}')
            groups = [[int(d) for d in re.findall(r'\d+', group)]
                      for group in re.split(r'\]\s*,\s*\[', groups_match.group(1))]

            def product(dims):
                if all(isinstance(d, int) for d in dims):
                    return math.prod(dims)
                return '(' + ' * '.join(f'({d})' for d in dims) + ')'

            if 'memref.collapse_shape' in expr:
                target.shape = [product([src_tensor.shape[i] for i in group]) for group in groups]
            else:
                shape = list(parse_memref(memrefs[-1]).shape)
                explicit = re.search(r'output_shape\s*\[([^]]*)\]', expr)
                if explicit:
                    shape = [self._parse_bound(d.strip()) for d in explicit.group(1).split(',')]
                for source_dim, group in zip(src_tensor.shape, groups):
                    dynamic = [i for i in group if shape[i] == '?']
                    if len(dynamic) > 1:
                        raise ValueError(f'Ambiguous expand_shape requires output_shape: {expr}')
                    if dynamic:
                        divisor = product([shape[i] for i in group if i not in dynamic])
                        if isinstance(source_dim, int) and isinstance(divisor, int):
                            if not divisor or source_dim % divisor:
                                raise ValueError(f'Non-integral expand_shape: {expr}')
                            shape[dynamic[0]] = source_dim // divisor
                        else:
                            shape[dynamic[0]] = f'(({source_dim}) // ({divisor}))'
                target.shape = shape
            target.raw_tensor = src_tensor
            # Reshape changes logical rank, not the storage occupied by the view.
            # Keep dependency coordinates in the source's rank so a selected
            # double-buffer bank cannot collapse back to offset zero.
            if src_tensor.mem_loc == MemLoc.UB:
                target.dependency_tensor = src_tensor
            if src_tensor.mem_loc != MemLoc.GM:
                target.physical_address = {'hivm_local_view': local_address.reshape(
                    local_address.descriptor(src_tensor), groups, target.shape, 'memref.collapse_shape' in expr)}
            if src_tensor.mem_loc == MemLoc.GM:
                target.physical_address = gm_address.reshape(gm_address.descriptor(src_tensor), groups, target.shape, 'memref.collapse_shape' in expr)
        elif '?' in parse_memref(memrefs[-1]).shape:
            raise ValueError(f'Dynamic reshape has no source shape: {expr}')
        self.tensor_source_map[var_name] = src_var
        self.tensor_registry[var_name] = target

    def _handle_memref_reinterpret_cast(self, var_name: str, expr: str):
        """
        处理memref.reinterpret_cast操作，从sizes或目标memref中提取形状

        memref.reinterpret_cast 格式:
        %var = memref.reinterpret_cast %src to offset: [...], sizes: [dim1, dim2, ...], strides: [...] : src_type to dst_type

        Args:
            var_name: 目标变量名
            expr: 表达式字符串
        """
        # 尝试从sizes属性中提取形状
        # 格式: sizes: [dim1, dim2, ...]
        sizes_match = re.search(r'sizes:\s*\[([^\]]+)\]', expr)
        if sizes_match:
            sizes_str = sizes_match.group(1)
            # 解析每个维度
            shape = []
            for dim_str in sizes_str.split(','):
                shape.append(self._parse_bound(dim_str.strip()))

            # 提取memref信息获取dtype和mem_loc
            memrefs = self._extract_memrefs(expr)
            memref_str = memrefs[-1] if memrefs else None
            if memref_str:
                memref_info = parse_memref(memref_str)
                shape_ir = list(shape)
                tensor_ir = TensorRef(
                    name=var_name,
                    shape=shape_ir,
                    dtype=memref_info.dtype,
                    mem_loc=memref_info.mem_loc
                )
                if tensor_ir.mem_loc == MemLoc.GM:
                    view = re.search(r'memref\.reinterpret_cast\s+(%[\w.-]+(?:#\d+)?)\s+to offset:\s*\[([^]]*)\].*?strides:\s*\[([^]]*)\]', expr)
                    if view:
                        src = self.tensor_registry.get(view.group(1))
                        if src is None and memrefs:
                            src = self._parse_memref_to_tensor(memrefs[0], view.group(1))
                        if src is not None:
                            source = dict(gm_address.descriptor(src))
                            # Unknown source layout does not invalidate a new explicit descriptor.
                            if 'gm_allocation' in source:
                                source.pop('gm_address_error', None)
                            tensor_ir.physical_address = gm_address.reinterpret(source,
                                self._parse_bound(view.group(2).strip()),
                                [self._parse_bound(x.strip()) for x in view.group(3).split(',')], tensor_ir.dtype.size)
                    if tensor_ir.physical_address is None:
                        tensor_ir.physical_address = {'gm_address_error': f'unresolved reinterpret source: {var_name}'}
                else:
                    view = re.search(r'memref\.reinterpret_cast\s+(%[\w.-]+(?:#\d+)?)\s+to offset:\s*\[([^]]*)\].*?strides:\s*\[([^]]*)\]', expr)
                    if view:
                        src = self.tensor_registry.get(view[1])
                        if src is None:
                            raise ValueError(f'Unknown local reinterpret source: {view[1]}')
                        offset = self._parse_bound(view[2].strip())
                        strides = [self._parse_bound(x.strip()) for x in view[3].split(',') if x.strip()]
                        tensor_ir.physical_address = {'hivm_local_view': local_address.map_view(
                            local_address.descriptor(src),
                            lambda parent: dict(parent,
                                byte_offset=gm_address.expr('*', offset, tensor_ir.dtype.size),
                                shape=list(shape),
                                strides=[gm_address.expr('*', stride, tensor_ir.dtype.size) for stride in strides]))}
                self.tensor_registry[var_name] = tensor_ir
                return

        # 如果无法从sizes提取，尝试从目标memref提取
        # 目标memref是最后一个memref<...>
        memref_str = self._extract_memref(expr)
        if memref_str:
            tensor_ir = self._parse_memref_to_tensor(memref_str, var_name)
            if tensor_ir:
                self.tensor_registry[var_name] = tensor_ir

    def _handle_memref_cast(self, var_name: str, expr: str):
        """
        处理memref.cast操作，从源tensor获取形状

        memref.cast 格式:
        %cast = memref.cast %src : memref<固定形状> to memref<?x?x?...>

        对于目标memref带有动态形状(?)的情况，使用源memref的固定形状

        Args:
            var_name: 目标变量名
            expr: 表达式字符串
        """
        # 提取源变量名
        # 格式: memref.cast %src : ...
        src_match = re.search(r'memref\.cast\s+(%\w+)', expr)
        if not src_match:
            return
        src_var = src_match.group(1)

        # 提取源memref类型（第一个memref<...>，它有固定形状）
        # 格式: memref.cast %src : memref<固定形状> to memref<动态形状>
        src_memref = self._extract_memref(expr, src_var)

        # 尝试提取目标memref类型
        dst_memref_match = re.search(r'to\s+(memref<[^>]+>)', expr)
        if dst_memref_match:
            dst_memref = dst_memref_match.group(1)
        else:
            dst_memref = None

        # 记录源tensor映射关系
        self.tensor_source_map[var_name] = src_var

        # 检查源tensor是否已在registry中
        if src_var in self.tensor_registry:
            # 直接使用源tensor的形状创建目标tensor
            src_tensor = self.tensor_registry[src_var]
            tensor_ir = TensorRef(
                name=var_name,
                shape=src_tensor.shape,
                dtype=src_tensor.dtype,
                mem_loc=src_tensor.mem_loc,
                raw_tensor=src_tensor,
                dependency_tensor=src_tensor if (src_tensor.mem_loc == MemLoc.UB
                                                 and src_tensor.dependency_tensor is not None) else None,
            )
            self.tensor_registry[var_name] = tensor_ir
        elif src_memref:
            # 从源memref创建tensor
            tensor_ir = self._parse_memref_to_tensor(src_memref, var_name)
            if tensor_ir:
                self.tensor_registry[var_name] = tensor_ir

    def _parse_arith_instruction(self, arith_op_info: ArithOpInfo) -> Optional[OpNode]:
        """
        解析arith操作，生成OpNode

        Args:
            arith_op_info: scalar算术操作信息

        Returns:
            OpNode对象
        """
        if arith_op_info.op_name == 'arith.select' and 'memref<' in arith_op_info.raw_line:
            condition, yes, no = arith_op_info.operands[:3]
            left, right = self.tensor_registry.get(yes), self.tensor_registry.get(no)
            if left is not None and right is not None:
                cond = self._scalar_value_expr(condition)
                shape = [a if a == b else f'({a} if {cond} else {b})' for a,b in zip(left.shape, right.shape)]
                self.tensor_registry[arith_op_info.result_var] = TensorRef(
                    name=arith_op_info.result_var, shape=shape, dtype=left.dtype,
                    mem_loc=left.mem_loc, raw_tensor=left if left is right else None,
                    physical_address=(gm_address.select(cond, left, right) if left.mem_loc == MemLoc.GM
                                      else {'hivm_local_view': local_address.select(eval_static_expr(cond) if isinstance(self.var_registry.get(condition), (int, bool)) else cond, left, right)}))
                return OpNode(TileOpCode.SCALAR_AIV if self.current_core_type == CoreType.AIV else TileOpCode.SCALAR_AIC,
                              attrs={'raw_inst_name': 'arith.select'})

        # 获取指令映射
        inst_name, raw_inst_name = get_arith_op_tile_code(arith_op_info.op_name)
        if inst_name == 'UNKNOWN':
            return None

        # 解析数据类型
        dtype = parse_dtype(arith_op_info.dtype)

        # 尝试计算算术表达式的值并记录到 var_registry
        self._try_eval_arith_op(arith_op_info)
        scalar_assignment = None
        if self.shared_state and arith_op_info.result_var not in self.var_registry:
            # Evaluate SSA once at its instruction. Repeated inlining of MIX
            # guards otherwise grows exponentially and can reread changed state.
            name = self._python_symbol(arith_op_info.result_var)
            scalar_assignment = {'result': name, 'expression': self.scalar_expr_registry[arith_op_info.result_var]}
            self.scalar_expr_registry[arith_op_info.result_var] = name

        # 确定内存位置 - Scalar 操作的内存位置不重要，使用默认值
        mem_loc = MemLoc.UB if self.current_core_type == CoreType.AIV else MemLoc.L1
        if inst_name == 'SCALAR_OP':
            inst_name = 'SCALAR_AIV' if self.current_core_type == CoreType.AIV else 'SCALAR_AIC'

        # 创建输入张量
        input_tensors = []
        for operand in arith_op_info.operands:
            if operand in self.tensor_registry:
                input_tensors.append(self.tensor_registry[operand])
            else:
                # 创建临时张量
                temp_tensor = self._create_scalar_tensor_with_mem(operand, dtype, mem_loc)
                self.tensor_registry[operand] = temp_tensor
                input_tensors.append(temp_tensor)

        # 创建输出张量
        output_tensor = self._create_scalar_tensor_with_mem(arith_op_info.result_var, dtype, mem_loc)
        self.tensor_registry[arith_op_info.result_var] = output_tensor

        # 创建OpNode
        try:
            op_code = TileOpCode[inst_name]
        except KeyError:
            # 未知操作码，使用NULL_OP
            op_code = TileOpCode.NULL_OP

        return OpNode(
            op_code=op_code,
            # TS-MIR scalar_aic/scalar_aiv are timing-only operations. Keep the
            # SSA tensors in the adaptor registry for expression evaluation,
            # but do not expose them as schema operands.
            inputs=[],
            outputs=[],
            attrs={'raw_inst_name': raw_inst_name, **({'hivm_scalar_assign': scalar_assignment} if scalar_assignment else {})}
        )

    def _try_eval_arith_op(self, arith_op_info: ArithOpInfo) -> None:
        """
        尝试计算算术操作的值并记录到 var_registry

        Args:
            arith_op_info: 算术操作信息
        """
        # 获取操作数的值
        self.scalar_expr_registry[arith_op_info.result_var] = self._canonical_scalar_expr(
            arith_op_info
        )
        expression = self.scalar_expr_registry[arith_op_info.result_var]
        try:
            folded = eval_static_expr(expression)
            if isinstance(folded, (int, float)):
                self.var_registry[arith_op_info.result_var] = folded
                return
        except (NameError, SyntaxError, TypeError, ValueError, ZeroDivisionError):
            pass
        self.var_registry.pop(arith_op_info.result_var, None)

    def _scalar_value_expr(self, name):
        value = self.var_registry.get(name)
        if isinstance(value, (int, float)):
            return str(value)
        return self.scalar_expr_registry.get(name, self._python_symbol(name) if name.startswith('%') else name)

    def _canonical_scalar_expr(self, arith_op_info: ArithOpInfo) -> str:
        """Return an evaluable, SSA-name-independent scalar expression."""
        if arith_op_info.op_name in ('affine.apply', 'affine.min', 'affine.max'):
            applied = re.search(r'affine\.(?:apply|min|max)\s+(#[\w.-]+)\((.*?)\)(?:\[(.*?)\])?', arith_op_info.raw_line)
            inline = re.search(r'affine\.(?:apply|min|max)\s+affine_map<(.*?)>\((.*?)\)(?:\[(.*?)\])?', arith_op_info.raw_line)
            if inline or (applied and applied.group(1) in self.affine_maps):
                spec = inline.group(1) if inline else self.affine_maps[applied.group(1)]
                signature, expr = spec.split('->', 1)
                formals = re.findall(r'\b[ds]\d+\b', signature)
                operands_match = inline or applied
                actual = [x.strip() for group in operands_match.groups()[1:] if group for x in group.split(',')]
                if len(formals) != len(actual):
                    raise ValueError(f'Affine map operand count mismatch: {arith_op_info.raw_line}')
                bindings = dict(zip(formals, [self._scalar_value_expr(x) for x in actual]))
                expr = expr.strip()
                if arith_op_info.op_name != 'affine.apply':
                    results = [affine_expr_to_python(part.strip(), bindings)
                               for part in expr[1:-1].split(',')]
                    if len(results) == 1:
                        return results[0]
                    return f'{arith_op_info.op_name.split(".")[1]}({", ".join(results)})'
                return affine_expr_to_python(expr, bindings)
            raise ValueError(f'Unsupported affine map: {arith_op_info.raw_line}')
        operands = []
        for operand in arith_op_info.operands:
            value = self.var_registry.get(operand)
            if isinstance(value, (int, float)):
                operands.append(str(value))
            else:
                operands.append(self.scalar_expr_registry.get(
                    operand, self._python_symbol(operand)
                ))
        if arith_op_info.op_name in {
            'arith.index_cast', 'arith.index_castui', 'arith.extsi',
            'arith.extui', 'arith.trunci',
        } and operands:
            from .scalar_cast import integer_cast_expr
            return integer_cast_expr(arith_op_info.op_name, operands[0], arith_op_info.raw_line)
        if arith_op_info.op_name == 'arith.negf' and operands:
            return f'(-({operands[0]}))'
        if arith_op_info.op_name in {'arith.sitofp', 'arith.extf', 'arith.truncf'} and operands:
            return operands[0]
        if arith_op_info.op_name == 'arith.select' and len(operands) >= 3:
            return f"({operands[1]} if {operands[0]} else {operands[2]})"
        from .scalar_cast import integer_operation_expr
        integer_expression = integer_operation_expr(arith_op_info.op_name, operands, arith_op_info.raw_line)
        if integer_expression is not None:
            return integer_expression
        binary = {'arith.addf': '+', 'arith.subf': '-', 'arith.mulf': '*', 'arith.divf': '/'}
        if arith_op_info.op_name in binary and len(operands) >= 2:
            return f"({operands[0]} {binary[arith_op_info.op_name]} {operands[1]})"
        if arith_op_info.op_name in {'arith.minf', 'arith.maxf'} and len(operands) >= 2:
            function = 'min' if arith_op_info.op_name == 'arith.minf' else 'max'
            return f"{function}({operands[0]}, {operands[1]})"
        return f"{arith_op_info.op_name}({','.join(operands)})"

    def _create_scalar_tensor_with_mem(self, var_name: str, dtype: DType, mem_loc: MemLoc) -> TensorRef:
        """
        创建标量张量，指定内存位置

        Args:
            var_name: 变量名
            dtype: 数据类型
            mem_loc: 内存位置

        Returns:
            TensorRef对象
        """
        name = var_name
        return TensorRef(
            name=name,
            shape=[1],
            dtype=dtype,
            mem_loc=mem_loc
        )

    def _create_scalar_tensor(self, var_name: str, dtype: DType) -> TensorRef:
        """
        创建标量张量

        Args:
            var_name: 变量名
            dtype: 数据类型

        Returns:
            TensorRef对象
        """
        name = var_name
        return TensorRef(
            name=name,
            shape=[1],
            dtype=dtype,
            mem_loc=MemLoc.UB if self.current_core_type == CoreType.AIV else MemLoc.L1
        )

    def _create_temp_tensor(self, var_name: str, line: str, is_input: bool) -> Optional[TensorRef]:
        """
        创建临时张量

        Args:
            var_name: 变量名
            line: 所在行
            is_input: 是否为输入

        Returns:
            TensorRef对象
        """
        # 尝试从行中提取memref信息（支持嵌套<>）
        memref_str = self._extract_memref(line)
        if memref_str:
            return self._parse_memref_to_tensor(memref_str, var_name)

        # 创建默认张量
        return TensorRef(
            name=var_name,
            shape=[1],
            dtype=DType.FP32,
            mem_loc=MemLoc.UB if self.current_core_type == CoreType.AIV else MemLoc.L1
        )

    def _extract_memref(self, line: str, var_name: str = None) -> Optional[str]:
        """
        从行中提取memref字符串（支持嵌套<>）

        Args:
            line: 代码行
            var_name: 可选的变量名，用于提取该变量对应的memref

        Returns:
            memref字符串，如果未找到返回None
        """
        if var_name:
            # 查找特定变量对应的memref
            # 格式: %var_name : memref<...>
            pattern = re.escape(var_name) + r'\s*:\s*(memref<)'
            match = re.search(pattern, line)
            if match:
                start = match.start(1)
                # 从memref<开始，找到匹配的>
                i = start + 7  # 跳过 'memref<'
                depth = 1
                while i < len(line) and depth > 0:
                    if line[i] == '<':
                        depth += 1
                    elif line[i] == '>':
                        depth -= 1
                    i += 1
                return line[start:i]

        # 提取第一个memref
        start = line.find('memref<')
        if start == -1:
            return None

        depth = 1
        i = start + 7  # 跳过 'memref<'
        while i < len(line) and depth > 0:
            if line[i] == '<':
                depth += 1
            elif line[i] == '>':
                depth -= 1
            i += 1
        return line[start:i]

    def _extract_memrefs(self, line: str) -> list[str]:
        """Extract every balanced ``memref<...>`` type from one MLIR line."""
        result = []
        cursor = 0
        while True:
            start = line.find('memref<', cursor)
            if start < 0:
                break
            depth = 1
            index = start + 7
            while index < len(line) and depth > 0:
                if line[index] == '<':
                    depth += 1
                elif line[index] == '>':
                    depth -= 1
                index += 1
            result.append(line[start:index])
            cursor = index
        return result


def build_mir_from_hivm(mlir_code: str, param, backend_config: ResolvedBackend, *, full_grid=False) -> Module:
    """从HIVM MLIR代码直接构建TS-MIR Module。"""
    builder = HIVMToIrBuilder(mlir_code, param, backend_config, full_grid=full_grid)
    return builder.parse_mir()
