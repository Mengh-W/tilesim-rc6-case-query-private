"""Shared TTIR event traversal, dependency tracking and original source positions."""
import re
from typing import List
from core.frontend.adaptor.ttir.events import InstEvent, TensorData
from core.frontend.adaptor.ttir.memory_parser import (
    _infer_ttir_load_output_mem_loc,
    _parse_load_operation,
    _parse_store_operation,
)
from core.frontend.adaptor.ttir.operation_parser import (
    _parse_insert_slice_to_tensor_data,
    _parse_multi_line_operation,
    _parse_operation_broadcast,
    _parse_operation_dot,
    _parse_operation_to_tensor_data,
    _parse_reshape_type_operation,
    _parse_scalar_operation,
)
from core.frontend.adaptor.ttir.source_parser import _entry_source, _operation_attributes, _record_control
from core.frontend.adaptor.ttir.structure import _find_module_body_lines
from core.frontend.adaptor.ttir.tensor_parser import extract_tensor_shapes, parse_shape_from_string
from core.frontend.adaptor.ttir.ttir_utils import data_type_mapping, init_logger

logger = init_logger()
log_debug = logger.debug


def _extract_arith_operations_as_tensor_data(mlir_code: str, lines, start_line, end_line,
                                           *, operation_parser=None, region_parser=None, context=None) -> List[InstEvent]:
    # 提取操作并转换为TensorData
    inst_event_list = []
    operation_count = 0
    output_tensor_from_event = {}  # ttir tensor标识 : event_id, 用于构建event前序依赖
    output_tensor_mem_loc = {}  # ttir tensor标识 : 该tensor当前所在memory，用于store/load消费推断
    tensor_shapes = extract_tensor_shapes(mlir_code)

    symbols = {arg['id']: dict(arg) for arg in context['arguments']} if context is not None else {}
    scopes = []
    leading_lines = mlir_code[:len(mlir_code) - len(mlir_code.lstrip())].count("\n")
    i = start_line
    while i < min(end_line + 1, len(lines)):
        line = lines[i].strip()
        if context is not None and _record_control(line, i, symbols, scopes, context):
            i += 1
            continue
        if not line or 'scf.for' in line or 'scf.yield' in line:
            i += 1
            continue
        if context is not None:
            operation = _operation_attributes(line, context['source'].get(i, {}), symbols)
            if operation is None:
                i += 1
                continue

        source_line_index = i
        load_output_mem_loc = _infer_ttir_load_output_mem_loc(lines, i) if 'tt.load' in line else "UB"
        store_input_mem_loc = "UB"
        if 'tt.store' in line:
            store_tensor_ids = re.findall(r'%[\w]+', line)
            if len(store_tensor_ids) >= 2:
                store_input_mem_loc = output_tensor_mem_loc.get(store_tensor_ids[1], "UB")
        operation_parsers = {
            'tt.load': (_parse_load_operation, [line, operation_count, load_output_mem_loc]),
            'tt.store': (_parse_store_operation, [line, operation_count, store_input_mem_loc]),
            'tensor.insert_slice': (_parse_insert_slice_to_tensor_data, [line, operation_count]),
            # 优先精确匹配
            'arith.muli': (_parse_scalar_operation, [line, operation_count, tensor_shapes, mlir_code]),
            'arith.': (_parse_operation_to_tensor_data, [line, operation_count, tensor_shapes, mlir_code]),
            'math.': (_parse_operation_to_tensor_data, [line, operation_count, tensor_shapes, mlir_code]),
            'tt.broadcast': (_parse_operation_broadcast, [line, operation_count]),
            'tt.dot': (_parse_operation_dot, [line, operation_count, tensor_shapes, mlir_code]),
            'tt.trans': (_parse_reshape_type_operation, [line, operation_count, tensor_shapes, mlir_code]),
            'arith.truncf': (_parse_reshape_type_operation, [line, operation_count, tensor_shapes, mlir_code])
        }

        if line.endswith("({") or re.search(r'"?tt\.reduce"?\s*\(', line):
            try:
                parsed_region = region_parser(lines, i, operation_count) if region_parser else None
            except NotImplementedError:
                if context is None:
                    raise
                # The source semantics pass records unsupported combiners as diagnostics.
                parsed_region = None
            inst_event, multi_line_num = (parsed_region if parsed_region is not None
                                          else _parse_multi_line_operation(lines, i, operation_count))
            extracted = inst_event is not None
            if extracted:
                inst_event_list.append(inst_event)
            i += multi_line_num
        else:
            typed_event = operation_parser(line, operation_count) if operation_parser else None
            if typed_event is not None:
                inst_event_list.append(typed_event)
            extracted = typed_event is not None or any(
                process_event(inst_event_list, func, args)
                for pattern, (func, args) in operation_parsers.items()
                if pattern in line
            )

        # 处理event之间的数据依赖
        tensor_ids = re.findall(r'%[\w]+', line)
        # 找不到id的认为没有前后依赖关系，直接跳过
        if len(tensor_ids) == 0:
            i += 1
            continue
        if 'tt.store' not in line:  # store没有输出
            output_tensor_from_event[tensor_ids[0]] = operation_count
        depend_id_list = []
        for tensor_id in tensor_ids[1:]:
            if (depend_id := output_tensor_from_event.get(tensor_id)) is not None:
                depend_id_list.append(depend_id)
        if extracted:
            inst_event_list[-1].event_depend_id = depend_id_list
            if 'tt.store' not in line and inst_event_list[-1].output_tensors:
                output_tensor_mem_loc[tensor_ids[0]] = inst_event_list[-1].output_tensors[0].mem_loc
        else:
            # 对于未提取的ir行，解析入参和出参，用于构建event依赖。输入输出tensor只需获取名称即可
            tensor_matches = re.findall(r'tensor<[^>]+>', line)
            if tensor_matches:
                output_shape, output_dtype = parse_shape_from_string(tensor_matches[-1])
                output_dtype = data_type_mapping[output_dtype] if output_dtype != 'unknown' else 'FP32'
            else:
                output_shape, output_dtype = [1], 'FP32'
            # NEXT 此处的input tensor的shape需要确定
            input_tensors = [TensorData(tensor_id, [1], 'FP32', 'UB', 'unknown') for tensor_id in tensor_ids[1:]]
            output_tensors = [TensorData(tensor_ids[0], output_shape, output_dtype, 'UB', 'unknown')]
            operation_pattern = re.compile(r'%\w+\s*=\s*([a-zA-Z0-9_.]+)')
            match = operation_pattern.search(line)
            raw_inst_name = match.group(1) if match is not None else "unknown"
            inst_event_list.append(
                InstEvent(operation_count, input_tensors, output_tensors, "(raw) " + raw_inst_name, raw_inst_name,
                          depend_id_list))
            output_tensor_mem_loc[tensor_ids[0]] = output_tensors[0].mem_loc

        if inst_event_list:
            if context is None:
                inst_event_list[-1].source_line = source_line_index + 1 + leading_lines
            else:
                inst_event_list[-1].source_line = context['source'][source_line_index]['canonical_line']
                inst_event_list[-1].attrs.update(ttir=operation, line=source_line_index)
        operation_count += 1
        i += 1
    return inst_event_list


def count_events_in_line_range(mlir_code: str, lines: List[str], start_line: int, end_line: int) -> int:
    """统计指定行范围内解析出的event数量（包含load/store）。"""
    if start_line > end_line:
        return 0
    events = _extract_arith_operations_as_tensor_data(mlir_code, lines, start_line, end_line)
    return len(events)


def extract_arith_operations_as_tensor_data(mlir_code: str, *, entry=None, context=None,
                                            operation_parser=None, region_parser=None) -> List[InstEvent]:
    """Extract instruction events, optionally retaining the selected entry's typed SSA and source positions."""
    if context is not None:
        mlir_code = _entry_source(mlir_code, entry, context)
        context['code'] = mlir_code
    lines = mlir_code.strip().split('\n')
    start_line, end_line = _find_module_body_lines(lines)
    return _extract_arith_operations_as_tensor_data(
        mlir_code, lines, start_line, end_line, operation_parser=operation_parser,
        region_parser=region_parser, context=context)


def process_event(inst_event_list, parse_func, parse_func_args):
    inst_event = parse_func(*parse_func_args)
    if inst_event is not None and inst_event.inst_name != 'unknown':
        inst_event_list.append(inst_event)
        log_debug(f"提取操作 {parse_func_args[1]}: {inst_event.inst_name}, "
                  f"shape: {inst_event.input_tensors[0].shape}")
        return True
    return False
