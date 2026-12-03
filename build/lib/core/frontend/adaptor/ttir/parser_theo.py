"""THEO load-to-store analysis window and synthetic load compatibility."""
import re
from typing import Dict, List, Tuple
from core.frontend.adaptor.ttir.events import InstEvent
from core.frontend.adaptor.ttir.parser import _extract_arith_operations_as_tensor_data
from core.frontend.adaptor.ttir.ttir_utils import init_logger

logger = init_logger()
log_debug = logger.debug


def _find_dummy_load_line_pos(innermost_loop, lines):
    """查找load行插入位置"""
    if innermost_loop is not None:  # 优先找最内层循环开始的位置
        return innermost_loop['body_start']
    else:
        for i, line in enumerate(lines):
            tensor_ids = re.findall(r'%[\w]+', line)
            if tensor_ids and tensor_ids[0] == '%0':  # 输出为%0的位置
                return i
    logger.error(f"未找到合适的load行插入位置")
    return 0


def find_load_store_lines(mlir_code, innermost_loop):
    """查找load和store操作，并支持补全"""
    lines = mlir_code.strip().split('\n')
    load_line, store_line = _find_load_store_lines(lines, innermost_loop)
    if load_line == -1 or store_line == -1 or store_line <= load_line:
        logger.warning(f"无法找到有效的load/store对 (load: {load_line}, store: {store_line})")
        if load_line == -1 and store_line != -1:
            load_line = _find_dummy_load_line_pos(innermost_loop, lines)
            lines.insert(load_line, '%dummy_0 = tt.load %dummy_1, %dummy_2, %dummy_3 : tensor<1x!tt.ptr<f32>>')
            store_line += 1
        else:
            raise ValueError(f"不支持load/store对补全，load_line = {load_line}，store_line = {store_line}")
    logger.info(f"ttir分析范围: 第{load_line}行到第{store_line}行")
    return lines, load_line, store_line


def _find_load_store_lines(lines: List[str], innermost_loop: Dict) -> Tuple[int, int]:
    """查找load和store操作的行号"""
    load_line, store_line = -1, -1
    if innermost_loop is None:
        start = 0
        end = len(lines)
    else:
        start = innermost_loop['body_start']
        end = innermost_loop['end_line']
    # 在循环体中搜索
    for i in range(start, end):
        if i >= len(lines):
            break

        line = lines[i].strip()
        if 'tt.load' in line and load_line == -1:
            load_line = i
        elif 'tt.store' in line:
            store_line = i

    # 如果没找到，在整个代码中搜索
    if load_line == -1:
        for i, line in enumerate(lines):
            if 'tt.load' in line:
                load_line = i
                break

    if store_line == -1:
        for i, line in enumerate(lines):
            if 'tt.store' in line:
                store_line = i
                break

    return load_line, store_line


def extract_load_store_window_operations_as_tensor_data(mlir_code: str) -> List[InstEvent]:
    """提取load到store窗口的操作（兼容原theo链路假设）。"""
    lines, load_line, store_line = find_load_store_lines(mlir_code, None)
    return _extract_arith_operations_as_tensor_data(mlir_code, lines, load_line, store_line)


def analyze_mlir_code(mlir_code: str) -> List[InstEvent]:
    """分析MLIR代码并返回TensorData列表"""
    logger.info("开始分析MLIR代码...")

    # theo链路要求首个event为MTE2，保持原有load->store分析窗口
    ints_event_list = extract_load_store_window_operations_as_tensor_data(mlir_code)
    logger.info(f"分析完成，共提取{len(ints_event_list)}个算子")
    return ints_event_list
