"""TTIR module boundaries and loop structure shared by both backends."""
import re
from typing import Any, Dict, List, Tuple
from core.frontend.adaptor.ttir.loop_analyzer import create_mlir_loop_calculator
from core.frontend.adaptor.ttir.ttir_utils import init_logger

logger = init_logger()
log_debug = logger.debug


def _parse_loop_header(line: str, line_idx: int, active_depth: int, lines: list) -> Dict[str, Any]:
    """子函数：提取循环头信息 (降低主函数深度)"""
    pattern = r'scf\.for\s+(%[\w_]+)\s*=\s*(%[\w_]+|\d+)\s+to\s+(%[\w_]+|\d+)\s+step\s+(%[\w_]+|\d+)'
    match = re.match(pattern, line.strip())
    if not match:
        return None

    # 计算 body_start
    body_start = line_idx + 1
    if not line.strip().endswith('{') and line_idx + 1 < len(lines):
        if lines[line_idx + 1].strip().startswith('{'):
            body_start = line_idx + 2

    return {
        'variable': match.group(1),
        'start': match.group(2),
        'end': match.group(3),
        'step': match.group(4),
        'start_line': line_idx,
        'end_line': -1,
        'depth': active_depth,
        'body_start': body_start
    }


def find_loop_structure(mlir_code: str) -> Dict[str, Any]:
    """优化后的MLIR循环识别函数"""
    lines = mlir_code.strip().split('\n')
    scope_stack, active_loop_indices, loops = [], [], []

    for i, line in enumerate(lines):
        stripped = line.strip()

        # 1. 处理循环开始 (使用子函数)
        loop_info = _parse_loop_header(stripped, i, len(active_loop_indices), lines)
        if loop_info:
            loops.append(loop_info)
            active_loop_indices.append(len(loops) - 1)
            scope_stack.append('loop')
            continue  # 处理完循环头，直接跳过后续判断

        # 2. 处理非循环的代码块开始
        if stripped.endswith('{') or stripped.endswith('({'):
            scope_stack.append('other')
            continue

        # 3. 处理块结束 (合并判定逻辑)
        if not (stripped.startswith('}') or stripped.startswith('})')):
            continue

        if not scope_stack:
            continue

        if scope_stack.pop() == 'loop' and active_loop_indices:
            idx = active_loop_indices.pop()
            loops[idx]['end_line'] = i

    logger.info(f"共找到{len(loops)}个循环")
    return {'loops': loops, 'loops_found': len(loops) > 0}


def find_innermost_loop(mlir_code):
    """分析循环结构，找到最内层循环"""
    loop_structure = find_loop_structure(mlir_code)
    loops = loop_structure['loops']

    if not loops:
        innermost_loop = None
        logger.warning("无法找到循环结构")
    else:
        innermost_loop = max(loops, key=lambda x: x['depth'])
        logger.info(f"找到{len(loops)}个循环，最内层循环: {innermost_loop['variable']}")
    return innermost_loop


def _find_module_body_lines(lines: List[str]) -> Tuple[int, int]:
    """查找module最外层花括号内的行范围（含起止行）"""
    module_line = -1
    open_brace_line = -1

    for i, line in enumerate(lines):
        if 'module' in line:
            module_line = i
            if '{' in line:
                open_brace_line = i
            break

    if module_line == -1:
        raise ValueError("未找到module定义，无法解析TTIR")

    if open_brace_line == -1:
        for i in range(module_line + 1, len(lines)):
            if '{' in lines[i]:
                open_brace_line = i
                break

    if open_brace_line == -1:
        raise ValueError("未找到module起始花括号，无法解析TTIR")

    depth = 0
    close_brace_line = -1
    for i in range(open_brace_line, len(lines)):
        depth += lines[i].count('{')
        depth -= lines[i].count('}')
        if depth == 0:
            close_brace_line = i
            break

    if close_brace_line == -1 or close_brace_line <= open_brace_line:
        raise ValueError("未找到module结束花括号，无法解析TTIR")

    start_line = open_brace_line + 1
    end_line = close_brace_line - 1
    if start_line > end_line:
        raise ValueError("module内容为空，无法解析TTIR")
    logger.info(f"ttir分析范围: module内部第{start_line}行到第{end_line}行")
    return start_line, end_line


def find_module_body_lines(mlir_code: str) -> Tuple[int, int]:
    """对外接口：查找module最外层花括号内的行范围。"""
    lines = mlir_code.strip().split('\n')
    return _find_module_body_lines(lines)


def get_loop_layout(mlir_code: str, aiv_core_num: int) -> dict:
    """对外接口：获取循环布局信息（all_loops/top_level_loops/module范围）。"""
    lines = mlir_code.strip().split('\n')
    module_start, module_end = _find_module_body_lines(lines)
    calculator = create_mlir_loop_calculator(mlir_code, aiv_core_num)
    formulas = calculator['formulas']
    return {
        'lines': lines,
        'module_start': module_start,
        'module_end': module_end,
        'all_loops': formulas.get('all_loops', {}),
        'top_level_loops': formulas.get('top_level_loops', [])
    }
