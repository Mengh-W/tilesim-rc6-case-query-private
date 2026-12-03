"""Expand counted loops for the THEO flat instruction model."""
import logging
import math
from typing import Any, Dict
from core.frontend.adaptor.ttir.ttir_utils import init_logger, set_log_level
from core.frontend.adaptor.ttir.loop_analyzer import MLIRLoopFormula, create_mlir_loop_calculator

logger = init_logger()


def expand_loop(new_mlir_lines, all_loops, current_loop_index, start_line_offset, end_line_offset) -> int:
    """核心循环展开逻辑，返回展开后的行数变化"""
    loop_info = all_loops[current_loop_index]
    if loop_info['child']:
        line_change = 0
        for child_index in sorted(loop_info['child'], reverse=True):
            # 从后往前遍历
            line_change += expand_loop(new_mlir_lines, all_loops, child_index, start_line_offset, end_line_offset)
        end_line_offset += line_change
    return_value = loop_info['return_value']
    start_val = loop_info['start_formula']
    end_val = loop_info['end_formula']
    step_val = loop_info['step_formula']
    raw_start_line = loop_info['start_line']
    raw_end_line = loop_info['end_line']
    curr_start_line = raw_start_line + start_line_offset
    curr_end_line = raw_end_line + end_line_offset

    if curr_start_line < 0 or curr_end_line >= len(new_mlir_lines):
        return 0

    loop_times = math.ceil((end_val - start_val) / step_val)
    if loop_times <= 0:
        return 0

    loop_body_lines = []
    for line_num in range(curr_start_line + 1, curr_end_line):
        line = new_mlir_lines[line_num]
        loop_body_lines.append(line)
    if not loop_body_lines:
        return 0

    expanded_body = []
    current_idx = start_val
    for i in range(loop_times):
        for body_line in loop_body_lines:
            if 'scf.yield' not in body_line:
                expanded_body.append(body_line)
            elif i == loop_times - 1:
                # 如果存在'scf.yield'并且是最后一次循环，则添加一行具有返回值的ttir
                expanded_body.append(body_line.replace('scf.yield', f'{return_value} = '))
        current_idx += step_val

    del_line_count = curr_end_line - curr_start_line + 1
    insert_line_count = len(expanded_body)
    del new_mlir_lines[curr_start_line: curr_end_line + 1]
    new_mlir_lines[curr_start_line:curr_start_line] = expanded_body
    return insert_line_count - del_line_count


def expand_all_loops(mlir_code: str, formulas: dict, loop_data: Dict[str, Any]) -> str:
    """展开ttir中的所有for循环，返回语义一致的新ttir文本"""
    mlir_lines = [line.rstrip('\n') for line in mlir_code.split('\n')]
    new_mlir_lines = mlir_lines.copy()
    all_loops = formulas['all_loops']
    for index, loop_info in all_loops.items():
        loop_info['start_formula'] = MLIRLoopFormula(loop_info['start_formula'])(**loop_data)
        loop_info['end_formula'] = MLIRLoopFormula(loop_info['end_formula'])(**loop_data)
        loop_info['step_formula'] = MLIRLoopFormula(loop_info['step_formula'])(**loop_data)
    top_level_loops = formulas['top_level_loops']
    for index in sorted(top_level_loops, reverse=True):
        expand_loop(new_mlir_lines, all_loops, index, 0, 0)

    expanded_mlir = '\n'.join(new_mlir_lines)
    return expanded_mlir


if __name__ == "__main__":
    set_log_level(logger, logging.INFO)
    # 测试MLIR代码
    mlir_path = '../../../mlir/examples/hc_split_sinkhorn_kernel.ttir'
    core_num = 56
    with open(mlir_path, "r") as f:
        mlir_code = f.read()
    analyzer = MLIRLoopAnalyzerWithLambda(mlir_code, core_num)

    # 测试完整分析
    logger.info("\n\n测试完整分析...")
    formulas = analyzer.analyze()

    logger.info(f"\n循环分析结果:")
    for loop_var, info in formulas['all_loops'].items():
        formula_obj = info['iterations_formula']
        logger.info(f"  {loop_var}: {formula_obj}")

    # 测试循环计算
    logger.info("\n\n测试循环计算:")
    test_cases = [
        {"arg2": 10, "arg3": 1536},
        {"arg2": 2, "arg3": 100},
        {"arg2": 4, "arg3": 3072},
        {"arg2": 0, "arg3": 0},
    ]

    for i, args in enumerate(test_cases, 1):
        logger.info(f"\n测试用例 {i}:")
        logger.info(f"  输入参数: {args}")

        try:
            # 使用计算器计算
            calculator = create_mlir_loop_calculator(mlir_code, core_num)
            result = calculator['get_loop_iterations'](**args)

            logger.info(f"  所有循环迭代次数: {result['all_loop_iterations']}")

            logger.info(f"\n  顶层循环计算结果:")
            for j, top_calc in enumerate(result['top_level_calculations'], 1):
                logger.info(f"    顶层循环 {j} ({top_calc['loop_variable']}):")
                logger.info(f"      自身迭代次数: {top_calc['individual_iterations']}")
                logger.info(f"      总嵌套迭代次数: {top_calc['total_nested_iterations']}")

            logger.info(f"  总迭代次数: {result['total_sum']}")
        except Exception as e:
            logger.info(f"  计算出错: {e}")

    # 循环展开样例
    calculator = create_mlir_loop_calculator(mlir_code, core_num)
    formulas = calculator['formulas']
    all_loops = formulas['all_loops']
    for index, loop in all_loops.items():
        logger.info(f"index = {index}")
        logger.info(f"loop = {loop}")

    new_mlir_code = expand_all_loops(mlir_code, formulas, {})
    logger.info(new_mlir_code)
