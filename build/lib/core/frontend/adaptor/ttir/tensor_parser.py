"""TTIR tensor types, shapes and operand shape lookup shared by ENG and THEO."""
import re
from typing import Dict, List, Tuple
from core.frontend.adaptor.ttir.ttir_utils import data_type_mapping, init_logger

logger = init_logger()
log_debug = logger.debug


def extract_tensor_shapes(mlir_code: str) -> Dict[str, str]:
    """从MLIR代码中提取张量形状信息"""
    shape_map = {}

    # 匹配变量定义和类型声明
    pattern = r'(%[\w_]+)\s*=\s*[^:]+:\s*(tensor<[^>]+>)'
    matches = re.findall(pattern, mlir_code)

    for var_name, shape in matches:
        if var_name not in shape_map:
            shape_map[var_name] = shape
            log_debug(f"提取变量形状: {var_name} -> {shape}")

    # 特别处理常量定义
    const_pattern = r'(%[\w_]+)\s*=\s*arith\.constant[^:]+:\s*(tensor<[^>]+>)'
    const_matches = re.findall(const_pattern, mlir_code)

    for const_name, shape in const_matches:
        shape_map[const_name] = shape
        log_debug(f"提取常量形状: {const_name} -> {shape}")

    # 处理没有dense的常量定义
    const_simple_pattern = r'(%[\w_]+)\s*=\s*arith\.constant[^:]+:\s*(tensor<[^>]+>)'
    const_simple_matches = re.findall(const_simple_pattern, mlir_code)

    for const_name, shape in const_simple_matches:
        if const_name not in shape_map:
            shape_map[const_name] = shape
            log_debug(f"提取简单常量形状: {const_name} -> {shape}")

    logger.info(f"共提取{len(shape_map)}个张量形状")
    return shape_map


def parse_shape_from_string(shape_str: str) -> Tuple[List[int], str]:
    """
    从形状字符串解析形状列表和数据类型
    例如: "tensor<7x568xf32>" -> ([7, 568], "f32")
    """
    if 'unknown' in shape_str:
        return [], 'unknown'

    # 匹配 tensor<dim1xdim2x...xtype> 格式
    match = re.search(r'tensor<((?:[^<>]+|<[^<>]+>)+)>', shape_str)
    if not match:
        # TTIR scalar types have a single element.
        scalar_pattern = re.compile(r'^(?:[ifu]\d+|bf16|index)$')
        if scalar_pattern.match(shape_str):
            return [1], shape_str
        return [], 'unknown'

    dims_str = match.group(1)
    parts = dims_str.split('x')

    if not parts:
        return [1], 'unknown'  # 标量张量

    shape = []
    d_type = 'unknown'

    # 修复：正确处理包含指针类型的形状
    for part in parts:
        part = part.strip()

        # 检查是否为数字维度
        if part.isdigit():
            shape.append(int(part))
        elif part.startswith('!'):
            # 遇到指针类型（如!tt.ptr<f32>），停止收集维度
            d_type = part
            break
        else:
            # 尝试解析可能包含符号的维度
            try:
                # 如果部分可以转换为数字，则添加
                shape.append(int(part))
            except ValueError:
                # 如果不是数字，可能是类型，停止收集维度
                d_type = part
                break

    # 如果没有找到明确的类型，使用最后一部分作为类型
    if d_type == 'unknown' and parts:
        last_part = parts[-1].strip()
        if not last_part.isdigit():
            d_type = last_part

    # 如果没有维度信息，视为标量
    if not shape:
        shape = [1]

    return shape, d_type


def calculate_data_size(shape: List[int]) -> int:
    """计算张量的数据量（元素数量）"""
    if not shape:
        return 0

    size = 1
    for dim in shape:
        if dim > 0:
            size *= int(dim)
        else:
            return 0  # 无效维度
    return size


def normalize_data_type_for_load_store(d_type: str) -> str:
    """将load/store操作的数据类型统一转换为f32格式"""
    support_dtype = data_type_mapping.keys()
    # 如果数据类型包含指针，提取基础类型
    if 'ptr<' in d_type:
        # 匹配ptr<type>格式，提取内部类型
        ptr_match = re.search(r'ptr<([^>]+)>', d_type)
        if ptr_match:
            d_type = ptr_match.group(1)

    if d_type in support_dtype:
        return d_type
    return 'f32'


def _extract_input_vars_shapes(line: str, shape_map: Dict[str, str], mlir_code: str) -> Dict[str, List[int]]:
    """从操作行提取所有输入张量的标识符和形状"""
    ret = {}

    # 提取所有输入变量
    input_vars = re.findall(r'%[\w]+', line)[1:]

    # 为每个输入变量获取形状
    for var in input_vars:
        if var in shape_map:
            shape_str = shape_map[var]
            shape, _ = parse_shape_from_string(shape_str)
            ret[var] = shape
            log_debug(f"找到变量 {var} 的形状: {shape}")
        else:
            # 如果不在shape_map中，尝试从MLIR代码中查找定义
            shape = _find_operand_shape_from_context(var, mlir_code)
            if shape:
                ret[var] = shape
                log_debug(f"从上下文找到变量 {var} 的形状: {shape}")
            else:
                ret[var] = []
                log_debug(f"未找到变量 {var} 的形状信息")

    return ret


def _find_operand_shape_from_context(operand: str, mlir_code: str) -> List[int]:
    """从上下文中查找操作数的形状定义"""
    lines = mlir_code.strip().split('\n')

    # 查找操作数的定义行
    for line in lines:
        if operand in line and ('arith.constant' in line or '=' in line):
            # 尝试提取形状信息
            shape_match = re.search(r'tensor<([^>]+)>', line)
            if shape_match:
                shape_str = shape_match.group(0)
                shape, _ = parse_shape_from_string(shape_str)
                return shape

    return []
