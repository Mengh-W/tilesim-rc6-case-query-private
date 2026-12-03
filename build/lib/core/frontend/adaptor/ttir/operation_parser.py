"""Shared TTIR operation parsing, retaining legacy instruction labels for compatibility."""
import re
from typing import Dict, List, Optional
from core.frontend.adaptor.ttir.events import InstEvent, TensorData
from core.frontend.adaptor.ttir.source_parser import _SSA, _region_parts, _top_level_parts, _type_list
from core.frontend.adaptor.ttir.tensor_parser import _extract_input_vars_shapes, parse_shape_from_string
from core.frontend.adaptor.ttir.ttir_utils import data_type_mapping, init_logger

logger = init_logger()
log_debug = logger.debug


def _parse_insert_slice_to_tensor_data(line: str, event_id: int) -> Optional[InstEvent]:
    """解析tensor.insert_slice操作并转换为TensorData对象"""
    tensors = re.findall(r'tensor<[^>]+>', line)
    if not tensors:
        return None

    # 解析源张量形状和数据类型
    input_shape, input_dtype = parse_shape_from_string(tensors[0])
    output_shape, output_dtype = parse_shape_from_string(tensors[1])

    inst_name, raw_inst_name = _get_instruction_name(line)
    output_tensor_name, input_tensor_name = re.findall(r'%[\w]+', line)[:2]
    input_tensors = [TensorData(
        name=input_tensor_name,
        shape=input_shape,
        d_type=data_type_mapping[input_dtype],
        mem_loc="UB",
        address="unknown")]
    output_tensors = [TensorData(
        name=output_tensor_name,
        shape=output_shape,
        d_type=data_type_mapping[output_dtype],
        mem_loc="UB",
        address="unknown")]
    return InstEvent(event_id, input_tensors, output_tensors, inst_name, raw_inst_name)


def _parse_multi_line_operation(lines, start_idx, operation_count):
    header, body, signature, consumed = _region_parts(lines, start_idx)
    kind = next((kind for spelling, kind in [('arith.add', 'add'), ('arith.max', 'max'), ('arith.min', 'min')]
                 if spelling in body), None)
    if 'tt.reduce' not in header or kind is None:
        return None, consumed
    parts = _top_level_parts(signature.lstrip().removeprefix(':').strip(), '->')
    result, operand = re.findall(_SSA, header)[:2]
    input_shape, input_dtype = parse_shape_from_string(_type_list(parts[0])[0])
    output_shape, output_dtype = parse_shape_from_string(_type_list(parts[-1])[0])
    inputs = [TensorData(operand, input_shape, data_type_mapping[input_dtype], 'UB', 'unknown')]
    outputs = [TensorData(result, output_shape, data_type_mapping[output_dtype], 'UB', 'unknown')]
    instruction = {'add': 'VCADD', 'max': 'VCGMAX', 'min': 'VCGMIN'}[kind]
    return InstEvent(operation_count, inputs, outputs, instruction, 'tt.reduce_' + kind), consumed


def _is_select_used_for_address(line: str, all_lines: List[str], current_index: int) -> bool:
    """检查select操作是否用于地址计算"""
    result_match = re.match(r'(%[\w_]+)\s*=', line)
    if not result_match:
        return False

    result_var = result_match.group(1)

    for j in range(current_index + 1, min(current_index + 10, len(all_lines))):
        if j >= len(all_lines):
            break

        next_line = all_lines[j].strip()
        if 'tt.addptr' in next_line and result_var in next_line:
            return True
        if 'tt.store' in next_line and result_var in next_line:
            store_match = re.search(r'tt\.store\s+(%[\w_]+)', next_line)
            if store_match and store_match.group(1) == result_var:
                return True

    return False


def _parse_reshape_type_operation(line: str, event_id: int, shape_map: Dict[str, str], mlir_code: str) -> Optional[
    InstEvent]:
    """支持 tt.trans, tt.expand_dims, arith.truncf, arith.extf 等"""
    # 1. 自动识别指令名映射
    if 'tt.trans' in line:
        inst_name = 'VTRANS'
        raw_inst_name = 'tt.trans'
    elif 'tt.expand_dims' in line:
        inst_name = 'VEXPAND'
        raw_inst_name = 'tt.expand_dims'
    elif 'arith.truncf' in line:
        inst_name = 'CONV_F322F16'  # NEXT - 通过dtype判断指令类别
        raw_inst_name = 'arith.truncf'
    elif 'arith.extf' in line:
        inst_name = 'VBRCB'
        raw_inst_name = 'arith.extf'
    else:
        inst_name = 'VRESHAPE'
        raw_inst_name = 'unknown'

    # 2. 提取所有 tensor 类型声明，小于两个矩阵的返回none
    # 兼容 "tensor<...> -> tensor<...>" 和 "tensor<...> to tensor<...>"
    type_matches = re.findall(r'tensor<[^>]+>', line)
    if len(type_matches) < 2:
        return None

    input_type_str = type_matches[0]
    output_type_str = type_matches[-1]

    # 3. 解析形状和数据类型
    input_shape, input_dtype = parse_shape_from_string(input_type_str)
    output_shape, output_dtype = parse_shape_from_string(output_type_str)

    if not output_shape or not input_shape:
        return None

    # 4. 提取 Tensor 名称
    output_tensor_name, input_tensor_name = re.findall(r'%[\w]+', line)

    # 4. 构建 TensorData
    input_tensors = [TensorData(
        name=input_tensor_name,
        shape=input_shape,
        d_type=data_type_mapping.get(input_dtype, input_dtype),
        mem_loc="UB",
        address="unknown"
    )]
    output_tensors = [TensorData(
        name=output_tensor_name,
        shape=output_shape,
        d_type=data_type_mapping.get(output_dtype, output_dtype),
        mem_loc="UB",
        address="unknown"
    )]

    # 5. 为了在日志中区分类型变化，可以动态修改指令名
    if input_dtype != output_dtype:
        inst_name = f"{inst_name}"

    return InstEvent(event_id, input_tensors, output_tensors, inst_name, raw_inst_name)


def _parse_tensor_select(line: str, event_id: int) -> Optional[InstEvent]:
    """Preserve select operand positions and the distinct predicate/data types."""
    match = re.search(r'(%[\w]+)\s*=\s*arith\.select\s+(%[\w]+)\s*,\s*(%[\w]+)\s*,\s*(%[\w]+)\s*:\s*(.*)', line)
    if not match:
        return None
    result, condition, yes, no, type_text = match.groups()
    types = re.findall(r'tensor<[^>]+>|\bi1\b', type_text.split('loc(')[0])
    # MLIR syntax: condition type, common data type. Also accept dumps that
    # repeat the common data type for both candidate operands.
    if len(types) not in (2, 3) or not types[1].startswith('tensor<'):
        return None
    if len(types) == 3 and types[1] != types[2]:
        raise ValueError("arith.select candidate types must match")
    shape, dtype = parse_shape_from_string(types[1])
    if types[0] == 'i1':
        condition_shape, condition_dtype = [1], 'i1'
    else:
        condition_shape, condition_dtype = parse_shape_from_string(types[0])
    if condition_dtype != 'i1':
        raise ValueError("arith.select condition must be i1")
    inputs = [
        TensorData(condition, condition_shape, data_type_mapping['i1'], "UB", "unknown"),
        TensorData(yes, shape, data_type_mapping[dtype], "UB", "unknown"),
        TensorData(no, shape, data_type_mapping[dtype], "UB", "unknown"),
    ]
    output = TensorData(result, shape, data_type_mapping[dtype], "UB", "unknown")
    return InstEvent(event_id, inputs, [output], 'VSEL', 'arith.select')


def _parse_operation_to_tensor_data(line: str, event_id: int, shape_map: Dict[str, str], mlir_code: str) -> Optional[
    InstEvent]:
    """解析操作并转换为TensorData对象"""
    if 'arith.select' in line:
        return _parse_tensor_select(line, event_id)
    # 提取结果类型
    type_match = re.search(r':\s*(tensor<[^>]+>)', line)
    if not type_match:
        return None

    output_shape_str = type_match.group(1)

    # 解析输出形状和数据类型
    output_shape, d_type = parse_shape_from_string(output_shape_str)
    if not output_shape:
        return None

    # 确定操作类型
    inst_name, raw_inst_name = _get_instruction_name(line)
    if not inst_name:
        return None

    # 提取输入变量列表并推测每个输入操作数的数据类型
    input_vars = re.findall(r'%[\w]+', line)[1:]
    input_d_types = []

    for var in input_vars:
        if var in shape_map:
            shape_str = shape_map[var]
            _, input_d_type = parse_shape_from_string(shape_str)
            input_d_types.append(input_d_type)
        else:
            input_d_types.append('unknown')

    # 记录输入操作数的数据类型推测结果
    logger.info(f"操作 {inst_name} 的输入操作数数据类型推测: {input_d_types}")

    # 特别处理常量操作数的数据类型推测
    for i, var in enumerate(input_vars):
        if var.startswith('%cst') and var in shape_map:
            shape_str = shape_map[var]
            _, const_d_type = parse_shape_from_string(shape_str)
            log_debug(f"常量操作数 {var} 的数据类型推测为: {const_d_type}")

    # 提取输入张量形状和标识符
    input_vars_shapes = _extract_input_vars_shapes(line, shape_map, mlir_code)

    # 创建InstEvent对象
    output_tensor_name = re.findall(r'%[\w]+', line)[0]
    input_tensors = [TensorData(var, shape, data_type_mapping[d_type], "UB", "unknown") for (var, shape) in
                     input_vars_shapes.items()]
    output_tensor = TensorData(output_tensor_name, output_shape, data_type_mapping[d_type], "UB", "unknown")

    return InstEvent(event_id, input_tensors, [output_tensor], inst_name, raw_inst_name)


def _parse_scalar_operation(line: str, event_id: int, shape_map: Dict[str, str], mlir_code: str) -> Optional[InstEvent]:
    """专门处理标量指令 (如 arith.muli, arith.addi : i32)"""
    inst_name, raw_inst_name = _get_instruction_name(line)
    if not inst_name:
        return None

    if ':' not in line:
        return None

    # 截取示例: " i32 loc(#loc51)" -> "i32"
    type_part = line.split(':')[-1].split('loc(')[0].strip()

    # 3. 提取类型 (i32, f32, f16 等)
    type_match = re.search(r'\b(f16|f32|i1|i8|i16|i32|i64)\b', type_part)
    if not type_match:
        return None

    d_type = type_match.group(1)

    # 4. 提取输入变量名称
    output_tensor_name = re.findall(r'%[\w]+', line)[0]
    input_vars_shapes = _extract_input_vars_shapes(line, shape_map, mlir_code)

    safe_dtype_str = data_type_mapping.get(d_type, "UNKNOWN")
    input_tensors = []
    scalar_shape = [1]

    # 5. 处理输入输出矩阵
    if not input_vars_shapes:
        # 如果没能提取到输入，作为标量运算，给两个默认的标量输入，防止报错
        input_tensors = [
            TensorData("unknown_scalar_1", scalar_shape, safe_dtype_str, "unknown", "unknown"),
            TensorData("unknown_scalar_2", scalar_shape, safe_dtype_str, "unknown", "unknown")
        ]
    else:
        # [修复] 遍历字典，将 key (变量名) 传给 TensorData
        for var_name, _ in input_vars_shapes.items():
            input_tensors.append(
                TensorData(var_name, scalar_shape, safe_dtype_str, "UB", "unknown")
            )

    output_tensor = TensorData(output_tensor_name, scalar_shape, safe_dtype_str, "UB", "unknown")

    return InstEvent(event_id, input_tensors, [output_tensor], inst_name, raw_inst_name)


def _parse_operation_dot(line: str, event_id: int, shape_map: Dict[str, str], mlir_code: str) -> Optional[InstEvent]:
    """精准解析 tt.dot A * B -> C"""
    # 1. 准确定位类型标注区（冒号之后的部分）
    if ':' not in line:
        return None
    type_part = line.split(':')[-1].split('loc(')[0].strip()

    # 2. 提取所有的 tensor 声明,少于3个tensor的时候返回None
    type_matches = re.findall(r'tensor<[^>]+>', type_part)

    if len(type_matches) < 3:
        logger.warning(f"tt.dot 类型声明不足: {type_part}")
        return None

    # 指令解析：tensor<32x128xf16> * tensor<128x256xf16> -> tensor<32x256xf32>
    input_a_str = type_matches[0]
    input_b_str = type_matches[1]
    output_c_str = type_matches[2]
    logger.info(f"匹配DOT第一个矩阵信息{input_a_str},第二个{input_b_str},第三个{output_c_str}")
    # 3. 解析具体数值
    shape_a, dtype_a = parse_shape_from_string(input_a_str)
    shape_b, dtype_b = parse_shape_from_string(input_b_str)
    shape_c, dtype_c = parse_shape_from_string(output_c_str)
    # 4. 提取变量名
    output_tensor_name = re.findall(r'%[\w]+', line)[0]
    input_vars = re.findall(r'%[\w]+', line)[1:]

    # 确保有足够的输入变量名，如果没有则使用默认名
    name_a = input_vars[0] if len(input_vars) > 0 else "unknown_dot_a"
    name_b = input_vars[1] if len(input_vars) > 1 else "unknown_dot_b"

    # 4. 构建包含完整信息的 TensorData
    input_tensors = [
        TensorData(name_a, shape_a, data_type_mapping.get(dtype_a, "f16"), "L1", "unknown"),
        TensorData(name_b, shape_b, data_type_mapping.get(dtype_b, "f16"), "L1", "unknown")
    ]

    output_tensors = [
        TensorData(output_tensor_name, shape_c, data_type_mapping.get(dtype_c, "f32"), "L0C", "unknown")
    ]

    inst_name = f"VDOT"
    return InstEvent(event_id, input_tensors, output_tensors, inst_name, "tt.dot")


def _parse_operation_broadcast(line: str, event_id: int) -> Optional[InstEvent]:
    """提取 tt.broadcast (张量->张量) 或 tt.splat (标量->张量)"""

    # 1. 识别指令名
    inst_type = 'VSPLAT' if 'tt.splat' in line else 'VBRCB'

    # 2. 提取类型声明
    # 逻辑：先找所有的 tensor<>，如果只有一个，说明是 splat
    tensor_matches = re.findall(r'tensor<[^>]+>', line)

    if 'tt.splat' in line:
        # --- 处理 tt.splat ---
        if len(tensor_matches) != 1:
            return None  # splat 必须有一个输出张量

        # 输出形状从唯一的 tensor 匹配中获取
        output_shape, d_type = parse_shape_from_string(tensor_matches[0])

        # 输入是标量，形状设为 [1]
        input_shape = [1]

        # 如果 d_type 没解析出来（因为 splat 输入可能是 !tt.ptr<f32>）
        # 我们从冒号后面手动提取一下
        if d_type == 'unknown':
            type_part = line.split(':')[-1].split('->')[0].strip()
            # 简单的指针或基础类型提取
            ptr_match = re.search(r'([fi]\d+|ptr<[^>]+>)', type_part)
            d_type = ptr_match.group(1) if ptr_match else 'unknown'

    else:
        # --- 处理普通的 tt.broadcast ---
        if len(tensor_matches) != 2:
            raise ValueError("tt.broadcast 必须包含输入和输出两个 tensor 声明")
        input_shape, d_type = parse_shape_from_string(tensor_matches[0])
        output_shape, _ = parse_shape_from_string(tensor_matches[1])

    # 3. 创建 InstEvent 对象
    # 使用 .get() 避免 KeyError
    safe_dtype = data_type_mapping.get(d_type, "DT_UNDEFINED")
    output_tensor_name, input_tensor_name = re.findall(r'%[\w]+', line)
    input_tensor = TensorData(input_tensor_name, input_shape, safe_dtype, "UB", "unknown")
    output_tensor = TensorData(output_tensor_name, output_shape, safe_dtype, "UB", "unknown")

    return InstEvent(event_id, [input_tensor], [output_tensor], inst_type)


def _get_instruction_name(line: str) -> tuple[str, str]:
    """从代码行提取指令名称"""
    if 'arith.addi' in line:
        return 'VADD', 'arith.addi'
    elif 'arith.addf' in line:
        return 'VADD', 'arith.addf'
    elif 'arith.muli' in line or 'arith.mulf' in line:
        return 'VMUL', 'arith.muli'
    elif 'arith.cmpi' in line:
        # NEXT: Need to correct the compare op
        return 'VCMPV_NE', 'arith.cmpi'
    elif 'arith.cmpf' in line:
        return 'VCMPV_GE', 'arith.cmpf'
    elif 'arith.select' in line:
        return 'VSEL', 'arith.select'
    elif 'arith.maxnumf' in line:
        return 'VMAX', 'arith.maxnumf'
    elif 'arith.divf' in line:
        return 'VDIV', 'arith.divf'
    elif 'math.exp' in line:
        return 'VEXP', 'math.exp'
    elif 'arith.subf' in line:
        return 'VSUB', 'arith.subf'
    elif 'tensor.insert_slice' in line:
        return 'VCOPY', 'tensor.insert_slice'
    elif 'tt.trans' in line:
        return 'VTRANS', 'tt.trans'
    elif 'math.log2' in line:
        return 'LOG', 'math.log2'
    else:
        return 'unknown', 'unknown'
