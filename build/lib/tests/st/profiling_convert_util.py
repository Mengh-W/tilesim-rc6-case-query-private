# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import ast
from enum import Enum

from pandas import Series

from api.operator_api.models.operator_api_models import HardwareTargetSpec
from core.arch import ArchName, load_arc_config
from core.common.entity import CoreType, OpType


class ProfilingDataFormat(Enum):
    ZHANLU = 'zhanlu'
    MSPROF = 'msprof'
    ZHANLU_PROF = 'zhanlu_prof'
    SGLANG_PROF = "sglang_prof"


def profiling_hardware_target(
    arch: ArchName | str,
    op_name: str,
    block_dim: int | None,
) -> HardwareTargetSpec:
    """Convert profiling launch cores into an explicit service target."""
    arch = ArchName.from_value(arch)
    aic_core_num = None
    aiv_core_num = None

    # Profiling block_dim=0 means launch cores are unspecified or inapplicable.
    if block_dim not in (None, 0):
        block_dim = int(block_dim)
        core_type = OpType.from_str(op_name).core_type
        if core_type == CoreType.AIC:
            aic_core_num = block_dim
        elif core_type == CoreType.AIV:
            aiv_core_num = block_dim
        elif core_type == CoreType.MIX:
            config = load_arc_config(arch)
            aic_core_num = block_dim
            aiv_core_num = int(
                config.core_config.vec_core_num
                / config.core_config.cube_core_num
                * block_dim
            )

    return HardwareTargetSpec.builtin(
        arch.value,
        aic_core_num=aic_core_num,
        aiv_core_num=aiv_core_num,
    )


def _shape_convert(shapes: str) -> list[list[int]]:
    if not isinstance(shapes, str):
        return []
    shape_list = []
    shapes = shapes.strip().replace('"', '')
    for shape in shapes.split(';'):
        if shape == '':
            shape_list.append([])
        else:
            shape_list.append([int(x) for x in shape.split(',')])
    return shape_list


def _dtype_convert(dtype: str) -> list[str]:
    if not isinstance(dtype, str):
        return []
    dtype_list = []
    dtype = dtype.strip().replace('"', '')
    for dtype_str in dtype.split(';'):
        dtype_list.append(dtype_str.strip())
    return dtype_list


def _dtype_convert_torch_format(dtype: str) -> list[str]:
    dtype_list = ast.literal_eval(dtype)
    ret = []
    for dtype_i in dtype_list:
        if "CustomDType" in dtype_i:
            start = dtype_i.find("dtype='") + len("dtype='")
            end = dtype_i.find("'", start)
            dtype_i = dtype_i[start:end]
        else:
            dtype_i = dtype_i.replace("torch.", "")
        ret.append(dtype_i.strip().upper())
    return ret


def _str_convert(input_str: str):
    if input_str is None or not isinstance(input_str, str) or input_str.strip() == '':
        return None
    try:
        return ast.literal_eval(input_str)
    except ValueError:
        return None


def _find_first_dict(input_value):
    """Parse a string representation of a list and find the first dict element."""
    input_list = _str_convert(input_value)
    if input_list is None:
        return None
    for item in input_list:
        if isinstance(item, dict):
            return item
    return None


def _get_zhanlu_format(row: Series) -> dict:
    parameters_input = row.get('parameters_input', '')
    extra_param = _find_first_dict(parameters_input)
    # 从 ori_inputs 列补充 extra_param（不覆盖已有 key）
    # 部分算子（如 MoeGatingTopK）的属性在 ori_inputs 的 dict 元素中，
    # 而 parameters_input 是位置参数列表，没有 dict。
    ori_input_param = _find_first_dict(row.get('ori_inputs', ''))
    if ori_input_param is not None:
        if extra_param is None:
            extra_param = ori_input_param
        else:
            for k, v in ori_input_param.items():
                if k not in extra_param:
                    extra_param[k] = v
    if extra_param is None:
        extra_param = _str_convert(row.get('extra_param', row.get('tilesim_extra_param')))
    return {
        'op_name': row['kernel_type'],
        'input_shapes': _str_convert(row['inputs_shape']),
        'output_shapes': _str_convert(row['outputs_shape']),
        'input_precision': _dtype_convert_torch_format(row['inputs_dtype']),
        'output_precision': _dtype_convert_torch_format(row['outputs_dtype']),
        'block_dim': row['block_dim'],
        'profiling_time': row['profiling_time'],
        'parameters_input': parameters_input,
        'extra_param': extra_param
    }


def _get_zhanlu_prof_format(row: Series) -> dict:
    input_dtypes = _dtype_convert(row['Input Data Types'])
    output_dtypes = _dtype_convert(row['Output Data Types'])

    if row['HF32 Eligible'] == 'YES':
        input_len = len(input_dtypes)
        for idx in range(input_len):
            if input_dtypes[idx] == 'FP32' or input_dtypes[idx] == 'FLOAT':
                input_dtypes[idx] = 'HF32'
        output_len = len(output_dtypes)
        for idx in range(output_len):
            if output_dtypes[idx] == 'FP32' or output_dtypes[idx] == 'FLOAT':
                output_dtypes[idx] = 'HF32'

    res = {
        'op_name': row['Type'],
        'input_shapes': _shape_convert(row['Input Shapes']),
        'output_shapes': _shape_convert(row['Output Shapes']),
        'input_precision': input_dtypes,
        'output_precision': output_dtypes,
        'block_dim': row['Block Dim'],
        'profiling_time': row['Duration(us)']
    }
    return res


def _get_msprof_format(row: Series) -> dict:
    input_dtypes = _dtype_convert(row['Input Data Types'])
    output_dtypes = _dtype_convert(row['Output Data Types'])

    if row['HF32 Eligible'] == 'YES':
        input_len = len(input_dtypes)
        for idx in range(input_len):
            if input_dtypes[idx] == 'FP32' or input_dtypes[idx] == 'FLOAT':
                input_dtypes[idx] = 'HF32'
        output_len = len(output_dtypes)
        for idx in range(output_len):
            if output_dtypes[idx] == 'FP32' or output_dtypes[idx] == 'FLOAT':
                output_dtypes[idx] = 'HF32'

    res = {
        'op_name': row.get('OP Type', row.get('Type')),
        'input_shapes': _shape_convert(row['Input Shapes']),
        'output_shapes': _shape_convert(row['Output Shapes']),
        'input_precision': input_dtypes,
        'output_precision': output_dtypes,
        'block_dim': row['Block Dim'],
        'profiling_time': row.get('Task Duration(us)', row.get('Duration(us)'))
    }

    return res


def _get_sglang_prof_format(row: Series) -> dict:
    input_dtypes = _dtype_convert(row['Input Data Types'])
    output_dtypes = _dtype_convert(row['Output Data Types'])

    if row['HF32 Eligible'] == 'YES':
        input_len = len(input_dtypes)
        for idx in range(input_len):
            if input_dtypes[idx] == 'FP32' or input_dtypes[idx] == 'FLOAT':
                input_dtypes[idx] = 'HF32'
        output_len = len(output_dtypes)
        for idx in range(output_len):
            if output_dtypes[idx] == 'FP32' or output_dtypes[idx] == 'FLOAT':
                output_dtypes[idx] = 'HF32'

    res = {
        'op_name': row['Type'],
        'input_shapes': _shape_convert(row['Input Shapes']),
        'output_shapes': _shape_convert(row['Output Shapes']),
        'input_precision': input_dtypes,
        'output_precision': output_dtypes,
        'block_dim': row['Block Dim'],
        'profiling_time': row['Duration(us)']
    }

    return res


def get_profiling_data(row: Series, profiling_format: ProfilingDataFormat) -> dict:
    if profiling_format == ProfilingDataFormat.ZHANLU:
        profiling_data = _get_zhanlu_format(row)
    elif profiling_format == ProfilingDataFormat.MSPROF:
        profiling_data = _get_msprof_format(row)
    elif profiling_format == ProfilingDataFormat.ZHANLU_PROF:
        profiling_data = _get_zhanlu_prof_format(row)
    elif profiling_format == ProfilingDataFormat.SGLANG_PROF:
        profiling_data = _get_sglang_prof_format(row)
    else:
        raise ValueError(f'不支持的采集数据格式: {profiling_format}')

    return profiling_data
