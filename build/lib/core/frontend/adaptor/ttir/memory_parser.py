"""TTIR loads/stores and consumer-based memory placement."""
import re
from typing import List
from core.frontend.adaptor.ttir.events import InstEvent, TensorData
from core.frontend.adaptor.ttir.tensor_parser import (
    normalize_data_type_for_load_store,
    parse_shape_from_string,
)
from core.frontend.adaptor.ttir.ttir_utils import data_type_mapping

def _parse_load_store_operation(line: str, event_id: int, op_type: str, output_mem_loc: str = "UB",
                                input_mem_loc: str = "UB"):
    """解析load/store操作的数据量"""
    # 核心修改：支持匹配 !tt.ptr<tensor<...>> 或直接 tensor<...>
    # 增加对 !tt.ptr< 的可选匹配
    type_match = re.search(r':\s*(?:!tt\.ptr<)?(tensor<[^>]+(?:>[^>]*)*>)', line)
    dtype_match = re.search(r'<(.*?)>', line)
    if type_match:
        # 张量类型
        type_str = type_match.group(1)
        shape, d_type = parse_shape_from_string(type_str)
        if not shape:
            return None
    elif dtype_match:
        # 标量类型，直接提取数据类型并将shape设置成[1]
        d_type = dtype_match.group(1)
        shape = [1]
    else:
        return None

    d_type = normalize_data_type_for_load_store(d_type)
    tensor_ids = re.findall(r'%[\w]+', line)
    if op_type == 'tt.load':
        if not tensor_ids:
            return None
        tensor_name = tensor_ids[0]
        input_tensors = [TensorData(name=tensor_name,
                                    shape=shape,
                                    d_type=data_type_mapping[d_type],
                                    mem_loc="GM",
                                    address="unknown")]
        output_tensors = [TensorData(name=tensor_name,
                                     shape=shape,
                                     d_type=data_type_mapping[d_type],
                                     mem_loc=output_mem_loc,
                                     address="unknown")]
        return InstEvent(event_id, input_tensors, output_tensors, inst_name='MTE2', raw_inst_name=op_type)

    if len(tensor_ids) < 2:
        return None
    tensor_name = tensor_ids[1]
    input_tensors = [TensorData(name=tensor_name,
                                shape=shape,
                                d_type=data_type_mapping[d_type],
                                mem_loc=input_mem_loc,
                                address="unknown")]
    output_tensors = [TensorData(name=tensor_name,
                                 shape=shape,
                                 d_type=data_type_mapping[d_type],
                                 mem_loc="GM",
                                 address="unknown")]
    return InstEvent(event_id, input_tensors, output_tensors, inst_name='MTE3', raw_inst_name=op_type)


def _parse_load_operation(line: str, event_id: int, output_mem_loc: str = "UB"):
    return _parse_load_store_operation(line, event_id, 'tt.load', output_mem_loc=output_mem_loc)


def _parse_store_operation(line: str, event_id: int, input_mem_loc: str = "UB"):
    return _parse_load_store_operation(line, event_id, 'tt.store', input_mem_loc=input_mem_loc)


def _infer_ttir_load_output_mem_loc(lines: List[str], line_idx: int) -> str:
    """Infer the destination buffer for a TTIR load from its first real consumer.

    A tensor loaded only for a following tt.dot is consumed by the cube path and
    should be modeled as GM->L1.  Modeling every tt.load as GM->UB creates an
    artificial GM->UB->L1 chain for attention kernels whose first operation is
    QK matmul.
    """
    line = lines[line_idx].strip()
    tensor_ids = re.findall(r'%[\w]+', line)
    if len(tensor_ids) < 2 or 'tt.load' not in line:
        return "UB"

    load_result = tensor_ids[0]
    for next_line in lines[line_idx + 1:]:
        stripped = next_line.strip()
        if not stripped:
            continue
        next_tensor_ids = re.findall(r'%[\w]+', stripped)
        if not next_tensor_ids:
            continue
        if load_result not in next_tensor_ids[1:]:
            continue
        if 'tt.dot' in stripped:
            return "L1"
        return "UB"
    return "UB"
