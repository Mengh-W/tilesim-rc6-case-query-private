"""Human-readable diagnostics for parsed TTIR events."""
from typing import List
from core.frontend.adaptor.ttir.events import InstEvent
from core.frontend.adaptor.ttir.ttir_utils import init_logger

logger = init_logger()
log_debug = logger.debug


def print_tensor_data_summary(ints_event_list: List[InstEvent]):
    """打印TensorData列表的摘要信息"""
    if not ints_event_list:
        log_debug("未找到任何算子")
        return

    log_debug(f"\n共找到{len(ints_event_list)}个算子:")
    log_debug("=" * 130)
    log_debug(
        f"{'event_id':<15} {'指令':<30} {'输入形状':<30} {'输出形状':<18} {'数据类型':<10} {'前序event依赖': <10}")
    log_debug("-" * 130)

    for _, inst_event in enumerate(ints_event_list, 1):
        # 格式化输入形状
        input_shapes_str = ""
        for j, tensor_data in enumerate(inst_event.input_tensors):
            shape_str = str([dim for dim in tensor_data.shape])
            if j > 0:
                input_shapes_str += ", "
            input_shapes_str += shape_str
        if input_shapes_str == "":
            input_shapes_str = "None"
        # 格式化输出形状
        if inst_event.inst_name == 'MTE2' or inst_event.inst_name == 'MTE3' or '(raw)' in inst_event.inst_name:
            output_shape_str = "None"
            output_dtype_str = "None"
        else:
            output_shape_str = str([dim for dim in inst_event.output_tensors[0].shape])
            output_dtype_str = inst_event.output_tensors[0].d_type
        logger.info(
            f"{inst_event.event_id:<15} {inst_event.inst_name:<30} {input_shapes_str:<35} "
            f"{output_shape_str:<20} {output_dtype_str:<12} {str(inst_event.event_depend_id):<10}"
        )


def print_detailed_tensor_data(inst_event_list: List[InstEvent], detail=False):
    """打印详细的TensorData信息"""
    if not inst_event_list:
        logger.info("未找到任何算子")
        return

    logger.info(f"\n详细TensorData信息:")
    logger.info("=" * 80)

    for i, inst_event in enumerate(inst_event_list, 1):
        logger.info(f"{i}. {inst_event.inst_name}:")
        if detail:
            logger.info(f"   输入标识: {inst_event.input_tensors[0].name}")
            logger.info(f"   输入形状: {inst_event.input_tensors[0].shape}")
            logger.info(f"   输出形状: {inst_event.output_tensors[0].shape}")
            logger.info(f"   数据类型: {inst_event.input_tensors[0].d_type}")
            logger.info(f"   内存位置: {inst_event.output_tensors[0].mem_loc}")
            logger.info(f"   地址: {inst_event.output_tensors[0].address}")
        logger.info("")
