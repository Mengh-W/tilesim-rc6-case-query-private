# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import csv
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any

from api.operator_api.models.operator_api_models import (
    HardwareTargetSpec,
    OperatorPredictRequest,
    OperatorPredictResponse,
)
from core.arch import ArchName, BuiltinHardwareTarget, CustomHardwareTarget
from core.backend.tile_op_costmodel.tile_op_registry import reset_tile_op_cache
from core.common import op_registry
from core.common.entity import OpType, BackendType
from core.common.log_format import logging
from core.common.op_registry import init_registry
from core.performance_analysis.small_packets import optimization_hints
from core.pipeline.basic_operator import OperatorResult
from core.pipeline.kernel_launch import finalize_kernel_launch_overhead

logger = logging.getLogger(__name__)


def init():
    init_registry()
    reset_tile_op_cache()


def _resolve_config_path(config_path: str) -> Path:
    config_path = Path(config_path)
    if config_path.exists():
        return config_path
    repo_root = Path(__file__).resolve().parents[2]
    candidate = repo_root / config_path
    if candidate.exists():
        return candidate
    return config_path


def op_latency_predict(op_input_data: dict | OperatorPredictRequest) -> dict:
    """
    算子性能预测对外接口
    Args:
        op_input_data:   算子输入

    Returns:
        计算结果
    """
    logger.info(f'[API.OP_LATENCY_PREDICT] receive new request for operator costmodel :{op_input_data}')
    try:
        if isinstance(op_input_data, dict) and 'use_l2_sdcm' in op_input_data:
            raise ValueError(
                "use_l2_sdcm has been removed; use extra_param.l2_cache "
                "(for example, {'model': 'off'}), or omit it to inherit engineering defaults"
            )
        init()
        if isinstance(op_input_data, OperatorPredictRequest):
            op_input_data = asdict(op_input_data)
        else:
            op_input_data = dict(op_input_data)
        if op_input_data.get('input_dict') is None:
            # 有input_dict的情况下，可以不给input_precision和output_precision
            op_input_data['input_dtypes'] = op_input_data['input_precision']
            op_input_data['output_dtypes'] = op_input_data['output_precision']
        op_type = OpType.from_str(op_input_data.get('op_name'))
        backend_type = BackendType.from_str(op_input_data.get('backend_type'))
        # 兼容旧请求格式：未给结构化 target 时用 accelerator 路径字符串构造
        # custom target（config_path = accelerator）。
        target_raw = op_input_data.get('target')
        if target_raw is None and op_input_data.get('accelerator'):
            target_raw = {
                "type": "custom",
                "config_path": op_input_data['accelerator'],
                "aic_core_num": op_input_data.get('aic_core_num'),
                "aiv_core_num": op_input_data.get('aiv_core_num'),
            }
        op_input_data['target'] = _target_from_serialized_input(target_raw)

        op_model = op_registry.get_handler(op_type, backend_type)
        op_input = op_model.op_input_convert(op_input_data)
        op_instance = op_model(op_input)
        predict_result = op_instance.run()
        predict_result = finalize_kernel_launch_overhead(predict_result, backend_type)
        op_name = op_instance.op_name
        if callable(op_name):
            op_name = op_name()
        op_output = _output_format(op_name, predict_result)

        return op_output
    except Exception as e:
        error_stack = traceback.format_exc()
        traceback.print_exc()
        logger.error(f"[API.OP_LATENCY_PREDICT] failed to predict operator costmodel : {e}")
        logger.error(error_stack)
        return {'error': str(e), 'error_stack': error_stack}


def _target_from_serialized_input(
    target: dict[str, Any] | HardwareTargetSpec,
):
    """Deserialize a structured service target into the core target type."""
    if isinstance(target, HardwareTargetSpec):
        target = asdict(target)
    if not isinstance(target, dict):
        raise TypeError("target must be a HardwareTargetSpec or dictionary")

    allowed_fields = {
        "type",
        "arch",
        "config_path",
        "aic_core_num",
        "aiv_core_num",
    }
    unknown_fields = set(target) - allowed_fields
    if unknown_fields:
        raise ValueError(f"unknown target fields: {sorted(unknown_fields)}")

    target_type = target.get("type")
    arch = target.get("arch")
    config_path = target.get("config_path")
    aic_core_num = target.get("aic_core_num")
    aiv_core_num = target.get("aiv_core_num")

    if target_type == "builtin":
        if arch is None:
            raise ValueError("builtin target requires arch")
        if config_path is not None:
            raise ValueError("builtin target must not define config_path")
        return BuiltinHardwareTarget(
            ArchName.from_value(arch),
            aic_core_num=aic_core_num,
            aiv_core_num=aiv_core_num,
        )
    if target_type == "custom":
        if config_path is None:
            raise ValueError("custom target requires config_path")
        if arch is not None:
            raise ValueError("custom target must not define arch")
        return CustomHardwareTarget(
            _resolve_config_path(config_path),
            aic_core_num=aic_core_num,
            aiv_core_num=aiv_core_num,
        )
    raise ValueError("target.type must be 'builtin' or 'custom'")


def _generate_optimization_hints(predict_result: OperatorResult) -> list:
    """生成性能优化提示表格

    Returns:
        优化提示列表，每个元素是一个字典包含：
        - 算子性能影响表征: 访存/计算/流水排布/负载均衡
        - 根因: 如小包搬运
        - 瓶颈定位结果: 小包搬运量占比
    """
    # 计算小包搬运量占比
    small_pkt_total = sum(predict_result.small_pkt_transfer.values()) if predict_result.small_pkt_transfer else 0
    data_transfer_total = sum(predict_result.data_transfer.values()) if predict_result.data_transfer else 0

    if data_transfer_total > 0:
        small_pkt_ratio = small_pkt_total / data_transfer_total * 100
    else:
        small_pkt_ratio = 0.0

    # 构建优化提示表格
    hints = []

    # 如果有小包搬运，填充访存行的信息
    if small_pkt_total > 0:
        hints.append({"算子性能影响表征": "访存",
                      "根因": "小包搬运",
                      "瓶颈定位结果": f"小包搬运量占比 {small_pkt_ratio:.2f}%"})
    hints.extend(optimization_hints(predict_result.tuning_result.get("small_packets", {})))
    return hints


def _output_format(op_type, predict_result: OperatorResult) -> dict:
    """对仿真结果进行统一格式化输出"""
    component_latency = {
        "CUBE": predict_result.aic_cube_time,
        "MTE1": predict_result.aic_mte1_time,
        "MTE2": predict_result.aic_mte2_time,
        "FIXPIPE": predict_result.aic_fixpipe_time,
        "VEC": predict_result.aiv_vec_time,
        "MTE2_AIV": predict_result.aiv_mte2_time,
        "MTE3": predict_result.aiv_mte3_time,
    }

    tiling_info = predict_result.tuning_result

    mem_volume = predict_result.data_transfer
    compute_workload = {
        "CUBE": predict_result.aic_cycles,
        "VEC": predict_result.aiv_cycles
    }

    # 生成优化提示
    optimization_hints = _generate_optimization_hints(predict_result)

    op_output = OperatorPredictResponse(
        op_name=op_type,
        latency=predict_result.latency,
        component_latency=component_latency,
        l2_hit_rate=predict_result.l2_access_rate,
        cube_utilization_rate=component_latency.get("CUBE") / predict_result.latency,
        vec_utilization_rate=component_latency.get("VEC") / predict_result.latency,
        mem_volume=mem_volume,
        compute_workload=compute_workload,
        gm_volume=0,
        tiling_info=tiling_info,
        optimization_hints=optimization_hints,
        kernel_body_latency=predict_result.kernel_body_latency,
        kernel_launch_overhead=predict_result.kernel_launch_overhead,
    )
    output = asdict(op_output)
    # PyTorch-derived models attach trace/export diagnostics to the common
    # OperatorResult.  Keep the established response unchanged for DSL models,
    # while making the additional frontend evidence available when present.
    frontend_report = getattr(predict_result, "frontend_report", None)
    if frontend_report is not None:
        output["frontend_report"] = frontend_report
    return output


def save_optimization_hints_csv(hints: list, output_path: str):
    """保存优化提示到CSV文件

    Args:
        hints: 优化提示列表
        output_path: 输出文件路径
    """
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        base_fields = ['算子性能影响表征', '根因', '瓶颈定位结果']
        fields = base_fields + sorted({key for hint in hints for key in hint} - set(base_fields))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(hints)
