# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
理论极限算子可运行性验证 - 不依赖 profiling CSV, 只验证模型能跑且延迟 > 0
"""
import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, ROOT)

from core.common import op_registry, DType, BackendType, OpType
from core.common.op_registry import init_registry
from core.pipeline.basic_operator import OperatorInput, OperatorExtraParam

init_registry()

ACCELERATOR_910B1 = "core/config/arc_config/910B1/910B1.yaml"


def predict(op_type: OpType, input_shapes: list[list[int]], output_shapes: list[list[int]],
            aic_cores: int = 1, aiv_cores: int = 1, dtype: DType = DType.FP16):
    handler = op_registry.get_handler(op_type, BackendType.THEO)
    op_input = OperatorInput(
        accelerator=ACCELERATOR_910B1,
        input_shapes=input_shapes,
        output_shapes=output_shapes,
        input_dtypes=[dtype] * len(input_shapes),
        output_dtypes=[dtype] * len(output_shapes),
        aic_core_num=aic_cores,
        aiv_core_num=aiv_cores,
        param=OperatorExtraParam(),
    )
    return handler(op_input).run()
