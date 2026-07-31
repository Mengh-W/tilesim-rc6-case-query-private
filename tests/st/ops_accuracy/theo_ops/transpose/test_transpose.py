# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from tests.st.ops_accuracy.theo_ops.theo_ops_test_util import theo_operator_check


def test_transpose_zhanlu_910B1():
    accelerator = '910B1'
    profiling_path = f'transpose_dpsk-v4-a3_zhanlu_profiling_910B1.csv'
    theo_operator_check(accelerator, profiling_path, accuracy_required=0.5534, accumulate_accuracy=True, enable_fit=False)


def test_transpose_zhanlu_910B1_fit():
    accelerator = '910B1'
    profiling_path = f'transpose_dpsk-v4-a3_zhanlu_profiling_910B1.csv'
    theo_operator_check(accelerator, profiling_path, accuracy_required=0.9221, accumulate_accuracy=True, enable_fit=True)


def test_transpose_deepseek_v3_quant_910B4_1_fit():
    accelerator = '910B4-1'
    profiling_path = f'transpose_deepseek_v3_quant_910B4-1.csv'
    theo_operator_check(accelerator, profiling_path, accuracy_required=0.3414, accumulate_accuracy=True, enable_fit=True)
