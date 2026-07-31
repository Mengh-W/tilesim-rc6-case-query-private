# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from tests.st.ops_accuracy.eng_ops_classic.eng_classic_ops_test_util import eng_classic_operator_check


def test_moegatingtopk_zhanlu_910B4_1():
    accelerator = '910B4-1'
    profiling_path = f'moegatingtopk_zhanlu_profiling_910B4_1.csv'
    eng_classic_operator_check(accelerator, profiling_path, accuracy_required=0.7735, accumulate_accuracy=True)


def test_moegatingtopk_command_optimized_deepseek_bf16_016_910B4_1():
    accelerator = '910B4-1'
    profiling_path = f'moegatingtopk_command_optimized_deepseek_bf16_016_910B4_1.csv'
    eng_classic_operator_check(accelerator, profiling_path, accuracy_required=0.9189, accumulate_accuracy=True)


def test_moegatingtopk_softmax_without_group_910B4_1():
    accelerator = '910B4-1'
    profiling_path = f'moegatingtopk_softmax_without_group_910B4_1.csv'
    eng_classic_operator_check(accelerator, profiling_path, accuracy_required=0.9739, accumulate_accuracy=True)
