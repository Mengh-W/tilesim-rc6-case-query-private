# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from tests.st.ops_accuracy.eng_ops_classic.eng_classic_ops_test_util import eng_classic_operator_check


def test_add_zhanlu_910B4_1():
    accelerator = '910B4-1'
    profiling_path = f'add_zhanlu_profiling_910B4_1.csv'
    eng_classic_operator_check(accelerator, profiling_path, accuracy_required=0.8095, accumulate_accuracy=True)


def test_add_gap_zhanlu_910B4_1():
    accelerator = '910B4-1'
    profiling_path = f'add_gap_zhanlu_profiling_910B4_1.csv'
    eng_classic_operator_check(accelerator, profiling_path, accuracy_required=0.85, accumulate_accuracy=True)
