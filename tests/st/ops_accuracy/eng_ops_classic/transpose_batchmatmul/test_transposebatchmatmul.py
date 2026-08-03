# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from tests.st.ops_accuracy.eng_ops_classic.eng_classic_ops_test_util import eng_classic_operator_check


def test_transposebatchmatmul_zhanlu_910B1():
    accelerator = '910B1'
    profiling_path = f'transposebatchmatmul_zhanlu_profiling_A3.csv'
    eng_classic_operator_check(accelerator, profiling_path, accuracy_required=0.9769, accumulate_accuracy=True)
