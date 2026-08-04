# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from tests.st.ops_accuracy.eng_ops_classic.eng_classic_ops_test_util import eng_classic_operator_check


def test_sliceaicore_zhanlu_910B1():
    accelerator = '910B1'
    profiling_path = f'sliceaicore_dpsk_v4_decode_zhanlu_profiling_910B1.csv'
    eng_classic_operator_check(accelerator, profiling_path, accuracy_required=0.9509, accumulate_accuracy=True)


def test_sliceaicore_910B4_1():
    accelerator = '910B4-1'
    profiling_path = f'sliceaicore_910B4_1.csv'
    eng_classic_operator_check(accelerator, profiling_path, accuracy_required=0.8826, accumulate_accuracy=True)
