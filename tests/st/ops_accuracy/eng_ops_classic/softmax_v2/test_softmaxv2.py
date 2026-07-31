# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from tests.st.ops_accuracy.eng_ops_classic.eng_classic_ops_test_util import eng_classic_operator_check


def test_softmaxv2_zhanlu_910B1():
    accelerator = '910B1'
    profiling_path = f'softmaxv2_output_dv121-2_zhanlu_profiling_910B1.csv'
    eng_classic_operator_check(accelerator, profiling_path, accuracy_required=0.0138, accumulate_accuracy=True)
