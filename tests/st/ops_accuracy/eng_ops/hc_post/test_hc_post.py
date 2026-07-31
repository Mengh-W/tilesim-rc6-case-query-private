# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from tests.st.ops_accuracy.eng_ops.eng_ops_test_util import eng_operator_check


def test_hc_post_zhanlu_910B4_1():
    accelerator = "910B4-1"
    profiling_path = "hcpost.csv"
    eng_operator_check(accelerator, profiling_path, accuracy_required=0.7846, accumulate_accuracy=True)
