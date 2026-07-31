# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from tests.st.ops_accuracy.theo_ops.theo_ops_test_util import theo_operator_check


def test_scatterndupdate_zhanlu_910B1_fit():
    accelerator = '910B1'
    profiling_path = f'scatterndupdate_dpsk-v4-a3_zhanlu_profiling_910B1.csv'
    theo_operator_check(accelerator, profiling_path, accuracy_required=0.9998, accumulate_accuracy=True, enable_fit=True)
