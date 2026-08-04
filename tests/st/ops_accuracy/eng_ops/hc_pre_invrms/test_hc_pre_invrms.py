# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.

from tests.st.ops_accuracy.eng_ops.eng_ops_test_util import eng_operator_check


def test_hc_pre_invrms_910B4_1():
    accelerator = "910B4-1"
    profiling_path = "hcpre_inv_rms.csv"
    eng_operator_check(accelerator, profiling_path, accuracy_required=0.8179, accumulate_accuracy=True)
