# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.

from tests.st.ops_accuracy.eng_ops_classic.eng_classic_ops_test_util import (
    eng_classic_operator_check,
)


def test_grouped_matmul_swiglu_quant_gap_910B4_1():
    eng_classic_operator_check(
        "910B4-1",
        "grouped_matmul_swiglu_quant_gap_910B4-1.csv",
        accuracy_required=0.8,
    )
