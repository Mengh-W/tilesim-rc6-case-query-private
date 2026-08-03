# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from tests.st.ops_accuracy.eng_ops_classic.eng_classic_ops_test_util import eng_classic_operator_check


def test_lightningindexer_zhanlu_910B4_1():
    accelerator = '910B4-1'
    profiling_path = f'lightningindexer_zhanlu_profiling_910B4_1.csv'
    eng_classic_operator_check(accelerator, profiling_path, accuracy_required=0.8453, accumulate_accuracy=True)


def test_lightningindexer_dsv32_zhanlu_910B4_1():
    accelerator = '910B4-1'
    profiling_path = f'lightning_indexer_dsv32_zhanlu.csv'
    eng_classic_operator_check(accelerator, profiling_path, accuracy_required=0.8670, accumulate_accuracy=True)
