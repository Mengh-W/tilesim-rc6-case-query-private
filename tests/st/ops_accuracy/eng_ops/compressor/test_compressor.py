# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.

from tests.st.ops_accuracy.eng_ops.eng_ops_test_util import eng_operator_check


def test_compressor_zhanlu_910B4_1():
    accelerator = "910B4-1"
    profiling_path = "compressor.csv"
    eng_operator_check(accelerator, profiling_path, accuracy_required=0.9535)


def test_compressor_dsv4_vllm_910B4_1():
    accelerator = "910B4-1"
    profiling_path = "compressor_dsv4_vllm.csv"
    eng_operator_check(accelerator, profiling_path, accuracy_required=0.7465)
