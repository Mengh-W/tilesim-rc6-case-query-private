# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from tests.st.profiling_convert_util import ProfilingDataFormat
from tests.st.ops_accuracy.theo_ops.theo_ops_test_util import theo_operator_check


def test_hc_pre_dsv4_vllm_910B4_1_returns_latency():
    theo_operator_check('910B4-1', 'hcpre_dsv4_vllm.csv', accuracy_required=0.031,
                        profiling_format=ProfilingDataFormat.ZHANLU)
