# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from api.operator_api.op_latency_predict import op_latency_predict
from tests.st.profiling_convert_util import ProfilingDataFormat
from tests.st.ops_accuracy.theo_ops.theo_ops_test_util import theo_operator_check


ACCELERATOR_910B4_1 = 'core/config/arc_config/910B4-1/910B4-1.yaml'


def test_hc_pre_dsv4_vllm_910B4_1_returns_latency():
    theo_operator_check('910B4-1', 'hcpre_dsv4_vllm.csv', accuracy_required=0.1093,
                        profiling_format=ProfilingDataFormat.ZHANLU)


def test_hc_pre_input_dict_returns_latency():
    result = op_latency_predict({
        'op_name': 'HcPre',
        'backend_type': 'theo',
        'accelerator': ACCELERATOR_910B4_1,
        'core_num': 20,
        'input_dict': {
            'tok': 16,
            'hc': 4,
            'd': 4096,
            'input_dtype': 'BFLOAT16',
            'param_dtype': 'FLOAT32',
            'output_dtype': 'BFLOAT16',
            'aux_dtype': 'FLOAT32',
        },
    })
    assert 'error' not in result
    assert result['latency'] > 0
