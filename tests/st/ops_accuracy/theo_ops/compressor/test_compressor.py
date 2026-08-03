# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from api.operator_api.op_latency_predict import op_latency_predict
from tests.st.profiling_convert_util import ProfilingDataFormat
from tests.st.ops_accuracy.theo_ops.theo_ops_test_util import theo_operator_check


ACCELERATOR_910B4_1 = 'core/config/arc_config/910B4-1/910B4-1.yaml'


def test_compressor_zhanlu_build_in_910B1_fit():
    accelerator = '910B1'
    profiling_path = f'compressor_dpsk-v4-build-in_zhanlu_profiling_910B1.csv'
    theo_operator_check(accelerator, profiling_path, accuracy_required=0.8348, accumulate_accuracy=True, enable_fit=True, profiling_format=ProfilingDataFormat.ZHANLU)


def test_compressor_zhanlu_build_in_910B1_limit():
    accelerator = '910B1'
    profiling_path = f'compressor_dpsk-v4-build-in_zhanlu_profiling_910B1.csv'
    theo_operator_check(accelerator, profiling_path, accuracy_required=0.1234, accumulate_accuracy=True, profiling_format=ProfilingDataFormat.ZHANLU)


def test_compressor_dsv4_vllm_910B4_1_returns_latency():
    theo_operator_check('910B4-1', 'compressor_dsv4_vllm.csv', accuracy_required=0.2890,
                        profiling_format=ProfilingDataFormat.ZHANLU)


def test_compressor_input_dict_returns_latency():
    result = op_latency_predict({
        'op_name': 'Compressor',
        'backend_type': 'theo',
        'accelerator': ACCELERATOR_910B4_1,
        'core_num': 20,
        'input_dict': {
            's': 2048,
            'h': 4096,
            'coff_d': 256,
            'd': 128,
            'r': 4,
            'coff_r': 8,
            'sc': 513,
            'dr': 64,
            'should_compress': True,
            'is_prefill': True,
        },
    })
    assert 'error' not in result
    assert result['latency'] > 0
