from core.common import BackendType
from core.common.backend_config import BackendConfig
from core.pipeline.basic_operator import OperatorResult
from core.pipeline.kernel_launch import finalize_kernel_launch_overhead, record_kernel_launch_overhead


ACCELERATOR = "core/config/arc_config/910B4/910B4.yaml"


def test_aic_kernel_launch_overhead():
    result = OperatorResult(latency=10.0, aic_time=10.0, aic_cube_time=8.0)
    config = BackendConfig(accelerator=ACCELERATOR, aic_core_num=20, aiv_core_num=40)

    record_kernel_launch_overhead(result, config, BackendType.ENG)
    assert result.latency == 10.0
    finalize_kernel_launch_overhead(result, BackendType.ENG)

    assert result.kernel_body_latency == 10.0
    assert result.kernel_launch_overhead == 1.8
    assert result.latency == 11.8


def test_aiv_kernel_launch_overhead():
    result = OperatorResult(latency=10.0, aiv_time=10.0, aiv_vec_time=8.0)
    config = BackendConfig(accelerator=ACCELERATOR, aic_core_num=20, aiv_core_num=40)

    record_kernel_launch_overhead(result, config, BackendType.THEO)
    assert result.latency == 10.0
    finalize_kernel_launch_overhead(result, BackendType.THEO)

    assert result.kernel_body_latency == 10.0
    assert result.kernel_launch_overhead == 2.6
    assert result.latency == 12.6


def test_eng_classic_does_not_apply_kernel_launch_overhead():
    result = OperatorResult(latency=10.0, aiv_time=10.0)
    config = BackendConfig(accelerator=ACCELERATOR, aic_core_num=20, aiv_core_num=40)

    record_kernel_launch_overhead(result, config, BackendType.ENG_CLASSIC)
    finalize_kernel_launch_overhead(result, BackendType.ENG_CLASSIC)

    assert result.kernel_body_latency == 0.0
    assert result.kernel_launch_overhead == 0.0
    assert result.latency == 10.0
