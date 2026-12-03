import pytest
from core.arch import ArchName
from core.arch.target import BuiltinHardwareTarget
from core.common import BackendType
from core.common.backend_config import BackendConfig
from core.pipeline.basic_operator import OperatorResult
from core.pipeline.kernel_launch import finalize_kernel_launch_overhead, record_kernel_launch_overhead


def _config() -> BackendConfig:
    return BackendConfig(
        target=BuiltinHardwareTarget(ArchName.N910B4, aic_core_num=20, aiv_core_num=40),
    )


def test_aic_kernel_launch_overhead():
    result = OperatorResult(latency=10.0, aic_time=10.0, aic_cube_time=8.0)
    config = _config()

    record_kernel_launch_overhead(result, config, BackendType.ENG)
    assert result.latency == 10.0
    finalize_kernel_launch_overhead(result, BackendType.ENG)

    assert result.kernel_body_latency == 10.0
    assert result.kernel_launch_overhead == 1.8
    assert result.latency == 11.8


def test_aiv_kernel_launch_overhead():
    result = OperatorResult(latency=10.0, aiv_time=10.0, aiv_vec_time=8.0)
    config = _config()

    record_kernel_launch_overhead(result, config, BackendType.THEO)
    assert result.latency == 10.0
    finalize_kernel_launch_overhead(result, BackendType.THEO)

    assert result.kernel_body_latency == 10.0
    assert result.kernel_launch_overhead == 2.6
    assert result.latency == 12.6


def test_finalize_kernel_launch_overhead_is_idempotent():
    result = OperatorResult(latency=12.0, kernel_launch_overhead=1.5)
    finalize_kernel_launch_overhead(result, BackendType.THEO)
    finalize_kernel_launch_overhead(result, BackendType.THEO)

    assert result.kernel_body_latency == 12.0
    assert result.latency == 13.5


def test_eng_classic_does_not_apply_kernel_launch_overhead():
    pytest.skip(
        "classic-eng 链路未合入 dev_zzh（BackendType.ENG_CLASSIC 枚举不存在），"
        "该测试为 master classic-eng 场景保留"
    )
    result = OperatorResult(latency=10.0, aiv_time=10.0)
    config = _config()

    record_kernel_launch_overhead(result, config, BackendType.ENG_CLASSIC)
    finalize_kernel_launch_overhead(result, BackendType.ENG_CLASSIC)

    assert result.kernel_body_latency == 0.0
    assert result.kernel_launch_overhead == 0.0
    assert result.latency == 10.0
