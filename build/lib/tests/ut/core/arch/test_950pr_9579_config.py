"""SKU selection, CANN resource units and the connected performance profiles."""

import pytest

from core.arch import ArchFamily, ArchName, BuiltinHardwareTarget, load_arch_config, resolve_hardware
from core.arch.performance import BandwidthRequest, CubeRequest, VectorRequest
from core.common.entity import CoreType, DType, MemLoc, MemType


def test_builtin_9579_has_sku_resources_in_bytes():
    hardware = resolve_hardware(BuiltinHardwareTarget(ArchName.N950PR_9579))
    config = hardware.config
    assert load_arch_config("950PR_9579").spec_name == "950PR_9579"
    assert hardware.family is ArchFamily.A5
    assert (hardware.aic_core_num, hardware.aiv_core_num) == (28, 56)
    assert config.clock_freq == config.aiv_clock_freq == 1650
    assert config.local_mem == {
        MemLoc.L1: 524288, MemLoc.UB: 253952, MemLoc.L0A: 65536,
        MemLoc.L0B: 65536, MemLoc.L0C: 262144,
    }
    assert config.lookup_cache_size(MemLoc.L2) == (MemType.SHARE_MEM, 134217728)
    assert config.lookup_cache_size(MemLoc.GM) == (MemType.SHARE_MEM, 137438953472)
    assert config.kernel_launch_overhead is None


def test_builtin_9579_connects_hardware_bandwidth_and_compute_models():
    config = load_arch_config(ArchName.N950PR_9579)
    gmub = config.performance_models["bandwidth"]["paths"]["GM->UB"]["intrinsic"]["default"]
    assert gmub["model"] == "percore_latency_shared_ceiling_v1"
    assert set(gmub["cores"]) == {1, *range(2, 57, 2)}
    prediction = config.performance.predict_bandwidth(
        BandwidthRequest(1, 212992, MemLoc.GM, MemLoc.UB, CoreType.AIV, core_count=1)
    )
    assert prediction.bandwidth / 1000 == pytest.approx(126.95255970855399, rel=1e-12)
    assert prediction.total_bytes == 212992
    assert prediction.latency == pytest.approx(212992 / prediction.bandwidth)
    assert config.performance.supports_bandwidth(MemLoc.UB, MemLoc.GM)
    store = config.performance.predict_bandwidth(
        BandwidthRequest(1, 212992, MemLoc.UB, MemLoc.GM, CoreType.AIV, core_count=1)
    )
    assert store.bandwidth > 0
    assert store.total_bytes == 212992
    assert store.latency == pytest.approx(212992 / store.bandwidth)
    cube = config.performance.predict_cube(CubeRequest(16, 16, 16, DType.FP16))
    assert cube.work_units == 1
    assert cube.cycles == 28
    assert cube.latency == pytest.approx(28 / 1650)
    vector = config.performance.predict_vector(VectorRequest("VADD", DType.FP16))
    assert vector.cycles > 0
    assert vector.latency == pytest.approx(vector.cycles / 1650)


def test_bandwidth_indexes_shared_coefficients_per_core_and_intrinsic():
    paths = load_arch_config(ArchName.N950PR_9579).performance_models["bandwidth"]["paths"]
    cores = paths["L2->UB"]["intrinsic"]["default"]["cores"]
    assert set(cores) == set(range(1, 57))
    assert cores[1] is cores[2]
    assert all(cores[n] is cores[3] for n in range(3, 57))
    assert cores[2] != cores[3]

    variants = paths["L1->L0A"]["intrinsic"]
    ordinary = variants["default"]["cores"]
    mx = variants["load_cbuf_to_ca_mx"]["cores"]
    assert set(ordinary) == set(mx) == {-1}
    assert ordinary[-1]["local_peak_GBs"] == pytest.approx(421.96702759269357)
    assert mx[-1]["quantum_bytes"] == 32
