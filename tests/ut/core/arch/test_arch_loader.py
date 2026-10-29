# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""Tests for the Phase 2 architecture loader facade."""

from pathlib import Path

import pytest

from core.arch import (
    ArchFamily,
    ArchName,
    BuiltinHardwareTarget,
    CustomHardwareTarget,
    builtin_arch_config_path,
    builtin_arch_names,
    load_arc_config,
    load_arch_config,
    resolve_hardware,
    resolve_arch_config_path,
)
from core.arch.performance import BandwidthRequest
from core.arch.config import CoreConfig
from core.common.entity import CoreType, MemLoc


def test_arch_name_from_value_accepts_enum_value_and_name():
    assert ArchName.from_value(ArchName.N910B1) is ArchName.N910B1
    assert ArchName.from_value("910B1") is ArchName.N910B1
    assert ArchName.from_value("N910B1") is ArchName.N910B1
    assert ArchName.from_value("n910b1") is ArchName.N910B1
    assert ArchName.from_value("950PR_9599") is ArchName.N950PR_9599
    assert ArchName.from_value("950pr_9579") is ArchName.N950PR_9579


def test_arch_family_from_value_accepts_enum_value_and_name():
    assert ArchFamily.from_value(ArchFamily.A2_A3) is ArchFamily.A2_A3
    assert ArchFamily.from_value("a2a3") is ArchFamily.A2_A3
    assert ArchFamily.from_value("A2_A3") is ArchFamily.A2_A3
    assert ArchFamily.from_value("A5") is ArchFamily.A5


def test_builtin_registry_resolves_known_arch():
    names = builtin_arch_names()
    assert ArchName.N910B1 in names
    assert set(names) == {ArchName.N910B1, ArchName.N910B3, ArchName.N910B4,
                          ArchName.N910B4_1, ArchName.N950PR_9599,
                          ArchName.N950PR_9579, ArchName.N950DT_9582}

    path = builtin_arch_config_path(ArchName.N910B1)
    assert path.name == "910B1.yaml"
    assert path.exists()

    pr_path = builtin_arch_config_path(ArchName.N950PR_9599)
    assert pr_path.name == "950PR_9599.yaml"
    assert pr_path.exists()

    pr_9579_path = builtin_arch_config_path(ArchName.N950PR_9579)
    assert pr_9579_path.name == "950PR_9579.yaml"
    assert pr_9579_path.exists()

    dt_path = builtin_arch_config_path(ArchName.N950DT_9582)
    assert dt_path.name == "950DT_9582.yaml"
    assert dt_path.exists()


def test_every_bundled_main_config_is_registered():
    config_root = Path("core/config/arc_config")
    configured_names = {
        directory.name
        for directory in config_root.iterdir()
        if directory.is_dir() and (directory / f"{directory.name}.yaml").is_file()
    }
    assert configured_names == {arch.value for arch in ArchName}


def test_resolve_arch_config_path_accepts_enum_name_and_repo_relative_path():
    enum_path = resolve_arch_config_path(ArchName.N910B1)
    value_path = resolve_arch_config_path("910B1")
    name_path = resolve_arch_config_path("N910B1")
    relative_path = resolve_arch_config_path("core/config/arc_config/910B1/910B1.yaml")

    assert enum_path == value_path == name_path == relative_path


def test_load_arch_config_accepts_enum_and_path():
    from_enum = load_arch_config(ArchName.N910B1)
    from_path = load_arch_config("core/config/arc_config/910B1/910B1.yaml")

    assert from_enum.spec_name == "910B1"
    assert from_path.spec_name == "910B1"
    assert from_enum.core_config.cube_core_num > 0
    assert from_path.core_config.vec_core_num > 0
    assert from_enum.arch_family is ArchFamily.A2_A3


def test_resolve_builtin_hardware_uses_config_defaults():
    hardware = resolve_hardware(BuiltinHardwareTarget(ArchName.N950PR_9599))

    assert hardware.arch is ArchName.N950PR_9599
    assert hardware.family is ArchFamily.A5
    assert hardware.aic_core_num == hardware.config.core_config.cube_core_num == 36
    assert hardware.aiv_core_num == hardware.config.core_config.vec_core_num == 72


def test_resolve_hardware_accepts_valid_core_overrides():
    hardware = resolve_hardware(
        BuiltinHardwareTarget(ArchName.N910B1, aic_core_num=1, aiv_core_num=2)
    )

    assert hardware.aic_core_num == 1
    assert hardware.aiv_core_num == 2


def test_resolve_hardware_rejects_invalid_core_overrides():
    with pytest.raises(ValueError, match="aiv_core_num must be positive"):
        resolve_hardware(BuiltinHardwareTarget(ArchName.N910B1, aiv_core_num=-1))


def test_hardware_targets_validate_explicit_core_overrides_at_construction():
    with pytest.raises(TypeError, match="aic_core_num must be an int or None"):
        BuiltinHardwareTarget(ArchName.N910B1, aic_core_num=True)

    with pytest.raises(ValueError, match="aiv_core_num must be positive"):
        CustomHardwareTarget(Path("custom.yaml"), aiv_core_num=0)


def test_core_config_validates_yaml_core_counts():
    with pytest.raises(TypeError, match="cube_core_num must be an int"):
        CoreConfig(cube_core_num=True, vec_core_num=64, cv_bind=True)

    with pytest.raises(ValueError, match="vec_core_num must be positive"):
        CoreConfig(cube_core_num=32, vec_core_num=0, cv_bind=True)


def test_builtin_hardware_target_accepts_external_topology_overrides():
    hardware = resolve_hardware(
        BuiltinHardwareTarget(ArchName.N950PR_9599, aic_core_num=40, aiv_core_num=96)
    )

    assert hardware.aic_core_num == 40
    assert hardware.aiv_core_num == 96


def test_custom_hardware_target_requires_an_explicit_path():
    config_path = Path("core/config/arc_config/910B3/910B3.yaml")
    hardware = resolve_hardware(CustomHardwareTarget(config_path))

    assert hardware.config_path == config_path.resolve()
    assert hardware.arch is ArchName.N910B3
    assert hardware.family is ArchFamily.A2_A3


def test_builtin_hardware_target_rejects_free_string():
    with pytest.raises(TypeError, match="must be an ArchName"):
        BuiltinHardwareTarget("910B1")


@pytest.mark.parametrize(
    "value",
    [
        ArchName.N910B1,
        "910B1",
        Path("core/config/arc_config/910B1/910B1.yaml"),
    ],
)
def test_resolve_hardware_requires_a_typed_target(value):
    with pytest.raises(TypeError, match="target must be"):
        resolve_hardware(value)


def test_resolve_hardware_rejects_an_already_resolved_result():
    hardware = resolve_hardware(BuiltinHardwareTarget(ArchName.N910B1))
    with pytest.raises(TypeError, match="target must be"):
        resolve_hardware(hardware)


def _inverse_power_saturation_gbps(
    *,
    b0_gbps_per_core: float,
    core_alpha: float,
    d0_bytes: float,
    data_beta: float,
    data_size_bytes: int,
    core_count: int,
) -> float:
    data_term = 1.0 + (d0_bytes / data_size_bytes) ** data_beta
    return b0_gbps_per_core * core_count / (core_count ** core_alpha * data_term)


def test_david_v100_uses_a5_fitted_bandwidth_overrides():
    config = load_arch_config(ArchName.N950PR_9599)
    gm_to_ub = config.performance.predict_bandwidth(
        BandwidthRequest(1, 4096, MemLoc.GM, MemLoc.UB, CoreType.AIV, core_count=56)
    )
    ub_to_gm = config.performance.predict_bandwidth(
        BandwidthRequest(1, 4096, MemLoc.UB, MemLoc.GM, CoreType.AIV, core_count=56)
    )
    l0c_to_gm = config.performance.predict_bandwidth(
        BandwidthRequest(1, 4096, MemLoc.L0C, MemLoc.GM, CoreType.AIC)
    )
    hbm_paths = [
        (MemLoc.L1, MemLoc.L2),
        (MemLoc.L2, MemLoc.L1),
        (MemLoc.L2, MemLoc.GM),
        (MemLoc.GM, MemLoc.L2),
    ]

    assert gm_to_ub.bandwidth == pytest.approx(
        _inverse_power_saturation_gbps(
            b0_gbps_per_core=26.55036951948673,
            core_alpha=0.002207047564908765,
            d0_bytes=5907.271342475345,
            data_beta=1.1045855116944276,
            data_size_bytes=4096,
            core_count=56,
        )
        * 1000.0
    )
    assert ub_to_gm.bandwidth == pytest.approx(
        _inverse_power_saturation_gbps(
            b0_gbps_per_core=27.38841610151947,
            core_alpha=0.007101604996052158,
            d0_bytes=5337.101633927123,
            data_beta=1.1719316935442854,
            data_size_bytes=4096,
            core_count=56,
        )
        * 1000.0
    )
    for src_mem, dst_mem in hbm_paths:
        prediction = config.performance.predict_bandwidth(
            BandwidthRequest(1, 4096, src_mem, dst_mem, CoreType.AIC, core_count=28)
        )
        assert prediction.bandwidth == pytest.approx(
            1238.599233 * 28 ** (1.0 - 0.951737) * 1000.0
        )
    assert l0c_to_gm.bandwidth > 0

    # The selected vector domains cover the isolated AIV and paired AIV layout.
    for src_mem, dst_mem, observations in [
        (MemLoc.GM, MemLoc.UB, [3.8627777099609375, 7.491666793823242, 7.519999980926514]),
        (MemLoc.UB, MemLoc.GM, [3.7899999618530273, 7.43055534362793, 7.449999809265137]),
    ]:
        for cores, observed_us in zip((1, 2, 64), observations):
            prediction = config.performance.predict_bandwidth(
                BandwidthRequest(1, 196608, src_mem, dst_mem, CoreType.AIV, core_count=cores)
            )
            assert prediction.latency == pytest.approx(observed_us, rel=0.10)

    # Independent 9599 single-copy observations. GM permits the agreed
    # held-out 10% large-payload tolerance; private paths have exact cycle
    # slopes and should remain independent of the requested core count.
    aic_completion_paths = [
        (MemLoc.GM, MemLoc.L1, 24, 65536, 1.4505555629730225, 0.10),
        (MemLoc.GM, MemLoc.L1, 32, 262144, 5.090555667877197, 0.10),
        (MemLoc.L1, MemLoc.L0A, 32, 65536, 0.15833333134651184, 1e-5),
        (MemLoc.L1, MemLoc.L0B, 32, 65536, 0.1577777862548828, 1e-5),
        (MemLoc.L0C, MemLoc.UB, 32, 65536, 0.16611111164093018, 1e-5),
    ]
    for src_mem, dst_mem, cores, payload, observed_us, tolerance in aic_completion_paths:
        path = f"{src_mem.value}->{dst_mem.value}"
        assert config.performance_models["bandwidth"]["paths"][path]["model"] == "percore_inverse_power_saturation_v1"
        prediction = config.performance.predict_bandwidth(
            BandwidthRequest(1, payload, src_mem, dst_mem, CoreType.AIC, core_count=cores)
        )
        assert prediction.latency == pytest.approx(observed_us, rel=tolerance)
        assert prediction.total_bytes == payload * cores
        assert prediction.bandwidth * prediction.latency == pytest.approx(payload * cores)


@pytest.mark.parametrize("arch", [ArchName.N910B1, ArchName.N910B3, ArchName.N950PR_9599])
def test_every_bundled_architecture_has_typed_performance_models(arch):
    config = load_arch_config(arch)
    assert config.performance is not None
    assert config.clock_freq > 0
    assert config.aiv_clock_freq > 0


def test_load_arc_config_alias_uses_new_loader():
    config = load_arc_config("910B1")
    assert config.spec_name == "910B1"


def test_resolve_arch_config_path_rejects_unknown_name():
    with pytest.raises(FileNotFoundError):
        resolve_arch_config_path("not_an_arch")


def test_resolve_arch_config_path_accepts_absolute_path():
    path = Path("core/config/arc_config/910B1/910B1.yaml").resolve()
    assert resolve_arch_config_path(path) == path
