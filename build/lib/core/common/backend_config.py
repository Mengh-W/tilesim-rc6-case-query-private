# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 backend_config 相关实现。"""
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Literal

from core.arch import HardwareTarget, ResolvedHardware, resolve_hardware


class CostModelSuite(Enum):
    """处理 `CostModelSuite` 的职责。"""
    PLAIN = "plain"
    ASCEND_C_API = "ascend_c_api"
    TRITON = "triton"
    DEFAULT = "default"


@dataclass(frozen=True)
class CostModelSelection:
    """TileOp suite selection. ``fallback_suite=None`` requires primary coverage."""

    suite: CostModelSuite | str = CostModelSuite.PLAIN
    fallback_suite: CostModelSuite | str | None = CostModelSuite.DEFAULT
    version: int | Literal["latest"] = "latest"
    data_dir: str | Path | None = None

    @property
    def is_triton(self) -> bool:
        value = self.suite.value if isinstance(self.suite, Enum) else self.suite
        return isinstance(value, str) and value.strip().lower() == CostModelSuite.TRITON.value


class FitParamKey(Enum):
    """处理 `FitParamKey` 的职责。"""
    BW_COEFF = ('bw_coeff', 1.0)
    COMP_COEFF = ('comp_coeff', 1.0)
    SCALAR_TIME = ('scalar_time', 0.0)

    def __init__(self, key, default_value):
        """初始化实例。"""
        self.key = key
        self.default_value = default_value


@dataclass(frozen=True)
class L2CachePolicy:
    """Per-evaluation shared-cache policy; hardware parameters live in ArcConfig."""

    model: Literal["off", "sdcm"] = "off"
    shared_mode: Literal["representative", "auto", "replay"] = "representative"

    shared_max_steps: int = 200_000_000
    shared_max_seconds: float = 600.0
    shared_max_spool_bytes: int = 512 * 1024 * 1024
    shared_max_intervals: int = 4_000_000
    on_unsupported: Literal["error", "off"] = "error"

    # Explicit provenance survives dataclass/dictionary round trips.
    model_source: Literal["explicit", "engineering_default"] = "explicit"

    def __post_init__(self):
        if self.model_source not in {"explicit", "engineering_default"}:
            raise ValueError("invalid L2 model_source")
        for name in ('shared_max_steps', 'shared_max_spool_bytes', 'shared_max_intervals'):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        import math
        if not math.isfinite(self.shared_max_seconds) or self.shared_max_seconds <= 0:
            raise ValueError('shared_max_seconds must be positive and finite')
        if self.on_unsupported not in {'error', 'off'}:
            raise ValueError("l2_cache.on_unsupported must be error or off")
        if self.shared_mode not in {"representative", "auto", "replay"}:
            raise ValueError("invalid L2 shared_mode")
        if self.model == "off" and self.shared_mode != "representative":
            raise ValueError("shared L2 estimation requires sdcm")
        if self.model not in {"off", "sdcm"}:
            raise ValueError("l2_cache.model must be 'off' or 'sdcm'")

    @classmethod
    def from_value(cls, value):
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(**value)
        raise TypeError("l2_cache must be L2CachePolicy or a mapping")


def theoretical_eval_config(config):
    """Do not apply an inherited engineering L2 model to THEO."""
    from dataclasses import replace, asdict
    if config.l2_cache.model_source == "engineering_default":
        values = asdict(config.l2_cache)
        values.update(model="off", shared_mode="representative")
        return replace(config, l2_cache=L2CachePolicy(**values))
    if config.l2_cache.model != "off":
        raise ValueError("SDCM requires the engineering backend")
    return config


@dataclass
class EvalConfig:
    """评估配置。

    旧版 eval_method/pipe 参数已移除；工程可达和理论极限由各自 pipeline 入口决定。
    """
    # 拟合系数
    fit_param: dict[FitParamKey, float] = field(default_factory=dict)
    l2_cache: L2CachePolicy | dict | None = None
    # VF 后端必须依赖 vfsimulator 做精度评估。该开关仅允许在缺少
    # vfsimulator 时使用指令数 fallback 生成非零 trace，用于结构验证。
    allow_vf_fallback: bool = False
    # Optional accuracy-calibration hook: selected copy pipeline roles can be
    # costed as L2-hit workspace traffic without changing the DSL-visible region
    # semantics. Direction controls whether GM-like src/dst endpoints are
    # rewritten to L2 for reads, writes, or both.
    l2_hit_pipeline_roles: set[str] = field(default_factory=set)
    l2_hit_direction: Literal["read", "write", "both"] = "both"
    # Optional vector-chain timing model. When enabled, consecutive VEC events on
    # the same AIV lane may overlap part of their pipeline startup according to
    # the microarchitecture's vector.chain_model configuration.
    enable_vector_chain_model: bool = False
    # Default off while operator coverage is still being built. Enable this in
    # coverage/audit runs to reject fallback, approximation, or placeholder
    # costmodel status instead of only recording it in tuning_result.
    strict_costmodel_status: bool | None = None
    # Whether AIV MTE2 (copy-in) and MTE3 (copy-out) may overlap.  Keep the
    # calibrated serial behavior by default; callers must opt in explicitly.
    aiv_mte23_parallel: bool = False
    # Approximate COPY request/service overlap; independent of the L2 model.
    copy_overlap: bool | None = None
    # Snowcat GEMM tiling search. Enabled by default to preserve the existing
    # behavior. When disabled, skip the genetic algorithm. None selects one
    # dtype-specific Cube fractal from the architecture performance profile;
    # an explicitly supplied tiling is used unchanged (including padding cost).
    enable_gemm_ga: bool = True
    gemm_default_tiling: tuple[int, int, int, int, int, int, int] | None = None

    def __post_init__(self):
        """初始化派生状态。"""
        from core.common.engineering_policy import load_engineering_policy
        if self.l2_cache is None or isinstance(self.l2_cache, dict) or self.copy_overlap is None or self.strict_costmodel_status is None:
            defaults = load_engineering_policy()
            # Validate even defaults not used by this particular override.
            L2CachePolicy(**defaults["l2_cache"])
            if self.l2_cache is None or isinstance(self.l2_cache, dict):
                overrides = self.l2_cache or {}
                source = "explicit" if {"model", "shared_mode"}.intersection(overrides) else "engineering_default"
                self.l2_cache = L2CachePolicy(**{**defaults["l2_cache"], "model_source": source, **overrides})
            if self.copy_overlap is None:
                self.copy_overlap = defaults["copy_overlap"]
            if self.strict_costmodel_status is None:
                self.strict_costmodel_status = defaults["strict_costmodel_status"]
        self.l2_cache = L2CachePolicy.from_value(self.l2_cache)
        if type(self.copy_overlap) is not bool or type(self.strict_costmodel_status) is not bool:
            raise TypeError("copy_overlap and strict_costmodel_status must be bool")
        if self.gemm_default_tiling is None:
            return
        tiling = tuple(self.gemm_default_tiling)
        if len(tiling) != 7:
            raise ValueError(
                "gemm_default_tiling must be "
                "[tm, tn, tk, db, split_m, split_n, split_k]"
            )
        if any(not isinstance(value, int) or value <= 0 for value in tiling[:4]):
            raise ValueError("gemm_default_tiling tm/tn/tk/db must be positive integers")
        if tiling[3] not in (1, 2):
            raise ValueError("gemm_default_tiling db must be 1 or 2")
        if any(value not in (0, 1) for value in tiling[4:]):
            raise ValueError("gemm_default_tiling split_m/split_n/split_k must be 0 or 1")
        self.gemm_default_tiling = tiling

    def set_default_fit_param(self):
        """设置default fit param相关内容。"""
        for key in FitParamKey:
            if key not in self.fit_param:
                self.fit_param[key] = key.default_value


@dataclass
class BackendConfig:
    """Public backend input resolved once before planning and evaluation.

    target 与 accelerator 二选一（至少提供一个）：
    - target: 类型化硬件目标（BuiltinHardwareTarget / CustomHardwareTarget）；
    - accelerator: 兼容旧调用的 yaml 配置路径字符串，resolve 时转为
      CustomHardwareTarget。
    effective_program_count: 独立 device program 数（>0 时按旧折算逻辑收缩
      aic/aiv 核数，AIV/AIC = 2 惯例）。
    """

    target: HardwareTarget | None = None
    accelerator: str | None = None
    effective_program_count: int | None = None
    layout_format: str | None = None
    costmodel: CostModelSelection = field(default_factory=CostModelSelection)
    eval_config: EvalConfig = field(default_factory=EvalConfig)


@dataclass(frozen=True)
class ResolvedBackend:
    """处理 `ResolvedBackend` 的职责。"""

    hardware: ResolvedHardware
    costmodel: CostModelSelection
    eval_config: EvalConfig
    layout_format: str | None = None

    @property
    def target(self) -> HardwareTarget:
        """处理 `target` 的职责。"""
        return self.hardware.target

    @property
    def aic_core_num(self) -> int:
        """处理 `aic_core_num` 的职责。"""
        return self.hardware.aic_core_num

    @property
    def aiv_core_num(self) -> int:
        """处理 `aiv_core_num` 的职责。"""
        return self.hardware.aiv_core_num

    @property
    def cv_group_num(self) -> int:
        """处理 `cv_group_num` 的职责。"""
        if self.aic_core_num and self.aiv_core_num:
            return max(1, min(self.aic_core_num, self.aiv_core_num // 2))
        return max(1, self.aic_core_num or (self.aiv_core_num // 2) or 1)

    @property
    def aiv_lanes_per_group(self) -> int:
        """处理 `aiv_lanes_per_group` 的职责。"""
        return max(1, self.aiv_core_num // self.cv_group_num)


def resolve_backend(config: BackendConfig) -> ResolvedBackend:
    """解析backend相关内容。"""

    if not isinstance(config, BackendConfig):
        raise TypeError("config must be a BackendConfig")
    target = config.target
    if target is None and config.accelerator:
        from core.arch.target import CustomHardwareTarget

        target = CustomHardwareTarget(config.accelerator)
    if target is None:
        raise ValueError("BackendConfig requires a target or an accelerator path")
    eval_config = deepcopy(config.eval_config)
    eval_config.set_default_fit_param()
    hardware = resolve_hardware(target)
    if config.effective_program_count is not None:
        hardware = _apply_effective_program_count(hardware, config.effective_program_count)
    return ResolvedBackend(
        hardware=hardware,
        costmodel=config.costmodel,
        eval_config=eval_config,
        layout_format=config.layout_format,
    )


def _apply_effective_program_count(
    hardware: ResolvedHardware, effective_program_count: int
) -> ResolvedHardware:
    """Shrink aic/aiv core counts for a fused multi-program device kernel.

    移植自旧 pipeline 的 _apply_effective_program_count：AIV 核数压到 program
    数（保持偶数），AIC 核数压到 AIV 的一半（AIV/AIC = 2 的 Ascend 惯例）。
    """
    from dataclasses import replace

    if effective_program_count <= 0:
        raise ValueError("effective_program_count must be positive")
    core_config = hardware.config.core_config
    aiv_core = min(core_config.vec_core_num, effective_program_count)
    if aiv_core > 1 and aiv_core % 2 != 0:
        aiv_core -= 1
    aic_core = max(1, min(core_config.cube_core_num, aiv_core // 2))
    return replace(hardware, aic_core_num=aic_core, aiv_core_num=max(1, aiv_core))
