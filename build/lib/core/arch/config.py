"""Architecture configuration used by TileSim backends."""

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.arch.names import ArchFamily
from core.arch.performance import (
    ArchitecturePerformance,
)
from core.arch.bandwidth_config import BandwidthConfig
from core.common.entity import CycleType, DType, MemLoc, MemType, VecOpType


@dataclass(frozen=True)
class CoreConfig:
    cube_core_num: int
    vec_core_num: int
    cv_bind: bool

    def __post_init__(self) -> None:
        for name in ("cube_core_num", "vec_core_num"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value < 1:
                raise ValueError(f"{name} must be positive, got {value}")


@dataclass
class CubeConfig:
    """Compatibility view for code not yet expressed as a CubeRequest."""

    cube_throughput: dict[DType, tuple[int, int, int]] | list[int]
    cube_repeat_cycles: dict[DType, float] | dict[str, float]

    def __post_init__(self) -> None:
        repeats = {
            (key if isinstance(key, DType) else DType.from_str(key)): float(value)
            for key, value in self.cube_repeat_cycles.items()
        }
        if isinstance(self.cube_throughput, list):
            m, bytes_per_k, n = self.cube_throughput
            throughput = {dtype: (m, bytes_per_k / dtype.size, n) for dtype in repeats}
        else:
            throughput = {
                (key if isinstance(key, DType) else DType.from_str(key)): tuple(value)
                for key, value in self.cube_throughput.items()
            }
        self.cube_repeat_cycles = repeats
        self.cube_throughput = throughput


@dataclass
class VecConfig:
    vec_size_single_repeat: dict[DType, float] | float

    def __post_init__(self) -> None:
        if isinstance(self.vec_size_single_repeat, (int, float)):
            self.vec_size_single_repeat = {dtype: float(self.vec_size_single_repeat) for dtype in DType}
        else:
            self.vec_size_single_repeat = {
                (key if isinstance(key, DType) else DType.from_str(key)): float(value)
                for key, value in self.vec_size_single_repeat.items()
            }


@dataclass(frozen=True)
class VecIntrinsic:
    computing_cycles: int
    head_cycles: int
    completion_cycles: float | None = None
    bank_compute_offset: int | None = None

    def cycle(self, cycle_type: CycleType) -> int:
        return {
            CycleType.COMPUTING_CYCLES: self.computing_cycles,
            CycleType.HEAD_CYCLES: self.head_cycles,
            CycleType.COMPLETION_CYCLES: self.completion_cycles if self.completion_cycles is not None else self.head_cycles,
        }[cycle_type]


@dataclass(frozen=True)
class VecDependency:
    """Producer readiness observed by a dependent pipeline."""

    ready_cycles: float
    repeat_cycles: float

    def __post_init__(self) -> None:
        if self.ready_cycles <= 0 or self.repeat_cycles <= 0:
            raise ValueError("vector dependency timing must be positive")


@dataclass(frozen=True)
class VecState:
    """State emitted by a vector instruction."""

    bytes_per_repeat: int
    block_bytes: int
    partial_block_cycles: int

    def __post_init__(self) -> None:
        if min(self.bytes_per_repeat, self.block_bytes, self.partial_block_cycles) <= 0:
            raise ValueError("vector state timing fields must be positive")


@dataclass(frozen=True)
class CceIntrinsic:
    """Timing for a CCE instruction or dependency state."""

    issue_cycles: float
    ready_cycles: float

    def __post_init__(self) -> None:
        if self.issue_cycles < 0 or self.ready_cycles < self.issue_cycles:
            raise ValueError("invalid CCE issue/ready timing")


@dataclass
class KernelLaunchOverheadConfig:
    """Kernel 启动开销配置（移植自 master C-4）。"""
    # Kernel 固定启动开销，单位 us
    fixed_us: float
    # 并行下发阶段的单 block 开销，单位 us
    per_block_us: float

    def __post_init__(self):
        self.fixed_us = float(self.fixed_us)
        self.per_block_us = float(self.per_block_us)


@dataclass(frozen=True)
class L2SDCMConfig:
    effective_capacity_kb: float
    associativity: int

    def __post_init__(self):
        if (isinstance(self.effective_capacity_kb, bool)
                or not math.isfinite(self.effective_capacity_kb)
                or self.effective_capacity_kb <= 0):
            raise ValueError("SDCM effective_capacity_kb must be positive and finite")
        if (type(self.associativity) is not int or self.associativity <= 0):
            raise ValueError("SDCM associativity must be a positive integer")

    def effective_capacity_bytes(self) -> float:
        return self.effective_capacity_kb * 1024


@dataclass
class ArcConfig:
    spec_name: str
    arch_family: ArchFamily | str
    clock_freq: float
    local_mem: dict[str, float]
    share_mem: dict[str, float]
    core_config: CoreConfig | dict[str, Any]
    cube_config: CubeConfig | dict[str, Any]
    vec_config: VecConfig | dict[str, Any]
    performance_models: dict[str, Any]
    vec_intrinsics: str | None = None
    aiv_clock_freq: float | None = None
    vec_no_bank_conflict_intrinsics: str | None = None
    # kernel 启动开销（移植自 master C-4）：fixed_us + per_block_us
    kernel_launch_overhead: "KernelLaunchOverheadConfig | dict | None" = None
    vec_dependencies: str | None = None
    vec_states: str | None = None
    cce_intrinsics: str | None = None
    l2_model_sdcm: L2SDCMConfig | dict | None = None

    def __post_init__(self) -> None:
        if isinstance(self.l2_model_sdcm, dict):
            self.l2_model_sdcm = L2SDCMConfig(**self.l2_model_sdcm)
        if self.l2_model_sdcm is not None and not isinstance(self.l2_model_sdcm, L2SDCMConfig):
            raise TypeError("l2_model_sdcm must be L2SDCMConfig or a mapping")
        self.arch_family = ArchFamily.from_value(self.arch_family)
        self.aiv_clock_freq = self.clock_freq if self.aiv_clock_freq is None else self.aiv_clock_freq
        self._base_clock_freq = self.clock_freq
        self._base_aiv_clock_freq = self.aiv_clock_freq
        self.local_mem = {MemLoc.from_str(key): value * 1024 for key, value in self.local_mem.items()}
        self.share_mem = {MemLoc.from_str(key): value * 1024 for key, value in self.share_mem.items()}
        if isinstance(self.kernel_launch_overhead, dict):
            self.kernel_launch_overhead = KernelLaunchOverheadConfig(**self.kernel_launch_overhead)
        self.core_config = self.core_config if isinstance(self.core_config, CoreConfig) else CoreConfig(**self.core_config)
        self.cube_config = self.cube_config if isinstance(self.cube_config, CubeConfig) else CubeConfig(**self.cube_config)
        self.vec_config = self.vec_config if isinstance(self.vec_config, VecConfig) else VecConfig(**self.vec_config)
        self._vec_intrinsics = self._load_vec_intrinsics(self.vec_intrinsics) if self.vec_intrinsics else {}
        self._vec_no_conflict = (
            self._load_vec_intrinsics(self.vec_no_bank_conflict_intrinsics, no_bank_conflict=True)
            if self.vec_no_bank_conflict_intrinsics else {}
        )
        self._vec_dependencies = (
            self._load_vec_dependencies(self.vec_dependencies) if self.vec_dependencies else {}
        )
        self._vec_states = self._load_vec_states(self.vec_states) if self.vec_states else {}
        self._cce_intrinsics = self._load_cce_intrinsics(self.cce_intrinsics) if self.cce_intrinsics else {}
        self.vec_intrinsics_dict = self._vec_intrinsics
        self.vec_no_bank_conflict_intrinsics_dict = self._vec_no_conflict
        self.vec_dependency_dict = self._vec_dependencies
        self.vec_state_dict = self._vec_states
        bandwidth = self.performance_models.get("bandwidth")
        if bandwidth and not isinstance(bandwidth, BandwidthConfig):
            self.performance_models = {**self.performance_models, "bandwidth": BandwidthConfig(bandwidth)}
        self.performance = ArchitecturePerformance(
            self.performance_models,
            self._vec_intrinsics,
            self._vec_no_conflict,
            self.clock_freq,
            self.aiv_clock_freq,
            vec_states=self._vec_states,
        )
        self._bw_coeff = 1.0

    @staticmethod
    def _load_vec_intrinsics(
        path: str, *, no_bank_conflict: bool = False,
    ) -> dict[tuple[VecOpType, DType], VecIntrinsic]:
        """Read the original calibration schema into explicit runtime timings.

        The historical interval column supplies state completion or the bank
        phase only. Ordinary partial-repeat timing is defined by the YAML fit.
        """
        result = {}
        with Path(path).open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                computing = int(row["computing_cycles"])
                state = row["intrinsic"] in ("SET_CMP_MASK", "VCMPV_GT", "VCMPVS_EQ")
                result[(VecOpType(row["intrinsic"]), DType.from_str(row["d_type"]))] = VecIntrinsic(
                    computing_cycles=computing,
                    head_cycles=int(row["head_cycles"]),
                    completion_cycles=computing + int(row["interval_cycles"]) if state else None,
                    bank_compute_offset=int(row["interval_cycles"]) - 3 if no_bank_conflict else None,
                )
        return result

    @staticmethod
    def _load_vec_dependencies(
        path: str,
    ) -> dict[tuple[VecOpType, DType, str], VecDependency]:
        result = {}
        with Path(path).open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                key = (
                    VecOpType(row["producer"]),
                    DType.from_str(row["d_type"]),
                    row["consumer"],
                )
                result[key] = VecDependency(
                    ready_cycles=float(row["ready_cycles"]),
                    repeat_cycles=float(row["repeat_cycles"]),
                )
        return result

    @staticmethod
    def _load_vec_states(path: str) -> dict[tuple[VecOpType, DType, str], VecState]:
        result = {}
        with Path(path).open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                key = (
                    VecOpType(row["producer"]),
                    DType.from_str(row["d_type"]),
                    row["state"],
                )
                result[key] = VecState(
                    bytes_per_repeat=int(row["bytes_per_repeat"]),
                    block_bytes=int(row["block_bytes"]),
                    partial_block_cycles=int(row["partial_block_cycles"]),
                )
        return result

    @staticmethod
    def _load_cce_intrinsics(path: str) -> dict[tuple[str, DType | None, str], CceIntrinsic]:
        result = {}
        with Path(path).open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                dtype = None if row["d_type"] == "*" else DType.from_str(row["d_type"])
                result[(row["instruction"], dtype, row.get("variant", ""))] = CceIntrinsic(
                    issue_cycles=float(row["issue_cycles"]),
                    ready_cycles=float(row["ready_cycles"]),
                )
        return result

    def cce_intrinsic(
        self,
        instruction: str,
        dtype: DType | None,
        variant: str = "",
    ) -> CceIntrinsic | None:
        return (
            self._cce_intrinsics.get((instruction, dtype, variant))
            or self._cce_intrinsics.get((instruction, None, variant))
            or self._cce_intrinsics.get((instruction, dtype, ""))
            or self._cce_intrinsics.get((instruction, None, ""))
        )

    def vec_dependency(
        self,
        producer: VecOpType,
        dtype: DType,
        consumer: str,
    ) -> VecDependency | None:
        return self._vec_dependencies.get(
            (producer, dtype, consumer)
        ) or self._vec_dependencies.get((producer, DType.FP32, consumer))

    def vec_state(
        self,
        producer: VecOpType,
        dtype: DType,
        state: str,
    ) -> VecState | None:
        return self._vec_states.get(
            (producer, dtype, state)
        ) or self._vec_states.get((producer, DType.FP32, state))

    @property
    def bw_coeff(self) -> float:
        return self._bw_coeff

    def set_bw_coeff(self, coeff: float) -> None:
        self._bw_coeff = float(coeff)
        self.performance.set_bandwidth_scale(coeff)

    def set_l2_hit_rate(self, hit_rate: float | None) -> None:
        """§84: set L2 hit rate for equivalent-bandwidth MTE2 (see ConfiguredBandwidthPredictor)."""
        self.performance.set_l2_hit_rate(hit_rate)

    def set_comp_coeff(self, coeff: float) -> None:
        scale = float(coeff) or 1.0
        if scale <= 0:
            raise ValueError("Compute scale must be positive")
        self.clock_freq = self._base_clock_freq * scale
        self.aiv_clock_freq = self._base_aiv_clock_freq * scale
        self.performance.set_compute_clocks(self.clock_freq, self.aiv_clock_freq)

    def lookup_cache_type(self, mem_loc: MemLoc) -> MemType:
        if mem_loc in self.local_mem:
            return MemType.LOCAL_MEM
        if mem_loc in self.share_mem or mem_loc == MemLoc.GM:
            return MemType.SHARE_MEM
        raise KeyError(f"No memory configuration for {mem_loc.value}")

    def lookup_cache_size(self, mem_loc: MemLoc) -> tuple[MemType, float]:
        if mem_loc in self.local_mem:
            return MemType.LOCAL_MEM, self.local_mem[mem_loc]
        if mem_loc in self.share_mem:
            return MemType.SHARE_MEM, self.share_mem[mem_loc]
        if mem_loc == MemLoc.GM:
            return MemType.SHARE_MEM, float("inf")
        raise KeyError(f"No memory configuration for {mem_loc.value}")

__all__ = [
    "ArcConfig",
    "CceIntrinsic",
    "CoreConfig",
    "CubeConfig",
    "VecConfig",
    "VecDependency",
    "VecState",
]
