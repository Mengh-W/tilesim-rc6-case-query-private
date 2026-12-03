"""Cube pipeline performance model independent from TileOp implementations."""

import math
from dataclasses import dataclass
from typing import Any

from core.arch.performance.registry import PERFORMANCE_FUNCTIONS
from core.common.entity import DType
from core.common.log_format import logging
from core.common.vinst import VInst

logger = logging.getLogger(__name__)

# Warn once per process: GA tiling / roofline may query INT32 cube many times.
_INT32_NORMALIZED_WARNED = False


@dataclass(frozen=True)
class CubeRequest:
    m: int
    k: int
    n: int
    dtype: DType
    instruction: VInst = VInst.MAD

    def __post_init__(self) -> None:
        if self.m <= 0 or self.k <= 0 or self.n <= 0:
            raise ValueError("Cube M, K, and N must be positive")
        if self.instruction not in (VInst.MAD, VInst.MAD_MX):
            raise ValueError(f"Unsupported Cube instruction {self.instruction!r}")


@dataclass(frozen=True)
class CubePrediction:
    cycles: float
    latency: float
    work_units: int


@PERFORMANCE_FUNCTIONS.register("periodic_tail_pipeline_v1")
def _periodic_tail_pipeline(request: dict[str, Any], params: dict[str, Any]) -> float:
    """cube（mmad）分段流水模型：cycles = period × B + G(R)。

    模型含义（参数全部来自实测标定，写在 cube_<chip>.yaml 中）：
      - Q（work_units）：本次 mmad 折算成最小分形（fractal）后的总工作量，
        由 ConfiguredCubePredictor 按 dtype 的 fractal 形状计算。
      - period：L0C 累加器的一个"超周期"。工作量每凑满 period 个分形，
        流水线就完整地走一轮，周期数是 period 的整数倍。
      - B = Q // period：完整超周期的个数（流水主体部分）。
      - R = Q % period：零头工作量，不足以凑满一个超周期。
      - G(R)（tail_cycles 查表）：处理零头 R 的流水排空（drain）代价，
        按 R 所在区间查表得到，单位 cycles。
        R == 0 时没有零头，G = 0。

    边界修正（boundary_rules，可选）：少数特殊 m/k/n 组合的实测行为偏离
    上述主公式（例如 K 方向串行累加、满 tile 进位），每条规则声明命中条件
    与替代 cycles；命中即直接返回，未命中任何规则则返回主公式结果。
    规则字段含义见 _boundary_rule_matches。
    """
    q = int(request["work_units"])
    period = int(params["period"])
    full_periods, remainder = divmod(q, period)

    # ---- 主体：完整超周期 + 零头查表 --------------------------------------
    if remainder == 0:
        tail = 0.0
    else:
        tail = _lookup_tail_cycles(remainder, params["tail_cycles"])
    cycles = full_periods * period + tail

    # ---- 边界修正：全部来自配置，代码里不藏标定值 --------------------------
    for rule in params.get("boundary_rules", []):
        if _boundary_rule_matches(rule, request, q):
            return float(rule["cycles"])
    return cycles


def _lookup_tail_cycles(remainder: int, tail_table: list) -> float:
    """在 tail_cycles 表中查找零头工作量 remainder 对应的排空周期数。

    表项形如 {min_work, max_work, cycles}，含义是
    "当 R 落在 [min_work, max_work] 区间时，G(R) = cycles"。
    """
    for item in tail_table:
        if int(item["min_work"]) <= remainder <= int(item["max_work"]):
            return float(item["cycles"])
    raise ValueError(f"Cube tail table does not cover work remainder {remainder}")


def _boundary_rule_matches(rule: dict[str, Any], request: dict[str, Any], q: int) -> bool:
    """判断一条边界修正规则是否命中当前请求。

    规则里出现的字段就是命中条件（全部满足才命中），支持：
      work / min_work / max_work : 总工作量 Q 的 =、<=、>= 约束
      m_fractals / n_fractals    : M、N 方向分形数的相等约束
      k_fractals_gt              : K 方向分形数的严格大于约束
      dims                       : 三个方向分形数的无序组合（如 [4, 8, 8]）
    cycles 字段是命中后的替代结果，不参与匹配。
    """
    if "work" in rule and q != int(rule["work"]):
        return False
    if "min_work" in rule and q < int(rule["min_work"]):
        return False
    if "max_work" in rule and q > int(rule["max_work"]):
        return False
    if "m_fractals" in rule and int(request["m_fractals"]) != int(rule["m_fractals"]):
        return False
    if "n_fractals" in rule and int(request["n_fractals"]) != int(rule["n_fractals"]):
        return False
    if "k_fractals_gt" in rule and int(request["k_fractals"]) <= int(rule["k_fractals_gt"]):
        return False
    if "dims" in rule:
        dims = sorted((int(request["m_fractals"]), int(request["n_fractals"]), int(request["k_fractals"])))
        if dims != [int(x) for x in rule["dims"]]:
            return False
    return True


@PERFORMANCE_FUNCTIONS.register("fractal_repeat_v1")
def _fractal_repeat(request: dict[str, Any], params: dict[str, Any]) -> float:
    del params
    return float(request["work_units"]) * float(request["cycles_per_work"])


@PERFORMANCE_FUNCTIONS.register("a5_mmad_v2")
def _a5_mmad_v2(request: dict[str, Any], params: dict[str, Any]) -> float:
    """MAD completion cycles fitted on the 9579, 9599 and 9582 CAModels.

    M/N storage fractals and the original K are independent timing inputs.
    Full-precision FP32 uses one K element per work unit, including K tails.
    MMAD_MX aligns logical K to 64 and prices native 8-bit or packed 4-bit inputs.
    The calibrated mode initializes L0C and disables GEMV and bias.
    """
    m_tiles = int(request["m_fractals"])
    n_tiles = int(request["n_fractals"])
    timing_k = int(request["timing_k"])
    k_elements_per_work = int(params["k_elements_per_work"])
    k_work = (timing_k + k_elements_per_work - 1) // k_elements_per_work
    work = min(m_tiles, n_tiles) * max(
        m_tiles, n_tiles, int(params["min_long_side_fractals"])
    ) * k_work
    return float(params["startup_cycles"]) + float(params.get("work_scale", 1)) * work


class ConfiguredCubePredictor:
    def __init__(self, config: dict[str, Any], clock_mhz: float):
        self._config = config
        self._clock_mhz = clock_mhz

    def set_clock_mhz(self, clock_mhz: float) -> None:
        if clock_mhz <= 0:
            raise ValueError("Cube clock must be positive")
        self._clock_mhz = float(clock_mhz)

    def predict(self, request: CubeRequest) -> CubePrediction:
        instruction_profiles = self._config.get("instructions", {VInst.MAD.name: {}})
        try:
            instruction_config = instruction_profiles[request.instruction.name]
        except KeyError as exc:
            raise ValueError(f"Cube profile does not support {request.instruction.name}") from exc
        dtype = request.dtype
        if dtype is DType.INT32:
            # Ascend AIC has no INT32-input cube compute mode: quantized GEMMs
            # are INT8-in / INT32-accumulate, and goldens that upcast inputs to
            # INT32 ("int32 matmul to avoid int8 overflow") are numerical
            # simulation artifacts, not hardware semantics. Normalize to the
            # INT8 configuration for compute rate; note data-movement bytes are
            # still accounted by callers at the original dtype width.
            global _INT32_NORMALIZED_WARNED
            if not _INT32_NORMALIZED_WARNED:
                _INT32_NORMALIZED_WARNED = True
                logger.warning(
                    "Cube has no INT32 compute mode; normalizing INT32 cube request "
                    "to the INT8 configuration (Ascend AIC is INT8-in/INT32-accum). "
                    "Callers still account data-movement at INT32 width."
                )
            dtype = DType.INT8
        supported_dtypes = instruction_config.get("dtypes")
        if supported_dtypes is not None and dtype.desc not in supported_dtypes:
            raise ValueError(
                f"Cube profile does not support {request.instruction.name} with {dtype.desc}"
            )
        try:
            dtype_config = self._config["dtypes"][dtype.desc]
        except KeyError as exc:
            raise KeyError(f"No Cube performance configuration for dtype {dtype.desc}") from exc
        params = dict(self._config)
        params.pop("dtypes", None)
        params.pop("instructions", None)
        params.update(dtype_config)
        params.update({key: value for key, value in instruction_config.items() if key != "dtypes"})
        # K alignment is an instruction property; storage and timing share it.
        # Legacy MAD profiles consume logical K directly (alignment of one element).
        k_alignment = int(params.get("k_alignment", 1))
        aligned_k = ((request.k + k_alignment - 1) // k_alignment) * k_alignment
        fractal_m, fractal_k, fractal_n = (int(value) for value in dtype_config["fractal"])
        m_fractals = math.ceil(request.m / fractal_m)
        k_fractals = math.ceil(aligned_k / fractal_k)
        n_fractals = math.ceil(request.n / fractal_n)
        physical_work = m_fractals * k_fractals * n_fractals
        work_units = physical_work * int(dtype_config.get("work_per_fractal", 1))
        cycles = PERFORMANCE_FUNCTIONS.evaluate(
            self._config["model"],
            {
                "timing_k": aligned_k,
                "work_units": work_units,
                "m_fractals": m_fractals,
                "k_fractals": k_fractals,
                "n_fractals": n_fractals,
                "cycles_per_work": float(dtype_config.get("cycles_per_work", 1.0)),
            },
            params,
        )
        return CubePrediction(cycles=cycles, latency=cycles / self._clock_mhz, work_units=work_units)
