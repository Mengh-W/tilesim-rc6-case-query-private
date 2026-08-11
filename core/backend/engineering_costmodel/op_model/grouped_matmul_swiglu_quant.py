# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.

"""Classic ENG model for the A2/A3 GroupedMatmulSwigluQuant A8W8 kernel.

The execution structure and constants in this file come from the arch22 CANN
implementation under ``ops-transformer/gmm/grouped_matmul_swiglu_quant``.  In
particular, the model does not use profiling data to select branches or to
define any workload formula.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.backend.engineering_costmodel.core.pipeline.util import calculate_tail_blocks_pipeline_time
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.backend.engineering_costmodel.core.vector_op import VectorBasicOp
from core.backend.engineering_costmodel.op_model.basic_operator import BasicOperatorModel
from core.common.entity import (
    CoreType,
    Cube,
    DType,
    MemLoc,
    ResultKey,
    TensorData,
    VecOpType,
)


# CANN: op_kernel/grouped_matmul_swiglu_quant_utils.h, lines 50-55.
SINGLE_CORE_M = 128
SINGLE_CORE_N = 256
BASIC_M = 128
BASIC_N = 256
BASIC_K = 128
SWIGLU_REDUCE_FACTOR = 2
DOUBLE_BUFFER = 2

# CANN: op_host/grouped_matmul_swiglu_quant_tiling.h/.cpp.
USER_WORKSPACE_LIMIT = 64 * 1024 * 1024
INT32_BYTES = 4
FP32_BYTES = 4
BLOCK_BYTES = 32
FP32_BLOCK_SIZE = 8
UB_ALIGNMENT_MARGIN = 64


@dataclass
class _PhaseTime:
    latency: float = 0.0
    cube: float = 0.0
    mte1: float = 0.0
    mte2_aic: float = 0.0
    fixpipe: float = 0.0
    vec: float = 0.0
    mte2_aiv: float = 0.0
    mte3: float = 0.0
    aic_mkn: float = 0.0
    aiv_cycles: float = 0.0


def _dtype(value) -> DType:
    if isinstance(value, DType):
        return value
    return DType.from_str(str(value).upper())


class GroupedMatmulSwigluQuant(BasicOperatorModel):
    """A8W8 model matching the Ascend 910B (A2/A3, arch22) kernel."""

    def __init__(
        self,
        input_precision: DType,
        output_precision: DType,
        group_list=None,
        input_dtypes=None,
        group_list_type: int = 0,
        **kwargs,
    ):
        super().__init__(
            "GroupedMatmulSwigluQuant", CoreType.MIX, input_precision, output_precision
        )
        self.group_list = list(group_list or [])
        self.group_list_type = 0 if group_list_type is None else int(group_list_type)
        self.input_dtypes = [_dtype(item) for item in (input_dtypes or [])]
        self._vector_ops = self._make_vector_ops()

    @staticmethod
    def _make_vector_ops() -> list[VectorBasicOp]:
        """Expand the vector body implemented by Dequant/SwiGLU/Quant.

        CANN calls the high-level ``SwiGLU<float, false>`` API.  The Classic ENG
        intrinsic table has no compound SwiGLU entry, so it is expanded into
        the same sigmoid-SiLU arithmetic used by the existing Swish model.
        """

        def op(op_type: VecOpType, precision: DType = DType.FP32):
            value = TensorData("value", precision, [1], MemLoc.UB)
            return VectorBasicOp(op_type, [value], [value])

        return [
            op(VecOpType.CONV_S322F32, DType.INT32),
            op(VecOpType.VMULS),                 # per-token dequant scale
            op(VecOpType.VMUL),                  # per-channel dequant scale
            op(VecOpType.VMULS),                 # -gate
            op(VecOpType.VEXP),
            op(VecOpType.VADDS),
            op(VecOpType.VDIV),                  # SiLU
            op(VecOpType.VMUL),                  # SiLU(gate) * up
            op(VecOpType.VABS),
            op(VecOpType.VREDUCEV2),
            op(VecOpType.VMULS),                 # per-token quant scale
            op(VecOpType.CONV_F322F16),
            op(VecOpType.CONV_F162S8R, DType.FP16),
        ]

    @staticmethod
    def _weight_dimensions(weight_shape: list[int]) -> tuple[int, int, int]:
        if len(weight_shape) == 5:
            experts, n1, k1, k0, n0 = weight_shape
            if k0 != 16 or n0 != 32:
                raise ValueError(
                    "GroupedMatmulSwigluQuant NZ weight must end with [16, 32]"
                )
            return experts, k1 * k0, n1 * n0
        if len(weight_shape) == 3:
            experts, k_size, n_size = weight_shape
            return experts, k_size, n_size
        raise ValueError(
            "GroupedMatmulSwigluQuant weight must be [E,K,N] or [E,N/32,K/16,16,32]"
        )

    def _group_sizes(self, physical_m: int, experts: int) -> list[int]:
        if not self.group_list:
            raise ValueError(
                "GroupedMatmulSwigluQuant requires runtime group_list values; "
                "x.shape[0] is only the allocated capacity"
            )
        if len(self.group_list) != experts:
            raise ValueError("group_list length must equal the expert count")
        if any(not isinstance(value, int) or value < 0 for value in self.group_list):
            raise ValueError("group_list values must be non-negative integers")

        if self.group_list_type == 0:
            if any(left > right for left, right in zip(self.group_list, self.group_list[1:])):
                raise ValueError("cumulative group_list must be non-decreasing")
            sizes = [self.group_list[0]] + [
                self.group_list[index] - self.group_list[index - 1]
                for index in range(1, len(self.group_list))
            ]
        elif self.group_list_type == 1:
            sizes = list(self.group_list)
        else:
            raise ValueError("group_list_type must be 0 (cumulative) or 1 (per expert)")

        if sum(sizes) <= 0 or sum(sizes) > physical_m:
            raise ValueError("effective grouped rows must be in (0, x.shape[0]]")
        return sizes

    def _validate(self, shapes: list) -> tuple[int, int, int, list[int]]:
        if len(shapes) != 5:
            raise ValueError("GroupedMatmulSwigluQuant expects five input shapes")
        if len(shapes[0]) != 2:
            raise ValueError("x must be [M,K]")
        physical_m, x_k = shapes[0]
        experts, weight_k, n_size = self._weight_dimensions(shapes[1])
        if x_k != weight_k:
            raise ValueError("x K must equal weight K")
        if n_size <= 0 or n_size % SWIGLU_REDUCE_FACTOR:
            raise ValueError("weight N must be positive and even")
        if shapes[2] != [experts, n_size]:
            raise ValueError("the A8W8 per-channel scale must be [E,N]")
        if shapes[3] != [physical_m] or shapes[4] != [experts]:
            raise ValueError("x_scale/group_list shapes must be [M]/[E]")

        if self.input_precision != DType.INT8 or self.output_precision != DType.INT8:
            raise ValueError("the current A2/A3 model supports A8W8 INT8 output only")
        if self.input_dtypes:
            if len(self.input_dtypes) < 2 or self.input_dtypes[:2] != [DType.INT8, DType.INT8]:
                raise ValueError("the current A2/A3 model supports INT8 x and INT8 weight only")

        return physical_m, x_k, n_size, self._group_sizes(physical_m, experts)

    @staticmethod
    def _max_process_rows(ub_size: int, n_size: int) -> int:
        # Exact CalMaxRowInUb expression from the A2/A3 host tiling source.
        fixed = (
            (n_size // SWIGLU_REDUCE_FACTOR) * FP32_BYTES
            + n_size * FP32_BYTES * DOUBLE_BUFFER
            + BLOCK_BYTES * 2
        )
        remain = ub_size - fixed
        per_row = n_size * FP32_BYTES + n_size // SWIGLU_REDUCE_FACTOR + FP32_BYTES
        rows = remain // (per_row * DOUBLE_BUFFER)
        aligned_rows = math.ceil(rows / FP32_BLOCK_SIZE) * FP32_BLOCK_SIZE
        occupied = DOUBLE_BUFFER * (
            rows * (INT32_BYTES * n_size + n_size // SWIGLU_REDUCE_FACTOR)
            + aligned_rows * FP32_BYTES
        )
        if occupied > remain:
            rows = (remain - UB_ALIGNMENT_MARGIN) // (per_row * DOUBLE_BUFFER)
        if rows <= 0:
            raise ValueError("N does not leave enough UB space for one vector row")
        return int(rows)

    @staticmethod
    def _m_limit(n_size: int) -> int:
        # TilingGMMSwigluQuant: ((64 MiB / 2) / sizeof(int32_t)) / N.
        return (USER_WORKSPACE_LIMIT // DOUBLE_BUFFER // INT32_BYTES) // n_size

    @staticmethod
    def _split_groups(group_sizes: list[int], m_limit: int) -> list[list[int]]:
        cumulative = []
        total = 0
        for size in group_sizes:
            total += size
            cumulative.append(total)

        chunks = []
        start = 0
        while start < total:
            end = min(start + m_limit, total)
            previous = 0
            chunk = []
            for boundary in cumulative:
                chunk.append(max(0, min(end, boundary) - max(start, previous)))
                previous = boundary
            chunks.append(chunk)
            start = end
        return chunks

    @staticmethod
    def _tile_inner_time(
        aicore: AICoreCostModel, k_size: int, n_size: int
    ) -> tuple[float, float]:
        # Matmul API uses baseM/baseN/baseK = 128/256/128.  A scheduled tail
        # still occupies one base-M tile; SetSingleShape only masks valid rows.
        cube = aicore.time_cube(Cube(BASIC_M, k_size, n_size, DType.INT8))
        l1_l0a_bw, _ = aicore.arc_config.lookup_bw(MemLoc.L1, MemLoc.L0A)
        l1_l0b_bw, _ = aicore.arc_config.lookup_bw(MemLoc.L1, MemLoc.L0B)
        mte1 = (
            BASIC_M * BASIC_K / l1_l0a_bw
            + BASIC_N * BASIC_K / l1_l0b_bw
            + 2e-3
        )
        return cube + mte1, mte1

    def _cube_phase(
        self,
        group_sizes: list[int],
        k_size: int,
        n_size: int,
        core_num: int,
        aicore: AICoreCostModel,
    ) -> _PhaseTime:
        per_core_latency = [0.0 for _ in range(core_num)]
        per_core_stats: list[_PhaseTime] = [_PhaseTime() for _ in range(core_num)]
        gm_l1_bw, _ = aicore.arc_config.lookup_bw(MemLoc.GM, MemLoc.L1, core_num)
        tile_index = 0

        for group_m in group_sizes:
            if group_m == 0:
                continue
            # Each expert reconfigures SetOrgShape/SetTensorA/SetTensorB before
            # IterateAll.  Keep its Matmul pipeline as a separate segment; a
            # tile from the next expert cannot be used as its pipeline tail.
            group_per_core: list[list[tuple[float, float, float]]] = [
                [] for _ in range(core_num)
            ]
            m_blocks = math.ceil(group_m / SINGLE_CORE_M)
            n_blocks = math.ceil(n_size / SINGLE_CORE_N)
            for m_index in range(m_blocks):
                valid_m = min(SINGLE_CORE_M, group_m - m_index * SINGLE_CORE_M)
                for n_index in range(n_blocks):
                    valid_n = min(SINGLE_CORE_N, n_size - n_index * SINGLE_CORE_N)
                    core = tile_index % core_num

                    # Both operands are GM inputs to the Matmul API.  The kernel
                    # explicitly disables weight caching for one-M-block groups;
                    # no profiling-derived L2 hit rate is assumed here.
                    mte2 = (
                        2 * 14e-3
                        + (valid_m * k_size + k_size * valid_n) / gm_l1_bw
                    )
                    inner, mte1 = self._tile_inner_time(aicore, k_size, valid_n)
                    fixpipe = aicore.time_fixpipe(
                        valid_m, valid_n, DType.INT32, core_num
                    )
                    group_per_core[core].append((mte2, inner, fixpipe))
                    stats = per_core_stats[core]
                    stats.cube += inner - mte1
                    stats.mte1 += mte1
                    stats.mte2_aic += mte2
                    stats.fixpipe += fixpipe
                    stats.aic_mkn += BASIC_M * k_size * valid_n
                    tile_index += 1

            for core, items in enumerate(group_per_core):
                if items:
                    per_core_latency[core] += calculate_tail_blocks_pipeline_time(items)

        critical_core = max(range(core_num), key=per_core_latency.__getitem__)
        result = per_core_stats[critical_core]
        result.latency = per_core_latency[critical_core]
        return result

    def _vector_batch(
        self,
        rows: int,
        n_size: int,
        core_num: int,
        aicore: AICoreCostModel,
    ) -> tuple[tuple[float, float, float], float]:
        full = rows * n_size
        half = full // SWIGLU_REDUCE_FACTOR
        counts = [
            full, full, full,
            half, half, half, half, half,
            half, half, half, half, half,
        ]
        vec_time, cycles = aicore.time_vec(
            self._vector_ops,
            {op.id: count for op, count in zip(self._vector_ops, counts)},
        )
        mte2 = aicore.time_mte2_aiv(
            [full * INT32_BYTES], 0, core_num, small_pack=False
        )
        mte3 = aicore.time_mte3(
            [half + rows * FP32_BYTES], 0, core_num, small_pack=False
        )
        return (mte2, vec_time, mte3), cycles

    def _vector_phase(
        self,
        total_m: int,
        n_size: int,
        max_process_rows: int,
        core_num: int,
        aicore: AICoreCostModel,
    ) -> tuple[_PhaseTime, float]:
        # UpdateVecConfig assigns the larger ceil(M / 40) interval to the first
        # vector cores.  That interval is the critical vector workload.
        rows_on_critical_core = math.ceil(total_m / core_num)
        batches = []
        total_cycles = 0.0
        left = rows_on_critical_core
        while left > 0:
            rows = min(max_process_rows, left)
            batch, cycles = self._vector_batch(rows, n_size, core_num, aicore)
            batches.append(batch)
            total_cycles += cycles
            left -= rows

        result = _PhaseTime()
        result.latency = calculate_tail_blocks_pipeline_time(batches)
        result.mte2_aiv = sum(batch[0] for batch in batches)
        result.vec = sum(batch[1] for batch in batches)
        result.mte3 = sum(batch[2] for batch in batches)
        result.aiv_cycles = total_cycles

        # PreLoadTokenAndChannel copies one FP32 [N] scale before SyncAll.
        preload = aicore.time_mte2_aiv(
            [n_size * FP32_BYTES], 0, core_num, small_pack=False
        )
        return result, preload

    def get_tiling_strategy(self, input_shapes):
        _, k_size, n_size, _ = self._validate(input_shapes)
        return [
            TilingParam(
                BASIC_M, BASIC_N, BASIC_K,
                SINGLE_CORE_M, SINGLE_CORE_N, k_size, k_size,
                1, 1,
            ),
            TilingParam(0, 0, 0, 1, n_size, 0, 0, 1, 1),
        ]

    def time_predict(
        self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        physical_m, k_size, n_size, group_sizes = self._validate(shapes)
        aic_num = tiling_param[0].core_num
        aiv_num = tiling_param[1].core_num
        max_rows = self._max_process_rows(aicore.arc_config.local_mem[MemLoc.UB], n_size)
        m_limit = self._m_limit(n_size)
        split_workspace = physical_m > m_limit * DOUBLE_BUFFER
        chunks = self._split_groups(group_sizes, m_limit) if split_workspace else [group_sizes]

        cube_phases = [
            self._cube_phase(chunk, k_size, n_size, aic_num, aicore)
            for chunk in chunks
        ]
        vector_data = [
            self._vector_phase(sum(chunk), n_size, max_rows, aiv_num, aicore)
            for chunk in chunks
        ]
        vector_phases = [item[0] for item in vector_data]
        preloads = [item[1] for item in vector_data]

        # Common kernel: cube/preload meet at SyncAll, then the vector body.
        # Split-workspace kernel: the two workspaces form a producer-consumer
        # pipeline (Cube chunk i overlaps Vector chunk i-1).
        producers = [
            max(cube.latency, preload)
            for cube, preload in zip(cube_phases, preloads)
        ]
        latency = producers[0]
        for index in range(1, len(producers)):
            latency += max(producers[index], vector_phases[index - 1].latency)
        latency += vector_phases[-1].latency

        return {
            ResultKey.CORE_TIME: latency,
            ResultKey.AIC_TIME: sum(item.latency for item in cube_phases),
            ResultKey.AIV_TIME: sum(
                phase.latency + preload
                for phase, preload in zip(vector_phases, preloads)
            ),
            ResultKey.CUBE_TIME: sum(item.cube for item in cube_phases),
            ResultKey.MTE1_TIME: sum(item.mte1 for item in cube_phases),
            ResultKey.MTE2_TIME_AIC: sum(item.mte2_aic for item in cube_phases),
            ResultKey.FIXPIPE_TIME: sum(item.fixpipe for item in cube_phases),
            ResultKey.VEC_TIME: sum(item.vec for item in vector_phases),
            ResultKey.MTE2_TIME_AIV: sum(item.mte2_aiv for item in vector_phases) + sum(preloads),
            ResultKey.MTE3_TIME: sum(item.mte3 for item in vector_phases),
            ResultKey.L2_MISS_RATE: 1.0,
            ResultKey.AIC_TOTAL_MKN: sum(item.aic_mkn for item in cube_phases),
            ResultKey.AIV_TOTAL_CYCLES: sum(item.aiv_cycles for item in vector_phases),
            ResultKey.L1_CACHE: (BASIC_M * k_size + BASIC_N * k_size) / 1024,
            ResultKey.L0A_CACHE: BASIC_M * BASIC_K / 1024,
            ResultKey.L0B_CACHE: BASIC_N * BASIC_K / 1024,
            ResultKey.L0C_CACHE: BASIC_M * BASIC_N * INT32_BYTES / 1024,
            ResultKey.L2_CACHE: 0,
            ResultKey.UB_CACHE: aicore.arc_config.local_mem[MemLoc.UB] / 1024,
        }
