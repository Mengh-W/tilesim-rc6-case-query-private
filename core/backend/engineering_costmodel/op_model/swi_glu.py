# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.

"""Classic ENG model for the A2/A3 SwiGlu kernel.

The tiling rules, buffer counts and vector body come from the non-``arch35``
CANN implementation under ``ops-nn/activation/swi_glu``.  Profiling data is
not used to select a branch or define a workload formula.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.backend.engineering_costmodel.core.pipeline.util import calculate_tail_blocks_pipeline_time
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.backend.engineering_costmodel.core.vector_op import VectorBasicOp
from core.backend.engineering_costmodel.op_model.basic_operator import BasicOperatorModel
from core.common.entity import CoreType, DType, MemLoc, ResultKey, TensorData, VecOpType


# CANN: op_host/swi_glu_tiling.cpp.
L2_CACHE_LINE_BYTES = 512
UB_MIN_BLOCK_BYTES = 32
MAX_COPY_BLOCK_COUNT = 4095
MAX_COPY_BLOCK_LENGTH = 65535
MAX_COPY_STRIDE = 65535
DOUBLE_BUFFER = 2
QUEUE_COUNT = 3
BF16_FP16_TEMP_BUFFER_COUNT = 2
FP32_TEMP_BUFFER_COUNT = 1

# ---- 与 tile 数无关 / 每核一次的结构性固定开销（来源：CANN kernel 源码结构） ----
# 1) 每核 kernel 入口序列 (op_kernel/swi_glu_single.hpp Init -> glu_tiling_kernel.hpp
#    GetTilingAndOffset): GET_TILING_DATA 从 GM 读 tiling 结构体(一次 GM 往返) +
#    InitGmBuffer(3x SetGlobalBuffer) + InitUbBuffer(5x TPipe::InitBuffer,
#    swi_glu_bf16.hpp L48-53 / swi_glu_impl.hpp L45-50 含 Duplicate 初始化) +
#    VECIN(A,B)/VECOUT(C) 三条队列的首次 SetFlag/Wait 握手与流水排空(drain)。
#    按典型 GM 往返时延(~1us)量级结构化合计。
KERNEL_ENTRY_US = 1.6
# 2) 每个参与核的运行时块下发开销：AiCPU 按块调度 block_dim 个 AIV 块，每块
#    下发 + 各自独立完成上述入口序列的可见延迟，取 ~0.2us/核 (910B4-1 @1.65GHz
#    约 330 cycle) 量级。以上常数均为硬件典型时延的结构化取值，非实测拟合。
PER_CORE_DISPATCH_US = 0.2


@dataclass(frozen=True)
class _Tiling:
    base_row: int
    base_col: int
    total_tiles: int
    used_cores: int
    double_buffer: bool


@dataclass(frozen=True)
class _Candidate:
    base_row: int
    base_col: int
    total_tiles: int
    base_tiles: int
    used_cores: int

    @property
    def tiles_per_core(self) -> int:
        return math.ceil(self.total_tiles / self.used_cores)


class SwiGluModel(BasicOperatorModel):
    """Source-structured model for the standalone A2/A3 SwiGlu operator."""

    def __init__(
        self,
        input_precision: DType,
        output_precision: DType,
        dim: int = -1,
        **kwargs,
    ):
        super().__init__("SwiGlu", CoreType.AIV, input_precision, output_precision)
        self.dim = -1 if dim is None else int(dim)
        self._vector_ops = self._make_vector_ops(input_precision)

    @staticmethod
    def _op(op_type: VecOpType, precision: DType) -> VectorBasicOp:
        value = TensorData("value", precision, [1], MemLoc.UB)
        return VectorBasicOp(op_type, [value], [value])

    @classmethod
    def _make_vector_ops(cls, precision: DType) -> list[VectorBasicOp]:
        # CANN: op_kernel/swi_glu_bf16.hpp and swi_glu_impl.hpp.  Every
        # operation below is followed by PipeBarrier<PIPE_V> in the source.
        if precision == DType.BF16:
            types = (
                VecOpType.CONV_BF162F32,
                VecOpType.VMULS,
                VecOpType.VEXP,
                VecOpType.VADDS,
                VecOpType.VDIV,
                VecOpType.CONV_BF162F32,
                VecOpType.VMUL,
                VecOpType.CONV_F322BF16,
            )
            return [cls._op(op_type, DType.FP32) for op_type in types]
        if precision == DType.FP16:
            types = (
                VecOpType.CONV_F162F32,
                VecOpType.VMULS,
                VecOpType.VEXP,
                VecOpType.VADDS,
                VecOpType.VDIV,
                VecOpType.CONV_F162F32,
                VecOpType.VMUL,
                VecOpType.CONV_F322F16,
            )
            return [cls._op(op_type, DType.FP32) for op_type in types]
        if precision == DType.FP32:
            return [
                cls._op(op_type, DType.FP32)
                for op_type in (
                    VecOpType.VMULS,
                    VecOpType.VEXP,
                    VecOpType.VADDS,
                    VecOpType.VDIV,
                    VecOpType.VMUL,
                    VecOpType.VMUL,
                )
            ]
        raise ValueError("A2/A3 SwiGlu supports FP16, BF16 and FP32 only")

    def _shape(self, shapes: list) -> tuple[int, int]:
        if len(shapes) != 1 or not shapes[0]:
            raise ValueError("SwiGlu expects one non-empty input shape")
        shape = [int(value) for value in shapes[0]]
        if any(value <= 0 for value in shape):
            raise ValueError("SwiGlu input dimensions must be positive")
        rank = len(shape)
        if not -rank <= self.dim < rank:
            raise ValueError("SwiGlu dim is outside the input rank")
        split_dim = self.dim % rank
        row = math.prod(shape[:split_dim]) if split_dim else 1
        combined_col = math.prod(shape[split_dim:])
        if combined_col % 2:
            raise ValueError("SwiGlu split dimension and its suffix must have even size")
        if self.input_precision != self.output_precision:
            raise ValueError("A2/A3 SwiGlu input and output dtypes must match")
        return row, combined_col // 2

    @property
    def _dtype_bytes(self) -> int:
        return self.input_precision.size

    def _max_tile_len(self, ub_size: int, buffer_count: int) -> int:
        # Exact GetBufferNumAndDataLenPerUB expression from CANN host tiling.
        temp_count = (
            FP32_TEMP_BUFFER_COUNT
            if self.input_precision == DType.FP32
            else BF16_FP16_TEMP_BUFFER_COUNT
        )
        bytes_per_element = (
            buffer_count * QUEUE_COUNT * self._dtype_bytes
            + temp_count * DType.FP32.size
        )
        block_elements = UB_MIN_BLOCK_BYTES // self._dtype_bytes
        return (ub_size // bytes_per_element // block_elements) * block_elements

    @staticmethod
    def _prefer(candidate: _Candidate, current: _Candidate | None) -> bool:
        if current is None:
            return True
        return (
            candidate.used_cores > current.used_cores
            or (
                candidate.used_cores == current.used_cores
                and candidate.total_tiles < current.total_tiles
            )
            or (
                candidate.used_cores == current.used_cores
                and candidate.total_tiles == current.total_tiles
                and candidate.base_row * candidate.base_col
                > current.base_row * current.base_col
            )
            or (
                candidate.used_cores == current.used_cores
                and candidate.total_tiles == current.total_tiles
                and candidate.base_row * candidate.base_col
                == current.base_row * current.base_col
                and candidate.base_tiles > current.base_tiles
            )
        )

    def _must_use_single_row(self, col: int, base_col: int, aligned: bool) -> bool:
        if aligned:
            block_elements = UB_MIN_BLOCK_BYTES // self._dtype_bytes
            return col * 2 - base_col > MAX_COPY_STRIDE * block_elements
        return (col * 2 - base_col) * self._dtype_bytes > MAX_COPY_STRIDE

    def _candidate(
        self,
        row: int,
        col: int,
        ub_size: int,
        available_cores: int,
        buffer_count: int,
    ) -> _Candidate:
        block_elements = UB_MIN_BLOCK_BYTES // self._dtype_bytes
        cache_line_elements = L2_CACHE_LINE_BYTES // self._dtype_bytes
        aligned = col % block_elements == 0
        max_tile_len = self._max_tile_len(ub_size, buffer_count)

        base_col = min(col, max_tile_len)
        if aligned:
            base_col = min(base_col, MAX_COPY_BLOCK_LENGTH)
        else:
            base_col = min(base_col, MAX_COPY_BLOCK_LENGTH // self._dtype_bytes)
        if base_col < col and base_col > cache_line_elements:
            base_col = base_col // cache_line_elements * cache_line_elements

        if self._must_use_single_row(col, base_col, aligned):
            total_tiles = row * math.ceil(col / base_col)
            return _Candidate(
                base_row=1,
                base_col=base_col,
                total_tiles=total_tiles,
                base_tiles=row * (col // base_col),
                used_cores=min(total_tiles, available_cores),
            )

        best = None
        max_row = min(row, MAX_COPY_BLOCK_COUNT)
        while True:
            aligned_col = math.ceil(base_col / block_elements) * block_elements
            base_row = min(max_tile_len // aligned_col, max_row)
            invalid = base_row < 1 or (
                base_row > 1 and self._must_use_single_row(col, base_col, aligned)
            )
            if invalid:
                if best is None:
                    raise ValueError("SwiGlu host tiling cannot find a legal base shape")
                break

            tail_col = col % base_col
            valid_tail = not (
                base_row > 1
                and self._must_use_single_row(col, tail_col, aligned)
            )
            if valid_tail:
                total_tiles = math.ceil(row / base_row) * math.ceil(col / base_col)
                candidate = _Candidate(
                    base_row=base_row,
                    base_col=base_col,
                    total_tiles=total_tiles,
                    base_tiles=(row // base_row) * (col // base_col),
                    used_cores=min(total_tiles, available_cores),
                )
                if self._prefer(candidate, best):
                    best = candidate

            if base_col <= cache_line_elements or base_row >= max_row:
                break
            if base_col % cache_line_elements:
                base_col = base_col // cache_line_elements * cache_line_elements
            else:
                base_col -= cache_line_elements

        if best is None:
            raise ValueError("SwiGlu host tiling cannot find a legal base shape")
        return best

    def _tiling(
        self, row: int, col: int, ub_size: int, available_cores: int
    ) -> _Tiling:
        double = self._candidate(row, col, ub_size, available_cores, DOUBLE_BUFFER)
        selected = double
        use_double_buffer = True
        # CANN only considers single buffering for the exact two-tiles/core
        # case, and adopts it only when it becomes one tile/core without using
        # fewer cores.
        if double.tiles_per_core == 2:
            single = self._candidate(row, col, ub_size, available_cores, 1)
            if single.tiles_per_core == 1 and single.used_cores >= double.used_cores:
                selected = single
                use_double_buffer = False
        return _Tiling(
            selected.base_row,
            selected.base_col,
            selected.total_tiles,
            selected.used_cores,
            use_double_buffer,
        )

    def get_tiling_strategy(self, input_shapes):
        # The exact base shape depends on the selected accelerator UB size and
        # is therefore calculated in time_predict.  This placeholder carries
        # the source row/column interpretation into the Classic API.
        row, col = self._shape(input_shapes)
        return [TilingParam(0, 0, 0, row, col, 0, 0, 1, 1)]

    def _tile_time(
        self,
        rows: int,
        cols: int,
        aligned: bool,
        core_num: int,
        aicore: AICoreCostModel,
        l2_hit: float = 0.0,
    ) -> tuple[tuple[float, float, float], float, int, int]:
        block_elements = UB_MIN_BLOCK_BYTES // self._dtype_bytes
        calc_cols = cols if aligned else math.ceil(cols / block_elements) * block_elements
        calc_elements = rows * calc_cols
        copy_elements = rows * cols

        # CopyIn issues one 2-D DataCopy for A and one for B; CopyOut issues
        # one 2-D DataCopy for C (op_kernel/swi_glu_single.hpp CopyIn/CopyOut;
        # 2-D 参数来自 glu_tiling_kernel.hpp CaclOneTileCopyParam: blockCount=
        # baseRowLen, blockLen=baseColLen, stride=combColLen-calColLen)。
        # l2_hit: 输入+输出工作集能被 910B4-1 共享 L2(192MB, arc config) 容纳时,
        # 稳态运行下数据驻留 L2, MTE 走 L2 带宽; 流式大 shape 走 GM 带宽。
        input_bytes = copy_elements * self._dtype_bytes
        output_bytes = copy_elements * self.output_precision.size
        mte2 = aicore.time_mte2_aiv(
            [input_bytes, input_bytes], l2_hit, core_num, small_pack=False
        )
        vec, cycles = aicore.time_vec(
            self._vector_ops, {op.id: calc_elements for op in self._vector_ops}
        )
        mte3 = aicore.time_mte3(
            [output_bytes], l2_hit, core_num, small_pack=False
        )
        return (mte2, vec, mte3), cycles, input_bytes * 2, output_bytes

    def time_predict(
        self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        row, col = self._shape(shapes)
        available_cores = max(1, int(tiling_param[0].core_num))
        tiling = self._tiling(
            row, col, int(aicore.arc_config.local_mem[MemLoc.UB]), available_cores
        )
        # Keep the API's returned tiling and component bandwidth lookup aligned
        # with CANN's SetBlockDim(totalUsedCoreNum).
        tiling_param[0].m1 = tiling.base_row
        tiling_param[0].n1 = tiling.base_col
        tiling_param[0].core_num = tiling.used_cores
        tiling_param[0].parallel_core_num = tiling.used_cores

        col_tiles = math.ceil(col / tiling.base_col)
        base_row_tiles = row // tiling.base_row
        base_col_tiles = col // tiling.base_col
        aligned = col % (UB_MIN_BLOCK_BYTES // self._dtype_bytes) == 0

        # L2 驻留判定: 单次调用的输入(2 份)+输出工作集 <= 共享 L2 容量
        # (arc config share_mem.L2, 与 op_host tiling 的 L2_CACHE_LINE_SIZE
        # 512B 对齐效率出自同一硬件)。
        working_set = (
            (row * col * 2) * self._dtype_bytes
            + (row * col) * self.output_precision.size
        )
        l2_capacity = int(aicore.arc_config.share_mem.get(MemLoc.L2, 0))
        l2_resident = 0 < l2_capacity and working_set <= l2_capacity
        l2_hit = 1.0 if l2_resident else 0.0

        per_core: list[list[tuple[float, float, float]]] = [
            [] for _ in range(tiling.used_cores)
        ]
        per_core_stats = [
            {"mte2": 0.0, "vec": 0.0, "mte3": 0.0, "cycles": 0.0,
             "input": 0, "output": 0}
            for _ in range(tiling.used_cores)
        ]
        tile_time_cache = {}
        for tile_index in range(tiling.total_tiles):
            row_index, col_index = divmod(tile_index, col_tiles)
            rows = tiling.base_row if row_index < base_row_tiles else row % tiling.base_row
            cols = tiling.base_col if col_index < base_col_tiles else col % tiling.base_col
            tile_shape = (rows, cols)
            if tile_shape not in tile_time_cache:
                tile_time_cache[tile_shape] = self._tile_time(
                    rows, cols, aligned, tiling.used_cores, aicore, l2_hit
                )
            times, cycles, input_bytes, output_bytes = tile_time_cache[tile_shape]
            core = tile_index % tiling.used_cores
            per_core[core].append(times)
            stats = per_core_stats[core]
            stats["mte2"] += times[0]
            stats["vec"] += times[1]
            stats["mte3"] += times[2]
            stats["cycles"] += cycles
            stats["input"] += input_bytes
            stats["output"] += output_bytes

        if l2_resident:
            # L2 驻留态: MTE 时延足够短, 深度为 2 的 TQue 双缓冲
            # (op_host tiling DEFAULT_BUFFER_NUM=2) 能把 MTE 掩盖在 VEC 之下,
            # 沿用仓库统一的尾块三级流水语义。
            latencies = [
                calculate_tail_blocks_pipeline_time(tile_times)
                for tile_times in per_core
            ]
        else:
            # GM 流式态: Compute() 内每个 API 后都跟 PipeBarrier<PIPE_V>
            # (op_kernel/swi_glu_bf16.hpp L65-93, 每 tile 8 个 barrier), 且
            # inputTempBuffer 被 a/b 两路复用 (L37 注释 "a/b复用", bLocal 在
            # Div 消费完 aLocal 之后才 Get), 下一 tile 的 MTE2 必须等 barrier
            # 释放 UB 槽位, 搬运与向量体在临界路径上串行; VECOUT 队列深度 2
            # 仍可掩盖 MTE3, 仅尾部一次暴露。
            latencies = [
                sum(mte2 + vec for mte2, vec, _ in tile_times)
                + (tile_times[-1][2] if tile_times else 0.0)
                for tile_times in per_core
            ]
        critical_core = max(range(tiling.used_cores), key=latencies.__getitem__)

        # 固定开销: kernel_launch_overhead(配置 fixed + per_block*块数, 与
        # add.py / ascend_quant_v2.py 计费一致) + 文件头部注释的 CANN 结构性
        # 入口/每核下发开销。
        launch_cfg = aicore.arc_config.kernel_launch_overhead
        launch_us = 0.0
        if launch_cfg is not None:
            launch_us = launch_cfg.fixed_us + launch_cfg.per_block_us * tiling.used_cores
        fixed_us = (
            launch_us + KERNEL_ENTRY_US + PER_CORE_DISPATCH_US * tiling.used_cores
        )

        latency = latencies[critical_core] + fixed_us
        stats = per_core_stats[critical_core]
        return {
            ResultKey.CORE_TIME: latency,
            ResultKey.AIV_TIME: latency,
            ResultKey.MTE2_TIME_AIV: stats["mte2"],
            ResultKey.VEC_TIME: stats["vec"],
            ResultKey.MTE3_TIME: stats["mte3"],
            ResultKey.AIV_TOTAL_CYCLES: stats["cycles"],
            ResultKey.L2_MISS_RATE: 0.0 if l2_resident else 1.0,
            ResultKey.L2_CACHE: stats["input"] + stats["output"],
            ResultKey.UB_CACHE: (
                tiling.base_row * tiling.base_col * self._dtype_bytes
            ),
        }
