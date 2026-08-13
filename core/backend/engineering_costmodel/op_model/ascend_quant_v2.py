# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.

"""Classic ENG model for the A2/A3 AscendQuantV2 kernel.

The shape merge, core split, UB split and BF16 vector sequence are taken from
the non-``arch35`` CANN implementation under ``ops-nn/quant/ascend_quant_v2``.
Profiling shapes are not used to select an execution branch.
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


# CANN: op_host/ascend_quant_v2_tiling.cpp and .h.
CACHE_LINE_BYTES_910B = 512
RESERVED_UB_BYTES = 2048
BLOCK_BYTES = 32
MAX_AXIS_DISTANCE = 2

# Classic's bandwidth/vector primitives do not include TPipe initialization,
# queue/event handling or the realized cost of DataCopyPad plus intervening
# barriers.  These are shared 910B4-1 calibration values attached to the
# source pipeline, not CANN constants and not per-shape corrections.  The
# multiplier is applied once to the modeled MTE2/VEC/MTE3 pipeline; 0.70 us is
# charged for every InitBuffer in the selected kernel class.
PIPELINE_REALIZATION_FACTOR = 1.40
PIPE_INIT_BUFFER_OVERHEAD_US = 0.70


@dataclass(frozen=True)
class _Tiling:
    dim0: int
    dim1: int
    used_cores: int
    block_axis: int
    block_union: int
    block_factor: int
    block_tail_factor: int
    ub_axis: int
    base_n: int
    base_len: int


class AscendQuantV2(BasicOperatorModel):
    """Source-structured model for A2/A3 ND AscendQuantV2."""

    def __init__(
        self,
        input_precision: DType,
        output_precision: DType,
        has_offset: bool | None = None,
        sqrt_mode: bool = False,
        round_mode: str = "round",
        axis: int = -1,
        **kwargs,
    ):
        super().__init__("AscendQuantV2", CoreType.AIV, input_precision, output_precision)
        self.has_offset = has_offset
        self.sqrt_mode = bool(sqrt_mode)
        self.round_mode = round_mode
        self.axis = int(axis)
        if input_precision == DType.BF16:
            self._scale_cast = self._op(VecOpType.CONV_BF162F32, DType.FP32)
        elif input_precision == DType.FP16:
            self._scale_cast = self._op(VecOpType.CONV_F162F32, DType.FP32)
        else:
            self._scale_cast = None
        self._body_ops_with_offset = self._make_body_ops(has_offset=True)
        self._body_ops_without_offset = self._make_body_ops(has_offset=False)

    @staticmethod
    def _op(op_type: VecOpType, precision: DType) -> VectorBasicOp:
        # The v220 cycle table indexes these BF16-kernel instructions by their
        # FP32 compute type, as also done by the SwiGlu Classic model.
        value = TensorData("value", precision, [1], MemLoc.UB)
        return VectorBasicOp(op_type, [value], [value])

    def _make_body_ops(self, has_offset: bool) -> list[VectorBasicOp]:
        if self.input_precision not in {DType.BF16, DType.FP16, DType.FP32}:
            raise ValueError("A2/A3 AscendQuantV2 supports BF16, FP16 and FP32 input only")
        if self.output_precision != DType.INT8:
            raise ValueError("A2/A3 AscendQuantV2 Classic model currently supports INT8 output only")
        if self.round_mode not in {"round", "floor", "ceil", "trunc"}:
            raise ValueError("round_mode must be one of round, floor, ceil or trunc")

        # CANN: op_kernel/ascend_quant_v2_bf16.h::Compute and
        # op_kernel/ascend_quant_v2.h::CastOut.  SetDeqScale is a scalar
        # instruction between the first two CastOut barriers and is not a
        # separate vector workload.
        types = []
        if self.input_precision == DType.BF16:
            types.append((VecOpType.CONV_BF162F32, DType.FP32))
        elif self.input_precision == DType.FP16:
            types.append((VecOpType.CONV_F162F32, DType.FP32))
        types.append((VecOpType.VMUL, DType.FP32))
        if self.sqrt_mode:
            types.append((VecOpType.VMUL, DType.FP32))
        if has_offset:
            types.append((VecOpType.VADD, DType.FP32))
        types.extend(
            [
                (VecOpType.CONV_F322S32R, DType.FP32),
                (VecOpType.CONV_DEQ, DType.INT32),
                (VecOpType.CONV_F162S8R, DType.FP16),
            ]
        )
        return [self._op(op_type, precision) for op_type, precision in types]

    def _shape(self, shapes: list) -> tuple[int, int, bool, bool]:
        if len(shapes) not in (2, 3):
            raise ValueError("AscendQuantV2 expects x, scale and optional offset shapes")
        x_shape = [int(value) for value in shapes[0]]
        scale_shape = [int(value) for value in shapes[1]]
        if not x_shape or any(value <= 0 for value in x_shape):
            raise ValueError("AscendQuantV2 x shape must be non-empty and positive")
        if not scale_shape or any(value <= 0 for value in scale_shape):
            raise ValueError("AscendQuantV2 scale shape must be non-empty and positive")

        rank = len(x_shape)
        if not -rank <= self.axis < rank:
            raise ValueError("AscendQuantV2 axis is outside the input rank")
        axis = self.axis % rank
        if rank > MAX_AXIS_DISTANCE and axis < rank - MAX_AXIS_DISTANCE:
            raise ValueError("A2/A3 AscendQuantV2 axis must be one of the last two dimensions")

        expected_scale = x_shape[axis]
        scale_elements = math.prod(scale_shape)
        if scale_elements not in (1, expected_scale):
            raise ValueError("AscendQuantV2 scale must be scalar or match the selected axis")

        has_offset = len(shapes) == 3 if self.has_offset is None else self.has_offset
        if has_offset != (len(shapes) == 3):
            raise ValueError("AscendQuantV2 offset presence does not match has_offset")
        if has_offset and [int(value) for value in shapes[2]] != scale_shape:
            raise ValueError("AscendQuantV2 scale and offset shapes must match")

        is_per_tensor = scale_elements == 1
        is_per_head = not is_per_tensor and axis == rank - 2 and rank > 1
        if is_per_head:
            raise ValueError("AscendQuantV2 per-head branch is not modeled by the A2/A3 Classic model")

        if is_per_tensor:
            return 1, math.prod(x_shape), has_offset, True
        return math.prod(x_shape[:-1]) if rank > 1 else 1, x_shape[-1], has_offset, False

    @staticmethod
    def _active_cores(factor: int, available_cores: int) -> int:
        elements_per_core = math.ceil(factor / available_cores)
        return math.ceil(factor / elements_per_core)

    @classmethod
    def _double_cut_cores(cls, dim0: int, cache_lines: int, available_cores: int) -> int:
        if dim0 == 0:
            return 0
        column_cores = available_cores // dim0
        if column_cores <= 0:
            return 0
        return dim0 * cls._active_cores(cache_lines, column_cores)

    def _max_base_len(self, available_ub: int, has_offset: bool, is_per_tensor: bool) -> int:
        # Exact CalcMaxBaseLen byte accounting for input and INT8 output.
        base_inputs = 1 if is_per_tensor else (3 if has_offset else 2)
        cast_bytes = DType.FP32.size if self.input_precision in {DType.BF16, DType.FP16} else 0
        bytes_per_element = (
            self.input_precision.size * base_inputs
            + self.output_precision.size
            + cast_bytes * base_inputs
        )
        return available_ub // bytes_per_element

    def _max_n(self, available_ub: int, base: int, has_offset: bool, is_per_tensor: bool) -> int:
        # Exact CalcMaxN accounting: scale/offset casts are column buffers,
        # while x input and y output scale with the number of rows in UB.
        column_inputs = 0 if is_per_tensor else (2 if has_offset else 1)
        cast_bytes = DType.FP32.size if self.input_precision in {DType.BF16, DType.FP16} else 0
        left_x_bytes = (
            available_ub
            - base * self.input_precision.size * column_inputs
            - base * cast_bytes * column_inputs
            - base * cast_bytes
        )
        if left_x_bytes <= 0:
            return 1
        row_bytes = self.input_precision.size + self.output_precision.size
        return left_x_bytes // row_bytes // base

    def _tiling(
        self,
        dim0: int,
        dim1: int,
        has_offset: bool,
        is_per_tensor: bool,
        ub_size: int,
        available_cores: int,
    ) -> _Tiling:
        cache_line_elements = CACHE_LINE_BYTES_910B // self.input_precision.size
        cache_lines = math.ceil(dim1 / cache_line_elements)
        core_rows = self._active_cores(dim0, available_cores)
        core_cols = self._active_cores(cache_lines, available_cores)
        used_cores = max(core_rows, core_cols)

        double_cut = False
        if used_cores < available_cores and dim0 > 1 and dim1 > BLOCK_BYTES:
            double_cores = self._double_cut_cores(dim0, cache_lines, available_cores)
            if double_cores > used_cores:
                used_cores = double_cores
                double_cut = True

        block_union = 1
        if double_cut:
            block_axis = 11
            block_union = used_cores // dim0
            block_factor = math.ceil(cache_lines / block_union) * cache_line_elements
            block_tail = dim1 - block_factor * (block_union - 1)
        elif core_rows >= core_cols:
            block_axis = 0
            block_factor = math.ceil(dim0 / used_cores)
            block_tail = dim0 - block_factor * (used_cores - 1)
        else:
            block_axis = 1
            block_factor = math.ceil(cache_lines / used_cores) * cache_line_elements
            block_tail = dim1 - block_factor * (used_cores - 1)
        if block_tail == 0:
            block_tail = block_factor

        available_ub = ub_size - RESERVED_UB_BYTES
        max_base = self._max_base_len(available_ub, has_offset, is_per_tensor)
        max_base = max_base // cache_line_elements * cache_line_elements
        block_base = dim1 if block_axis == 0 else block_factor
        block_base = math.ceil(block_base / cache_line_elements) * cache_line_elements

        if double_cut:
            ub_axis = 1
            base_n = 1
            base_len = min(block_base, max_base)
        elif block_base <= max_base // 2:
            ub_axis = 0
            block_inner_size = block_factor if block_axis == 0 else dim0
            base_n = min(
                self._max_n(available_ub, block_base, has_offset, is_per_tensor),
                block_inner_size,
            )
            base_len = block_base
        else:
            ub_axis = 1
            base_n = 1
            base_len = min(block_base, max_base)

        return _Tiling(
            dim0=dim0,
            dim1=dim1,
            used_cores=used_cores,
            block_axis=block_axis,
            block_union=block_union,
            block_factor=block_factor,
            block_tail_factor=block_tail,
            ub_axis=ub_axis,
            base_n=base_n,
            base_len=base_len,
        )

    @staticmethod
    def _core_block(tiling: _Tiling, core: int) -> tuple[int, int]:
        if tiling.block_union > 1:
            column_cores = tiling.used_cores // tiling.dim0
            column_core = core % tiling.block_union
            if column_core >= column_cores:
                return 0, 0
            block_len = (
                tiling.block_tail_factor
                if column_core == column_cores - 1
                else tiling.block_factor
            )
            return 1, block_len
        if tiling.block_axis == 0:
            block_n = (
                tiling.block_tail_factor
                if core == tiling.used_cores - 1
                else tiling.block_factor
            )
            return block_n, tiling.dim1
        block_len = (
            tiling.block_tail_factor
            if core == tiling.used_cores - 1
            else tiling.block_factor
        )
        return tiling.dim0, block_len

    def _vector_time(
        self, ops: list[VectorBasicOp], elements: int, aicore: AICoreCostModel
    ) -> tuple[float, float]:
        return aicore.time_vec(ops, {op.id: elements for op in ops})

    def _core_time(
        self,
        tiling: _Tiling,
        block_n: int,
        block_len: int,
        has_offset: bool,
        is_per_tensor: bool,
        aicore: AICoreCostModel,
    ) -> tuple[float, dict[str, float]]:
        total = 0.0
        stats = {"mte2": 0.0, "vec": 0.0, "mte3": 0.0, "cycles": 0.0, "input": 0.0, "output": 0.0}
        body_ops = self._body_ops_with_offset if has_offset else self._body_ops_without_offset

        for len_offset in range(0, block_len, tiling.base_len):
            data_count = min(tiling.base_len, block_len - len_offset)

            if is_per_tensor:
                scale_volumes = [self.input_precision.size]
                if has_offset:
                    scale_volumes.append(self.input_precision.size)
                scale_mte2 = aicore.time_mte2_aiv(scale_volumes, 0, tiling.used_cores)
                scale_vec = scale_cycles = 0.0
            elif self._scale_cast is not None:
                scale_volumes = [data_count * self.input_precision.size]
                if has_offset:
                    scale_volumes.append(data_count * self.input_precision.size)
                scale_mte2 = aicore.time_mte2_aiv(scale_volumes, 0, tiling.used_cores)
                one_cast, one_cast_cycles = self._vector_time([self._scale_cast], data_count, aicore)
                cast_count = len(scale_volumes)
                scale_vec = one_cast * cast_count
                scale_cycles = one_cast_cycles * cast_count
            else:
                scale_volumes = [data_count * self.input_precision.size]
                if has_offset:
                    scale_volumes.append(data_count * self.input_precision.size)
                scale_mte2 = aicore.time_mte2_aiv(scale_volumes, 0, tiling.used_cores)
                scale_vec = scale_cycles = 0.0

            # CopyInScaleAndOffset is synchronized with each Cast in the CANN
            # kernel, so this prefix is serial before CopyXAndCompute.
            total += scale_mte2 + scale_vec
            stats["mte2"] += scale_mte2
            stats["vec"] += scale_vec
            stats["cycles"] += scale_cycles
            stats["input"] += sum(scale_volumes)

            tile_times = []
            for row_offset in range(0, block_n, tiling.base_n):
                rows = min(tiling.base_n, block_n - row_offset)
                x_bytes = rows * data_count * self.input_precision.size
                y_bytes = rows * data_count * self.output_precision.size
                mte2 = aicore.time_mte2_aiv([x_bytes], 0, tiling.used_cores)
                one_row_vec, one_row_cycles = self._vector_time(body_ops, data_count, aicore)
                vec = one_row_vec * rows
                cycles = one_row_cycles * rows
                mte3 = aicore.time_mte3([y_bytes], 0, tiling.used_cores)
                tile_times.append((mte2, vec, mte3))
                stats["mte2"] += mte2
                stats["vec"] += vec
                stats["mte3"] += mte3
                stats["cycles"] += cycles
                stats["input"] += x_bytes
                stats["output"] += y_bytes
            total += calculate_tail_blocks_pipeline_time(tile_times)
        # CANN BF16 Init() buffer counts:
        # per-channel: X/scale/out queues + X/scale cast buffers, plus the
        # offset queue/cast buffer; per-tensor does not allocate scale casts.
        if self.input_precision == DType.FP32:
            if is_per_tensor:
                init_buffers = 2
            else:
                init_buffers = 4 if has_offset else 3
        elif is_per_tensor:
            init_buffers = 5 if has_offset else 4
        else:
            init_buffers = 7 if has_offset else 5
        total = total * PIPELINE_REALIZATION_FACTOR + init_buffers * PIPE_INIT_BUFFER_OVERHEAD_US
        return total, stats

    def get_tiling_strategy(self, input_shapes: list) -> list[TilingParam]:
        dim0, dim1, _, _ = self._shape(input_shapes)
        # Accelerator UB size is only available in time_predict.
        return [TilingParam(0, 0, 0, dim0, dim1, 0, 0, 1, 1)]

    def time_predict(
        self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        dim0, dim1, has_offset, is_per_tensor = self._shape(shapes)
        available_cores = max(1, int(tiling_param[0].core_num))
        tiling = self._tiling(
            dim0,
            dim1,
            has_offset,
            is_per_tensor,
            int(aicore.arc_config.local_mem[MemLoc.UB]),
            available_cores,
        )

        tiling_param[0].m1 = tiling.base_n
        tiling_param[0].n1 = tiling.base_len
        tiling_param[0].core_num = tiling.used_cores
        tiling_param[0].parallel_core_num = tiling.used_cores

        core_results = []
        for core in range(tiling.used_cores):
            block_n, block_len = self._core_block(tiling, core)
            if block_n == 0:
                continue
            latency, stats = self._core_time(
                tiling, block_n, block_len, has_offset, is_per_tensor, aicore
            )
            core_results.append((latency, stats))

        latency, stats = max(core_results, key=lambda value: value[0])
        launch = aicore.arc_config.kernel_launch_overhead
        if launch is not None:
            latency += launch.fixed_us + launch.per_block_us * tiling.used_cores
        return {
            ResultKey.CORE_TIME: latency,
            ResultKey.AIV_TIME: latency,
            ResultKey.MTE2_TIME_AIV: stats["mte2"],
            ResultKey.VEC_TIME: stats["vec"],
            ResultKey.MTE3_TIME: stats["mte3"],
            ResultKey.AIV_TOTAL_CYCLES: stats["cycles"],
            ResultKey.L2_MISS_RATE: 1.0,
            ResultKey.L2_CACHE: stats["input"] + stats["output"],
            ResultKey.UB_CACHE: tiling.base_n * tiling.base_len * self.input_precision.size,
        }
