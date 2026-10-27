# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math

from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.backend.engineering_costmodel.core.vector_op import VectorBasicOp
from core.backend.engineering_costmodel.op_model.basic_operator import BasicOperatorModel
from core.common.entity import CoreType, DType, MemLoc, ResultKey, TensorData, VecOpType

# Constants mirror CANN ops-transformer/moe/moe_init_routing_v3:
# op_host/moe_init_routing_v3_tiling.cpp and non-arch35 op_kernel headers.
ONE_BLOCK_BYTE = 32
SORT32_ALIGN_ELEMENT = 32
MRG_LIST_NUM = 4
ASSIST_NUM = 256
MAX_COLS_ONE_LOOP = 16376
COUNTING_SORT_THRESHOLD = 1536
COUNTING_SORT_MIN_N = 256
COUNTING_SORT_MAX_N = 1024 * 1024
PERFORMANCE_MODE_TOP_K = 8
PERFORMANCE_MODE_BS_MIN = 384
PERFORMANCE_MODE_BS_MAX = 8192
PERFORMANCE_MODE_RANGE_MAX = 32
PERFORMANCE_MODE_MAX_BATCH_SIZE_TOP_K = PERFORMANCE_MODE_BS_MAX * PERFORMANCE_MODE_TOP_K
PERFORMANCE_MODE_MAX_ONE_CORE_GATHER = 21845
UN_QUANT = -1
STATIC_QUANT = 0
DYNAMIC_QUANT = 1
CUMSUM = 0
COUNT = 1
KEY_VALUE = 2
DROP_LESS = 0
DROP_PAD = 1
GATHER = 0
SCATTER = 1


def _ceil_div(x: int, y: int) -> int:
    return 0 if y == 0 else math.ceil(x / y)


def _align(elements: int, dtype_size: int) -> int:
    if dtype_size == 0:
        return 0
    return (elements * dtype_size + ONE_BLOCK_BYTE - 1) // ONE_BLOCK_BYTE * ONE_BLOCK_BYTE // dtype_size


def _result(mte2: float, vec: float, mte3: float, cycles: float) -> dict[ResultKey, float]:
    total = mte2 + vec + mte3
    return {
        ResultKey.CORE_TIME: total,
        ResultKey.AIV_TIME: total,
        ResultKey.VEC_TIME: vec,
        ResultKey.MTE2_TIME_AIV: mte2,
        ResultKey.MTE3_TIME: mte3,
        ResultKey.L2_MISS_RATE: 0,
        ResultKey.AIV_TOTAL_CYCLES: cycles,
    }


class MoeInitRouting(BasicOperatorModel):
    """910B classic ENG model for CANN MoeInitRoutingV3.

    This follows the common DAV_2201/910B CANN source path, not op_kernel/arch35:
    host tiling selects full-load, counting-sort or sort/gather stages; the
    model preserves those stages as AIV MTE and vector work.
    """

    def __init__(
            self,
            input_precision: DType,
            output_precision: DType,
            input_dtypes: list[DType] = None,
            output_shape=None,
            active_num: int = -1,
            expert_capacity: int = -1,
            expert_num: int = ASSIST_NUM,
            drop_pad_mode: int = DROP_LESS,
            expert_tokens_num_type: int = COUNT,
            expert_tokens_num_flag: bool = False,
            quant_mode: int = UN_QUANT,
            row_idx_type: int = GATHER,
            **kwargs,
    ):
        super().__init__("MoeInitRoutingV3", CoreType.AIV, input_precision, output_precision)
        self.input_dtypes = input_dtypes or [input_precision, DType.INT32]
        self.output_shape = output_shape
        self.active_num = int(kwargs.get("expanded_rows", active_num))
        self.expert_capacity = int(kwargs.get("expert_capacity", expert_capacity))
        self.expert_num = int(kwargs.get("expert_num", expert_num))
        self.drop_pad_mode = int(kwargs.get("drop_pad_mode", drop_pad_mode))
        self.expert_tokens_num_type = int(kwargs.get("expert_tokens_num_type", expert_tokens_num_type))
        self.expert_tokens_num_flag = bool(kwargs.get("expert_tokens_num_flag", expert_tokens_num_flag))
        self.quant_mode = int(kwargs.get("quant_mode", quant_mode))
        self.row_idx_type = int(kwargs.get("row_idx_type", row_idx_type))
        self.expert_start = 0
        self.expert_end = int(kwargs.get("experts", self.expert_num))

    @property
    def actual_expert_num(self) -> int:
        return self.expert_end - self.expert_start

    def get_tiling_strategy(self, shapes: list) -> list[TilingParam]:
        n = int(shapes[0][0])
        return [TilingParam(0, 0, 0, max(1, n), 1, 0, 0, 1, 1, swizzle_offset=0, swizzle_direction=0)]

    def _performance_mode(self, total_length: int, n: int, k: int) -> str:
        if (
                n <= COUNTING_SORT_THRESHOLD
                and self.row_idx_type == SCATTER
                and self.quant_mode == UN_QUANT
                and self.expert_tokens_num_type == COUNT
                and self.actual_expert_num <= PERFORMANCE_MODE_RANGE_MAX
                and k == PERFORMANCE_MODE_TOP_K
                and self.expert_num == ASSIST_NUM
        ):
            if total_length <= PERFORMANCE_MODE_MAX_ONE_CORE_GATHER:
                return "one_core_gather_sort"
            return "multi_core_gather_sort"
        return "common"

    def _should_counting_sort(self, n: int, k: int, cols: int) -> bool:
        if not COUNTING_SORT_MIN_N <= n <= COUNTING_SORT_MAX_N:
            return False
        if self._performance_mode(n * k, n, k) != "common":
            return False
        expert_num_valid = self.expert_num <= 1024
        drop_pad_valid = (
            self.drop_pad_mode == DROP_PAD
            or (self.drop_pad_mode == DROP_LESS and self.actual_expert_num * 2 <= self.expert_num)
        )
        quant_valid = self.quant_mode != DYNAMIC_QUANT
        exclude_non_drop_pad_small_n = not (
            n <= 2560 and self.drop_pad_mode == DROP_LESS and self.quant_mode == STATIC_QUANT
        )
        exclude_drop_pad_tiny_n = not (self.drop_pad_mode == DROP_PAD and n < 512)
        return (
            cols > 0
            and expert_num_valid
            and drop_pad_valid
            and quant_valid
            and exclude_non_drop_pad_small_n
            and exclude_drop_pad_tiny_n
        )

    def _is_full_load(self, n: int, k: int, cols: int) -> bool:
        if self.drop_pad_mode != DROP_LESS or self.actual_expert_num > ASSIST_NUM:
            return False
        if self.quant_mode == DYNAMIC_QUANT:
            return cols <= 6144
        if self.quant_mode == STATIC_QUANT:
            return cols <= MAX_COLS_ONE_LOOP
        return n * k <= PERFORMANCE_MODE_MAX_BATCH_SIZE_TOP_K and k == PERFORMANCE_MODE_TOP_K

    def _vec(self, aicore: AICoreCostModel, op_type: VecOpType, elements: int, precision: DType):
        src = TensorData("src", precision, ["n"], MemLoc.UB)
        dst = TensorData("dst", precision, ["n"], MemLoc.UB)
        op = VectorBasicOp(op_type, [src], [dst])
        return aicore.time_vec([op], {op.id: max(1, elements)})

    def _sort_time(self, total_length: int, core_num: int, aicore: AICoreCostModel):
        per_core = _ceil_div(total_length, core_num)
        sort_num = _ceil_div(per_core, SORT32_ALIGN_ELEMENT) * SORT32_ALIGN_ELEMENT
        mte2 = aicore.time_mte2_aiv([per_core * DType.INT32.size], 0, core_num, False)
        mte3 = aicore.time_mte3([_align(sort_num * 2, DType.FP32.size) * DType.FP32.size], 0, core_num, False)
        cycles = 0.0
        vec = 0.0
        for op_type in (VecOpType.CONV_S322F32, VecOpType.VMULS):
            v, c = self._vec(aicore, op_type, sort_num, DType.FP32)
            vec += v
            cycles += c
        # CANN Sort<float, true> operates on 32-element repeats.  The same
        # Sort32 expansion is used by the 910B MoeGatingTopK model.
        repeat_count = _ceil_div(sort_num, SORT32_ALIGN_ELEMENT)
        for op_type in (
                VecOpType.VADD,
                VecOpType.VBS32,
                VecOpType.VREDUCEV2,
                VecOpType.VCADD,
                VecOpType.VBS32,
                VecOpType.VREDUCEV2,
        ):
            v, c = self._vec(aicore, op_type, SORT32_ALIGN_ELEMENT, DType.FP32)
            vec += v * repeat_count
            cycles += c * repeat_count
        merge_levels = max(0, math.ceil(math.log(max(1, core_num), MRG_LIST_NUM)))
        if merge_levels:
            v, c = self._vec(aicore, VecOpType.VMS4V2, sort_num, DType.FP32)
            vec += v * merge_levels
            cycles += c * merge_levels
            merge_bytes = _align(sort_num * MRG_LIST_NUM * 2, DType.FP32.size) * DType.FP32.size
            mte2 += aicore.time_mte2_aiv([merge_bytes] * merge_levels, 0, core_num, False)
            mte3 += aicore.time_mte3([merge_bytes] * merge_levels, 0, core_num, False)
        final_repeat_count = _ceil_div(total_length, SORT32_ALIGN_ELEMENT)
        v, c = self._vec(aicore, VecOpType.VMS4V2, SORT32_ALIGN_ELEMENT, DType.FP32)
        vec += v * final_repeat_count
        cycles += c * final_repeat_count
        final_bytes = _align(total_length * 2, DType.FP32.size) * DType.FP32.size
        mte2 += aicore.time_mte2_aiv([final_bytes], 0, 1, False)
        mte3 += aicore.time_mte3([final_bytes], 0, 1, False)
        return mte2, vec, mte3, cycles

    def _histogram_time(self, total_length: int, core_num: int, aicore: AICoreCostModel):
        per_core = _ceil_div(total_length, core_num)
        mte2 = aicore.time_mte2_aiv([per_core * DType.INT32.size], 0, core_num, False)
        mte3 = aicore.time_mte3([self.actual_expert_num * DType.INT32.size], 0, core_num, False)
        v, c = self._vec(aicore, VecOpType.VECTOR_DUP, self.actual_expert_num, DType.INT32)
        if self.expert_tokens_num_flag:
            mte2 += aicore.time_mte2_aiv([self.actual_expert_num * DType.INT32.size], 0, core_num, False)
            mte3 += aicore.time_mte3([self.actual_expert_num * DType.INT64.size], 0, 1, False)
            cast_v, cast_c = self._vec(aicore, VecOpType.CONV_S322F32, self.actual_expert_num, DType.INT32)
            v += cast_v
            c += cast_c
        return mte2, v, mte3, c

    def _row_idx_time(self, total_length: int, core_num: int, aicore: AICoreCostModel):
        per_core = _ceil_div(total_length, core_num)
        mte2 = aicore.time_mte2_aiv([per_core * DType.INT32.size], 0, core_num, False)
        mte3 = aicore.time_mte3([per_core * DType.INT32.size], 0, core_num, True)
        v, c = self._vec(aicore, VecOpType.VADDS, _ceil_div(per_core, ASSIST_NUM) * ASSIST_NUM, DType.INT32)
        return mte2, v, mte3, c

    def _filter_pairs_time(self, total_length: int, core_num: int, aicore: AICoreCostModel):
        """Phase A of the counting-sort (cut-origin) kernel.

        CANN ops-transformer/moe/moe_init_routing_v3/op_kernel/moe_v3_cut_origin_t.h,
        MoeV3CutOriginT::FilterAndCountChunked (ep_==0 branch): each core reads
        its chunk of expertIdx (int32), builds the flat-index vector
        (vector Adds over the chunk) and writes (originIdx, expertIdx) int32
        pairs to the pairs workspace before GatherAndWriteChunked.
        """
        per_core = _ceil_div(total_length, core_num)
        mte2 = aicore.time_mte2_aiv([per_core * DType.INT32.size], 0, core_num, False)
        mte3 = aicore.time_mte3([per_core * 2 * DType.INT32.size], 0, core_num, False)
        vec = cycles = 0.0
        for op_type in (VecOpType.VADDS, VecOpType.VCOPY):
            v, c = self._vec(aicore, op_type, per_core, DType.INT32)
            vec += v
            cycles += c
        return mte2, vec, mte3, cycles

    def _gather_out_time(self, n: int, k: int, cols: int, core_num: int, aicore: AICoreCostModel):
        total = n * k if self.active_num <= 0 else min(n * k, self.active_num)
        if self.expert_start > 0:
            # In EP mode CANN writes expertTotalCount in ExpertTokensCount and
            # MoeGatherOut uses that count instead of n*k for the active range.
            # Non-EP (expertStart==0) keeps every entry: moe_v3_cut_origin_t.h
            # FilterAndCountChunked "ep_ == 0: No filtering: all entries valid
            # (expertStart_==0, expertEnd_==expertNum)".
            total = _ceil_div(total * self.actual_expert_num, self.expert_num)
        per_core = _ceil_div(total, core_num)
        dtype_size = DType.INT16.size if self.input_precision == DType.INT8 else self.input_precision.size
        per_loop_cols = cols
        col_multiple = 2 * dtype_size
        row_multiple = 2
        ub_size = int(aicore.arc_config.local_mem[MemLoc.UB])
        max_indices = (ub_size - _align(per_loop_cols, dtype_size) * col_multiple - ONE_BLOCK_BYTE * 2)
        max_indices = max(1, max_indices // row_multiple // DType.INT32.size)
        while max_indices <= 0:
            per_loop_cols = _ceil_div(per_loop_cols, 2)
            max_indices = (ub_size - _align(per_loop_cols, dtype_size) * col_multiple - ONE_BLOCK_BYTE * 2)
            max_indices = max_indices // row_multiple // DType.INT32.size
        col_loops = _ceil_div(cols, per_loop_cols)
        index_loop = min(per_core, max_indices)
        index_loops = _ceil_div(per_core, index_loop)
        mte2 = aicore.time_mte2_aiv([index_loop * DType.INT32.size] * index_loops, 1, core_num, False)
        x_bytes = per_loop_cols * self.input_precision.size
        # GatherAndWriteChunked re-reads the origin row of X for every expanded
        # row (LoadAndCastToFloat); the K gather copies of one origin row hit L2.
        x_copies = per_core * col_loops
        x_mte2 = aicore.time_mte2_aiv([x_bytes] * x_copies, 1, core_num, False)
        # expandedX is written with the output dtype (int8 under static quant):
        # moe_v3_cut_origin_t.h GatherAndWriteChunked DataCopy(expandedXInt8Gm_).
        out_bytes = per_loop_cols * self.output_precision.size
        x_mte3 = aicore.time_mte3([out_bytes] * per_core * col_loops, 0, core_num, False)
        # expandedRowIdx (int32) and expandedScale (float) per expanded row.
        x_mte3 += aicore.time_mte3([per_core * (DType.INT32.size + DType.FP32.size)], 0, core_num, False)
        mte2 += x_mte2
        mte3 = x_mte3
        vec = cycles = 0.0
        if self.output_precision == DType.INT8 and self.input_precision in (DType.BF16, DType.FP16, DType.FP32):
            # StaticQuantCompute (moe_v3_cut_origin_t.h:741-758) per expanded
            # element: Cast->float (LoadAndCastToFloat), Muls, Adds,
            # Cast(F32->S32, RINT), Cast(S32->F16, ROUND), Cast(F16->S8, TRUNC).
            per_core_elements = per_core * col_loops * per_loop_cols
            in_prec = DType.FP16 if self.input_precision == DType.BF16 else self.input_precision
            for op_type in (
                    VecOpType.CONV_BF162F32,
                    VecOpType.VMULS,
                    VecOpType.VADDS,
                    VecOpType.CONV_F322S32R,
                    VecOpType.CONV_S322F32,
                    VecOpType.CONV_F162S8R,
            ):
                v, c = self._vec(aicore, op_type, per_core_elements, in_prec if op_type == VecOpType.CONV_BF162F32 else DType.FP32)
                vec += v
                cycles += c
        return mte2, vec, mte3, cycles

    def time_predict(
            self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        n, cols = int(shapes[0][0]), int(shapes[0][1])
        k = int(shapes[1][1])
        total_length = n * k
        core_num = tiling_param[0].core_num
        mte2 = vec = mte3 = cycles = 0.0

        if self._is_full_load(n, k, cols):
            mte2 += aicore.time_mte2_aiv([total_length * DType.INT32.size], 0, core_num, False)
            mte2 += aicore.time_mte2_aiv([n * cols * self.input_precision.size], 0, core_num, False)
            mte3 += aicore.time_mte3([total_length * cols * self.output_precision.size / core_num], 0, core_num, False)
            mte3 += aicore.time_mte3([total_length * DType.INT32.size / core_num], 0, core_num, False)
            v, c = self._vec(aicore, VecOpType.VCOPY, total_length, DType.INT32)
            vec += v
            cycles += c
        else:
            if self._should_counting_sort(n, k, cols):
                # Counting-sort (cut-origin) tiling replaces the Sort32/
                # mrgsort pipeline entirely: moe_init_routing_v3_tiling.cpp
                # GetTilingKey() selects sortMode 3 (MoeV3CutOriginT) when
                # countingSortFullLoad_ == 0, whose stages are
                # FilterAndCountChunked -> GatherAndWriteChunked.
                f_mte2, f_vec, f_mte3, f_cycles = self._filter_pairs_time(total_length, core_num, aicore)
                mte2 += f_mte2
                vec += f_vec
                mte3 += f_mte3
                cycles += f_cycles
                h_mte2, h_vec, h_mte3, h_cycles = self._histogram_time(total_length, core_num, aicore)
                mte2 += h_mte2
                vec += h_vec
                mte3 += h_mte3
                cycles += h_cycles
            else:
                s_mte2, s_vec, s_mte3, s_cycles = self._sort_time(total_length, core_num, aicore)
                mte2 += s_mte2
                vec += s_vec
                mte3 += s_mte3
                cycles += s_cycles

                r_mte2, r_vec, r_mte3, r_cycles = self._row_idx_time(total_length, core_num, aicore)
                mte2 += r_mte2
                vec += r_vec
                mte3 += r_mte3
                cycles += r_cycles
                if self.expert_tokens_num_flag or self.drop_pad_mode == DROP_PAD:
                    h_mte2, h_vec, h_mte3, h_cycles = self._histogram_time(total_length, core_num, aicore)
                    mte2 += h_mte2
                    vec += h_vec
                    mte3 += h_mte3
                    cycles += h_cycles

            g_mte2, g_vec, g_mte3, g_cycles = self._gather_out_time(n, k, cols, core_num, aicore)
            # Sort/count/row-index construction must precede gather-out, while
            # gather-out itself is CopyIn/CopyOut queued in MoeGatherOut.
            prefix = mte2 + vec + mte3
            mte2 += g_mte2
            vec += g_vec
            mte3 += g_mte3
            cycles += g_cycles
            result = _result(mte2, vec, mte3, cycles)
            # The StaticQuantCompute VEC chain runs on the vector pipe between
            # the CopyIn/CopyOut queue stages; as in the MoeTokenUnpermute
            # model the queued MTE2/MTE3 path is the observed critical stage,
            # so VEC stays in the component report only.
            result[ResultKey.CORE_TIME] = prefix + max(g_mte2, g_mte3)
            result[ResultKey.AIV_TIME] = result[ResultKey.CORE_TIME]
            return result

        return _result(mte2, vec, mte3, cycles)
