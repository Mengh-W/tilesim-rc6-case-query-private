# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import math

from core.common.entity import Cube, DType, CoreType, TensorData, MemLoc, VecOpType, Tile, Section, ResultKey
from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.backend.engineering_costmodel.core.pipeline.inter_core_pipeline import InterCorePipeline
from core.backend.engineering_costmodel.core.pipeline.util import calculate_tail_blocks_pipeline_time
from core.backend.engineering_costmodel.core.tiling_and_core_split.catlass_tiling import CatlassTiling
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.backend.engineering_costmodel.core.vector_op import VectorBasicOp
from core.backend.engineering_costmodel.op_model.basic_operator import BasicOperatorModel


class LightningIndexer(BasicOperatorModel):
    VECTOR_GROUP_INNER = 16
    INTERNAL_TOPK = 2048
    SOURCE_S1_BASE_SIZE = 8
    SOURCE_S2_BASE_SIZE = 512
    SOURCE_L0_BASE_SIZE = 128
    TOPK_BUCKET_SIZE = 256
    TOPK_BUCKET_SCALAR_HEAD_CYCLES = 176
    ONE_TOKEN_DECODE_SYNC_CYCLES = 1024

    def __init__(self, input_precision: DType, output_precision: DType, output_shape, layout=None, index_topk=None,
                 kv_len=None, layout_format=None, q_len=None, **kwargs):
        super().__init__('LightningIndexer', CoreType.MIX, input_precision, output_precision)
        self.k = index_topk if index_topk is not None else output_shape[0][-1]
        self.layout_query = kwargs.get("layout_query")
        self.layout_key = kwargs.get("layout_key")
        self.block_table = kwargs.get("block_table")
        actual_seq_lengths_query = kwargs.get("actual_seq_lengths_query")
        actual_seq_lengths_key = kwargs.get("actual_seq_lengths_key")
        query_seq = q_len if q_len is not None else actual_seq_lengths_query
        key_seq = kv_len if kv_len is not None else actual_seq_lengths_key
        self.q_lens = self._normalize_query_lengths(query_seq, self.layout_query, "q_len")
        self.kv_lens = self._normalize_key_lengths(key_seq, self.layout_key, "kv_len")
        self.q_len = self.q_lens[0] if self.q_lens is not None and len(self.q_lens) == 1 else None
        self.kv_len = self.kv_lens[0] if self.kv_lens is not None and len(self.kv_lens) == 1 else None
        self.section_list = []
        self.cnt = 0
        self.layout = layout

    @staticmethod
    def _normalize_seq_values(seq_len, name):
        """Normalize scalar or per-batch actual sequence lengths from profiling adapters."""
        if seq_len is None:
            return None
        if isinstance(seq_len, int) and not isinstance(seq_len, bool):
            seq_values = [seq_len]
        elif isinstance(seq_len, (list, tuple)):
            seq_values = list(seq_len)
        else:
            raise ValueError(f"LightningIndexer {name} must be a positive integer or a non-empty integer list")
        if len(seq_values) == 0:
            raise ValueError(f"LightningIndexer {name} must be a positive integer or a non-empty integer list")
        if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in seq_values):
            raise ValueError(f"LightningIndexer {name} must contain positive integers")
        return seq_values

    @classmethod
    def _normalize_query_lengths(cls, seq_len, layout_query, name):
        seq_values = cls._normalize_seq_values(seq_len, name)
        if seq_values is None:
            return None
        # The AscendC TND kernel treats actual_seq_lengths_query as prefix sums.
        if layout_query == "TND" or len(seq_values) > 1:
            prev = 0
            seq_lens = []
            for value in seq_values:
                if value <= prev:
                    raise ValueError(f"LightningIndexer {name} prefix sums must be strictly increasing")
                seq_lens.append(value - prev)
                prev = value
            return seq_lens
        return seq_values

    @classmethod
    def _normalize_key_lengths(cls, seq_len, layout_key, name):
        seq_values = cls._normalize_seq_values(seq_len, name)
        if seq_values is None:
            return None
        # TND key lengths are cumulative in CANN; PA_BSND lengths are per batch.
        if layout_key == "TND":
            prev = 0
            seq_lens = []
            for value in seq_values:
                if value <= prev:
                    raise ValueError(f"LightningIndexer {name} prefix sums must be strictly increasing")
                seq_lens.append(value - prev)
                prev = value
            return seq_lens
        return seq_values

    @staticmethod
    def __generate_combo_weight_mm(group_size, base_n):
        """
        计算QK_result 和 weight的向量乘
        """
        mm_res_gm_single_row = TensorData("mm_res_gm_single_row", DType.FP32, [1, base_n], MemLoc.GM)
        weight_gm_single_row = TensorData("weight_gm_single_row", DType.FP32, [1, base_n], MemLoc.GM)
        mm2_res_ub_single_row = TensorData("mm2_res_ub_single_row", DType.FP32, [1, base_n], MemLoc.UB)
        combo_list = []

        for _ in range(group_size):
            # 一个base_g,base_n大小，需要进行base_g次乘法，次次都要pipe, NEXT: 确认是否需要pipe_barrier
            combo_list.append(
                VectorBasicOp(VecOpType.VMULS, [mm_res_gm_single_row, weight_gm_single_row], [mm2_res_ub_single_row]),
            )

        # 更新base_g的reduce sum
        return combo_list

    @staticmethod
    def __generate_group_reduce_combo(group_size, base_n):
        """Model the arch22 DoReduce tree for the final score group."""
        combo_list = []
        nearest_power2 = 1 << (group_size.bit_length() - 1)
        remaining_rows = group_size

        if group_size != nearest_power2:
            tail_rows = group_size - nearest_power2
            tail = TensorData("mm2_res_ub_tail", DType.FP32, [tail_rows, base_n], MemLoc.UB)
            combo_list.append(VectorBasicOp(VecOpType.VADD, [tail, tail], [tail]))
            remaining_rows = nearest_power2

        while remaining_rows > 2:
            remaining_rows //= 2
            reduce = TensorData("mm2_res_ub_reduce", DType.FP32, [remaining_rows, base_n], MemLoc.UB)
            combo_list.append(VectorBasicOp(VecOpType.VADD, [reduce, reduce], [reduce]))

        if group_size > 1:
            final_row = TensorData("mm2_reduce_res_ub", DType.FP32, [1, base_n], MemLoc.UB)
            combo_list.append(VectorBasicOp(VecOpType.VADD, [final_row, final_row], [final_row]))
        return combo_list

    def __generate_combo(self, max_row_start, max_col_start, tile: Tile, tiling_base_n, top_k, g_param,
                         each_core_process_num):
        """
        根据每个tile的位置，生成不同的计算逻辑
        """
        base_g = tile.rows
        base_n = tile.cols
        s2_index = tile.col_start // tiling_base_n

        mm2_reduce_res_ub = TensorData("mm2_reduce_res_ub", DType.FP32, [1, base_n], MemLoc.UB)
        merge_sort_tensor = TensorData("merge_sort_tensor", DType.FP32, [top_k], MemLoc.UB)
        combo_list = []
        # 如果是当前列的最后一个块
        if tile.row_start == max_row_start:
            self.cnt += 1
            for _ in range(each_core_process_num):
                group_num = math.ceil(g_param / self.VECTOR_GROUP_INNER)
                for group_idx in range(group_num):
                    group_start = group_idx * self.VECTOR_GROUP_INNER
                    group_size = min(self.VECTOR_GROUP_INNER, g_param - group_start)
                    # QK_result * weight
                    combo_list.extend(self.__generate_combo_weight_mm(group_size, base_n))
                    if group_idx > 0:
                        group_cache = TensorData("mm2_res_ub", DType.FP32, [group_size, base_n], MemLoc.UB)
                        combo_list.append(VectorBasicOp(VecOpType.VADD, [group_cache, group_cache], [group_cache]))
                    # ReduceSum
                combo_list.extend(self.__generate_group_reduce_combo(
                    min(self.VECTOR_GROUP_INNER, g_param), base_n))
                combo_list.append(VectorBasicOp(VecOpType.VADDS, [mm2_reduce_res_ub], [mm2_reduce_res_ub]))

                combo_list.extend(self.__generate_combo_merge_sort(base_n, s2_index, top_k))

        # 如果计算完了，mask+搬出
        if tile.col_start == max_col_start:
            mask_result_gm = TensorData("mask_result_gm", DType.FP16, [top_k], MemLoc.GM)
            combo_list.append(VectorBasicOp(VecOpType.MOVEV, [merge_sort_tensor], [mask_result_gm]))

        return combo_list

    def __generate_combo_merge_sort(self, base_n, s2_index, top_k):
        """生成merge sort相关的运算逻辑"""
        # arch22 keeps a BASE_TOPK-sized candidate list in UB when the requested
        # sparse count is smaller.  The internal merge cadence therefore cannot
        # be derived from the final output width alone.
        merge_top_k = max(top_k, self.INTERNAL_TOPK)
        sort_input = TensorData("sort_input", DType.FP32, [1, base_n * 2], MemLoc.UB)
        merge_sort_input = TensorData(
            "merge_sort_input", DType.FP32, [math.ceil(merge_top_k / base_n), base_n * 2], MemLoc.UB)

        combo_list = []
        # T.sort包含一个sort和两个merge_sort
        combo_list.extend([
            VectorBasicOp(VecOpType.VBS32, [sort_input], [sort_input]),
            # NEXT: merge_sort输入总数据量虽然不变，但是列表长度在变化
            VectorBasicOp(VecOpType.VMS4V2, [sort_input], [sort_input]),
            VectorBasicOp(VecOpType.VMS4V2, [sort_input], [sort_input])])

        # 每top_k_merge_times merge sort一次
        top_k_merge_times = math.ceil(merge_top_k / base_n)
        if s2_index % top_k_merge_times == top_k_merge_times - 1:
            combo_list.append(VectorBasicOp(VecOpType.VMS4V2, [merge_sort_input], [merge_sort_input]))
            if s2_index == top_k_merge_times - 1:
                combo_list.append(
                    VectorBasicOp(VecOpType.VMS4V2, [merge_sort_input], [merge_sort_input, merge_sort_input]))
        return combo_list

    def __generate_sections(self, tiling_param: list[TilingParam], T, S2, G, N2, D):

        # 合并成大的矩阵乘 = [T*G,D]*[D,S2*N2]
        sec_qk = Section(bias=0,
                         core_type=CoreType.AIC,
                         m=T * G,
                         k=D,
                         n=S2 * N2,
                         tiling_param=tiling_param[0],
                         input_precision=self.input_precision,
                         output_precision=self.output_precision
                         )

        sec_vec = Section(bias=1,
                          core_type=CoreType.AIV,
                          m=T * G,
                          k=0,
                          n=S2 * N2,
                          tiling_param=tiling_param[1],
                          input_precision=self.input_precision,
                          output_precision=self.output_precision)

        self.section_list = [sec_qk, sec_vec]

    def _get_effective_shape(self, shapes):
        if len(shapes) != 6:
            raise ValueError("LightningIndexer input size must be 6")
        B = shapes[3][0]
        S1 = shapes[0][0] // B
        S2 = shapes[1][0]
        T = S1 * B
        if self.q_lens is not None:
            B = len(self.q_lens)
            S1 = max(self.q_lens)
            T = sum(self.q_lens)
        if self.block_table is not None:
            # Paged-attention (PA) cache: the cube N axis is the number of KV
            # blocks (index_kv[0]), not the total KV token sequence length.
            # Feeding actual_seq_lengths_key (KV token count) into the N axis
            # over-scales the vector/cube pipeline by the block size. The
            # block_table presence identifies the PA layout regardless of
            # whether layout_key was explicitly forwarded (precision flow
            # through LightningIndexerShapeHandler omits layout_key).
            S2 = shapes[1][0]
        elif self.kv_lens is not None and self.layout_key != "PA_BSND":
            # Non-paged (contiguous) KV cache: score each KV position, so the
            # N axis is the KV sequence length.
            S2 = max(self.kv_lens)
        N1 = shapes[0][1]
        N2 = shapes[1][2]
        D = shapes[0][2]
        return B, S1, S2, T, N1, N2, D

    def _count_topk_scalar_rows(self, top_k, S2, N2, active_vec_core):
        if self.q_lens is None:
            return 0
        if self.kv_lens is not None and len(self.kv_lens) == len(self.q_lens):
            topk_rows = sum(q_len for q_len, kv_len in zip(self.q_lens, self.kv_lens) if kv_len >= top_k) * N2
            return min(topk_rows, max(1, active_vec_core // 2))
        effective_s2 = max(self.kv_lens) if self.kv_lens is not None else S2
        if effective_s2 < top_k:
            return 0
        return min(sum(self.q_lens) * N2, max(1, active_vec_core // 2))

    def _one_token_decode_scalar_time(self, B, S2, N2, top_k, tiling_param, clock_freq):
        if self.q_lens is None or max(self.q_lens) != 1:
            return 0
        active_vec_core = min(tiling_param[1].parallel_core_num, B * N2 * 2)
        scalar_cycles = active_vec_core * self.ONE_TOKEN_DECODE_SYNC_CYCLES

        # Source ProcessTopK has a separate topK library path only when
        # validS2Len >= topK. Its histogram/index setup is scalar-like head
        # work per output row and is not captured by the throughput combo.
        topk_rows = self._count_topk_scalar_rows(top_k, S2, N2, active_vec_core)
        topk_buckets = math.ceil(top_k / self.TOPK_BUCKET_SIZE)
        scalar_cycles += topk_rows * topk_buckets * self.TOPK_BUCKET_SCALAR_HEAD_CYCLES
        return scalar_cycles / clock_freq

    def __generate_tiles(self):
        """
        分section生成tile
        """
        tiling = CatlassTiling()
        for section in self.section_list:
            tiles = tiling.generate_tiles(section)
            section.input_tiles = tiles[0]
            section.output_tiles = tiles[1]

    def _uses_source_prefill_schedule(self):
        """Use the arch22 PA prefill task schedule when runtime sequence lengths are available."""
        return (
            self.layout_key == "PA_BSND"
            and self.q_lens is not None
            and max(self.q_lens) > 1
            and self.k < self.INTERNAL_TOPK
        )

    def _source_mte2_time(self, rows, cols, aicore, core_num):
        # The cost-model primitive is Tile based.  This tile represents one
        # source-visible ND->NZ input copy rather than a Catlass L1 tile.
        tile = Tile(
            self.section_list[0], 0, 0, 0, rows, cols, 0,
            self.input_precision, 0,
        )
        return aicore.time_mte2_aic(tile, core_num)

    def _time_source_prefill_aic(self, T, S2, G, N2, D, tiling_param, aicore):
        """Model arch22 LightningIndexer AIC work at the kernel task granularity.

        The PA kernel assigns contiguous ``[S1_BASE_SIZE * G, S2_BASE_SIZE]``
        tasks to AIC cores.  Each task keeps the query resident while walking
        the S2 block and double-buffers MTE2, MTE1, Cube and Fixpipe work.  The
        generic GEMM section model uses 128x128 L1 tiles instead, which starts
        a new three-stage pipeline too often for long prefill requests.
        """
        core_num = tiling_param[0].parallel_core_num
        m_task_size = self.SOURCE_S1_BASE_SIZE * G
        q_lens = self.q_lens if self.q_lens is not None else [T]
        tasks = []

        # Match GetTotalBaseBlockNum / SplitCore: N2, query blocks, then S2
        # blocks.  Retaining each batch boundary matters for a TND prefill.
        for _ in range(N2):
            for q_len in q_lens:
                for m_start in range(0, q_len * G, m_task_size):
                    m_size = min(m_task_size, q_len * G - m_start)
                    for n_start in range(0, S2, self.SOURCE_S2_BASE_SIZE):
                        n_size = min(self.SOURCE_S2_BASE_SIZE, S2 - n_start)
                        tasks.append((m_size, n_start, n_size))

        task_per_core = math.ceil(len(tasks) / core_num)
        core_stats = []
        for core_idx in range(core_num):
            assigned_tasks = tasks[core_idx * task_per_core: (core_idx + 1) * task_per_core]
            operations = []
            stats = {
                ResultKey.MTE2_TIME_AIC: 0.0,
                ResultKey.MTE1_TIME: 0.0,
                ResultKey.CUBE_TIME: 0.0,
                ResultKey.FIXPIPE_TIME: 0.0,
            }

            for m_size, n_start, n_size in assigned_tasks:
                # QueryNd2Nz runs only for the first S2 block of each query
                # task.  KeyNd2NzForPA copies page-sized (128) fragments.
                query_mte2 = self._source_mte2_time(m_size, D, aicore, core_num) if n_start == 0 else 0.0
                key_mte2 = sum(
                    self._source_mte2_time(min(self.SOURCE_L0_BASE_SIZE, n_size - key_start), D, aicore, core_num)
                    for key_start in range(0, n_size, self.SOURCE_L0_BASE_SIZE)
                )

                for m_start in range(0, m_size, self.SOURCE_L0_BASE_SIZE):
                    l0_m = min(self.SOURCE_L0_BASE_SIZE, m_size - m_start)
                    for n_offset in range(0, n_size, self.SOURCE_L0_BASE_SIZE):
                        l0_n = min(self.SOURCE_L0_BASE_SIZE, n_size - n_offset)
                        cube = Cube(l0_m, D, l0_n, self.input_precision)
                        right_tile = Tile(
                            self.section_list[0], 0, 0, 0, l0_n, D, 0,
                            self.input_precision, 1,
                        )
                        mte1_time = aicore.time_mte1(cube, right_tile)
                        cube_time = aicore.time_cube(cube)
                        fixpipe_time = aicore.time_fixpipe(
                            l0_m, l0_n, self.output_precision, core_num,
                        )
                        mte2_time = query_mte2 + key_mte2 if m_start == 0 and n_offset == 0 else 0.0
                        operations.append((mte2_time, mte1_time, cube_time, fixpipe_time))
                        stats[ResultKey.MTE2_TIME_AIC] += mte2_time
                        stats[ResultKey.MTE1_TIME] += mte1_time
                        stats[ResultKey.CUBE_TIME] += cube_time
                        stats[ResultKey.FIXPIPE_TIME] += fixpipe_time

            stats[ResultKey.AIC_TIME] = calculate_tail_blocks_pipeline_time(operations) if operations else 0.0
            stats[ResultKey.CORE_TIME] = stats[ResultKey.AIC_TIME]
            core_stats.append(stats)

        return max(core_stats, key=lambda stat: stat[ResultKey.CORE_TIME])

    def time_predict(self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel, ) -> dict[
        ResultKey, float]:
        """
        在B维度上分了不同的核
        B S1 S2 G N2 D topK
        """
        # 对于[[4096, 64, 128], [1254, 128, 1, 128], [4096, 64], [2], [2], [2, 64]]这样的输入，
        # 其格式为TND、[block_count, block_size, N2, D]、[T,N1]、B、B、[B, >=maxBlockNumPerSeq]
        # NEXT -- 此处S2取的可能不对
        if self.layout is not None:
            # 常见 'layout': {'input':{'q':['t','n','d'],'weights':['t','n'],'index_kv':['b','s','d']},'output':{'result':['t','k']}
            q_layout = self.layout['input']['q']
            weights_layout = self.layout['input']['weights']
            index_kv_layout = self.layout['input']['index_kv']
            result_layout = self.layout['output']['result']
            B = shapes[2][index_kv_layout.index('b')]
            S1 = shapes[0][q_layout.index('t')] // B
            S2 = self.kv_len
            T = S1 * B
            N1 = shapes[0][q_layout.index('n')]
            N2 = 1
            D = shapes[0][q_layout.index('d')]
        else:
            B, S1, S2, T, N1, N2, D = self._get_effective_shape(shapes)
        top_k = self.k
        G = N1 // N2

        base_n = tiling_param[1].n1

        # 实际使用AIC核数为B*N2，AIV核数=AIC核数*2
        self.__generate_sections(tiling_param, T, S2, G, N2, D)
        self.__generate_tiles()

        vec_tiles = self.section_list[1].input_tiles

        max_row_start = max([t.row_start for t in vec_tiles])
        max_col_start = max([t.col_start for t in vec_tiles])
        vec_each_core_process_num = max(1, math.ceil(N2 * S1 / 2))

        # 设定calc combo
        for tile in vec_tiles:
            tile.fused_op = self.__generate_combo(max_row_start, max_col_start, tile, base_n, top_k, G,
                                                  vec_each_core_process_num)

        # 计算CV并行时间
        # The generic AIC tiles are discarded for source-scheduled PA
        # prefill. Retain only the AIV diagnostic pass in that case.
        source_prefill_schedule = self._uses_source_prefill_schedule()
        pipeline_sections = [self.section_list[1]] if source_prefill_schedule else self.section_list
        inter_core_pipe = InterCorePipeline(pipeline_sections, aicore)
        res = inter_core_pipe.calculate_sections_time()
        if source_prefill_schedule:
            source_aic = self._time_source_prefill_aic(T, S2, G, N2, D, tiling_param, aicore)
            for key in (
                    ResultKey.AIC_TIME,
                    ResultKey.MTE2_TIME_AIC,
                    ResultKey.MTE1_TIME,
                    ResultKey.CUBE_TIME,
                    ResultKey.FIXPIPE_TIME,
            ):
                res[key] = source_aic[key]
            # In ProcessMain, the AIV stage is synchronized per source task.
            # Its generic estimate is retained as a diagnostic, but does not
            # extend an AIC-dominated long prefill critical path here.
            res[ResultKey.CORE_TIME] = source_aic[ResultKey.CORE_TIME]
        scalar_time = self._one_token_decode_scalar_time(B, S2, N2, top_k, tiling_param, aicore.arc_config.clock_freq)
        res[ResultKey.CORE_TIME] += scalar_time

        return res
