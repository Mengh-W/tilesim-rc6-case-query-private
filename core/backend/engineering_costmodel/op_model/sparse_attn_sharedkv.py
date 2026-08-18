# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import math

from core.common.entity import CycleType, DType, MemLoc, ResultKey, VecOpType
from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.backend.engineering_costmodel.op_model.sparse_flash_attention import SparseFlashAttention
from core.common.log_format import logging

logger = logging.getLogger(__name__)


class SparseAttnSharedkv(SparseFlashAttention):
    def __init__(self, input_precision: DType, output_precision: DType, layout=None, layout_format=None, tail_dim=None,
                 seqused_kv_cmp_window=None, seqused_kv=None, ori_win_left=None, cmp_ratio=None, **kwargs):
        super().__init__(input_precision, output_precision)
        self.layout = layout
        self.layout_format = layout_format
        self.tail_dim = tail_dim
        self.seqused_kv_cmp_window = self._scalar(seqused_kv_cmp_window)
        self.seqused_kv = seqused_kv
        self.ori_win_left = ori_win_left
        self.cmp_ratio = cmp_ratio
        self._unified = dict(kwargs)
        if layout is not None and tail_dim is None:
            raise ValueError("SparseAttnSharedkv should have tail_dim param when layout is not None")

    @staticmethod
    def _scalar(value):
        if isinstance(value, (list, tuple)) and len(value) == 1:
            return value[0]
        return value

    def __parse_shapes(self, shapes: list):
        if self.layout is not None:
            # shape如下：input: [[1, 1, 64, 512], [1, 1159, 512], [1, 1, 128]], output: [[1, 1, 64, 512]]
            # 额外入参如下：{'tail_dim': 64, 'layout': {'input': {'q_up': ['b', 's', 'n', 'd'], 'kv_cache': ['b', 't', 'd'],
            # 以及 'topk_ids': ['b', 's', 'w']}, 'output': {'result': ['b', 's', 'n', 'd']}}, 'layout_format': 'zhanlu'}
            input_layout = self.layout.get('input')
            q_layout = input_layout['q_up']
            kv_layout = input_layout['kv_cache']
            topk_ids_layout = input_layout['topk_ids']
            self.batch = shapes[0][q_layout.index('b')]
            self.seq_len = shapes[0][q_layout.index('s')]
            self.seq_len_kv = shapes[1][kv_layout.index('t')]
            self.heads = shapes[0][q_layout.index('n')]
            self.heads_kv = 1
            self.kv_group = self.heads // self.heads_kv
            self.dim = shapes[0][q_layout.index('d')]
            self.top_k = self.seq_len_kv  # 此处seq_len_kv即为window+compress的结果，是实际处理的token数量
        else:
            # 对于输入shape [[1, 64, 512], [2069, 128, 1, 512], [17, 128, 1, 512], [1, 512], [1, 512], [2], [1], [64], [1024]]
            # 或者 [[1, 64, 512], [2069, 128, 1, 512], [518, 128, 1, 512], [1, 1, 512], [1, 512], [1, 512], [2], [1], [64], [1024]]
            # 第一个输入Q为TND，第二个输入KV为[block_num, block_size, N2, D]
            # 后续输入中，batch取倒数第3个shape的值，tail_dim取倒数第二个shape的值，top_k取最后一个shape的值
            # NEXT -- shape含义目前没有明确资料参考，后续需要确认清楚
            if len(shapes) < 5:
                raise ValueError("SparseAttnSharedkv input size must larger then 5")
            u = self._unified
            self.batch = int(u.get("batch", shapes[-3][0]))
            self.seq_len = int(u.get("seq_len", shapes[0][0] // max(1, self.batch)))
            self.seq_len_kv = self._scalar(u.get("seq_len_kv", None)) or (
                self.seqused_kv_cmp_window
                if self.self.seqused_kv_cmp_window is not None
                else shapes[1][0]
            )
            self.heads = int(u.get("heads", shapes[0][1]))
            self.heads_kv = int(u.get("heads_kv", shapes[1][2]))
            self.kv_group = self.heads // self.heads_kv
            self.dim = int(u.get("dim", shapes[0][2]))
            self.tail_dim = int(u.get("tail_dim", shapes[-2][-1]))
            self.top_k = int(u.get("top_k", shapes[-1][-1]))

    @staticmethod
    def __shape_exists(shapes: list, index: int) -> bool:
        return len(shapes) > index and isinstance(shapes[index], list) and len(shapes[index]) > 0

    def __is_tnd_pa_nd_case(self, shapes: list) -> bool:
        return (
            self.layout is None and
            len(shapes) >= 14 and
            self.__shape_exists(shapes, 0) and len(shapes[0]) == 3 and
            self.__shape_exists(shapes, 1) and len(shapes[1]) == 4
        )

    def __template_mode(self, shapes: list) -> str:
        has_cmp_kv = self.__shape_exists(shapes, 2)
        has_cmp_sparse_indices = self.__shape_exists(shapes, 4)
        if has_cmp_kv and has_cmp_sparse_indices:
            return "SCFA"
        if has_cmp_kv:
            return "CFA"
        return "SWA"

    def __get_batch(self, shapes: list) -> int:
        if isinstance(self.seqused_kv, list) and len(self.seqused_kv) > 0:
            return len(self.seqused_kv)
        if self.__shape_exists(shapes, 7) and shapes[7][0] > 1:
            return shapes[7][0] - 1
        return max(1, shapes[0][0] // max(1, self.seq_len))

    def __seq_used_kv_per_batch(self, batch: int) -> list[int]:
        if isinstance(self.seqused_kv, list) and len(self.seqused_kv) > 0:
            return self.seqused_kv
        seq_len_kv = int(self.seqused_kv if self.seqused_kv is not None else self.seq_len_kv)
        return [seq_len_kv] * batch

    @staticmethod
    def __ceil_div(a: int, b: int) -> int:
        return (a + b - 1) // b

    @staticmethod
    def __dtype_config_value(config_value, dtype: DType, default_dtype: DType = DType.FP32):
        if isinstance(config_value, dict):
            return config_value.get(dtype, config_value.get(default_dtype, next(iter(config_value.values()))))
        return config_value

    def __vec_inst_time(
            self, aicore: AICoreCostModel, op_type: VecOpType, dtype: DType, element_count: int) -> float:
        if element_count <= 0:
            return 0
        repeat_elements = int(self.__dtype_config_value(
            aicore.arc_config.vec_config.vec_size_single_repeat, dtype
        ) / dtype.size)
        repeat_times = self.__ceil_div(element_count, repeat_elements)
        cycles = (
            aicore.arc_config.lookup_vec_cycle(op_type, dtype, CycleType.HEAD_CYCLES) +
            aicore.arc_config.lookup_vec_cycle(op_type, dtype, CycleType.COMPUTING_CYCLES) * repeat_times +
            aicore.arc_config.lookup_vec_cycle(op_type, dtype, CycleType.INTERVAL_CYCLES) *
            max(0, repeat_times - 1)
        )
        return cycles / aicore.arc_config.clock_freq

    def __softmax_flash_v2_vec_time(self, summary: dict[str, float], aicore: AICoreCostModel) -> float:
        if summary["mode"] not in ("SWA", "CFA"):
            return 0

        softmax_elements = int(summary["m_inner_elems"])
        softmax_main_ops = (
            VecOpType.VMULS,   # scale mm1 result by softmaxScale before SoftmaxFlashV2.
            VecOpType.VCGMAX,  # row max in SoftmaxFlashV2.
            VecOpType.VEXP,    # exp(score - max) in SoftmaxFlashV2.
            VecOpType.VCGADD,  # row sum in SoftmaxFlashV2.
        )
        return sum(
            self.__vec_inst_time(aicore, op_type, DType.FP32, softmax_elements)
            for op_type in softmax_main_ops
        )

    def __source_loop_summary(self, shapes: list) -> dict[str, float]:
        mode = self.__template_mode(shapes)
        query_tokens = shapes[0][0]
        head_num = shapes[0][1]
        head_dim = shapes[0][2]
        kv_head_num = max(1, shapes[1][2])
        group_size = max(1, head_num // kv_head_num)
        batch = self.__get_batch(shapes)
        query_per_batch = query_tokens // batch
        seq_used_kv = self.__seq_used_kv_per_batch(batch)
        ori_win_left = self.ori_win_left if self.ori_win_left is not None else 127
        ori_win_right = 0
        cmp_ratio = max(1, self.cmp_ratio if self.cmp_ratio is not None else 1)

        s2_base_size = 512
        m_base_size = group_size if mode == "SCFA" else (256 // group_size) * group_size
        rows_per_gs1 = max(1, m_base_size // group_size)
        sparse_block_count = shapes[4][-1] if mode == "SCFA" else 0

        g_s1_blocks = 0
        s2_loops = 0
        ori_tokens = 0
        cmp_tokens = 0
        m_inner_elems = 0
        m_dim_elems = 0
        cube_work_items = []

        for batch_idx in range(batch):
            act_s1_size = query_per_batch
            act_ori_s2_size = int(seq_used_kv[batch_idx])
            invalid_rows = max(act_s1_size - act_ori_s2_size, 0)
            valid_rows = max(act_s1_size - invalid_rows, 0)
            g_s1_split_num = self.__ceil_div(valid_rows * group_size, m_base_size)

            for g_s1_loop_idx in range(g_s1_split_num):
                g_s1_idx = invalid_rows * group_size + g_s1_loop_idx * m_base_size
                s1_start_idx = g_s1_idx // group_size
                s1_end_idx = min(s1_start_idx + rows_per_gs1 - 1, act_s1_size - 1)
                if s1_start_idx > s1_end_idx:
                    continue

                if mode == "SCFA":
                    ori_mask_left_ref = s1_end_idx
                else:
                    ori_mask_left_ref = s1_start_idx
                ori_mask_right = act_ori_s2_size - act_s1_size + s1_end_idx + ori_win_right
                ori_mask_left = max(act_ori_s2_size - act_s1_size + ori_mask_left_ref - ori_win_left, 0)
                ori_size = max(0, ori_mask_right - ori_mask_left + 1)

                cmp_size = 0
                if mode in ("CFA", "SCFA"):
                    cmp_mask_right = act_ori_s2_size - act_s1_size
                    threshold = max(0, (cmp_mask_right + s1_end_idx + 1) // cmp_ratio)
                    cmp_size = min(sparse_block_count, threshold) if mode == "SCFA" else threshold

                if mode == "SWA":
                    loop_count = self.__ceil_div(ori_size, s2_base_size)
                    chunk_sizes = [min(s2_base_size, max(0, ori_size - i * s2_base_size))
                                   for i in range(loop_count)]
                elif mode == "CFA":
                    if cmp_size == 0:
                        loop_count = self.__ceil_div(ori_size, s2_base_size)
                        chunk_sizes = [min(s2_base_size, max(0, ori_size - i * s2_base_size))
                                       for i in range(loop_count)]
                    else:
                        ori_loop_times = ori_size // s2_base_size
                        mix_loop_times = 0 if ori_size % s2_base_size == 0 else 1
                        chunk_sizes = [s2_base_size] * ori_loop_times
                        if mix_loop_times == 0:
                            cmp_mix_size = 0
                        else:
                            cmp_left_size = s2_base_size - (ori_size - ori_loop_times * s2_base_size)
                            cmp_mix_size = min(cmp_left_size, cmp_size)
                            chunk_sizes.append((ori_size - ori_loop_times * s2_base_size) + cmp_mix_size)
                        cmp_loop_times = self.__ceil_div(max(0, cmp_size - cmp_mix_size), s2_base_size)
                        for i in range(cmp_loop_times):
                            chunk_sizes.append(min(s2_base_size, cmp_size - cmp_mix_size - i * s2_base_size))
                        loop_count = ori_loop_times + mix_loop_times + cmp_loop_times
                else:
                    ori_loop_times = self.__ceil_div(ori_size, s2_base_size)
                    cmp_loop_times = self.__ceil_div(cmp_size, s2_base_size)
                    chunk_sizes = [min(s2_base_size, max(0, ori_size - i * s2_base_size))
                                   for i in range(ori_loop_times)]
                    chunk_sizes.extend(
                        min(s2_base_size, max(0, cmp_size - i * s2_base_size)) for i in range(cmp_loop_times)
                    )
                    loop_count = ori_loop_times + cmp_loop_times

                actual_m = min(m_base_size, max(0, (s1_end_idx - s1_start_idx + 1) * group_size))
                g_s1_blocks += 1
                s2_loops += loop_count
                ori_tokens += ori_size
                cmp_tokens += cmp_size
                m_inner_elems += actual_m * (ori_size + cmp_size)
                m_dim_elems += actual_m * head_dim * loop_count
                cube_work_items.extend((actual_m, chunk_size) for chunk_size in chunk_sizes if chunk_size > 0)

        return {
            "mode": mode,
            "head_dim": head_dim,
            "g_s1_blocks": g_s1_blocks,
            "s2_loops": s2_loops,
            "ori_tokens": ori_tokens,
            "cmp_tokens": cmp_tokens,
            "m_inner_elems": m_inner_elems,
            "m_dim_elems": m_dim_elems,
            "cube_work_items": cube_work_items,
        }

    def __predict_tnd_pa_nd(self, shapes: list, aicore: AICoreCostModel) -> dict[ResultKey, float]:
        summary = self.__source_loop_summary(shapes)
        mode = summary["mode"]
        m_inner_elems = summary["m_inner_elems"]
        m_dim_elems = summary["m_dim_elems"]

        gm_to_ub_bw, _ = aicore.arc_config.lookup_bw(MemLoc.GM, MemLoc.UB, aicore.arc_config.core_config.vec_core_num)
        ub_to_gm_bw, _ = aicore.arc_config.lookup_bw(MemLoc.UB, MemLoc.GM, aicore.arc_config.core_config.vec_core_num)

        mm1_workspace_bytes = m_inner_elems * DType.FP32.size
        vec1_workspace_bytes = m_inner_elems * DType.FP16.size
        mm2_workspace_bytes = m_dim_elems * DType.FP32.size
        vec2_workspace_bytes = m_dim_elems * DType.FP32.size

        mte2_aiv = (mm1_workspace_bytes + vec1_workspace_bytes + mm2_workspace_bytes) / gm_to_ub_bw
        mte3 = (mm1_workspace_bytes + vec1_workspace_bytes + mm2_workspace_bytes + vec2_workspace_bytes) / ub_to_gm_bw
        memory_time = max(mte2_aiv, mte3)

        cube_repeat = aicore.arc_config.cube_config.cube_repeat_cycles.get(self.input_precision)
        if cube_repeat is None:
            cube_repeat = aicore.arc_config.cube_config.cube_repeat_cycles.get(DType.BF16)
        basic_m, basic_k, basic_n = aicore.arc_config.cube_config.cube_throughput.get(self.input_precision)
        cube_repeats_mm1 = 0
        cube_repeats_mm2 = 0
        for actual_m, inner_size in summary["cube_work_items"]:
            cube_repeats_mm1 += (
                self.__ceil_div(actual_m, basic_m) *
                self.__ceil_div(summary["head_dim"], basic_k) *
                self.__ceil_div(inner_size, basic_n)
            )
            cube_repeats_mm2 += (
                self.__ceil_div(actual_m, basic_m) *
                self.__ceil_div(inner_size, basic_k) *
                self.__ceil_div(summary["head_dim"], basic_n)
            )
        mm1_time = cube_repeats_mm1 * cube_repeat / aicore.arc_config.clock_freq
        mm2_time = cube_repeats_mm2 * cube_repeat / aicore.arc_config.clock_freq
        cube_time = max(mm1_time, mm2_time)

        vec_size_single_repeat = self.__dtype_config_value(
            aicore.arc_config.vec_config.vec_size_single_repeat, DType.FP32
        )
        vec2_lightweight_time = summary["s2_loops"] * summary["head_dim"] / (
            vec_size_single_repeat / DType.FP32.size
        ) / aicore.arc_config.clock_freq
        vec_time = max(vec2_lightweight_time, self.__softmax_flash_v2_vec_time(summary, aicore))

        if mode == "CFA":
            core_time = mte2_aiv + mte3 + max(cube_time, vec_time)
        elif mode == "SCFA":
            core_time = max(cube_time, vec_time)
        else:
            core_time = max(cube_time, memory_time, vec_time)

        res = {key: 0 for key in ResultKey.time_keys()}
        res[ResultKey.L2_MISS_RATE] = 0
        res[ResultKey.CORE_TIME] = core_time
        res[ResultKey.AIC_TIME] = max(cube_time, memory_time)
        res[ResultKey.AIV_TIME] = max(vec_time, memory_time)
        res[ResultKey.CUBE_TIME] = cube_time
        res[ResultKey.VEC_TIME] = vec_time
        res[ResultKey.MTE2_TIME_AIV] = mte2_aiv
        res[ResultKey.MTE3_TIME] = mte3
        res[ResultKey.AIC_TOTAL_MKN] = (summary["ori_tokens"] + summary["cmp_tokens"]) * summary["head_dim"]
        res[ResultKey.AIV_TOTAL_CYCLES] = math.ceil(vec_time * aicore.arc_config.clock_freq)
        return res

    def time_predict(self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel, sfa_shape=True) -> \
            dict[ResultKey, float]:
        self.__parse_shapes(shapes)
        if self.__is_tnd_pa_nd_case(shapes):
            return self.__predict_tnd_pa_nd(shapes, aicore)
        return super().time_predict(shapes, tiling_param, aicore, False)
