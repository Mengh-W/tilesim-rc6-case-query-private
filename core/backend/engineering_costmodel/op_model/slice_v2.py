# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import numpy as np

from core.common.entity import DType, ResultKey
from core.common.log_format import logging

# 创建一个日志记录器
logger = logging.getLogger("engineering_costmodel.operator_test.operator_tests")


class Layout:
    def __init__(self, shape, stride=None):
        self.dim = len(shape)
        self.s = shape
        if stride:
            self.d = stride
        else:
            self.make_stride()

    def make_stride(self, form="RowMajor"):
        d = [1 for i in range(self.dim)]
        if form == "RowMajor":
            for i in range((self.dim - 1), 0, -1):
                d[i - 1] = d[i] * self.s[i]
        self.d = d


class SliceV2:
    BLOCK_SIZE = 32
    VL_SIZE = 256
    LAST_DIM_MIN_DATA_SIZE = 1024
    TWO_DIM_MIN_OUTPUT_SIZE = 4096
    SHORT_COPY_ISSUE_CYCLES = 128
    # L2 cache line / GM fetch granularity on 910B: see op_model/swi_glu.py
    # (CANN op_host/swi_glu_tiling.cpp, L2_CACHE_LINE_BYTES = 512). A strided
    # GM read segment that is not 512B-aligned in length amplifies the DRAM
    # traffic up to the next 512B window.
    L2_CACHE_LINE_BYTES = 512

    # 8.3.RC1.alpha001, SliceV2
    def __init__(self, input_precision: DType, output_precision: DType, output_shape, arch="910B",
                 vec_core_num=48, ub_size=None, gm_to_ub_bw=None, ub_to_gm_bw=None, clock_freq=1650, **kwargs):
        self.arch = arch
        self.ub_size = int(ub_size) if ub_size is not None else 192 * 1024
        self.output_shape = output_shape
        self.data_size = input_precision.size
        self.input_precision = input_precision
        self.core_num = vec_core_num
        # arc_config.lookup_bw returns B/us. The classic model below uses B/s.
        self.config_mte2_bw = gm_to_ub_bw * 1e6 if gm_to_ub_bw is not None else None
        self.config_mte3_bw = ub_to_gm_bw * 1e6 if ub_to_gm_bw is not None else None
        self.clock_freq = clock_freq

    @staticmethod
    def _ceil_div(lhs, rhs):
        return (int(lhs) + int(rhs) - 1) // int(rhs)

    @classmethod
    def _ceil_align(cls, value, align=None):
        align = align or cls.BLOCK_SIZE
        return cls._ceil_div(value, align) * align

    def _get_mte2_bw(self, default_gb_s):
        return self.config_mte2_bw if self.config_mte2_bw is not None else default_gb_s * 1024 ** 3

    def _get_mte3_bw(self, default_gb_s):
        return self.config_mte3_bw if self.config_mte3_bw is not None else default_gb_s * 1024 ** 3

    def _cycles_to_us(self, cycles):
        return cycles / self.clock_freq

    def _match_two_dim_small_shape(self):
        """Mirror SliceTiling::CalMaxSplitDim for SLICE_KEY_TWO_DIM_SMALL_SHAPE."""
        if self.dim != 2:
            return False
        last_one_input_dim = self.input_shape[-1]
        last_one_output_dim = self.output_shape[-1]
        last_two_input_dim = self.input_shape[-2]
        last_two_output_dim = self.output_shape[-2]
        return (
            last_one_output_dim * self.data_size < self.VL_SIZE
            and last_two_output_dim == last_two_input_dim
            and self.VL_SIZE * last_two_input_dim < self.core_num * self.ub_size / 4
            and (last_one_output_dim != 1 or last_two_output_dim <= self.LAST_DIM_MIN_DATA_SIZE)
        )

    def _match_all_in_ub_nddma(self):
        """Mirror RunStrideSliceTiling's all-in-UB fallback for small tensors."""
        return self.output_size <= self.LAST_DIM_MIN_DATA_SIZE and self.dim <= 5

    def pre_process(self, input_shape, output_shape):
        self.dim = len(input_shape)
        self.input_shape = input_shape
        self.input_size = int(np.prod(input_shape) * self.data_size)
        self.output_shape = output_shape
        self.output_size = int(np.prod(output_shape) * self.data_size)
        self.step = [1 for i in range(self.dim)]

        self.input_layout = Layout(input_shape)
        self.output_layout = Layout(output_shape)

        # 从右往左第一个切分轴
        cut_axis = self.dim - 1
        single_size = self.data_size
        while (
                cut_axis >= 0
                and self.output_shape[cut_axis] == self.input_shape[cut_axis]
                and self.step[cut_axis] == 1
        ):
            single_size *= output_shape[cut_axis]
            cut_axis -= 1
        if cut_axis >= 0 and self.step[cut_axis] == 1:
            single_size *= output_shape[cut_axis]

        # 如果切分轴是最后一个轴
        if cut_axis == self.dim - 1:
            # 如果Step[-1]!=1，一次搬运的size是End-Start
            if self.step[self.dim - 1] != 1:
                single_size = (
                                      self.input_shape[self.dim - 1] - self.output_shape[self.dim - 1]
                              ) * self.data_size
            else:
                single_size = self.output_shape[self.dim - 1] * self.data_size
        self.cut_axis = cut_axis
        self.single_size = single_size
        self.information = {}  # 包含分支和组件信息

    def mov_out_to_ub(
            self, burst=0, burst_size=0, src_stride=0, dst_stride=0, src_offset=0, dst_offset=0
    ):
        head = 1e-7
        # Strided multi-burst DataCopy: each burst pulls ceil-to-L2-line bytes
        # from GM even though only burst_size are useful (512B fetch
        # granularity, swi_glu.py L2_CACHE_LINE_BYTES). Contiguous bursts
        # (no gap to the next burst) need no amplification.
        if src_stride > burst_size > 0:
            burst_size = self._ceil_align(burst_size, self.L2_CACHE_LINE_BYTES)
        size = burst * burst_size
        if size > 8192:
            self.mte2_bw = self._get_mte2_bw(39)
        else:
            self.mte2_bw = self._get_mte2_bw(20)
        return head + burst * burst_size / self.mte2_bw

    def mov_ub_to_out(
            self, burst=0, burst_size=0, src_stride=0, dst_stride=0, src_offset=0, dst_offset=0
    ):
        head = 1e-7
        self.mte3_bw = self._get_mte3_bw(80)
        return head + burst * burst_size / self.mte3_bw

    def mov_out_to_ub_align(
            self, burst, burst_size=0, src_stride=0, dst_stride=0, src_offset=0, dst_offset=0
    ):
        head = 1e-7
        self.mte2_bw = self._get_mte2_bw(30)
        if burst * burst_size >= 4096:
            head = 8e-8
            self.mte2_bw = self._get_mte2_bw(45)
        return head + burst * burst_size / self.mte2_bw

    def mov_ub_to_out_align(
            self, burst, burst_size=0, src_stride=0, dst_stride=0, src_offset=0, dst_offset=0
    ):
        head = 1e-7
        self.mte3_bw = self._get_mte3_bw(45)
        if burst * burst_size >= 4096:
            head = 8e-8
            self.mte3_bw = self._get_mte3_bw(80)
        return head + burst * burst_size / self.mte3_bw

    def _handle_two_dim_small_shape_case(self):
        """Model SliceTwoDimSmallShape: one DataCopyPad in and one DataCopyPad out per core."""
        last_one_input_dim = self.input_shape[-1]
        last_one_output_dim = self.output_shape[-1]
        last_two_input_dim = self.input_shape[-2]
        last_two_output_dim = self.output_shape[-2]

        input_tail_bytes = last_one_input_dim * self.data_size
        output_tail_bytes = last_one_output_dim * self.data_size
        # Same condition as StrideSliceTiling::SetTwoDimTilingInfo for full-row copy-in.
        if input_tail_bytes < self.VL_SIZE:
            copy_in_burst_len = input_tail_bytes
        else:
            copy_in_burst_len = output_tail_bytes
        copy_out_burst_len = output_tail_bytes

        per_core_rows = max(1, self.ub_size // 4 // self._ceil_align(copy_in_burst_len))
        core_num_by_input = self._ceil_div(last_two_input_dim, per_core_rows)
        core_num_by_output = self._ceil_div(self.output_size, self.TWO_DIM_MIN_OUTPUT_SIZE)
        real_core_num = min(self.core_num, max(core_num_by_input, core_num_by_output))
        blk_tail_factor = last_two_input_dim // real_core_num
        main_core_num = last_two_input_dim % real_core_num
        blk_factor = blk_tail_factor + 1 if main_core_num != 0 else blk_tail_factor

        active_rows_per_core = min(blk_factor, last_two_output_dim)
        read_size_per_core = active_rows_per_core * copy_in_burst_len
        write_size_per_core = active_rows_per_core * copy_out_burst_len
        self.mte2_bw = self._get_mte2_bw(80)
        self.mte3_bw = self._get_mte3_bw(80)
        mte2 = 1e-7 + read_size_per_core / self.mte2_bw
        mte3 = 1e-7 + write_size_per_core / self.mte3_bw
        copy_issue_us = 0
        if copy_out_burst_len < self.VL_SIZE:
            # SliceTwoDimSmallShape uses compact DataCopyPad in/out. For short
            # bursts the byte transfer is tiny, but each active core still pays
            # the CopyPad queue/issue cost that the bandwidth model cannot see.
            # Classic ST passes the profiled block_dim as core_num; use it for
            # issue cost because launched idle/tail cores still execute the
            # early guard and queue setup path.
            copy_issue_core_num = max(real_core_num, self.core_num)
            copy_issue_us = self._cycles_to_us(2 * copy_issue_core_num * self.SHORT_COPY_ISSUE_CYCLES)
        t = mte2 + mte3

        self.information["branch"] = "TwoDimSmallShape"
        self.information["RealCoreNum"] = real_core_num
        self.information["CopyIssueCoreNum"] = max(real_core_num, self.core_num)
        self.information["RowsPerCore"] = active_rows_per_core
        self.information["SingleSize(B)"] = copy_out_burst_len
        self.information["CopyInBurstLen(B)"] = copy_in_burst_len
        self.information["CopyIssue(us)"] = copy_issue_us
        self.information["aiv_mte2_time(us)"] = mte2 * 1e6
        self.information["mte2_BW(GB/s)"] = self.mte2_bw / 1024 ** 3
        self.information["aiv_mte3_time(us)"] = mte3 * 1e6
        self.information["mte3_BW(GB/s)"] = self.mte3_bw / 1024 ** 3
        self.information["aiv_time(us)"] = t * 1e6 + copy_issue_us
        return t + copy_issue_us * 1e-6

    def _handle_all_in_ub_nddma_case(self):
        """Model the source all-in-UB NDDMA path for tiny tensors."""
        self.mte2_bw = self._get_mte2_bw(20)
        self.mte3_bw = self._get_mte3_bw(80)
        mte2 = 1e-7 + self.input_size / self.mte2_bw
        mte3 = 1e-7 + self.output_size / self.mte3_bw
        nddma_loop_num = max(1, int(np.prod(self.output_shape)))
        copy_issue_us = self._cycles_to_us(nddma_loop_num * self.SHORT_COPY_ISSUE_CYCLES)
        t = mte2 + mte3
        self.information["branch"] = "AllInUbNDDMA"
        self.information["SingleSize(B)"] = self.output_size
        self.information["NddmaLoopNum"] = nddma_loop_num
        self.information["CopyIssue(us)"] = copy_issue_us
        self.information["aiv_mte2_time(us)"] = mte2 * 1e6
        self.information["mte2_BW(GB/s)"] = self.mte2_bw / 1024 ** 3
        self.information["aiv_mte3_time(us)"] = mte3 * 1e6
        self.information["mte3_BW(GB/s)"] = self.mte3_bw / 1024 ** 3
        self.information["aiv_time(us)"] = t * 1e6 + copy_issue_us
        return t + copy_issue_us * 1e-6

    def _handle_small_cut_axis_case(self):
        """处理切分轴较小的情况"""
        # VNCHWCONV处理的SingleSize不超过6144B？
        single_size = min(6144, 6144 // self.cut_size * self.cut_size)
        self.information["branch"] = "Small CutAxis"
        # mte2是瓶颈组件
        # mte2搬运模式：Burst=1，BurstSize=CutSize的连续整块数据搬运，搬运SingleSzie//CutSize次
        # 起始地址不对齐似乎不影响带宽
        keep_ratio = self.single_size / max(self.cut_size, self.single_size)
        read_size = self.output_size
        use_original_cut_bw = False
        # Last-dim SliceAiCore keeps a whole small previous-axis group in UB before
        # VNCHWCONV/copy-out; larger previous axes can still be coalesced by group.
        if self.dim >= 3 and self.input_shape[self.cut_axis - 1] <= 2 and keep_ratio >= 0.5:
            read_size = self.input_size
            use_original_cut_bw = (
                    self.input_shape[self.cut_axis - 1] <= 2
                    and keep_ratio >= 0.75
                    and self.single_size > 32
            )
        elif keep_ratio >= 0.5:
            # MTE2 only moves the sliced bytes of each segment: the GM read is a
            # strided burst of single_size per row, not the averaged in+out
            # payload the old heuristic assumed.
            read_size = self.output_size
        elif keep_ratio >= 0.25:
            read_size = self.output_size * 1.5

        self.mte2_bw = 35 * 1024 ** 3
        if use_original_cut_bw:
            self.mte2_bw = 15 * 1024 ** 3
        mte2 = float(max(read_size, single_size) / self.core_num / self.mte2_bw)

        # mte3搬运模式：Burst=1，BurstSize=SingleSize的连续整块数据搬运
        self.mte3_bw = 105 * 1024 ** 3
        mte3 = float(max(self.output_size, single_size) / self.core_num / self.mte3_bw)

        # 一次VNCHWCONV处理16组
        # step只影响VNCHWCONV
        vec_size = 16 * single_size  # B
        # VNCHWCONV only rearranges the kept elements, so the vector work
        # scales with the output payload, not with the (possibly amplified)
        # GM read size.
        outer_loop_per_core = self.output_size / self.core_num / vec_size
        vnchwconv_per_loop = 1.0e-6
        if use_original_cut_bw:
            vnchwconv_per_loop = 1.625e-6
        self.vnchwconv = float(
            outer_loop_per_core * vnchwconv_per_loop
        )  # 1.62 5e-6是一个很粗糙的值，需要测试确认，但目前不知道如何测试VNCHWCONV指令的耗时曲线
        if self.single_size <= 32:
            self.vnchwconv += 5e-6

        # MTE2/MTE3 and the vector pipeline (VNCHWCONV + per-core copy issue,
        # SHORT_COPY_ISSUE_CYCLES per direction) run on independent engines in
        # the SliceAiCore tile loop, so the kernel time is the engine that
        # finishes last, not the serial sum.
        copy_issue_us = self._cycles_to_us(2 * self.core_num * self.SHORT_COPY_ISSUE_CYCLES)
        vec_time = self.vnchwconv + copy_issue_us * 1e-6
        t = max(mte2 + mte3, vec_time)

        self.information["SingleSize(B)"] = single_size
        self.information["EffectiveReadSize(B)"] = read_size
        self.information["UseOriginalCutBw"] = use_original_cut_bw
        self.information["aiv_mte2_time(us)"] = mte2 * 1e6
        self.information["mte2_BW(GB/s)"] = self.mte2_bw / 1024 ** 3
        self.information["aiv_mte3_time(us)"] = mte3 * 1e6
        self.information["mte3_BW(GB/s)"] = self.mte3_bw / 1024 ** 3
        self.information["VNCHWCONV(us)"] = self.vnchwconv * 1e6
        self.information["CopyIssue(us)"] = copy_issue_us
        self.information["VecPipelineTime(us)"] = vec_time * 1e6
        self.information["aiv_time(us)"] = t * 1e6
        return t

    def _calculate_composition_params(self, src_stride_size, outer_loop):
        """计算组合传输参数"""
        outer_loop_per_core = (outer_loop + self.core_num - 1) // self.core_num  # 单核OuterLoop
        burst = self.ub_size // self.single_size  # 一次批量传输的Burst大小
        burst = min(burst, self.input_shape[self.cut_axis - 1])  # Burst不能超过上一个轴的大小
        # DataCopyExtParams burst is not limited to the immediate previous axis for
        # last-dim slice, but tiny previous-axis groups still cap useful coalescing.
        if self.cut_axis == self.dim - 1 and self.input_shape[self.cut_axis - 1] <= 2:
            burst = min(self.ub_size // self.single_size, self.input_shape[self.cut_axis - 1] * 12)
        return outer_loop_per_core, burst

    def _handle_composition_case(self, src_stride_size, outer_loop):
        """处理组合传输情况"""
        outer_loop_per_core, burst = self._calculate_composition_params(src_stride_size, outer_loop)

        single_size = burst * self.single_size  # 一次mte2搬运指令总共的SingleSize
        if burst == 0:
            rounds = 0
        else:
            rounds = outer_loop_per_core // burst  # 多少次mte2搬运指令

        tail_burst = outer_loop_per_core - rounds * burst  # 尾块
        tail_size = tail_burst * self.single_size

        # SrcStride是否对齐512B似乎不影响带宽？
        # 这样计算流水是对的，但不好使，不知道为什么带宽会随着Rounds上升而下降，Cache的命中率似乎在降低
        # A single large aligned BF16/FP16 tail copy reaches the contiguous DataCopy path.
        # It is only truly contiguous when the source stride equals the segment
        # size (no inter-segment gap in GM).
        if (
                rounds == 0
                and tail_size >= 64 * 1024
                and self.data_size <= 2
                and src_stride_size == self.single_size
        ):
            self.mte2_bw = 120 * 1024 ** 3
            self.mte3_bw = 100 * 1024 ** 3
            mte2_time = 1e-7 + tail_size / self.mte2_bw
            mte3_time = 1e-7 + tail_size / self.mte3_bw
        else:
            mte2_time = rounds * self.mov_out_to_ub(
                burst=burst, burst_size=self.single_size, src_stride=src_stride_size
            ) + self.mov_out_to_ub(
                burst=tail_burst, burst_size=self.single_size, src_stride=src_stride_size
            )
            mte3_time = rounds * self.mov_ub_to_out(
                burst=1, burst_size=single_size
            ) + self.mov_ub_to_out(burst=1, burst_size=tail_size)

        # MTE issue / queue-setup cost per active core (one in + one out,
        # SHORT_COPY_ISSUE_CYCLES each, same constant the TwoDimSmallShape
        # branch uses). In the pipelined tile loop this overhead overlaps with
        # the DMA of neighbouring tiles, so it only shows up as a floor when
        # the payload itself is tiny.
        copy_issue_us = self._cycles_to_us(2 * self.core_num * self.SHORT_COPY_ISSUE_CYCLES)
        t = max(mte2_time + mte3_time, copy_issue_us * 1e-6)
        self.information["CopyIssue(us)"] = copy_issue_us
        self.information["branch"] = "Composition"
        self.information["OuterLoopPerCore"] = outer_loop_per_core
        self.information["TailSize"] = tail_size
        self.information["Rounds"] = rounds
        self.information["Burst"] = burst
        self.information["SingleSize(B)"] = single_size
        self.information["aiv_mte2_time(us)"] = mte2_time * 1e6
        self.information["aiv_mte3_time(us)"] = mte3_time * 1e6
        self.information["aiv_time(us)"] = t * 1e6
        return t

    def _handle_32b_aligned_full_loop(self, outer_loop):
        """处理32字节对齐的完整循环"""
        self.information["branch"] = "Full Loop 32B Align"
        single_size = self.single_size
        outer_loop_per_core = (outer_loop + self.core_num - 1) // self.core_num
        mte2_time = outer_loop_per_core * self.mov_out_to_ub_align(
            burst=1, burst_size=single_size
        )
        mte3_time = outer_loop_per_core * self.mov_ub_to_out_align(
            burst=1, burst_size=single_size
        )
        return mte2_time, mte3_time, single_size

    def _handle_non_32b_aligned_full_loop(self, outer_loop):
        """处理非32字节对齐的完整循环"""
        self.information["branch"] = "Full Loop"
        mov_32b = 0
        single_size = (self.single_size // 32) * 32
        outer_loop_per_core = (outer_loop + self.core_num - 1) // self.core_num
        if self.single_size <= 128:
            # The non-32B tail is handled by padded DataCopy, so there is no separate
            # 32B fix-up move for each row.
            head = 4.8e-8
            self.mte2_bw = 30 * 1024 ** 3
            self.mte3_bw = 45 * 1024 ** 3
            mte2_time = outer_loop_per_core * (head + single_size / self.mte2_bw)
            mte3_time = outer_loop_per_core * (head + single_size / self.mte3_bw)
        else:
            mte2_time = (
                    outer_loop_per_core * mov_32b
                    + outer_loop_per_core
                    * self.mov_out_to_ub_align(burst=1, burst_size=single_size)
            )
            mte3_time = (
                    outer_loop_per_core * mov_32b
                    + outer_loop_per_core
                    * self.mov_ub_to_out_align(burst=1, burst_size=single_size)
            )
        return mte2_time, mte3_time, single_size

    def _update_performance_info(self, mte2_time, mte3_time, single_size, t):
        """更新性能信息"""
        self.information["SingleSize(B)"] = single_size
        self.information["aiv_mte2_time(us)"] = mte2_time * 1e6
        self.information["mte2_BW(GB/s)"] = self.mte2_bw / 1024 ** 3
        self.information["aiv_mte3_time(us)"] = mte3_time * 1e6
        self.information["mte3_BW(GB/s)"] = self.mte3_bw / 1024 ** 3
        self.information["aiv_time(us)"] = t * 1e6

    def _time_predict(self, input_shape, output_shape):
        self.pre_process(input_shape, output_shape)

        if self._match_two_dim_small_shape():
            t = self._handle_two_dim_small_shape_case()
            return t * 1e6

        if self._match_all_in_ub_nddma():
            t = self._handle_all_in_ub_nddma_case()
            return t * 1e6

        if self.cut_axis <= 0:
            bw = 100 * 1024 ** 3
            t = self.output_size / self.core_num / bw
            self.information["branch"] = "CutAxis<=0"
            self.information["aiv_mte2_time(us)"] = t * 1e6
            self.information["aiv_mte3_time(us)"] = t * 1e6
            self.information["aiv_time(us)"] = 2 * t * 1e6
            return self.information["aiv_time(us)"]

        # 切分轴之后的Input数据量很小，直接把切分轴之后的数据不做切分整体搬到UB，然后用VNCHWCONV在UB里切分
        self.cut_size = int(np.prod(self.input_layout.s[self.cut_axis:])) * self.data_size
        if self.cut_size < 1536:  # 试出来的边界
            t = self._handle_small_cut_axis_case()
            return t * 1e6

        src_stride_size = self.input_layout.d[self.cut_axis - 1] * self.data_size
        outer_loop = int(np.prod(self.output_shape[: self.cut_axis]))

        # 判断是否满足组合传输条件
        condition1 = self.single_size < self.ub_size
        condition2 = np.prod(self.input_shape[:self.cut_axis]) == outer_loop
        condition3 = (src_stride_size % 32 == 0) and (self.single_size % 32 == 0)

        if condition1 and condition2 and condition3:
            t = self._handle_composition_case(src_stride_size, outer_loop)
            return t * 1e6

        # Burst=1，每回合mte2，mte3传输一个SingleSize
        # 对齐32B
        if self.single_size % 32 == 0:
            mte2_time, mte3_time, single_size = self._handle_32b_aligned_full_loop(outer_loop)
        # 不对齐32B，会先传输一个32B
        else:
            mte2_time, mte3_time, single_size = self._handle_non_32b_aligned_full_loop(outer_loop)

        t = mte2_time + mte3_time
        self._update_performance_info(mte2_time, mte3_time, single_size, t)
        return t * 1e6  # us

    def time_predict(self, shapes: list, tiling_param, aicore):
        core_time = self._time_predict(shapes[0], self.output_shape[0])
        launch_overhead = 1.5
        core_time += launch_overhead  # CPU/AIV task launch overhead
        return {
            ResultKey.CORE_TIME: core_time,
            ResultKey.VEC_TIME: self.information['aiv_time(us)'],
            ResultKey.MTE2_TIME_AIV: self.information['aiv_mte2_time(us)'],
            ResultKey.MTE3_TIME: self.information['aiv_mte3_time(us)'],
            ResultKey.L2_MISS_RATE: 1
        }


if __name__ == "__main__":
    input_shape = [384, 180, 160]
    output_shape = [384, 90, 160]
    s = SliceV2(DType.FP32, DType.FP32, output_shape=output_shape)
    t = s._time_predict(
        input_shape=input_shape,
        output_shape=output_shape
    )
    logger.info("t = %s", t)
    logger.info("S.information = %s", s.information)
