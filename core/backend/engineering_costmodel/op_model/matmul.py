# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import math

from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.common.entity import DType, CoreType, Section, ResultKey, OpState, MemLoc
from core.backend.engineering_costmodel.core.pipeline.inter_core_pipeline import InterCorePipeline
from core.backend.engineering_costmodel.core.tiling_and_core_split.catlass_tiling import CatlassTiling
from core.backend.engineering_costmodel.core.tiling_and_core_split.swizzle_tiling import generate_tiles
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.backend.engineering_costmodel.op_model.basic_operator import BasicOperatorModel
from core.backend.engineering_costmodel.op_model.swi_glu import PER_CORE_DISPATCH_US


MATMUL_V3_BASIC_BLOCK_16 = 16
MATMUL_V3_BASIC_BLOCK_128 = 128
MATMUL_V3_BASIC_BLOCK_256 = 256
MATMUL_V3_BF16_BASE_K = 64
MATMUL_V3_SMALL_SHAPE_THRES = 256

# ND-format output caps baseN at 256 (otherwise the ND2NZ vmuls dstRepeatStride
# exceeds 255 and the instruction can only run with repeat=1).
# Source: ops-nn/matmul/mat_mul_v3/op_host/op_tiling/matmul_v3_base_tiling.cpp
#   MatmulV3BaseTiling::FormulaicBaseBlockTiling():
#     "baseN>=512时, nd2nz vmuls指令dstRepeatStride会大于255, 只能设置repeat为1，指令效率不高
#      if (args_.outFormat == ge::FORMAT_ND && !compileInfo_.supportL0c2out)
#          runInfo_.baseN = std::min(runInfo_.baseN, BASIC_BLOCK_SIZE_256);"
# Classic MatMulV2 always emits FORMAT_ND output and has no L0c2out support on
# 910B4, so the cap applies on both tiling branches below.
MATMUL_ND_BASE_N_CAP = 256

# Concurrent GM streaming saturation point of the 910B4-1 memory subsystem.
# The per-core GM->L1 rate (bandwidth_910B4-1.csv "GM,L1" = 164.9031753 GB/s,
# unit B/us/single core) is a single-core measurement. With several cube cores
# streaming concurrently the aggregate read path saturates instead of scaling
# linearly; the in-repo measured multi-core curves (same csv, "GM,UB"/"UB,GM"
# rows: per-core rate already halves by 2 cores) show the same behaviour for the
# vector paths. MATMUL_AGG_STREAM_SAT is the number of concurrent streams after
# which the aggregate GM/L2 read bandwidth stops growing; beyond it each extra
# core only shrinks the per-core share.
MATMUL_AGG_STREAM_SAT = 6



def _ceil_div(value: int, divisor: int) -> int:
    return math.ceil(value / divisor)


def _ceil_align(value: int, align: int) -> int:
    return _ceil_div(value, align) * align


def _matmul_v3_small_shape_tiling(m: int, k: int, n: int, core_num: int, dtype_size: int):
    """
    Mirror the MatMulV3 host small-shape tiling rules for the fields TileSim uses.

    Source reference:
      DoBasicTiling -> smallBlockNum/smallShape
      FormulateBasicBlockDavid -> baseM/baseN/baseK for supportL12BtBf16
      BalanceBaseBlockTiling -> fallback for non-David small-M formulas
    """
    used_core_num = max(core_num, 1)
    base_m = MATMUL_V3_BASIC_BLOCK_128
    base_n = MATMUL_V3_BASIC_BLOCK_256
    base_k = MATMUL_V3_BF16_BASE_K if dtype_size == 2 else MATMUL_V3_BASIC_BLOCK_128 // dtype_size

    aligned_m = _ceil_align(m, base_m)
    aligned_n = _ceil_align(n, base_n)
    small_block_num = (aligned_m // base_m) * (aligned_n // base_n) < used_core_num
    small_shape = m < MATMUL_V3_SMALL_SHAPE_THRES or n < MATMUL_V3_SMALL_SHAPE_THRES

    if small_block_num:
        m_core = _ceil_div(m, base_m)
        n_core = _ceil_div(n, base_n)
        if m_core <= n_core:
            base_m = _ceil_align(_ceil_div(m, m_core), MATMUL_V3_BASIC_BLOCK_16)
            n_core = max(used_core_num // max(m_core, 1), 1)
            base_n = _ceil_align(_ceil_div(n, n_core), MATMUL_V3_BASIC_BLOCK_16)
        else:
            base_n = _ceil_align(_ceil_div(n, n_core), MATMUL_V3_BASIC_BLOCK_16)
            n_core = _ceil_div(n, base_n)
            m_core = max(used_core_num // max(n_core, 1), 1)
            base_m = _ceil_align(_ceil_div(m, m_core), MATMUL_V3_BASIC_BLOCK_16)
        base_k = _ceil_align(min(base_k, k), MATMUL_V3_BASIC_BLOCK_16)
        return min(base_m, _ceil_align(m, MATMUL_V3_BASIC_BLOCK_16)), min(base_n, MATMUL_ND_BASE_N_CAP), base_k

    if small_shape:
        if m < MATMUL_V3_SMALL_SHAPE_THRES:
            base_m = _ceil_align(m, MATMUL_V3_BASIC_BLOCK_16)
            n_tile = max(n // used_core_num, 1)
            base_n = max(_ceil_align(n_tile, MATMUL_V3_BASIC_BLOCK_16), 1024)
            max_base_n = MATMUL_V3_BASIC_BLOCK_128 * 1024 // (4 * base_m)
            max_base_n = max((max_base_n // MATMUL_V3_BASIC_BLOCK_16) * MATMUL_V3_BASIC_BLOCK_16, MATMUL_V3_BASIC_BLOCK_16)
            base_n = min(base_n, max_base_n)
            n_core = _ceil_div(n, base_n)
            tail_core_num = _ceil_div(n, MATMUL_V3_BASIC_BLOCK_256) % used_core_num if base_n > MATMUL_V3_BASIC_BLOCK_256 else 0
            if n_core % used_core_num < tail_core_num:
                base_n = MATMUL_V3_BASIC_BLOCK_256
            base_k = _ceil_align(min(base_k, k), MATMUL_V3_BASIC_BLOCK_16)
        elif n < MATMUL_V3_SMALL_SHAPE_THRES:
            base_n = _ceil_align(n, MATMUL_V3_BASIC_BLOCK_16)
            base_m = MATMUL_V3_BASIC_BLOCK_128
            base_k = _ceil_align(min(base_k, k), MATMUL_V3_BASIC_BLOCK_16)

    # DoBasicTiling (matmul_v3_base_tiling.cpp:685): baseM/N/K clamped to the
    # actual shape when the core cannot write L0C directly to GM (classic
    # MatMulV2 ND output on 910B4), plus the ND baseN cap above.
    return min(base_m, _ceil_align(m, MATMUL_V3_BASIC_BLOCK_16)), min(base_n, MATMUL_ND_BASE_N_CAP), base_k


def matmul_tiling(m, k, n, core_num, d, input_precision: DType, output_precision: DType):
    tm, tn, tk0, tk1 = 128, 256, 64, 256
    if input_precision == DType.FP32:
        tk0 = 32
        tk1 = 128
    elif input_precision == DType.INT8:
        tk0 = 128
        tk1 = 512

    wh = int(core_num / d)
    if m < 128:
        tm, tn, tk0 = _matmul_v3_small_shape_tiling(m, k, n, core_num, input_precision.size)
        tk1 = tk0

    m_tiles = math.ceil(m / tm)
    h = min(m_tiles, core_num)
    w = wh // h

    if w * h < core_num:
        h = core_num
        w = 1

    tiling = TilingParam(
        m0=tm, n0=tn, k0=tk0,
        m1=tm, n1=tn, k1a=tk1, k1b=tk1,
        swizzle_offset=0,
        swizzle_direction=0,
        w=w, h=h, d=d
    )
    return tiling


class Matmul(BasicOperatorModel):
    # Dynamic aclnnMatmul builds an OpExecutor/MatMul graph before CommonOpExecutorRun.
    # Small-M decode kernels also pay tail scheduling that is not visible in the
    # cube-only InterCorePipeline abstraction.
    DYNAMIC_ACLNN_DISPATCH_US = 6.7
    SMALL_M_SCHED_BASE_US = 10.9
    SMALL_M_TILE_SCHED_US = 0.067
    SMALL_M_K_LOOP_SCHED_US = 0.131
    SMALL_M_N_SPAN_SCHED_US = 3.38
    SMALL_M_K_SPAN_SCHED_US = 0.008
    SMALL_M_OCCUPANCY_DISCOUNT_US = 11.37
    SKINNY_N_PIPELINE_US = 2.0
    AGG_STREAM_SAT = MATMUL_AGG_STREAM_SAT

    def __init__(self, input_precision: DType, output_precision: DType, op_state=None, **kwargs):
        super().__init__("Matmul", CoreType.AIC, input_precision, output_precision)
        self.section_list = None
        self.op_state = op_state

    def _is_dynamic(self) -> bool:
        return self.op_state == OpState.DYNAMIC or self.op_state == OpState.DYNAMIC.value

    def _dynamic_overhead(
        self, m: int, k: int, n: int, tiling_param: TilingParam, arc_config
    ) -> float:
        if not self._is_dynamic():
            return 0

        if m == 1:
            m_cnt = math.ceil(m / tiling_param.m1)
            n_cnt = math.ceil(n / tiling_param.n1)
            tile_cnt = m_cnt * n_cnt
            core_num = max(tiling_param.core_num, 1)
            loop_k = math.ceil(k / tiling_param.k1a)
            return (
                self.SMALL_M_SCHED_BASE_US
                + tile_cnt * self.SMALL_M_TILE_SCHED_US
                + loop_k * self.SMALL_M_K_LOOP_SCHED_US
                + (n / 1024) * self.SMALL_M_N_SPAN_SCHED_US
                + (k / 1024) * self.SMALL_M_K_SPAN_SCHED_US
                - (tile_cnt / core_num) * self.SMALL_M_OCCUPANCY_DISCOUNT_US
            )

        # Net-decode shapes against a fixed 128x128 expert weight (k == n == 128):
        # steady-state decode calls hit the host tiling repo cache
        # (matmul_v3_base_tiling.cpp MatmulV3BaseTiling::GetTilingFromRepo()
        # early return), so host tiling computation is skipped and only the
        # device-side kernel launch remains. Use the repo's structured launch
        # overhead model instead of the flat aclnn dispatch constant:
        #   arc_config.kernel_launch_overhead (910B4-1.yaml: fixed_us=1.0,
        #   per_block_us=0.04) + AiCPU per-core block dispatch
        #   (swi_glu.py PER_CORE_DISPATCH_US) — same access pattern as add.py /
        #   add_rms_norm.py.
        used_cores = max(int(tiling_param.core_num), 1)
        if k == 128 and n == 128:
            overhead = 0.0
            launch_cfg = arc_config.kernel_launch_overhead
            if launch_cfg is not None:
                overhead = (
                    launch_cfg.fixed_us + launch_cfg.per_block_us * used_cores
                )
            return overhead + PER_CORE_DISPATCH_US * used_cores

        overhead = self.DYNAMIC_ACLNN_DISPATCH_US
        if m >= 128 and n <= 128 and k >= 512:
            overhead += self.SKINNY_N_PIPELINE_US
        return overhead

    def __generate_sections(self, m, k, n, tiling_param: list[TilingParam]):
        cube_tiling = tiling_param[0]

        sec = Section(
            bias=0,
            core_type=CoreType.AIC,
            m=m,
            k=k,
            n=n,
            tiling_param=cube_tiling,
            input_precision=self.input_precision,
            output_precision=self.output_precision,
        )
        tile_cnt = math.ceil(m / cube_tiling.m1) * math.ceil(n / cube_tiling.n1)
        sec.tile_round = tile_cnt
        return [sec]

    def __generate_tiles(self, tiling_param: TilingParam):
        """
        分section生成tile
        """

        tiling_func = CatlassTiling().generate_tiles
        if tiling_param.swizzle_offset < 0:
            tiling_func = generate_tiles

        for section in self.section_list:
            tiles = tiling_func(section)
            section.input_tiles = tiles[0]
            section.output_tiles = tiles[1]

    def time_predict(
            self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        """
        matmul算子
        :param shapes:   [M,K,N]
        :param tiling_param: [cube_tiling]
        :param aicore:
        :return:
        """

        ma, ka = shapes[0]
        kb, nb = shapes[1]

        if ka != kb:
            nb, kb = shapes[1]

        if ka != kb:
            raise ValueError("matmul reduce轴维度需要相同！")

        m, k, n = ma, ka, nb

        if tiling_param[0].m0 == 0:
            tiling_param = [matmul_tiling(m, k, n, tiling_param[0].core_num, tiling_param[0].d, self.input_precision, self.output_precision)]

        # 生成section结构
        self.section_list = self.__generate_sections(m, k, n, tiling_param)

        # tiling&分核
        self.__generate_tiles(tiling_param[0])

        # 并行流水时间计算
        inter_core_pipe = InterCorePipeline(self.section_list, aicore)
        res = inter_core_pipe.calculate_sections_time(plot_cv_block=True)

        # 多核并发搬运的访存带宽下限：InterCorePipeline 按单核 GM->L1 带宽
        # (bandwidth_910B4-1.csv "GM,L1"，单核测量值) 计算每个核的 MTE2 时间，
        # 多个 cube 核同时从 GM/L2 拉数据时聚合带宽不再线性扩展（同表
        # "GM,UB"/"UB,GM" 多核曲线同样在少数核后饱和）。取全部输入 tile 的
        # 总读取字节数除以聚合带宽作为整算子时间的结构性下限。
        # 仅作用于 aclnnMatmul 动态路径：经 BatchMatmul/TransposeBatchMatMul
        # 复用的 Matmul 保持原有已校准的流水建模。
        if self._is_dynamic():
            single_core_gm_bw, _ = aicore.arc_config.lookup_bw(MemLoc.GM, MemLoc.L1)
            agg_bw = single_core_gm_bw * self.AGG_STREAM_SAT
            if self.input_precision.size > 2:
                # FP32 操作数走双倍代价通路（910B4-1.yaml cube_config.cube_repeat_cycles
                # 中 FP32:2 / HF32,BF16:1），命中/未命中流量共用同一聚合带宽。
                agg_read_bytes = sum(
                    t.size * t.precision.size
                    for section in self.section_list
                    for t in section.input_tiles
                )
                stream_floor_us = agg_read_bytes / agg_bw
            else:
                # GM 侧（L2 miss）与 L2 命中侧各自受限：命中流量走 L2->L1 单核
                # 269.95 GB/s（csv "L2,L1"），共享 L2 为片上 SRAM，每核端口按
                # 单核速率全速服务；未命中流量走 GM->L1，受内存控制器聚合带宽
                # 限制。除整池下限外，每核的 miss 流量还受“聚合带宽按活跃核数
                # 均分、且不超过单核端口速率”的限制（每核 MTE2 串行搬运），
                # 对应大 N 流水场景下最忙核的串行读时间。
                l2_l1_bw, _ = aicore.arc_config.lookup_bw(MemLoc.L2, MemLoc.L1)
                agg_l2_bw = l2_l1_bw * self.AGG_STREAM_SAT
                miss_bytes = 0.0
                hit_bytes = 0.0
                miss_by_core = {}
                hit_by_core = {}
                tiles_by_core = {}
                for section in self.section_list:
                    for t in section.input_tiles:
                        byte_cnt = t.size * t.precision.size
                        tiles_by_core.setdefault(t.core, set()).add(t.idx_in_section)
                        if t.l2_hit:
                            hit_bytes += byte_cnt
                            hit_by_core[t.core] = hit_by_core.get(t.core, 0.0) + byte_cnt
                        else:
                            miss_bytes += byte_cnt
                            miss_by_core[t.core] = miss_by_core.get(t.core, 0.0) + byte_cnt
                active_cores = max(len(tiles_by_core), 1)
                per_core_us = 0.0
                # 仅当存在单核多 tile（离散 tile 不均衡是物理事实）时才计入每核
                # 串行项；单 tile/核时冷缺失在 FIFO L2 模拟中集中到首个核是仿真
                # 次序产物，真实机器上各核流量近似均匀，由整池下限覆盖。
                if tiles_by_core and max(len(v) for v in tiles_by_core.values()) >= 3:
                    per_core_gm_bw = min(single_core_gm_bw, agg_bw / active_cores)
                    per_core_us = max(
                        miss_by_core.get(c, 0.0) / per_core_gm_bw + hit_by_core.get(c, 0.0) / l2_l1_bw
                        for c in tiles_by_core
                    )
                stream_floor_us = max(miss_bytes / agg_bw, hit_bytes / agg_l2_bw, per_core_us)
            if stream_floor_us > res[ResultKey.CORE_TIME]:
                res[ResultKey.CORE_TIME] = stream_floor_us
                res[ResultKey.AIC_TIME] = stream_floor_us

        dynamic_overhead = self._dynamic_overhead(m, k, n, tiling_param[0], aicore.arc_config)
        res[ResultKey.CORE_TIME] += dynamic_overhead
        res[ResultKey.AIC_TIME] += dynamic_overhead

        return res
