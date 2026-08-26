# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import math

from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.common.entity import DType, CoreType, Section, ResultKey, OpState
from core.backend.engineering_costmodel.core.pipeline.inter_core_pipeline import InterCorePipeline
from core.backend.engineering_costmodel.core.tiling_and_core_split.catlass_tiling import CatlassTiling
from core.backend.engineering_costmodel.core.tiling_and_core_split.swizzle_tiling import generate_tiles
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.backend.engineering_costmodel.op_model.basic_operator import BasicOperatorModel


MATMUL_V3_BASIC_BLOCK_16 = 16
MATMUL_V3_BASIC_BLOCK_128 = 128
MATMUL_V3_BASIC_BLOCK_256 = 256
MATMUL_V3_BF16_BASE_K = 64
MATMUL_V3_SMALL_SHAPE_THRES = 256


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
        return base_m, base_n, base_k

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

    return base_m, base_n, base_k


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

    def __init__(self, input_precision: DType, output_precision: DType, op_state=None, **kwargs):
        super().__init__("Matmul", CoreType.AIC, input_precision, output_precision)
        self.section_list = None
        self.op_state = op_state

    def _is_dynamic(self) -> bool:
        return self.op_state == OpState.DYNAMIC or self.op_state == OpState.DYNAMIC.value

    def _dynamic_overhead(self, m: int, k: int, n: int, tiling_param: TilingParam) -> float:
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
        dynamic_overhead = self._dynamic_overhead(m, k, n, tiling_param[0])
        res[ResultKey.CORE_TIME] += dynamic_overhead
        res[ResultKey.AIC_TIME] += dynamic_overhead

        return res
