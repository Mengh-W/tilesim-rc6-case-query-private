# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import copy
import math

from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.common.entity import DType, CoreType, ResultKey, MemLoc
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.backend.engineering_costmodel.op_model.matmul import Matmul, matmul_tiling
from core.backend.engineering_costmodel.op_model.basic_operator import BasicOperatorModel
from core.config.arc_spec import BandwidthMode
from core.common.log_format import logging

# 创建一个日志记录器
logger = logging.getLogger(__name__)


def _cann_calc_base_mn(m, k, n, core_num, dtype_size):
    """Port of CANN BatchMatmulV3BaseTiling::CalcBaseMN (+ TuneBaseMN pick).

    Source: matmul/batch_mat_mul_v3/op_host/op_tiling/
    batch_mat_mul_v3_base_tiling.cpp, static CalcBaseMN / TuneBaseMKN.
    TransposeBatchMatMul is hosted by the BatchMatMulV3 tiling (node type
    special-cased at ~line 345), so its (baseM, baseN) follow CalcBaseMN:
      - getBestBaseM(!transX1): maxM = 1024B/dtype (k >= 32), mTimes split,
        CeilAlign(singleTimeM, BLOCK_CUBE=16) -> baseM = ceil_align(m, 16)
      - getBestBaseN(!transX2): bestBaseN = min(NextPower2(n), 2048B/dtype),
        capped by the L0C limit min(LastPower2(32768/baseM), bestBaseN)
    For baseM <= 32 the L0C cap stays >= 1024, so n <= 1024 yields a single
    n block (one core streams the whole B operand); for baseM >= 48 the cap
    drops to 512 and B splits into per-core column slices.
    """
    def next_pow2(v):
        p = 1
        while p < v:
            p <<= 1
        return p

    def last_pow2(v):
        p = 1
        while p * 2 <= v:
            p <<= 1
        return p

    max_m = 1024 // dtype_size  # k >= 32 -> 1024B limit
    m_times = math.ceil(m / max_m)
    base_m = math.ceil(math.ceil(m / m_times) / 16) * 16
    min_base_n = max(min(32768 // dtype_size // base_m, 512 // dtype_size), 32)
    max_base_n = 2048 // dtype_size  # transX2 == False
    best_base_n = max(min(next_pow2(n), max_base_n), 16)
    cand = best_base_n
    while cand >= min_base_n:
        if n % cand == 0:
            break
        if math.ceil(n / cand) * cand < math.ceil(n / best_base_n) * best_base_n:
            best_base_n = cand
        cand >>= 1
    return base_m, min(last_pow2(32768 // base_m), best_base_n)


def _default_matmul_tiling(m, k, n, core_num, d, input_precision: DType, output_precision: DType):
    """Single-n-block CANN tiling for the small-m TransposeBatchMatMul.

    When the CANN BatchMatMulV3 host blocks (CalcBaseMN above) cover n in a
    single block (baseN >= n, i.e. baseM <= 32 for n <= 1024), the real
    kernel runs ONE cube core per batch and streams the whole B operand
    through L2 (DoL2CacheAndCalOrderTiling tileL2cacheTiling; singleCoreK =
    kValue full-K streaming, batch_mat_mul_v3_base_tiling.cpp:529-531).
    The legacy fallback below (existing calibrated code) balances n tiles
    over all cores and stays in charge otherwise.
    """
    base_m, base_n = _cann_calc_base_mn(m, k, n, core_num, input_precision.size)
    if base_n < n or core_num <= 1:
        # legacy balanced path (existing fitted behavior stays)
        tiling = matmul_tiling(m, k, n, core_num, d, input_precision, output_precision)
        if core_num > 1:
            tiles = math.ceil(m / tiling.m1) * math.ceil(n / tiling.n1)
            if tiles < core_num:
                balanced_n = math.ceil(n / core_num)
                balanced_n = math.ceil(balanced_n / 16) * 16
                tiling.n0 = balanced_n
                tiling.n1 = balanced_n
        return tiling
    tiling = matmul_tiling(m, k, n, core_num, d, input_precision, output_precision)
    tiling.m0 = base_m
    tiling.m1 = base_m
    tiling.n0 = base_n
    tiling.n1 = base_n
    # DoCommonTiling depthA1/stepKa with L1 512KB (910B4-1.yaml) gives a
    # k-depth >= 128 elements for these blocks, so the stream advances in
    # 256-element k steps (matmul.py non-small-shape default k1a=256).
    tiling.k0 = 64
    tiling.k1a = 64
    tiling.k1b = 64
    return tiling


class _GmContentionArcConfig:
    """Delegate arc_config that degrades the per-core GM->L1 bandwidth.

    The whole batch group runs concurrently on the chip: every core streams
    its GM slice at the same time, so the per-core GM read bandwidth follows
    the concurrency degradation curve of the bandwidth csv itself. The csv
    only carries a core-indexed curve for the GM->UB hop (used the same way
    by aicore_costmodel.time_mte2_aiv), while GM->L1 is a single
    core-independent row; scale that row by bw(GM,UB,N)/bw(GM,UB,1) taken
    from the same csv -- no new fitted constant is introduced.
    """

    def __init__(self, inner, gm_l1_scale: float):
        self._inner = inner
        self._gm_l1_scale = gm_l1_scale

    def lookup_bw(self, src_mem: MemLoc, dst_mem: MemLoc, core_num: int = -1,
                  pkt_size: int = -1, mode: BandwidthMode = BandwidthMode.NORMAL):
        bw, is_small_pkt = self._inner.lookup_bw(src_mem, dst_mem, core_num, pkt_size, mode)
        if self._gm_l1_scale < 1.0 and src_mem == MemLoc.GM and dst_mem == MemLoc.L1:
            bw *= self._gm_l1_scale
        return bw, is_small_pkt

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _gm_l1_contention_scale(arc_config, concurrent_cores: int) -> float:
    """Per-core GM->L1 degradation under N-way concurrency, read from the
    csv's own core-indexed GM read curve: bw(GM,UB,N) / bw(GM,UB,1)."""
    if concurrent_cores <= 1:
        return 1.0
    try:
        bw_n, _ = arc_config.lookup_bw(MemLoc.GM, MemLoc.UB, concurrent_cores)
        bw_1, _ = arc_config.lookup_bw(MemLoc.GM, MemLoc.UB, 1)
    except KeyError:
        return 1.0
    if bw_1 <= 0:
        return 1.0
    return min(1.0, bw_n / bw_1)


class _BStreamViaL2AICore:
    """Delegate AICoreCostModel that streams the B operand from L2.

    In the single-n-block regime the only active cube core reads the whole
    B[k, n] operand; B is the shared/reused operand that CANN's L2 cache
    tiling keeps resident (DoL2CacheAndCalOrderTiling -> tileL2cacheTiling,
    batch_mat_mul_v3_base_tiling.cpp:242-303), so its GM->L1 stream runs at
    the csv L2->L1 bandwidth row rather than the core-independent GM->L1
    row. A-tiles (input_bias == 0) keep the plain GM->L1 path.
    """

    def __init__(self, inner):
        self._inner = inner

    def time_mte2_aic(self, tile, core_num):
        if getattr(tile, "input_bias", None) == 1 and tile.l1_hit != 1:
            data_volume = tile.size * tile.precision.size
            l2_bw, _ = self._inner.arc_config.lookup_bw(MemLoc.L2, MemLoc.L1, core_num)
            delta_hit = 3e-3  # aicore_costmodel.time_mte2_aic hit delta
            return delta_hit + data_volume / l2_bw
        return self._inner.time_mte2_aic(tile, core_num)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class TransposeBatchMatMul(BasicOperatorModel):
    def __init__(self, input_precision: DType, output_precision: DType, output_shape, **kwargs):
        super().__init__("TransposeBatchMatMul", CoreType.AIC, input_precision, output_precision)
        self.section_list = None
        self.output_shape = output_shape
        self.scalar = 8
        self.transpose_x1 = False
        self.transpose_out = False

    def _parse_shapes(self, shapes: list):
        if len(shapes[0]) != 3 or len(shapes[1]) != 3:
            raise ValueError("TransposeBatchMatMul input and output dim must be 3")

        if shapes[0][0] != shapes[1][0]:
            # 第一维不相等，说明input_0的batch和m维度交换了位置
            shapes[0][0], shapes[0][1] = shapes[0][1], shapes[0][0]
            self.transpose_x1 = True

        batch_num, m, k = shapes[0]
        batch_num_b, kb, n = shapes[1]
        if batch_num != batch_num_b:
            raise ValueError("batch dim not match")
        if k != kb:
            raise ValueError("k dim not match")

        if self.output_shape[0][1] == batch_num:
            self.transpose_out = True

        return batch_num, m, k, n

    def time_predict(self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel) -> dict[
        ResultKey, float]:
        """
        TransposeBatchMatMul算子
        :param shapes:   A[batch, m, k], B[batch, k, n]
        :param tiling_param: [cube_tiling]
        :param aicore:
        :return:
        """
        batch_num, m, k, n = self._parse_shapes(shapes)

        # batch 分核
        tiling = copy.copy(tiling_param[0])
        total_cores = tiling.core_num
        # 整片同时流式访问GM的核数：batch>=核数时所有核都在跑batch；
        # 否则 batch_num * core_per_batch 个核并发（剩余核空闲）。
        concurrent_cores = min(batch_num, total_cores)
        if batch_num < total_cores:
            concurrent_cores = batch_num * (total_cores // batch_num)
        if batch_num >= tiling.core_num:
            # 单核计算的batch数量
            batch_per_core = math.ceil(batch_num / tiling.core_num)
            batch_num = batch_per_core
            tiling.core_num = 1
            tiling.w = 1
            tiling.h = 1
        else:
            # 单个batch有多少核
            core_per_batch = tiling.core_num // batch_num
            batch_num = 1
            tiling.core_num = core_per_batch
            tiling.w = core_per_batch
            tiling.h = 1

        matmul = Matmul(self.input_precision, self.output_precision)
        matmul_tiling_param = tiling_param
        single_n_block = False
        if tiling_param[0].m0 == 0:
            # Tile the per-batch GEMM with the cores actually assigned to one
            # batch (tiling.core_num after the batch split above), not the
            # whole-chip core count.
            matmul_tiling_param = [_default_matmul_tiling(
                m, k, n, tiling.core_num, tiling.d, self.input_precision, self.output_precision)]
            single_n_block = matmul_tiling_param[0].n1 >= n
        # 并发竞争：所有并发核同时流式读GM，每核可用GM->L1带宽按csv自身的
        # 核数索引降速曲线折减；同时把真实并发核数传给查表（当前csv的
        # GM->L1行核数无关，parallel_core_num设置为并发核数是语义正确的）。
        gm_l1_scale = _gm_l1_contention_scale(aicore.arc_config, concurrent_cores)
        contended_aicore = copy.copy(aicore)
        contended_aicore.arc_config = _GmContentionArcConfig(aicore.arc_config, gm_l1_scale)
        if single_n_block:
            # single cube core per batch: B streams L2->L1 (see
            # _BStreamViaL2AICore), and no cross-core GM contention applies.
            contended_aicore = _BStreamViaL2AICore(aicore)
        for tp in matmul_tiling_param:
            if tp is not tiling_param[0]:
                tp.parallel_core_num = concurrent_cores
        res = matmul.time_predict([[m, k], [k, n]], matmul_tiling_param, contended_aicore)

        for key in ResultKey.time_keys():
            if key in res:
                res[key] *= batch_num
        if single_n_block:
            # DoCommonTiling double-buffers the A/B L1 queues (depthA1 =
            # (totalL1Size/2/dtypeSize/(baseM*baseK)/4)*4 >= 2, likewise
            # depthB1; batch_mat_mul_v3_base_tiling.cpp:495-500), and the
            # single-n-block kernel streams full-K through those queues
            # (singleCoreK = kValue, line 531). With >= 2 buffers the three
            # independent engines pipeline at the slowest stream rate, so
            # the core time is the engine maximum plus the fixpipe store,
            # not the serial sum the generic pipeline produces.
            streamed = max(
                res.get(ResultKey.MTE1_TIME, 0.0),
                res.get(ResultKey.MTE2_TIME_AIC, 0.0),
                res.get(ResultKey.CUBE_TIME, 0.0),
            )
            streamed += res.get(ResultKey.FIXPIPE_TIME, 0.0)
            for key in (ResultKey.CORE_TIME, ResultKey.AIC_TIME):
                if key in res and res[key] > streamed:
                    res[key] = streamed
        if self.transpose_x1:
            # Only the x1 (A) operand is transposed: its ND->NZ / strided
            # read costs ~3x a contiguous load. The legacy code multiplied
            # the whole MTE2 (dominated by the non-transposed B) by 3.
            a_traffic_share = (m * k) / (m * k + k * n)
            mte2_transpose_time = res[ResultKey.MTE2_TIME_AIC] * a_traffic_share * 2
            res[ResultKey.MTE2_TIME_AIC] += mte2_transpose_time
            res[ResultKey.CORE_TIME] += mte2_transpose_time
            res[ResultKey.AIC_TIME] += mte2_transpose_time
        if self.transpose_out:
            fixpipe_transpose_time = res[ResultKey.FIXPIPE_TIME] * 2
            res[ResultKey.FIXPIPE_TIME] += fixpipe_transpose_time
            res[ResultKey.CORE_TIME] += fixpipe_transpose_time
            res[ResultKey.AIC_TIME] += fixpipe_transpose_time
        res[ResultKey.CORE_TIME] += self.scalar
        res[ResultKey.AIC_TIME] += self.scalar
        # The legacy 0.3085*m+32 additive fit compensated the deprecated
        # (m, 16, 32, 32) small-m tiling; with the CANN MatMulV3-mirrored
        # tiling above it is structurally covered, so it is dropped.
        res[ResultKey.CORE_TIME] = max(res[ResultKey.CORE_TIME], 13.85)
        return res
