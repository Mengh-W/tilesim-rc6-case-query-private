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


def _default_matmul_tiling(m, k, n, core_num, d, input_precision: DType, output_precision: DType):
    """Delegate to the shared CANN MatMulV3-mirrored host tiling.

    Source reference (matmul.py::_matmul_v3_small_shape_tiling):
      CANN ops-nn matmul op_host DoBasicTiling -> smallBlockNum/smallShape,
      FormulateBasicBlockDavid -> baseM/baseN/baseK, BalanceBaseBlockTiling.
    The legacy TransposeBatchMatMul fallback tiled m<128 as (m, 16, 32, 32),
    fragmenting one GEMM into 128+ pieces; the real kernel follows the
    MatMulV3 host rules with 16-aligned basic blocks.
    """
    tiling = matmul_tiling(m, k, n, core_num, d, input_precision, output_precision)
    # After the batch split, one batch's GEMM owns core_num cores. The David
    # small-M formula can yield baseN >= n (a single m*n tile), which leaves
    # the sibling cores idle (CANN batch matmul balances n blocks over the
    # cores assigned to one batch). Shrink baseN so the n tiles can cover
    # the assigned cores, keeping 16-alignment.
    if core_num > 1:
        tiles = math.ceil(m / tiling.m1) * math.ceil(n / tiling.n1)
        if tiles < core_num:
            balanced_n = math.ceil(n / core_num)
            balanced_n = math.ceil(balanced_n / 16) * 16
            tiling.n0 = balanced_n
            tiling.n1 = balanced_n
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
        if tiling_param[0].m0 == 0:
            # Tile the per-batch GEMM with the cores actually assigned to one
            # batch (tiling.core_num after the batch split above), not the
            # whole-chip core count.
            matmul_tiling_param = [_default_matmul_tiling(
                m, k, n, tiling.core_num, tiling.d, self.input_precision, self.output_precision)]
        # 并发竞争：所有并发核同时流式读GM，每核可用GM->L1带宽按csv自身的
        # 核数索引降速曲线折减；同时把真实并发核数传给查表（当前csv的
        # GM->L1行核数无关，parallel_core_num设置为并发核数是语义正确的）。
        gm_l1_scale = _gm_l1_contention_scale(aicore.arc_config, concurrent_cores)
        contended_aicore = copy.copy(aicore)
        contended_aicore.arc_config = _GmContentionArcConfig(aicore.arc_config, gm_l1_scale)
        for tp in matmul_tiling_param:
            if tp is not tiling_param[0]:
                tp.parallel_core_num = concurrent_cores
        res = matmul.time_predict([[m, k], [k, n]], matmul_tiling_param, contended_aicore)

        for key in ResultKey.time_keys():
            if key in res:
                res[key] *= batch_num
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
