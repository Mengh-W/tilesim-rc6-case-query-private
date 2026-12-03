# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math

from core.arch.performance import BandwidthRequest
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import CoreType, MemLoc, CoreUnit
from core.common.tile_op_enum import TileOpCode, TileOpType


# 逐 survivor 散写：每 survivor 一次 4B 随机 GM 写（pkt_param 小包惩罚）+ 标量开销。
# 由慢路径实测反推：384×136605×(4B/小包bw + SCATTER_SCALAR_CYCLES/clock) + 固定阶段 ≈ 280ms。
# SCATTER_SCALAR_CYCLES 含地址计算 / 比较 / 分支 / S↔MTE3 屏障等待；初值 7.0，按实测标定微调。
SCATTER_SCALAR_CYCLES = 7.0


@tile_op_handler(opcode=TileOpCode.SCATTER, op_type=TileOpType.PLAIN)
def plain_scatter(tile_op: TileOpEntity) -> TileOpLatency:
    """逐 survivor 随机 GM 散写代价模型（ApplyTopKTopPCustom 性能缺陷核心）。

    真实 kernel (ScatterCumtomImpl) 对每个 survivor 执行一次 4B DataCopyPad 到 GM 随机地址，
    并伴随 S↔MTE3 屏障，导致：
      1) 4B 小包写通过 BandwidthRequest 命中小包带宽惩罚；
      2) 屏障 + 标量地址计算使散写无法跨核 / 向量化并行 -> 等效串行。

    本原语按「全量 survivor 数 × 每 survivor 开销」一次性计费（task 以 grid=(1,) 串行执行，
    复现「无有效并行」缺陷）。小包带宽项通过微架构 BandwidthPredictor 查询。
    """
    arc_config = tile_op.context.arc_config
    src_tile = tile_op.i_operand[0]
    dtype = src_tile.data_type_str
    n = math.prod(src_tile.shape)                       # rows × survivors

    element_bytes = dtype.size
    # 4B 小包随机写的有效带宽（pkt_param 驱动；未启用小包建模时退化为 bulk 带宽）
    pkt_size = element_bytes if tile_op.context.enable_small_pkt_bw else 1024 * 1024
    # This TileOp models a single serialized scatter task, not a multi-core bulk copy.
    core_count = 1
    prediction = arc_config.performance.predict_bandwidth(
        BandwidthRequest(1, pkt_size, MemLoc.UB, MemLoc.GM, CoreType.AIV, core_count)
    )
    small_bw = prediction.bandwidth / core_count
    store_latency = n * element_bytes / small_bw        # 串行小包存储

    # 每 survivor 标量开销（地址计算 / 比较 / 分支 / 屏障等待）
    scalar_latency = n * SCATTER_SCALAR_CYCLES / arc_config.aiv_clock_freq

    latency = store_latency + scalar_latency
    cycles = latency * arc_config.aiv_clock_freq
    return TileOpLatency(
        latency=latency,
        unit_latency={CoreUnit.AIV_MTE3: latency},
        cycles=cycles,
    )
