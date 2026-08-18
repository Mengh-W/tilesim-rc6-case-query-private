# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import math

from core.common.entity import CoreType, VecOpType, DType, ResultKey, Section, TensorData, MemLoc, PipeAnaConfig, \
    CoreUnit
from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.backend.engineering_costmodel.core.pipeline.aiv_pipeline import AIVPipeline
from core.backend.engineering_costmodel.core.pipeline.util import calculate_tail_blocks_pipeline_time
from core.backend.engineering_costmodel.core.tiling_and_core_split.catlass_tiling import CatlassTiling
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.backend.engineering_costmodel.core.vector_op import VectorBasicOp
from core.backend.engineering_costmodel.op_model.basic_operator import BasicOperatorModel
from core.common.log_format import logging
from core.backend.engineering_costmodel.utils import binocular_op_shape_parse

# 创建一个日志记录器
logger = logging.getLogger(__name__)

# ---- CANN 源码常量 (ascendc include 树, /Users/wangxingkai/WorkBuddy/2026-08-10-20-32-39) ----
# basic_api/impl/utils/kernel_utils_constants.h:
#   const uint32_t TMP_UB_SIZE = 8 * 1024;            (字节, 单块搬入 UB 的临时缓冲粒度)
#   const uint32_t TOTAL_L0B_SIZE = 64 * 1024;        (字节)
# basic_api/interface/kernel_struct_data_copy.h / kernel_operator_data_copy_impl.h:
#   ONE_BLK_SIZE = 32 字节 (DataCopy 突发对齐粒度)
# highlevel_api/impl/pad/broadcast/broadcast_v220_impl.h:
#   BRCB_ONE_SIZE = 8, TwoDimBroadCastLastDim 按 256 元素向量块(Brcb)展开广播操作数,
#   每个数据块级处理伴随 PipeBarrier<PIPE_V>()。
# basic_api/impl/dav_c220/kernel_operator_vec_binary_impl.h:
#   vadd 仅支持 half/float/int16/int32 —— BF16 加法必须经过 BF16->F32、VADD、F32->BF16 三段流水。
_TMP_UB_SIZE = 8 * 1024        # TMP_UB_SIZE
_STREAM_THRESHOLD = 64 * 1024  # TOTAL_L0B_SIZE: 单核 chunk 超过该规模后 MTE 描述符流水吃满, 进入带宽饱和态
_ONE_BLK_SIZE = 32
_BCAST_TILE_BYTES = 2048       # 64 * ONE_BLK_SIZE: 广播路径按 2KB 块处理 (Brcb 8 元素/块 x 256 元素向量块)


def _flat_elements(shape: list) -> int:
    cnt = 1
    for d in shape:
        cnt *= int(d)
    return cnt


class AddModel(BasicOperatorModel):
    def __init__(self, input_precision: DType, output_precision: DType, **kwargs):
        super().__init__(
            "aclnn_add_add_add", CoreType.AIV, input_precision, output_precision
        )
        self.section_list = None
        self.row = "row"
        self.col_other = "col_other"
        self.col = "col"
        if input_precision == DType.BF16:
            self._generate_op_bf16()
        else:
            self._generate_op_fp32()

    def _generate_op_fp32(self):
        input_x = TensorData("input_x", DType.FP32, [self.row, self.col], MemLoc.GM)
        s_mul_other = TensorData("s_mul_other", DType.FP32, [self.row, self.col], MemLoc.UB)
        out = TensorData("out", DType.FP32, [self.row, self.col], MemLoc.GM)
        self.add_op = [VectorBasicOp(VecOpType.AXPY, [input_x, s_mul_other], [out], pipe_barrier=False)]

    def _generate_op_bf16(self):
        input_x = TensorData("input_x", DType.BF16, [self.row, self.col], MemLoc.GM)
        input_other = TensorData("input_other", DType.BF16, [self.row, self.col_other], MemLoc.GM)
        input_x_ub = TensorData("s_mul_other", DType.FP32, [self.row, self.col], MemLoc.UB)
        input_other_ub = TensorData("input_other_ub", DType.FP32, [self.row, self.col_other], MemLoc.UB)
        self.add_op = [
            VectorBasicOp(VecOpType.CONV_BF162F32, [input_x, input_other], [input_x_ub, input_other_ub],
                          pipe_barrier=False),
            VectorBasicOp(VecOpType.VADD, [input_x_ub, input_other_ub], [input_x_ub]),
            VectorBasicOp(VecOpType.CONV_F322BF16, [input_x_ub], [input_x])
        ]

    # ------------------------------------------------------------------
    # 旧版 AIV pipeline 预测 (FP32 路径保留存量行为)
    # ------------------------------------------------------------------
    def _time_predict_pipeline(
            self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        rows, cols = binocular_op_shape_parse(shapes)

        section = Section(
            0,
            CoreType.AIV,
            rows,
            0,
            cols,
            tiling_param[0],
            self.input_precision,
            self.output_precision,
        )
        tiling = CatlassTiling()
        input_tiles, output_tiles = tiling.generate_tiles(section)
        for tile in input_tiles:
            tile.fused_op = self.add_op
            shape_dict = {self.row: tile.rows, self.col: tile.cols}
            if len(shapes) == 2 and shapes[0] == shapes[1]:
                shape_dict[self.col_other] = tile.cols
            else:
                shape_dict[self.col_other] = 1
            tile.shape_dict = shape_dict

        aiv_pipe = AIVPipeline(aicore, tiling_param[0], mte3_hit_rate=1)

        core_set = {tile.core for tile in input_tiles}
        size_by_core = {
            core: sum([t.size for t in input_tiles if t.core == core])
            for core in core_set
        }
        max_size_core = max(size_by_core.items(), key=lambda x: x[1])[0]
        input_tiles_new = [tile for tile in input_tiles if tile.core == max_size_core]
        pipe_ana_config = PipeAnaConfig([(CoreUnit.AIV_MTE2, CoreUnit.AIV_MTE3)])
        ret = aiv_pipe.calculate_time(input_tiles_new, output_tiles, pipe_ana_config)
        mte2_time_aiv = ret[ResultKey.MTE2_TIME_AIV]
        if mte2_time_aiv > ret[ResultKey.VEC_TIME] and mte2_time_aiv > ret[ResultKey.MTE3_TIME]:
            ret[ResultKey.MTE2_TIME_AIV] += mte2_time_aiv
            ret[ResultKey.CORE_TIME] += mte2_time_aiv
            ret[ResultKey.AIV_TIME] += mte2_time_aiv
        return ret

    # ------------------------------------------------------------------
    # BF16 kernel 级模型 (对齐 aclnnAdd_AddAiCore_Add 的扁平/广播两条数据通路)
    # ------------------------------------------------------------------
    def _copy_issue_us(self, aicore: AICoreCostModel) -> float:
        """单次 DataCopyPad 的下发/同步下限。

        来源: core/config/arc_config/<arch>/<arch>.yaml 的 pkt_param["64B"][0]
        (小包 DMA 时延系数, 910B4-1 = 0.295us)。浅流水态单块搬入量 <= TMP_UB_SIZE(8KB),
        以最小包档位的下发时延作单块下发下限。算子内不下发次数相关的魔数。
        """
        pkt = aicore.arc_config.pkt_param
        if not pkt:
            return 0.0
        return float(pkt.get("64B", (0.0, 0.0))[0])

    def _time_predict_kernel(
            self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        arc = aicore.arc_config
        dtype_size = self.input_precision.size
        used_cores = max(int(tiling_param[0].core_num), 1)
        n_in = len(shapes)
        out_elems = _flat_elements(shapes[0])
        broadcast = n_in == 2 and list(shapes[0]) != list(shapes[1])
        b_elems = _flat_elements(shapes[1]) if n_in == 2 else 0

        # kernel launch 开销: 来源于 arc config kernel_launch_overhead (fixed + per_block * 块数),
        # 与 ascend_quant_v2 / DSL kernel_launch.py 的计费方式一致。
        launch_cfg = arc.kernel_launch_overhead
        launch_us = 0.0
        if launch_cfg is not None:
            launch_us = launch_cfg.fixed_us + launch_cfg.per_block_us * used_cores

        # 单核连续 chunk (扁平二进制 kernel 按输出元素均分)
        chunk_elems = math.ceil(out_elems / used_cores)
        chunk_bytes = chunk_elems * dtype_size

        gm_ub_bw, _ = arc.lookup_bw(MemLoc.GM, MemLoc.UB, used_cores)
        ub_gm_bw, _ = arc.lookup_bw(MemLoc.UB, MemLoc.GM, used_cores)
        issue_us = self._copy_issue_us(aicore)

        # 读侧权重: 元素逐位相加有 2 条并发读流 + 1 条写流共享 HBM/L2,
        # 写分配(write-allocate)使读代价近似翻倍 —— 等价于旧模型 MTE2 主导时翻倍的存量行为。
        read_factor = min(n_in, 2)

        def vec_us(elems: int) -> float:
            # CONV_BF162F32 携带两个输入张量(两条转换流), 其余算子各一条流
            ele_cnt = {}
            for op in self.add_op:
                cnt = elems
                if op.op_type == VecOpType.CONV_BF162F32:
                    cnt = elems * len(op.inputs)
                ele_cnt[op.id] = cnt
            t, _ = aicore.time_vec(self.add_op, ele_cnt)
            return t

        if broadcast:
            read_bytes = chunk_elems * dtype_size + min(b_elems, chunk_elems) * dtype_size
        else:
            read_bytes = chunk_bytes * n_in
        write_bytes = chunk_bytes

        if chunk_bytes > _STREAM_THRESHOLD:
            # 流水饱和态: MTE2/MTE3 串行共享访存带宽, VEC 与之重叠
            mte2_us = read_factor * read_bytes / gm_ub_bw
            mte3_us = write_bytes / ub_gm_bw
            vec_total = vec_us(chunk_elems)
            core_time = max(mte2_us + mte3_us, vec_total)
            total_bytes = read_bytes + write_bytes
            ret = {
                ResultKey.MTE2_TIME_AIV: mte2_us,
                ResultKey.VEC_TIME: vec_total,
                ResultKey.MTE3_TIME: mte3_us,
                ResultKey.CORE_TIME: core_time + launch_us,
                ResultKey.AIV_TIME: core_time + launch_us,
                ResultKey.AIV_TOTAL_CYCLES: vec_total * arc.clock_freq,
                ResultKey.L2_MISS_RATE: 1,
                ResultKey.L2_CACHE: total_bytes,
                ResultKey.UB_CACHE: total_bytes,
            }
            return ret

        # 浅流水态: 每块 DataCopyPad 的下发时延无法被后续块掩盖 (每块 <= TMP_UB_SIZE),
        # (MTE2+MTE3, VEC) 两级按块间双缓冲流水推进, 与仓库 pipeline 语义一致。
        if broadcast:
            tile_elems = min(max(_BCAST_TILE_BYTES // dtype_size, 1), chunk_elems)
        else:
            tile_elems = min(max(_TMP_UB_SIZE // dtype_size, 1), chunk_elems)
        iters = math.ceil(chunk_elems / tile_elems)
        tile_bytes = tile_elems * dtype_size
        b_tile_bytes = min(b_elems, tile_elems) * dtype_size
        loads_per_iter = 1 if broadcast else n_in

        # 复用 aicore_costmodel 的存量小包效率拟合 (small_pack), 叠加读流竞争权重与单块下发下限
        def load_us(vol: float) -> float:
            return max(read_factor * aicore.time_mte2_aiv([vol], 0, used_cores, True), issue_us)

        def store_us(vol: float) -> float:
            t = max(aicore.time_mte3([vol], 0, used_cores, True), issue_us)
            if vol <= _TMP_UB_SIZE:
                t = max(t, math.ceil(vol / _TMP_UB_SIZE) * issue_us)
            return t

        time_data = []
        mte2_sum = mte3_sum = 0.0
        for i in range(iters):
            m2 = loads_per_iter * load_us(tile_bytes)
            if broadcast and i == 0:
                m2 += load_us(b_tile_bytes)  # 广播小操作数每核整体载入一次 UB 复用
            m3 = store_us(tile_bytes)
            mte2_sum += m2
            mte3_sum += m3
            time_data.append((m2 + m3, vec_us(tile_elems)))
        core_time = calculate_tail_blocks_pipeline_time(time_data)
        total_bytes = read_bytes + write_bytes
        ret = {
            ResultKey.MTE2_TIME_AIV: mte2_sum,
            ResultKey.VEC_TIME: iters * vec_us(tile_elems),
            ResultKey.MTE3_TIME: mte3_sum,
            ResultKey.CORE_TIME: core_time + launch_us,
            ResultKey.AIV_TIME: core_time + launch_us,
            ResultKey.AIV_TOTAL_CYCLES: iters * vec_us(tile_elems) * arc.clock_freq,
            ResultKey.L2_MISS_RATE: 1,
            ResultKey.L2_CACHE: total_bytes,
            ResultKey.UB_CACHE: total_bytes,
        }
        return ret

    def time_predict(
            self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        if self.input_precision == DType.BF16 and shapes and len(shapes[0]) > 0:
            return self._time_predict_kernel(shapes, tiling_param, aicore)
        return self._time_predict_pipeline(shapes, tiling_param, aicore)
