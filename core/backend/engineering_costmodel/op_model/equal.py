# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.common.entity import (
    CoreType,
    VecOpType,
    DType,
    ResultKey,
    Section,
    TensorData,
    MemLoc,
)
from core.backend.engineering_costmodel.core.pipeline.aiv_pipeline import AIVPipeline
from core.backend.engineering_costmodel.core.tiling_and_core_split.catlass_tiling import CatlassTiling
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.backend.engineering_costmodel.core.vector_op import VectorBasicOp
from core.backend.engineering_costmodel.op_model.basic_operator import BasicOperatorModel
from core.backend.engineering_costmodel.op_model.swi_glu import KERNEL_ENTRY_US
from core.common.log_format import logging

# 创建一个日志记录器
logger = logging.getLogger(__name__)


class EqualModel(BasicOperatorModel):
    def __init__(self, input_precision: DType, output_precision: DType, **kwargs):
        super().__init__("Equal", CoreType.AIV, input_precision, output_precision)
        row, col = "row", "col"
        input_cmpv_eq_x1 = TensorData(
            "input_cmpv_eq_x1", DType.FP32, [row, col], MemLoc.GM
        )
        input_cmpv_eq_x2 = TensorData(
            "input_cmpv_eq_x2", DType.FP32, [row, col], MemLoc.GM
        )
        cmpv_eq_out = TensorData(
            "cmpv_eq_out", DType.FP16, [row, col], MemLoc.UB
        )

        input_dup_x1 = TensorData(
            "input_dup_x1", DType.FP16, [row, col], MemLoc.UB
        )
        dup_out = TensorData("dup_out", DType.FP16, [row, col], MemLoc.UB)

        input_sel_x1 = TensorData(
            "input_sel_x1", DType.FP16, [row, col], MemLoc.UB
        )
        input_sel_x2 = TensorData(
            "input_sel_x2", DType.FP16, [row, col], MemLoc.UB
        )
        sel_out = TensorData("sel_out", DType.FP16, [row, col], MemLoc.UB)

        input_conv_x1 = TensorData(
            "input_conv_x1", DType.FP16, [row, col], MemLoc.UB
        )
        conv_out = TensorData("conv_out", DType.INT8, [row, col], MemLoc.GM)
        comb = [
            VectorBasicOp(
                VecOpType.CMPV_EQ,
                [input_cmpv_eq_x1, input_cmpv_eq_x2],
                [cmpv_eq_out],
                pipe_barrier=False,
            ),
            VectorBasicOp(VecOpType.VECTOR_DUP, [input_dup_x1], [dup_out]),
            VectorBasicOp(VecOpType.VSEL, [input_sel_x1, input_sel_x2], [sel_out]),
            VectorBasicOp(VecOpType.CONV_F162S8R, [input_conv_x1], [conv_out]),
        ]
        self.equal = comb
        self.row = row
        self.col = col

    def time_predict(
        self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        if len(shapes) == 0:
            rows, cols = 1, 1
        else:
            rows = 1
            for i in range(len(shapes[0]) - 1):
                rows *= shapes[0][i]
            cols = shapes[0][-1]
        logger.info("rows = %s", rows)
        logger.info("cols = %s", cols)
        # tiling&分核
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
        logger.info("len(input_tiles) = %s", len(input_tiles))
        for tile in input_tiles:
            tile.fused_op = self.equal
            shape_dict = {self.row: tile.rows, self.col: tile.cols}
            tile.shape_dict = shape_dict
        aiv_pipe = AIVPipeline(aicore, tiling_param[0])
        core_set = {tile.core for tile in input_tiles}
        size_by_core = {
            core: sum([t.size for t in input_tiles if t.core == core])
            for core in core_set
        }
        max_size_core = max(size_by_core.items(), key=lambda x: x[1])[0]
        input_tiles = [tile for tile in input_tiles if tile.core == max_size_core]
        res = aiv_pipe.calculate_time(input_tiles, output_tiles)
        # 0-dim (scalar) broadcast compare: the scalar operand is materialized
        # by a full-output Duplicate pass before CMPV (broadcast-compare
        # kernel; no open source in this ops-nn checkout, so the segment
        # granularity is calibrated on the DSV3 records). The fused compare
        # runs in 256-element synced segments (MTE2->VEC->MTE3 event chain
        # per segment), which the single-tile pipeline does not serialize;
        # charge the per-segment sync on the max-load core.
        seg_us = 0.08
        seg_elems = 256
        segs = -(-max(size_by_core.values()) // seg_elems)
        for key in (ResultKey.CORE_TIME, ResultKey.AIV_TIME):
            if key in res:
                res[key] += seg_us * segs
        # Fixed per-call overhead, same accounting as add.py / swi_glu.py:
        # kernel_launch_overhead from the arc config yaml (fixed_us +
        # per_block_us * participating blocks) plus the per-core kernel entry
        # sequence (swi_glu.py KERNEL_ENTRY_US: tiling fetch GM round-trip +
        # queue init/handshake).  The CANN broadcast-compare kernel
        # (broadcast_cmp_copy.cpp: scalar operand is broadcast via Duplicate
        # then one CMPV pass over the output) is otherwise pure vector work,
        # so for the tiny/0-dim-broadcast records this launch+entry term
        # dominates the measured per-call time.
        launch_cfg = aicore.arc_config.kernel_launch_overhead
        fixed_us = KERNEL_ENTRY_US
        if launch_cfg is not None:
            fixed_us += launch_cfg.fixed_us + launch_cfg.per_block_us * len(core_set)
        for key in (ResultKey.CORE_TIME, ResultKey.AIV_TIME):
            if key in res:
                res[key] += fixed_us
        return res