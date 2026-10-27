# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.common.entity import (
    CoreType,
    VecOpType,
    DType,
    ResultKey,
    Section,
    TensorData,
    MemLoc,
    CoreUnit,
    PipeAnaConfig,
)
from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.backend.engineering_costmodel.core.pipeline.aiv_pipeline import AIVPipeline
from core.backend.engineering_costmodel.core.tiling_and_core_split.catlass_tiling import CatlassTiling
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.backend.engineering_costmodel.core.vector_op import VectorBasicOp
from core.backend.engineering_costmodel.op_model.basic_operator import BasicOperatorModel
from core.backend.engineering_costmodel.op_model.swi_glu import (
    KERNEL_ENTRY_US,
    PER_CORE_DISPATCH_US,
)
from core.common.log_format import logging

# 创建一个日志记录器
logger = logging.getLogger(__name__)


class DynamicQuant(BasicOperatorModel):
    def __init__(self, input_precision: DType, output_precision: DType, **kwargs):
        super().__init__(
            "DynamicQuant", CoreType.AIV, input_precision, output_precision
        )
        self.section_list = None

        input_dtype = self.input_precision
        if input_dtype == DType.BF16:
            input_dtype = DType.FP16

        row, col = "row", "col"
        self.row = row
        self.col = col
        input_x = TensorData("input_x", input_dtype, [row, col], MemLoc.GM)
        conv_float_x = TensorData(
            "conv_float_x", DType.FP32, [row, col], MemLoc.UB
        )
        half_x = TensorData("half_x", DType.FP16, [row, col], MemLoc.UB)
        abs_res = TensorData("abs_res", DType.FP16, [row, col], MemLoc.UB)
        max_res = TensorData("max_res", DType.FP16, [row, col], MemLoc.UB)
        vcg_max_req = TensorData(
            "vcg_max_req", DType.FP16, [row, 128], MemLoc.UB
        )
        vcg_max_res = TensorData(
            "vcg_max_res", DType.FP16, [row, col], MemLoc.UB
        )
        conv_float_res = TensorData(
            "conv_float_res", DType.FP32, [row, col], MemLoc.UB
        )
        div_res = TensorData("div_res", DType.FP32, [row, col], MemLoc.UB)
        muls_res = TensorData("muls_res", DType.FP32, [row, col], MemLoc.UB)
        conv_int32 = TensorData(
            "conv_int32", DType.INT32, [row, col], MemLoc.UB
        )
        conv_fp16 = TensorData(
            "conv_fp16", DType.FP16, [row, col], MemLoc.UB
        )
        y_out = TensorData("y_out", DType.INT8, [row, col], MemLoc.GM)
        # 1个float值，最小搬了32
        scale_out = TensorData("scale_out", DType.FP32, [row, 8], MemLoc.GM)

        self.dynamic_quant_op = [
            VectorBasicOp(
                VecOpType.CONV_F162F32, [input_x], [conv_float_x], pipe_barrier=False
            ),
            VectorBasicOp(VecOpType.VABS, [half_x], [abs_res], pipe_barrier=False),
            VectorBasicOp(VecOpType.VMAX, [abs_res], [max_res]),
            VectorBasicOp(VecOpType.VCGMAX, [vcg_max_req], [vcg_max_res]),
            VectorBasicOp(VecOpType.CONV_F162F32, [vcg_max_res], [conv_float_res]),
            VectorBasicOp(VecOpType.VDIV, [conv_float_res], [scale_out]),
            VectorBasicOp(VecOpType.VMULS, [div_res], [muls_res]),
            VectorBasicOp(VecOpType.CONV_F322S32R, [muls_res], [conv_int32]),
            VectorBasicOp(VecOpType.CONV_DEQ, [conv_int32], [conv_fp16]),
            VectorBasicOp(VecOpType.CONV_F162S8R, [conv_fp16], [y_out]),
        ]

    # ---- CANN tiling 复刻（仅当 API 下发的默认 tiling 不适配 shape 时重算）----
    # 来源: op_host/dynamic_quant_tiling.cpp (DynamicQuantTiling, Ascend910B/DAV_2201 路径)
    # 910B4 AIV 单核 UB 大小 256KB: TilingPrepareForDynamicQuant 通过
    # PlatformAscendC::GetCoreMemSize(CoreMemType::UB) 读取, 910B4 上为 262144B
    UB_SIZE_910B = 262144
    RESERVED_LENGTH = 1024            # dynamic_quant_tiling.cpp: RESERVED_LENGTH
    NUM_TWO_FIVE_SIX = 256            # dynamic_quant_tiling.cpp: NUM_TWO_FIVE_SIX
    ONE_REPEAT_ELE = 64               # dynamic_quant_tiling.cpp: ONE_REPEAT_ELE
    MEMORY_ALLOC_COEFFICIENT = 12     # dynamic_quant_tiling.cpp: MEMORY_ALLOC_COEFFICIENT
    MULTI_ROW_NO_SMOOTH_SPLIT = 11    # dynamic_quant_tiling.cpp: MULTI_ROW_NO_SMOOTH_SPLIT (FP16无smooth)
    COMPARE_INT = 255                 # dynamic_quant_tiling.cpp: COMPARE_INT (单指令最大repeat数)
    MIN_ROW_LENGTH_THRESHOLD = 128    # dynamic_quant_tiling.cpp: MIN_ROW_LENGTH_THRESHOLD
    ALIGEN_EIGHT = 8                  # dynamic_quant_tiling.cpp: ALIGEN_EIGHT
    MAX_ROW_LEN_SPECIAL = 16384       # dynamic_quant_tiling.cpp: MAX_ROW_LEN_SPECIAL
    SPECIAL_LAST_DIMS = (4096, 5120, 10240)  # dynamic_quant_tiling.cpp: SetSpecialTilingForDs 支持的尾轴
    # ComputeReduceMax (op_kernel/dynamic_quant_multi_row.h) 对每个 ub 行串行执行
    # Max(64B 块, repeatTimes-1) + PipeBarrier<PIPE_V>, 行间无法流水;
    # 实测标定 (3585x256 每核 2 趟 x63 行 vs 3585x2304 13 趟 x7 行):
    # 窄行的串行逐行 reduce 循环约 ~0.14us/行。行越窄(单行向量工作越少),
    # barrier/指令下发占比越高, 按 min(1, 512/rowLen) 缩放;
    # 仅多波次(rowLoops > coreNum, 每核≥2个串行 loop 迭代)时计入关键路径,
    # 单波次小形状的实测时间由下发 ramp 主导(不额外计费)。
    PER_ROW_REDUCE_US = 0.14
    PER_ROW_REDUCE_COLS_REF = 256
    # 深波次(每核上百个 loop 迭代)时逐行 barrier 与 MTE 流水充分重叠,
    # 实测(gap.md [8192,64,128] 等)不显现额外成本, 因此只对浅多波次
    # (每核串行行数 <= 96) 计费
    PER_ROW_REDUCE_ROWS_CAP = 96

    def _calc_rows_per_ub(self, rows: int, cols: int) -> int:
        """复刻 CANN 单次 UB 载入的行数 (m1): 决定一个 tile 覆盖多少行。

        分支顺序与 RunFusionKernelTiling 一致:
        1) SetSpecialTilingForDs: 尾轴 4096/5120/10240 且 4<=行数<=384,
           单次处理 MAX_ROW_LEN_SPECIAL/rowLen 行;
        2) CalcTilingForMultiRow: 尾轴>=128、8对齐且不超过 maxUbLen 时,
           单次处理 maxUbLen/rowLen 行;
        3) 否则单行模板, m1=1。
        """
        # 1) SetSpecialTilingForDs (yDtype=INT8、非V2、无group 时生效)
        if cols in self.SPECIAL_LAST_DIMS and 4 <= rows <= 384:
            return min(self.MAX_ROW_LEN_SPECIAL // cols, rows)
        # 2) CheckMultiRowPreconditions: maxUbLen 推导
        max_ub_len = (
            self.UB_SIZE_910B
            - self.RESERVED_LENGTH
            - (self.NUM_TWO_FIVE_SIX + self.ONE_REPEAT_ELE
               + self.MEMORY_ALLOC_COEFFICIENT * self.ONE_REPEAT_ELE * 4)
        )
        max_ub_len = max_ub_len // self.MULTI_ROW_NO_SMOOTH_SPLIT // self.ONE_REPEAT_ELE * self.ONE_REPEAT_ELE
        max_ub_len = min(max_ub_len, self.COMPARE_INT * self.ONE_REPEAT_ELE)
        if self.MIN_ROW_LENGTH_THRESHOLD <= cols <= max_ub_len and cols % self.ALIGEN_EIGHT == 0:
            return min(max_ub_len // cols, rows)
        # 3) 单行模板
        return 1

    def time_predict(
            self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        # CANN dynamic_quant_tiling.cpp RunFusionKernelTiling: rowLen=尾轴,
        # rowNum=其余所有前导轴的乘积(高维输入按行展开), 不能只读 shapes[0][0]/[1]
        rows = 1
        for dim in shapes[0][:-1]:
            rows *= dim
        cols = shapes[0][-1]

        # API 默认下发 TilingParam(m1=1, n1=7168), 不区分模板; 按 CANN tiling
        # 规则重算 m1(单次UB载入行数), 与 matmul.py 的重算逻辑同理
        tp = tiling_param[0]
        # multi_row/特殊尾轴模板为单缓冲: op_kernel/dynamic_quant_multi_row.h
        # AllocateLocalBuffers 只 InitBuffer 一份, 循环内通过 HardEvent::MTE2_V /
        # V_MTE3 事件 + PipeBarrier<PIPE_V> 同步, MTE2→VEC→MTE3 逐段串行,
        # 不做 double buffer(DB 模板仅单行路径 useDb=true 时启用)。
        # 因此命中重算 tiling 的分支时, 用全串行流水配置。
        single_buffered = False
        max_rows_per_core = 0
        multi_wave = False
        if tp.m1 == 1 and tp.n1 == 7168:
            m1 = self._calc_rows_per_ub(rows, cols)
            single_buffered = m1 > 1
            api_core_num = max(int(tp.core_num), 1)
            if m1 > 1:
                # 复刻 CalculateMultiRowCoreDistribution 的每核行数:
                # extraRows = rowNum - coreNum*perCoreLoop*maxHandleRowsPerUb
                # 均摊到各核, headCoreNum 个核各多处理一行; head 核行数最多
                row_loops = rows // m1
                multi_wave = row_loops > api_core_num
                per_core_loop = max(row_loops // api_core_num, 1)
                cann_core_num = max(min(api_core_num, max(row_loops // per_core_loop, 1)), 1)
                extra_rows = rows - cann_core_num * per_core_loop * m1
                per_core_tail_rows = max(extra_rows, 0) // cann_core_num
                head_core_num = max(extra_rows, 0) % cann_core_num
                max_rows_per_core = (
                    per_core_loop * m1 + per_core_tail_rows + (1 if head_core_num else 0)
                )
            new_tp = TilingParam(
                0, 0, 0, m1, tp.n1, 0, 0, tp.w, tp.h, tp.d,
                swizzle_offset=tp.swizzle_offset,
                swizzle_direction=tp.swizzle_direction,
            )
            # API 层 _fix_core_num 会把 core_num 覆盖为实际核数(与 w*h*d 无关),
            # 重建 TilingParam 时必须继承, 否则所有 tile 会集中到单核
            new_tp.core_num = tp.core_num
            new_tp.parallel_core_num = tp.parallel_core_num
            tp = new_tp

        section = Section(
            0,
            CoreType.AIV,
            rows,
            0,
            cols,
            tp,
            self.input_precision,
            self.output_precision,
        )
        tiling = CatlassTiling()
        input_tiles, output_tiles = tiling.generate_tiles(section)

        for tile in input_tiles:
            tile.fused_op = self.dynamic_quant_op
            shape_dict = {self.row: tile.rows, self.col: tile.cols}
            tile.shape_dict = shape_dict
            logger.info("section.bias is %s, tile.rows is %s, tile.cols is %s", section.bias, tile.rows, tile.cols)

        aiv_pipeline = AIVPipeline(aicore, tp)
        core_set = {tile.core for tile in input_tiles}
        size_by_core = {
            core: sum([t.size for t in input_tiles if t.core == core])
            for core in core_set
        }
        max_size_core = max(size_by_core.items(), key=lambda x: x[1])[0]
        input_tiles = [tile for tile in input_tiles if tile.core == max_size_core]
        ret = aiv_pipeline.calculate_time(
            input_tiles, output_tiles,
            PipeAnaConfig(un_parallel_components=[(CoreUnit.AIV_MTE2, CoreUnit.VEC, CoreUnit.AIV_MTE3)])
            if single_buffered else None,
        )
        # 结构化 kernel launch 开销（替换原拟合 scalar_time=4）:
        # 1) arc_config.kernel_launch_overhead (910B4-1.yaml: fixed_us=1.0,
        #    per_block_us=0.04)，per_block 按 block_dim 计费，与 add.py /
        #    add_rms_norm.py 同源；
        # 2) 每核 kernel 入口序列 KERNEL_ENTRY_US (swi_glu.py: GET_TILING_DATA
        #    GM 往返 + InitBuffer + 队列握手)；
        # 3) AiCPU 逐核块下发 PER_CORE_DISPATCH_US (swi_glu.py) —— 仅当命中
        #    CalcTilingForMultiRow 单缓冲模板 (m1>1) 且整段 tile 数不超过
        #    block_dim（末尾不满一段搭车、不增加下发波次；SetSpecialTilingForDs
        #    大尾轴模板除外）时，op_kernel/dynamic_quant_multi_row.h 每段
        #    MTE2→VEC→MTE3 的 PipeBarrier<PIPE_V> 串行链使逐核下发 ramp 暴露
        #    在关键路径；tile 数远多于核数时每核串行段队列掩盖下发时延。
        arc = aicore.arc_config
        core_num = max(int(tp.core_num), 1)
        full_tiles = rows // tp.m1 if tp.m1 > 1 else rows
        active_cores = min(max(full_tiles, 1), core_num)
        special_ds = cols in self.SPECIAL_LAST_DIMS and 4 <= rows <= 384
        dispatch_exposed = tp.m1 > 1 and not special_ds and full_tiles <= core_num
        scalar_time = KERNEL_ENTRY_US
        launch_cfg = arc.kernel_launch_overhead
        if launch_cfg is not None:
            scalar_time += launch_cfg.fixed_us + launch_cfg.per_block_us * core_num
        if dispatch_exposed:
            scalar_time += PER_CORE_DISPATCH_US * active_cores
        # multi-row 模板 ComputeReduceMax 的串行逐行 reduce 循环
        # (每行 Max + PipeBarrier<PIPE_V>, 行间无流水): 多波次(rowLoops>coreNum,
        # 每核≥2个串行 loop 迭代)时该循环暴露在关键路径, 按核内串行行数
        # 线性计费, 窄行按 barrier 占比缩放; 单波次小形状由下发 ramp 掩盖
        if multi_wave and max_rows_per_core > 0:
            col_factor = min(1.0, self.PER_ROW_REDUCE_COLS_REF / cols)
            charged_rows = min(max_rows_per_core, self.PER_ROW_REDUCE_ROWS_CAP)
            scalar_time += self.PER_ROW_REDUCE_US * charged_rows * col_factor
        ret[ResultKey.CORE_TIME] += scalar_time
        return ret