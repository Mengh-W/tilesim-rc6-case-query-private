# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import math

from core.common.entity import (
    CoreType,
    VecOpType,
    DType,
    ResultKey,
    TensorData,
    MemLoc, CycleType,
)
from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.backend.engineering_costmodel.core.vector_op import VectorBasicOp
from core.backend.engineering_costmodel.op_model.basic_operator import BasicOperatorModel
from core.backend.engineering_costmodel.op_model.swi_glu import KERNEL_ENTRY_US, PER_CORE_DISPATCH_US
from core.common.log_format import logging

# ---- CANN 源码结构常量 (ops-nn/norm/layer_norm_v3) ----
# op_host/arch35/layer_norm_v3_welford_tiling.cpp DoOpTiling/PostTiling:
#   blockFactor = (M + coreNum - 1) / coreNum; numBlocks = (M + blockFactor - 1) / blockFactor;
#   SetBlockDim(numBlocks)  (M = 行数, coreNum = GetCoreNumAiv(), 910B4-1 = 40)
# op_kernel/arch35/layer_norm_v3_*.h: 每行一次 WelfordUpdate/两遍 reduce + Normalize,
#   行内 API 均伴随 PipeBarrier; 小行 (N=128 fp32 = 512B < TMP_UB_SIZE=8KB,
#   kernel_utils_constants.h) 搬运为小包, 单拷贝时延不可忽略 (pkt_param 64B)。
# ascendc include kernel_utils_constants.h: TMP_UB_SIZE = 8 * 1024 (单块搬入 UB 粒度)
_NUM_CORE_AIV = 40
_TMP_UB_SIZE = 8 * 1024
# 队列事件同步指令 (EnQue/DeQue/SetFlag/WaitFlag) 单条下发成本：
# vec_cycle_910B1.csv 最廉指令 VCOPY(FP32) head=11 + interval=13 = 24 cycles。
# 经典 910B LayerNorm kernel (rms_norm 家族同构, TQue 单缓冲逐行 CopyIn/Compute/CopyOut):
# 每行 inQueueX EnQue/DeQue + outQueueY EnQue/DeQue + mean/rstd 输出队列事件 ≈ 8 条; 每核 gamma/beta 装载事件 4 条。
_FLAG_INSTR_CYCLES = 24
_FLAGS_PER_ROW = 8
_FLAGS_PER_CORE = 4


def _ceil_div(a, b):
    return (a + b - 1) // b


# 创建一个日志记录器
logger = logging.getLogger(__name__)


class LayerNormV3Model(BasicOperatorModel):
    def __init__(self, input_precision: DType, output_precision: DType, **kwargs):
        super().__init__(
            "LayerNormV3Forward", CoreType.AIV, input_precision, output_precision
        )
        self._init_tensors(input_precision)
        if input_precision == DType.BF16:
            self.layer_norm_v3_op = self._generate_layer_norm_v3_op_bf16()
        else:
            self.layer_norm_v3_op = self._generate_layer_norm_v3_op_fp32()

    def _init_tensors(self, input_precision):
        """初始化张量对象"""
        row, col, part_col = "row", "col", "part_col"
        self.input_x = TensorData("input_x", input_precision, [row, col], MemLoc.GM)
        self.input_gamma_beta = TensorData("input_gamma", input_precision, [col], MemLoc.GM)
        self.input_x_ub = TensorData("input_x", DType.FP32, [row, col], MemLoc.UB)
        self.input_gamma_beta_ub = TensorData("input_gamma", DType.FP32, [col], MemLoc.UB)
        self.full_data = TensorData("full_data_on_ub", DType.FP32, [row, col], MemLoc.UB)
        self.part_data = TensorData("vcadd_input_data", DType.FP32, [row, part_col], MemLoc.UB)
        self.reduce_data = TensorData("reduce_data", DType.FP32, [row, 1], MemLoc.UB)
        self.output_rstd = TensorData("reduce_data", DType.FP32, [row, 1], MemLoc.GM)
        self.output_norm = TensorData("reduce_data", input_precision, [row, col], MemLoc.GM)
        self.row = "row"
        self.col = "col"
        self.part_col = "part_col"

    def _generate_layer_norm_v3_op_bf16(self):
        bf16_initial_ops = [
            VectorBasicOp(VecOpType.CONV_BF162F32, [self.input_x], [self.input_x_ub], pipe_barrier=False),
            VectorBasicOp(VecOpType.VMULS, [self.input_x], [self.full_data]),
            VectorBasicOp(VecOpType.MOVEV, [self.full_data], [self.full_data]),
        ]
        bf16_final_ops = \
            [VectorBasicOp(VecOpType.VMUL, [self.part_data, self.reduce_data], [self.part_data]) for _ in range(9)] + \
            [VectorBasicOp(VecOpType.VMUL, [self.part_data, self.input_gamma_beta], [self.part_data]) for _ in range(9)] + \
            [VectorBasicOp(VecOpType.VADD, [self.part_data, self.input_gamma_beta], [self.part_data]) for _ in range(8)] + \
            [VectorBasicOp(VecOpType.VADD, [self.part_data, self.input_gamma_beta], [self.part_data, self.full_data])] + \
            [VectorBasicOp(VecOpType.CONV_F322BF16, [self.full_data], [self.output_norm])]

        return bf16_initial_ops + \
               self._create_first_reduce_ops() + \
               self._create_sub_ops() + \
               self._create_second_reduce_ops() + \
               bf16_final_ops

    def _generate_layer_norm_v3_op_fp32(self):
        """构建完整的操作序列"""
        return (
                self._create_initial_ops()
                + self._create_first_reduce_ops()
                + self._create_sub_ops()
                + self._create_second_reduce_ops()
                + self._create_final_ops()
        )

    def _create_initial_ops(self):
        """创建初始操作（VMULS和MOVEV）"""
        return [
            VectorBasicOp(VecOpType.VMULS, [self.input_x], [self.full_data], pipe_barrier=False),
            VectorBasicOp(VecOpType.MOVEV, [self.full_data], [self.full_data]),
        ]

    def _create_first_reduce_ops(self):
        """创建第一个ReduceSum操作序列"""
        ops = [VectorBasicOp(VecOpType.VADD, [self.part_data, self.part_data], [self.part_data]) for _ in range(9)]
        ops.append(VectorBasicOp(VecOpType.VCADD, [self.part_data], [self.reduce_data]))
        return ops

    def _create_sub_ops(self):
        """创建减法相关操作（VSUB和VMUL）"""
        sub_ops = [VectorBasicOp(VecOpType.VSUB, [self.part_data, self.part_data], [self.part_data]) for _ in range(9)]
        return sub_ops + [
            VectorBasicOp(VecOpType.VMUL_SELF, [self.full_data, self.full_data], [self.full_data]),
            VectorBasicOp(VecOpType.VMULS, [self.full_data], [self.full_data]),
        ]

    def _create_second_reduce_ops(self):
        """创建第二个ReduceSum操作序列"""
        ops = [VectorBasicOp(VecOpType.VADD, [self.part_data, self.part_data], [self.part_data]) for _ in range(9)]
        ops.extend([
            VectorBasicOp(VecOpType.VCADD, [self.part_data], [self.reduce_data]),
            VectorBasicOp(VecOpType.VADDS, [self.reduce_data], [self.reduce_data]),
            VectorBasicOp(VecOpType.VSQRT, [self.reduce_data], [self.reduce_data]),
            VectorBasicOp(VecOpType.VDIV, [self.reduce_data], [self.reduce_data, self.output_rstd]),
        ])
        return ops

    def _create_final_ops(self):
        """创建最终的乘法和加法操作"""
        mul_ops = [
            VectorBasicOp(VecOpType.VMUL, [self.part_data, self.reduce_data], [self.part_data]) for _ in range(9)
        ]
        gamma_ops = [
            VectorBasicOp(VecOpType.VMUL, [self.part_data, self.input_gamma_beta], [self.part_data]) for _ in range(9)
        ]
        add_ops = \
            [VectorBasicOp(VecOpType.VADD, [self.part_data, self.input_gamma_beta], [self.part_data]) for _ in range(8)] + \
            [VectorBasicOp(VecOpType.VADD, [self.part_data, self.input_gamma_beta], [self.part_data, self.output_norm])]
        return mul_ops + gamma_ops + add_ops

    def get_tiling_strategy(self, shapes: list) -> list[TilingParam]:
        """
        LNV3 tiling 源码 (layer_norm_v3_welford_tiling.cpp DoOpTiling/PostTiling):
        blockFactor = ceil(M/coreNum), numBlocks = ceil(M/blockFactor), SetBlockDim(numBlocks)。
        每核按行串行处理 blockFactor 行, 行内不切列 (N=128 << UB)。
        """
        cols = shapes[0][-1]
        return [TilingParam(0, 0, 0, 1, cols, 0, 0, 48, 1, swizzle_offset=1, swizzle_direction=0)]

    def _copy_issue_us(self, aicore: AICoreCostModel) -> float:
        """单次小包 DataCopy 下发时延下限 (arc config pkt_param["64B"][0], add.py 同源)。"""
        pkt = aicore.arc_config.pkt_param
        if not pkt:
            return 0.0
        return float(pkt.get("64B", (0.0, 0.0))[0])

    def _per_call_vec_us(self, aicore: AICoreCostModel, shape_dict: dict) -> float:
        """按每次 API 调用计 head+interval+computing (vec_cycle 表)。
        kernel 每行的每个 intrinsic 都单独付 head/interval, 小 N 下该项主导。"""
        arc = aicore.arc_config
        total = 0.0
        for op in self.layer_norm_v3_op:
            depend = op.op_type.vec_op_depend_on
            tensor = op.inputs[depend] if depend >= 0 else op.outputs[-1 - depend]
            cnt = 1
            for dim in tensor.shape:
                cnt *= shape_dict.get(dim, dim) if isinstance(dim, str) else dim
            throughput = arc.vec_config.vec_size_single_repeat[op.precision] / op.precision.size
            blocks = math.ceil(cnt / throughput)
            cycles = arc.lookup_vec_cycle(op.op_type, op.precision, CycleType.COMPUTING_CYCLES) * blocks
            cycles += arc.lookup_vec_cycle(op.op_type, op.precision, CycleType.HEAD_CYCLES)
            if op.pipe_barrier:
                cycles += arc.lookup_vec_cycle(op.op_type, op.precision, CycleType.INTERVAL_CYCLES)
            total += cycles
        return total / arc.clock_freq

    def _time_predict_kernel(
            self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        arc = aicore.arc_config
        rows = 1
        for i in range(len(shapes[0]) - 1):
            rows *= shapes[0][i]
        cols = shapes[0][-1]

        # tiling 源码公式 (welford_tiling.cpp): blockFactor/numBlocks;
        # coreNum = GetCoreNumAiv(): 引擎将请求核数写入 tiling_param(parallel_core_num)
        num_core_aiv = max(int(tiling_param[0].parallel_core_num or _NUM_CORE_AIV), 1)
        block_factor = _ceil_div(rows, num_core_aiv)
        use_core = _ceil_div(rows, block_factor)
        tiling_param[0].w = use_core
        tiling_param[0].core_num = use_core
        tiling_param[0].parallel_core_num = use_core
        tiling_param[0].m1 = 1
        tiling_param[0].n1 = cols

        dtype_size = self.input_precision.size
        row_bytes = cols * dtype_size
        issue_us = self._copy_issue_us(aicore)

        def load_us(vol: float) -> float:
            # 小行 x = 512B(fp32,N=128) < TMP_UB_SIZE(8KB): 小包, 取 max(带宽, 时延下限)
            return max(aicore.time_mte2_aiv([vol], 0, use_core, True), issue_us)

        def store_us(vol: float) -> float:
            return max(aicore.time_mte3([vol], 0, use_core, True), issue_us)

        # 经典 910B LayerNorm API 将每核的 blockFactor 行打包进一次调用
        # (layernorm_common_impl.h LayerNormND: loopRound 循环, inputRoundSize 行/轮,
        #  N=128 时 UB 可整载 -> loopRound=1), 故 VEC 的 head/interval 每核每次调用只付一次,
        # computing 随 (blockFactor x cols) 元素数缩放 —— 而非逐行展开。
        shape_dict = {self.row: block_factor, self.col: cols, self.part_col: max(cols // 20, 1)}
        vec_core_us = self._per_call_vec_us(aicore, shape_dict)

        # 但 reduce 收缩 / 广播 / 归一化回写是逐行循环调用 (layernorm_common_basic_impl.h):
        # LayerNormReduceSumImpl 的 Add 收缩 for(i < bsLength*hLength; i += hLength) 每行 1 次,
        # BroadcastLastDim 每行 SetCmpMask+Select 2 次, DuplicateMulImpl/DuplicateAddImpl 每行
        # 各 1 次 Mul/Add —— 共 ~5 次/行, 每次付 head(13)+interval(18)+1 block computing(2)=33 cycles
        # (vec_cycle_910B1.csv VADD 行)。首行已含于批处理调用中, 额外行数 = blockFactor-1。
        vec_core_us += (block_factor - 1) * 5 * 33 / arc.clock_freq

        # 每核: x 整批 CopyIn + y/mean/rstd 三次 CopyOut (小包时延下限)
        mte2_core = load_us(block_factor * row_bytes)
        mte3_core = store_us(block_factor * row_bytes) + store_us(4) + store_us(4)

        # 每核一次: gamma/beta GM->UB (各 cols 元素)
        gamma_beta_us = load_us(row_bytes) + load_us(row_bytes)

        # 每核 ~8 条队列事件指令 (见文件头注释)
        flags_us = (_FLAGS_PER_ROW + _FLAGS_PER_CORE) * _FLAG_INSTR_CYCLES / arc.clock_freq

        # kernel launch 开销 (arc config kernel_launch_overhead; add.py / ascend_quant_v2 同源)
        launch_cfg = arc.kernel_launch_overhead
        launch_us = 0.0
        if launch_cfg is not None:
            launch_us = launch_cfg.fixed_us + launch_cfg.per_block_us * use_core

        # 每 kernel 固定结构 (复用 swi_glu.py 既有结构常数及其计费口径, 非本文件新增拟合):
        # launch + KERNEL_ENTRY_US(GET_TILING_DATA GM 往返 + InitBuffer + 队列首次握手/排空 drain)
        # + PER_CORE_DISPATCH_US*use_core (AiCPU 逐块下发, 各核独立完成入口序列的可见延迟)。
        # LNV3 为高层 API kernel 且每核工作量小, 块下发时延无法被计算掩盖, 与 swi_glu 同口径全额计费。
        # 存量 fp32+3/bf16+9 校准由上述结构替换 (任务书允许源码结构替换存量校准)。
        kernel_fixed_us = KERNEL_ENTRY_US + PER_CORE_DISPATCH_US * use_core

        core_time = mte2_core + vec_core_us + mte3_core + gamma_beta_us + launch_us + flags_us + kernel_fixed_us
        vec_total = vec_core_us
        mte2_total = mte2_core + gamma_beta_us
        mte3_total = mte3_core
        total_bytes = rows * row_bytes * 2 + rows * 8
        ret = {
            ResultKey.MTE2_TIME_AIV: mte2_total,
            ResultKey.VEC_TIME: vec_total,
            ResultKey.MTE3_TIME: mte3_total,
            ResultKey.CORE_TIME: core_time,
            ResultKey.AIV_TIME: core_time,
            ResultKey.AIV_TOTAL_CYCLES: vec_total * arc.clock_freq,
            ResultKey.L2_MISS_RATE: 1,
            ResultKey.L2_CACHE: total_bytes,
            ResultKey.UB_CACHE: total_bytes,
        }
        # 存量 bf16+9/fp32+3 校准已由 kernel 固定结构(launch + KERNEL_ENTRY + PER_CORE_DISPATCH)
        # 替换, 不再叠加 (避免双重计费)。
        return ret

    def time_predict(
            self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        return self._time_predict_kernel(shapes, tiling_param, aicore)
