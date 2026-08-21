# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import math

from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.common.entity import CoreType, VecOpType, DType, ResultKey, Section, TensorData, MemLoc, PipeAnaConfig, CoreUnit
from core.backend.engineering_costmodel.core.pipeline.aiv_pipeline import AIVPipeline
from core.backend.engineering_costmodel.core.tiling_and_core_split.catlass_tiling import CatlassTiling
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.backend.engineering_costmodel.core.vector_op import VectorBasicOp
from core.backend.engineering_costmodel.op_model.basic_operator import BasicOperatorModel
from core.backend.engineering_costmodel.op_model.swi_glu import PER_CORE_DISPATCH_US
from core.common.log_format import logging

logger = logging.getLogger(__name__)

# ---- CANN 源码结构常量 (ops-nn/norm/add_rms_norm) ----
# op_host/add_rms_norm_tiling.cpp:
#   constexpr uint32_t UB_FACTOR_B16 = 12288;  (MODE_NORMAL bf16 的 ubFactor)
#   CalculateBlockParameters(): blockFactor = ceil(numRow / numCore); useCoreNum = ceil(numRow / blockFactor)
#   DetermineModeParameters(): blockFactor == 1 且非 310P -> MODE_SINGLE_N; 否则 cols<=12288 -> MODE_NORMAL
#   GetCompileParameters(): numCore = ascendc_platform.GetCoreNumAiv()  (910B4-1 = yaml vec_core_num = 40)
# op_kernel/add_rms_norm_base.h:
#   constexpr int32_t BUFFER_NUM = 1;  (所有 TQue 单缓冲, 行内 MTE2/VEC/MTE3 串行)
#   ReduceSumFP32ToBlock(): Duplicate + Add(repeat) + BlockReduceSum, 每步 PipeBarrier<PIPE_V>
# op_kernel/add_rms_norm.h (KernelAddRmsNorm, MODE_NORMAL bf16):
#   Process(): CopyInGamma 一次/核; SubProcess 每行 CopyIn(x1,x2) -> Cast,Add,Cast -> x CopyOut
#              -> Compute: Mul,Muls,ReduceSum,Adds,Sqrt,Duplicate,Div,V_S/S_V 事件对,
#                 Muls,Cast,Cast,Cast(gamma),Mul,Cast -> CopyOutY
# op_kernel/add_rms_norm_single_n.h (KernelAddRmsNormSingleN, rows<=numCore, bf16):
#   每核 1 整行, 显式 SetFlag/WaitFlag(MTE2_V/V_MTE2/V_MTE3/MTE3_V/V_S/S_V) 事件链, 逐拷贝下发.
_NUM_CORE_AIV = 40        # 910B4-1 vec_core_num == GetCoreNumAiv()
_UB_FACTOR_B16 = 12288    # add_rms_norm_tiling.cpp UB_FACTOR_B16
# 队列事件同步指令 (EnQue/DeQue/SetFlag/WaitFlag) 单条下发成本：
# 取 vec_cycle_910B1.csv 最廉指令 VCOPY(FP32) head=11 + interval=13 = 24 cycles。
# MODE_NORMAL (add_rms_norm.h)：每行 12 条 —— CopyIn: inQueueX EnQue/DeQue + outQueueY(x) EnQue/DeQue = 4；
#   Compute(bf16): V_S 对 + S_V 对 + V_MTE2 对 + outQueueY(y) EnQue = 7；CopyOutY: DeQue = 1；
#   每核 CopyInGamma EnQue/DeQue + CopyOutRstd EnQue/DeQue = 4。
# MODE_SINGLE_N (add_rms_norm_single_n.h ProcessBf16)：每核单行约 24 条显式 SetFlag/WaitFlag。
_FLAG_INSTR_CYCLES = 24
_FLAGS_PER_ROW_NORMAL = 12
_FLAGS_PER_CORE_NORMAL = 4
_FLAGS_PER_CORE_SINGLE_N = 24


def _ceil_div(a, b):
    return (a + b - 1) // b


class AddRmsNormModel(BasicOperatorModel):
    # 从 tiling 源码 add_rms_norm_tiling.cpp 提取的 kernel 参数
    # rowFactor = 64 (MODE_NORMAL 默认), ubFactor = 12288 (UB_FACTOR_B16)
    ROW_FACTOR = 64
    UB_FACTOR_B16 = 12288

    def __init__(self, input_precision: DType, output_precision: DType, **kwargs):
        super().__init__("AddRmsNormForward", CoreType.AIV, input_precision, output_precision)

        self.row, self.col, self.col_half = self._initialize_dimensions()
        self._initialize_tensors(input_precision)
        if input_precision == DType.BF16:
            self._initialize_operations_bf16()
        else:
            self._initialize_operations_fp32()

    def _initialize_dimensions(self) -> tuple[str, str, str]:
        row = "row"
        col = "col"
        col_half = "col_half"
        return row, col, col_half

    def _initialize_tensors(self, input_precision) -> None:
        self.input_x1 = TensorData("input_x1", input_precision, [self.row, self.col], MemLoc.GM)
        self.input_x2 = TensorData("input_x2", input_precision, [self.row, self.col], MemLoc.GM)
        self.input_gamma = TensorData("input_gamma", input_precision, [self.col], MemLoc.GM)
        self.gamma_ub = TensorData("gamma_ub", input_precision, [self.col], MemLoc.UB)
        self.tmp_x = TensorData("tmp_x", input_precision, [self.row, self.col], MemLoc.UB)
        self.ub_gamma = TensorData("ub_gamma", DType.FP32, [self.col], MemLoc.UB)
        self.x1_add_x2 = TensorData("x1_add_x2", DType.FP32, [self.row, self.col], MemLoc.UB)
        self.x_square = TensorData("x_square", DType.FP32, [self.row, self.col], MemLoc.UB)
        self.x_square_per_dim = TensorData("x_square_per_dim", DType.FP32, [self.row, self.col], MemLoc.UB)
        self.vadd_1 = TensorData("vadd_1", DType.FP32, [self.row, self.col_half], MemLoc.UB)
        self.vadd_2 = TensorData("vadd_2", DType.FP32, [self.row, self.col_half], MemLoc.UB)
        self.reduce_sum_result = TensorData("reduce_sum_result", DType.FP32, [self.row, 1], MemLoc.UB)
        self.reduce_sum_add_eps = TensorData("reduce_sum_add_eps", DType.FP32, [self.row, 1], MemLoc.UB)
        self.sqrt_result = TensorData("sqrt_result", DType.FP32, [self.row, 1], MemLoc.UB)
        self.rstd = TensorData("rstd", DType.FP32, [self.row, 1], MemLoc.UB)
        self.rstd_gm = TensorData("rstd_gm", DType.FP32, [self.row, 1], MemLoc.GM)
        self.broadcast = TensorData("broadcast", DType.FP32, [self.row, self.col], MemLoc.UB)
        self.x1_add_x2_mul_broadcast = TensorData("x1_add_x2_mul_broadcast",
                                                  DType.FP32,
                                                  [self.row, self.col],
                                                  MemLoc.UB)
        self.out = TensorData("out", input_precision, [self.row, self.col], MemLoc.GM)
        self.work_buf = TensorData("work_buf", DType.FP32, [64], MemLoc.UB)
        self.one_buf = TensorData("one_buf", DType.FP32, [1], MemLoc.UB)

    def _initialize_operations_bf16(self) -> None:
        """bf16 路径: 按 add_rms_norm.h CopyIn + Compute(bf16) + CopyOutY 的每行 API 序列构建。
        每个算子对应 kernel 中一次 vector intrinsic 调用 (含 PipeBarrier -> pipe_barrier=True),
        ReduceSumFP32ToBlock 展开为 VECTOR_DUP + VADD + VCADD (add_rms_norm_base.h)。"""
        self.add_rms_norm_op = [
            # CopyIn: Cast(x1), Cast(x2)  (MTE2 搬入 x1/x2, 输入 GM)
            VectorBasicOp(VecOpType.CONV_BF162F32, [self.input_x1, self.input_x2],
                          [self.x1_add_x2, self.tmp_x], pipe_barrier=False),
            # Add(xFp32, xFp32)  (add_rms_norm.h CopyIn bf16 分支)
            VectorBasicOp(VecOpType.VADD, [self.tmp_x, self.tmp_x], [self.tmp_x]),
            # Cast(xLocal, x1_fp32, RINT) -> x CopyOut (MTE3)
            VectorBasicOp(VecOpType.CONV_F322BF16, [self.tmp_x], [self.tmp_x]),
            # Compute(bf16): Mul(sqx, x_fp32, x_fp32)
            VectorBasicOp(VecOpType.VMUL, [self.tmp_x, self.tmp_x], [self.x_square]),
            # Muls(sqx, sqx, avgFactor)
            VectorBasicOp(VecOpType.VMULS, [self.x_square], [self.x_square_per_dim]),
            # ReduceSumFP32ToBlock: Duplicate(work, 0, 64)
            VectorBasicOp(VecOpType.VECTOR_DUP, [self.work_buf], [self.work_buf]),
            # Add(work, src, work, 112 repeats)
            VectorBasicOp(VecOpType.VADD, [self.x_square_per_dim, self.work_buf], [self.work_buf]),
            # BlockReduceSum(dst, work)
            VectorBasicOp(VecOpType.VCADD, [self.work_buf], [self.reduce_sum_result]),
            # Adds(sqx, sqx, epsilon, 1)
            VectorBasicOp(VecOpType.VADDS, [self.reduce_sum_result], [self.reduce_sum_add_eps]),
            # Sqrt(sqx, sqx, 1)
            VectorBasicOp(VecOpType.VSQRT, [self.reduce_sum_add_eps], [self.sqrt_result]),
            # Duplicate(reduce_buf, ONE, 1)
            VectorBasicOp(VecOpType.VECTOR_DUP, [self.one_buf], [self.one_buf]),
            # Div(sqx, reduce_buf, sqx, 1) -> rstd (V_S/S_V 标量事件对后 Muls 使用标量)
            VectorBasicOp(VecOpType.VDIV, [self.sqrt_result], [self.rstd, self.rstd_gm]),
            # Muls(x_fp32, x_fp32, rstdValue)
            VectorBasicOp(VecOpType.VMULS, [self.tmp_x], [self.tmp_x]),
            # Cast(yLocal bf16) + Cast(x_fp32 back) 往返舍入
            VectorBasicOp(VecOpType.CONV_F322BF16, [self.tmp_x], [self.tmp_x]),
            VectorBasicOp(VecOpType.CONV_BF162F32, [self.tmp_x], [self.tmp_x]),
            # Cast(sqx, gammaLocal) 每行将 bf16 gamma 转 fp32 (gamma GM->UB 每核仅 CopyInGamma 一次)
            VectorBasicOp(VecOpType.CONV_BF162F32, [self.gamma_ub], [self.ub_gamma]),
            # Mul(x_fp32, x_fp32, gamma_fp32)
            VectorBasicOp(VecOpType.VMUL, [self.tmp_x, self.ub_gamma], [self.tmp_x]),
            # Cast(yLocal, x_fp32, RINT) -> y CopyOut (MTE3)
            VectorBasicOp(VecOpType.CONV_F322BF16, [self.tmp_x], [self.out]),
        ]

    def _initialize_operations_fp32(self) -> None:
        self.add_rms_norm_op = [
            VectorBasicOp(VecOpType.VADD, [self.input_x1, self.input_x2], [self.x1_add_x2, self.out],
                          pipe_barrier=False),
            VectorBasicOp(VecOpType.VMUL_SELF, [self.x1_add_x2, self.x1_add_x2], [self.x_square]),
            VectorBasicOp(VecOpType.VMULS, [self.x_square], [self.x_square_per_dim]),
            VectorBasicOp(VecOpType.MOVEV, [self.x_square_per_dim], [self.x_square_per_dim]),
            VectorBasicOp(VecOpType.VADD, [self.vadd_1, self.vadd_1], [self.vadd_1]),
            VectorBasicOp(VecOpType.VADD, [self.vadd_2, self.vadd_2], [self.vadd_2]),
            VectorBasicOp(VecOpType.VCADD, [self.vadd_2], [self.reduce_sum_result]),
            VectorBasicOp(VecOpType.VADDS, [self.reduce_sum_result], [self.reduce_sum_add_eps]),
            VectorBasicOp(VecOpType.VSQRT, [self.reduce_sum_add_eps], [self.sqrt_result]),
            VectorBasicOp(VecOpType.VDIV, [self.sqrt_result], [self.rstd, self.rstd_gm]),
            VectorBasicOp(VecOpType.VBRCB, [self.rstd], [self.broadcast]),
            VectorBasicOp(VecOpType.VCOPY, [self.broadcast], [self.broadcast]),
            VectorBasicOp(VecOpType.VMUL, [self.x1_add_x2, self.broadcast], [self.x1_add_x2_mul_broadcast]),
            VectorBasicOp(VecOpType.VMUL, [self.x1_add_x2_mul_broadcast, self.input_gamma], [self.out]),
        ]

    def get_tiling_strategy(self, shapes: list) -> list[TilingParam]:
        """
        基于 kernel tiling 源码参数确定 (m1, n1)：
        - MODE_NORMAL: rowFactor=64, ubFactor=12288 (UB_FACTOR_B16)
          行方向每个外循环处理最多 rowFactor 行，不切列 (cols <= 12288)
        - MODE_SINGLE_N (blockFactor==1): 每核 1 整行，不切列
          发生在 rows <= numCore 时
        """
        cols = shapes[0][-1]
        if self.input_precision == DType.BF16:
            # 当 cols <= UB_FACTOR_B16(=12288) 时，kernel 不切列 (MODE_NORMAL / MODE_SINGLE_N)
            # m1 使用 kernel 的 rowFactor=64
            return [TilingParam(0, 0, 0, self.ROW_FACTOR, cols, 0, 0, 48, 1,
                                swizzle_offset=1, swizzle_direction=0)]
        return [TilingParam(0, 0, 0, self.ROW_FACTOR, 128, 0, 0, 48, 1,
                            swizzle_offset=1, swizzle_direction=0)]

    def _get_pipeline_config(self, cols: int) -> list:
        """
        MODE_SINGLE_N/NORMAL 均使用事件同步:
        MTE2 和 VEC 串行，MTE3 可与下一 tile 的 MTE2+VEC 重叠。
        """
        return [(CoreUnit.AIV_MTE2, CoreUnit.VEC)]

    # ------------------------------------------------------------------
    # bf16 kernel 级结构模型 (对齐 add_rms_norm_tiling.cpp + add_rms_norm.h/single_n.h)
    # ------------------------------------------------------------------
    @staticmethod
    def _block_plan(rows: int, num_core: int) -> tuple[int, int]:
        """add_rms_norm_tiling.cpp CalculateBlockParameters:
        blockFactor = ceil(numRow/numCore); useCoreNum = ceil(numRow/blockFactor)。
        numCore = GetCoreNumAiv()：引擎将请求核数写入 tiling_param(w/parallel_core_num)。"""
        block_factor = _ceil_div(rows, num_core)
        use_core = _ceil_div(rows, block_factor)
        return block_factor, use_core

    def _copy_issue_us(self, aicore: AICoreCostModel) -> float:
        """单次 DataCopyPad 下发时延下限, 来源 arc config pkt_param["64B"][0] (add.py 同源用法)。"""
        pkt = aicore.arc_config.pkt_param
        if not pkt:
            return 0.0
        return float(pkt.get("64B", (0.0, 0.0))[0])

    def _per_call_vec_cycles(self, aicore: AICoreCostModel, shape_dict: dict) -> float:
        """按每次 API 调用计 head + interval + computing 周期 (vec_cycle_910B1.csv)。
        time_vec 只对首个 op 计 head, 这里对每个 op (即 kernel 中每次 intrinsic 调用) 都计。"""
        from core.common.entity import CycleType
        arc = aicore.arc_config
        total = 0.0
        for op in self.add_rms_norm_op:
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
        return total

    def _time_predict_kernel_bf16(
            self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        arc = aicore.arc_config
        rows = 1
        for i in range(len(shapes[0]) - 1):
            rows *= shapes[0][i]
        cols = shapes[0][-1]

        # GetCoreNumAiv(): 引擎按请求 core_num 注入 tiling_param(parallel_core_num);
        # gap5 场景 core_num=None -> yaml vec_core_num=40
        num_core_aiv = max(int(tiling_param[0].parallel_core_num or _NUM_CORE_AIV), 1)
        block_factor, use_core = self._block_plan(rows, num_core_aiv)
        # 按 tiling 源码恢复真实 useCoreNum (引擎会把 w 重置为全核数)
        tiling_param[0].w = use_core
        tiling_param[0].core_num = use_core
        tiling_param[0].parallel_core_num = use_core

        dtype_size = self.input_precision.size  # bf16 = 2
        row_bytes = cols * dtype_size
        flag_us = _FLAG_INSTR_CYCLES / arc.clock_freq

        def load_us(vol: float) -> float:
            # CopyIn 中 DataCopy(x1)/DataCopy(x2) 连续下发, 描述符流水衔接 (add_rms_norm.h CopyIn),
            # 每行 2*cols*2B=28KB 按 bandwidth 表流式计
            return aicore.time_mte2_aiv([vol], 0, use_core, True)

        def store_us(vol: float, exposed: bool) -> float:
            # x CopyOut 后续仍有 VEC(norm) 段, 其下发与后续计算重叠 (add_rms_norm.h CopyIn);
            # y CopyOut 是行内最后一条 MTE3, 下发时延无法掩盖 -> 取小包时延下限 (pkt_param 64B)
            t = aicore.time_mte3([vol], 0, use_core, True)
            return max(t, self._copy_issue_us(aicore)) if exposed else t

        # 每行: CopyIn(x1, x2) -> VEC(add 路径) -> x CopyOut -> VEC(norm 路径) -> y CopyOut
        # BUFFER_NUM=1 (add_rms_norm_base.h): outQueueY 同时承载 x/y 输出, 行内 MTE2/VEC/MTE3 串行
        mte2_row = load_us(row_bytes) + load_us(row_bytes)
        mte3_row = store_us(row_bytes, exposed=False) + store_us(row_bytes, exposed=True)
        shape_dict = {self.row: 1, self.col: cols, self.col_half: cols // 2}
        vec_row_us = self._per_call_vec_cycles(aicore, shape_dict) / arc.clock_freq
        # 每行 12 条队列事件指令 (EnQue/DeQue/SetFlag/WaitFlag, 见文件头注释)
        row_us = mte2_row + vec_row_us + mte3_row + _FLAGS_PER_ROW_NORMAL * flag_us

        # 每核一次: CopyInGamma (GM->UB bf16 gamma) + CopyOutRstd (blockFactor 个 fp32)。
        # SINGLE_N (add_rms_norm_single_n.h): gamma 拷贝(line 259)与 rstd 拷贝(line 302)之后
        # 仍有 ~10 个 VEC 操作, MTE2_V/MTE3_V 等待在后续 VEC 期间到达 -> 与计算重叠, 不计。
        # NORMAL (add_rms_norm.h): CopyInGamma 在行循环前 DeQue, CopyOutRstd 是 SubProcess 末操作
        # -> 均暴露在关键路径。
        is_single_n = block_factor == 1 and rows <= num_core_aiv
        if is_single_n:
            gamma_us = 0.0
            rstd_us = 0.0
        else:
            gamma_us = load_us(row_bytes)
            rstd_us = store_us(block_factor * 4, exposed=True)

        # kernel launch 开销 (arc config kernel_launch_overhead; add.py / kernel_launch.py 同源)
        launch_cfg = arc.kernel_launch_overhead
        launch_us = 0.0
        if launch_cfg is not None:
            launch_us = launch_cfg.fixed_us + launch_cfg.per_block_us * min(num_core_aiv, use_core)

        # AiCPU 逐块下发: 复用 swi_glu.py PER_CORE_DISPATCH_US 口径 (其注释明确每块下发含
        # "各自独立完成入口序列的可见延迟", 即入口/GET_TILING_DATA/InitBuffer 已涵盖于此,
        # 不另计 KERNEL_ENTRY_US 以免双重计费)。存量 ×1.9/×0.25 校准由该结构替换。
        core_time = block_factor * row_us + gamma_us + rstd_us + launch_us + PER_CORE_DISPATCH_US * use_core
        vec_total = block_factor * vec_row_us
        mte2_total = block_factor * mte2_row + gamma_us
        mte3_total = block_factor * mte3_row
        total_bytes = rows * cols * dtype_size * 3 + rows * 4  # x1+x2 读, y 写(含 x 复用同量级), rstd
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
        return ret

    def time_predict(
            self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        if self.input_precision == DType.BF16:
            return self._time_predict_kernel_bf16(shapes, tiling_param, aicore)

        rows = 1
        for i in range(len(shapes[0]) - 1):
            rows *= shapes[0][i]
        cols = shapes[0][-1]
        logger.info("rows = %s", rows)
        logger.info("cols = %s", cols)

        tiling = tiling_param[0]

        section = Section(
            0,
            CoreType.AIV,
            rows,
            0,
            cols,
            tiling,
            self.input_precision,
            self.output_precision,
        )
        catlass_tiling = CatlassTiling()
        input_tiles, output_tiles = catlass_tiling.generate_tiles(section)
        logger.info("len(input_tiles) = %s", len(input_tiles))
        for tile in input_tiles:
            tile.fused_op = self.add_rms_norm_op
            shape_dict = {
                self.row: tile.rows,
                self.col: tile.cols,
                self.col_half: tile.cols // 2,
            }
            tile.shape_dict = shape_dict

        aiv_pipe = AIVPipeline(aicore, tiling_param[0])

        core_set = {tile.core for tile in input_tiles}
        size_by_core = {
            core: sum([t.size for t in input_tiles if t.core == core])
            for core in core_set
        }
        max_size_core = max(size_by_core.items(), key=lambda x: x[1])[0]
        input_tiles_new = [tile for tile in input_tiles if tile.core == max_size_core]
        pipe_ana_config = self._get_pipeline_config(cols)
        ret = aiv_pipe.calculate_time(input_tiles_new, output_tiles, PipeAnaConfig(pipe_ana_config))
        # 经验校准：单行场景 VEC 流水线无 row-loop 开销，MODE_SINGLE_N 场景需补偿 PipeBarrier 开销
        if rows == 1:
            ret[ResultKey.CORE_TIME] *= 0.25
        elif rows <= tiling_param[0].m1:
            ret[ResultKey.CORE_TIME] *= 1.9
        return ret
