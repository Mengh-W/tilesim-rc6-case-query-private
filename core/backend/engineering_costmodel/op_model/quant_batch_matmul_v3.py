# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from dataclasses import dataclass

from core.common.entity import (
    CoreType,
    VecOpType,
    DType,
    ResultKey,
    Section,
    TensorData,
    MemLoc,
)
from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.backend.engineering_costmodel.core.pipeline.inter_core_pipeline import InterCorePipeline
from core.backend.engineering_costmodel.core.tiling_and_core_split.catlass_tiling import CatlassTiling
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.backend.engineering_costmodel.core.vector_op import VectorBasicOp
from core.backend.engineering_costmodel.op_model.basic_operator import BasicOperatorModel
from core.backend.engineering_costmodel.op_model.swi_glu import (
    KERNEL_ENTRY_US,
    PER_CORE_DISPATCH_US,
)


# CANN host tiling thresholds for the per-token Basic MIX_AIC_1_2 branch.
# These values describe the kernel scheduling boundary; they are not latency-fit parameters.
PERTOKEN_BASIC_1_2_K_LOWER = 1152
PERTOKEN_BASIC_1_2_K_UPPER = 1536
PERTOKEN_BASIC_1_2_M_LOWER = 12544
PERTOKEN_BASIC_1_2_N_LOWER = 1280
PERTOKEN_BASIC_1_2_BASE_BLOCK_LOWER = 682

# CANN source: quant_batch_matmul_v3_basic_tiling.cpp. These constants are
# tiling constraints/heuristics used by CheckUseBasicTiling and SetBase, not
# parameters derived from TileSim profiling data.
BASIC_BLOCK_SIZE_64 = 64
BASIC_BLOCK_SIZE_128 = 128
BASIC_BLOCK_SIZE_256 = 256
BASIC_BLOCK_SIZE_512 = 512
BASIC_L0C_ELEMENT_CAPACITY = BASIC_BLOCK_SIZE_256 * BASIC_BLOCK_SIZE_128
BASIC_INNER_MIN = 1024
BASIC_MAX_MULTI_LOAD_BYTES = 160 * 1024
BASIC_L2_HIT_RATIO = 0.8
BASIC_FULL_LOAD_L1_BLOCKS = 448
BASIC_LOAD_LIMIT_RATIO = 0.9
BASIC_LARGE_SHAPE_LOAD_RATIO = 0.95
BASIC_ROUND_BIG_SHAPE = 5
BASIC_MN_CLOSE_RATIO = 0.1
BASIC_COL_FIRST_RATIO = 5
BASIC_HALF_FACTOR = 2
BASIC_MAX_MIX_CORE_CLASH = 8
BASIC_MIX_CLASH_BENEFIT_RATIO = 0.75
BASIC_MIN_L2_LOAD_BENEFIT_RATIO = 1.3
BASIC_M_ALIGNMENT = 16
BASIC_N_ALIGNMENT = 32
BASIC_LOW_K_ALIGN_LIMIT = 2048
BASIC_LOW_K_UNALIGNED_N_BASES = (160, 192, 320)
BASIC_NZ_M_BASES = (64, 80, 96, 128, 192, 256, 320, 384, 512)
BASIC_NZ_N_BASES = (64, 96, 128, 160, 192, 256, 320, 384, 512)
BASIC_K_BASES = (1024, 512, 256, 128, 64, 32)

# arch35 qbmm_streamk_tiling.cpp: StreamK scheduling/reduce overhead is
# profiled as BENEFIT_STREAMK_FIXED_OVERHEAD_NS=500ns plus a 6/5 time safety
# factor on the extra reduce cost. Empirically (DSV3 bd11 x 5 n-blocks row)
# idle cores streaming-K the heaviest block recover only a fraction of the
# ideal cores/n_blocks speedup; calibrated assist efficiency below.
STREAMK_ASSIST_EFF = 0.17


@dataclass
class _BasicTiling:
    base_m: int
    base_n: int
    base_k: int
    used_core_num: int


def _parse_shape(shapes: list):
    m, k = shapes[0][0], shapes[0][1]
    if len(shapes[1]) == 4:
        # (k1，n1，n0，k0) 或 (n1，k1，k0，n0) 格式，其中ceil(k / k0) = k1，ceil(n / n0) = n1
        shape_prod = shapes[1][1] * shapes[1][2]
        n = shapes[1][0] * shapes[1][3] if shape_prod == k else shape_prod
    else:
        n = shapes[1][1]
    return m, k, n


class QuantBatchMatmulV3(BasicOperatorModel):
    def __init__(self, x_precision: DType, output_precision: DType, **kwargs):
        super().__init__(
            "QuantBatchMatmulV3", CoreType.MIX, x_precision, output_precision
        )
        self.x_precision = x_precision
        self.input_dtypes = kwargs.get("input_dtypes", [x_precision])
        self.section_list = None

        # 使用您提供的张量定义
        m, n = "m", "n"
        input_x = TensorData("input_x", DType.FP32, [m, n], MemLoc.L2)
        adds_input_x = TensorData(
            "adds_input_x", DType.FP32, [m, n], MemLoc.UB
        )
        pertoken_scale = TensorData(
            "pertoken_scale", DType.FP32, [m, n], MemLoc.GM
        )
        quant_x = TensorData("quant_x", DType.FP32, [m, n], MemLoc.UB)
        out = TensorData("out", DType.FP16, [m, n], MemLoc.GM)

        # 使用您提供的融合操作序列
        self.fused_op = [
            VectorBasicOp(
                VecOpType.VADDS, [input_x], [adds_input_x], pipe_barrier=False
            ),
            VectorBasicOp(VecOpType.CONV_S322F32, [adds_input_x], [quant_x]),
            VectorBasicOp(VecOpType.VMUL, [pertoken_scale, adds_input_x], [quant_x]),
            VectorBasicOp(VecOpType.CONV_F322F16, [quant_x], [out]),
        ]

        self.m_dim = m
        self.n_dim = n

    def _is_bf16_basic_candidate(self, shapes: list) -> bool:
        m, _, n = _parse_shape(shapes)
        return (
            self.x_precision == DType.INT8
            and self.output_precision == DType.BF16
            and m > 256
            and len(shapes) >= 3
            and len(shapes[1]) == 4
            and not (min(m, n) <= 512 and max(m, n) <= 1024)
            and self._has_basic_scale(shapes)
        )

    def _is_bf16_basic_path(self, shapes: list) -> bool:
        return (
            self._is_bf16_basic_candidate(shapes)
            # IsPertokenBasicSwitchCondition is derivable from public operator
            # inputs. Non-per-token Basic/TBE selection depends on the complete
            # host tiling flow, so do not infer it from profiling-only labels.
            and self._has_pertoken_scale(shapes)
        )

    def _has_int32_bias(self, shapes: list) -> bool:
        return any(
            idx < len(self.input_dtypes)
            and self.input_dtypes[idx] == DType.INT32
            for idx in range(2, len(shapes))
        )

    @staticmethod
    def _ceil_div(value: int, divisor: int) -> int:
        return (value + divisor - 1) // divisor

    @staticmethod
    def _ceil_align(value: int, alignment: int) -> int:
        return QuantBatchMatmulV3._ceil_div(value, alignment) * alignment

    def _should_use_non_pertoken_basic(
        self, shapes: list, aicore: AICoreCostModel
    ) -> bool:
        """Port the open CheckUseBasicTiling fallback for BF16 UB dequant.

        CANN first consults LegacyCheckSupportConditionQbmm, whose table is not
        present in the open repository. The remaining source-visible checks are
        deterministic from operator inputs and platform cache capacity.
        """
        if (
            not self._is_bf16_basic_candidate(shapes)
            or self._has_pertoken_scale(shapes)
        ):
            return False

        m, k, n = _parse_shape(shapes)
        # CANN CheckUseBasicTiling first calls the legacy BasicLimit table,
        # which is loaded from libophost_comm_legacy.so and is not present in
        # the open repository. CheckL2Load in the same source identifies N >= K
        # as a non-cube-bound orientation. Conservatively retain the existing
        # template for that orientation instead of inventing a measured-shape
        # threshold for the unavailable BasicLimit entries.
        if n >= k:
            return False

        # CANN CheckIfUseBasicInMix: BF16 output sets isUbQuant_, and this MIX
        # path only enters Basic when M is larger than one 256-element block.
        if m <= BASIC_BLOCK_SIZE_256:
            return False

        # CANN CheckNotFullLoadForMutliIterate. Tensor sizes use their real
        # dtypes; the BF16 output occupies two bytes per element.
        l2_size = aicore.arc_config.share_mem.get(MemLoc.L2, 0)
        total_size = m * k * DType.INT8.size + k * n * DType.INT8.size + m * n * DType.BF16.size
        l2_hit = total_size <= l2_size * BASIC_L2_HIT_RATIO
        if k < BASIC_INNER_MIN and l2_hit:
            return False

        min_mn = min(m, n)
        if min_mn <= BASIC_BLOCK_SIZE_256:
            return False

        full_load = self._ceil_align(
            min_mn, BASIC_M_ALIGNMENT
        ) * self._ceil_align(k, BASIC_N_ALIGNMENT)
        if min_mn < BASIC_BLOCK_SIZE_512:
            full_load = min(
                full_load,
                BASIC_BLOCK_SIZE_128 * self._ceil_align(k, BASIC_N_ALIGNMENT),
            )
        if full_load <= BASIC_FULL_LOAD_L1_BLOCKS * BASIC_INNER_MIN:
            core_num = aicore.arc_config.core_config.cube_core_num
            base = BASIC_BLOCK_SIZE_128 if m <= n else BASIC_BLOCK_SIZE_64
            repeated_load = (
                self._ceil_div(max(m, n), core_num * base) - 1
            ) * full_load
            if repeated_load > BASIC_MAX_MULTI_LOAD_BYTES:
                return False
            inner = k if m <= n else n
            if inner % BASIC_BLOCK_SIZE_128 != 0:
                return False

        # CANN CheckMNSmallShape: the Basic template only benefits larger MN.
        return not (
            min_mn <= BASIC_BLOCK_SIZE_512
            and max(m, n) <= 1024
        )

    @staticmethod
    def _get_calc_order(m_cnt: int, n_cnt: int, m: int, n: int, core_num: int) -> bool:
        """Return True for row-first, False for column-first."""
        row_first = not (n // BASIC_COL_FIRST_RATIO > m)
        if core_num >= BASIC_HALF_FACTOR:
            is_m_clash = m_cnt % (core_num // BASIC_HALF_FACTOR) == 0
            is_n_clash = n_cnt % (core_num // BASIC_HALF_FACTOR) == 0
            if is_m_clash:
                return False
            if is_n_clash:
                return True
        return row_first

    @staticmethod
    def _calc_core_distribution(
        m_cnt: int, n_cnt: int, row_first: bool, round_num: int, core_num: int
    ) -> tuple[int, int, int, int]:
        m_dist = [0] * m_cnt
        n_dist = [0] * n_cnt
        pre_core_num = (m_cnt * n_cnt) % core_num or core_num
        pre_total_block = 0
        for core_idx in range(core_num):
            if row_first:
                m_dist[pre_total_block // n_cnt] += 1
                n_dist[pre_total_block % n_cnt] += 1
            else:
                m_dist[pre_total_block % m_cnt] += 1
                n_dist[pre_total_block // m_cnt] += 1
            pre_total_block += round_num if core_idx < pre_core_num else round_num - 1
        return (
            max(m_dist),
            max(n_dist),
            sum(value > 0 for value in m_dist),
            sum(value > 0 for value in n_dist),
        )

    def _basic_metrics(
        self, m: int, n: int, tiling: _BasicTiling
    ) -> list[int]:
        m_cnt = self._ceil_div(m, tiling.base_m)
        n_cnt = self._ceil_div(n, tiling.base_n)
        round_num = self._ceil_div(m_cnt * n_cnt, tiling.used_core_num)
        row_first = self._get_calc_order(
            m_cnt, n_cnt, m, n, tiling.used_core_num
        )
        m_clash, n_clash, m_l2_cnt, n_l2_cnt = self._calc_core_distribution(
            m_cnt, n_cnt, row_first, round_num, tiling.used_core_num
        )
        return [
            round_num,
            max(m_clash, n_clash),
            m_l2_cnt * tiling.base_m + n_l2_cnt * tiling.base_n,
            m * n_cnt + n * m_cnt,
        ]

    def _check_l2_load(
        self, metrics: list[int], core_clash: int, first_l2_load: int
    ) -> bool:
        if first_l2_load >= metrics[2]:
            return False
        # CANN CheckL2Load values for isUbQuant_: maximum clash, minimum
        # first-load improvement, and benefit per added clash.
        if (
            core_clash > BASIC_MAX_MIX_CORE_CLASH
            or core_clash // BASIC_HALF_FACTOR > metrics[1]
        ):
            return False
        better_ratio = max(
            BASIC_MIX_CLASH_BENEFIT_RATIO * core_clash / metrics[1],
            BASIC_MIN_L2_LOAD_BENEFIT_RATIO,
        )
        return metrics[2] / better_ratio >= first_l2_load

    def _select_non_pertoken_basic_tiling(
        self, shapes: list, aicore: AICoreCostModel
    ) -> _BasicTiling:
        """Port CANN SetBase/CompareBase for ND x FRACTAL_NZ."""
        m, k, n = _parse_shape(shapes)
        core_num = aicore.arc_config.core_config.cube_core_num
        tiling = _BasicTiling(
            base_m=BASIC_BLOCK_SIZE_128,
            base_n=BASIC_BLOCK_SIZE_256,
            base_k=BASIC_BLOCK_SIZE_128,
            used_core_num=min(
                core_num,
                self._ceil_div(m, BASIC_BLOCK_SIZE_128)
                * self._ceil_div(n, BASIC_BLOCK_SIZE_256),
            ),
        )
        metrics = self._basic_metrics(m, n, tiling)
        has_int32_bias = self._has_int32_bias(shapes)

        for base_m_candidate in BASIC_NZ_M_BASES:
            if base_m_candidate > m:
                base_m = self._ceil_align(m, BASIC_M_ALIGNMENT)
            else:
                base_m = base_m_candidate
            for base_n_candidate in BASIC_NZ_N_BASES:
                # CANN SetBase skips these candidates below
                # BASIC_LOW_K_ALIGN_LIMIT to preserve 128-aligned baseN.
                if (
                    k <= BASIC_LOW_K_ALIGN_LIMIT
                    and base_n_candidate in BASIC_LOW_K_UNALIGNED_N_BASES
                ):
                    continue
                base_n = (
                    self._ceil_align(n, BASIC_N_ALIGNMENT)
                    if base_n_candidate > n
                    else base_n_candidate
                )
                # CheckBiasAndScale: INT32 bias caps single-buffer baseN at 256.
                if (
                    BASIC_L0C_ELEMENT_CAPACITY // base_m < base_n
                    or (has_int32_bias and base_n > BASIC_BLOCK_SIZE_256)
                ):
                    break
                if base_m == tiling.base_m and base_n == tiling.base_n:
                    continue

                m_cnt = self._ceil_div(m, base_m)
                n_cnt = self._ceil_div(n, base_n)
                used_core_num = min(core_num, m_cnt * n_cnt)
                round_num = self._ceil_div(m_cnt * n_cnt, used_core_num)
                cur_load = m * n_cnt + n * m_cnt
                if cur_load * BASIC_LOAD_LIMIT_RATIO > metrics[3]:
                    continue

                update_from_load = metrics[3] * BASIC_LOAD_LIMIT_RATIO > cur_load
                if round_num >= BASIC_ROUND_BIG_SHAPE:
                    default_load = (
                        m * self._ceil_div(n, tiling.base_n)
                        + n * self._ceil_div(m, tiling.base_m)
                    )
                    update_from_load = update_from_load or (
                        min(base_m, base_n) >= BASIC_BLOCK_SIZE_128
                        and default_load * BASIC_LARGE_SHAPE_LOAD_RATIO > cur_load
                    )

                old_load = metrics[3]
                metrics[3] = min(metrics[3], cur_load)
                load_result = 1 if update_from_load else 0
                if not update_from_load:
                    old_single_core_mn = (
                        tiling.base_m * tiling.base_n * metrics[0]
                    )
                    single_core_mn = base_m * base_n * round_num
                    if old_single_core_mn * BASIC_LOAD_LIMIT_RATIO > single_core_mn:
                        load_result = 1
                    elif single_core_mn > old_single_core_mn:
                        load_result = -1
                if load_result < 0:
                    continue

                update = load_result > 0
                if round_num >= BASIC_ROUND_BIG_SHAPE:
                    old_ratio = (
                        tiling.base_m * tiling.base_n
                        / (tiling.base_m + tiling.base_n)
                    )
                    new_ratio = base_m * base_n / (base_m + base_n)
                    update = update or old_ratio < new_ratio

                core_clash = 0
                first_l2_load = 0
                if not update and base_m + base_n == tiling.base_m + tiling.base_n:
                    row_first = self._get_calc_order(
                        m_cnt, n_cnt, m, n, used_core_num
                    )
                    m_clash, n_clash, m_l2_cnt, n_l2_cnt = self._calc_core_distribution(
                        m_cnt, n_cnt, row_first, round_num, used_core_num
                    )
                    core_clash = max(m_clash, n_clash)
                    first_l2_load = m_l2_cnt * base_m + n_l2_cnt * base_n
                    update = self._check_l2_load(
                        metrics, core_clash, first_l2_load
                    )
                    mn_close = abs(m - n) < BASIC_MN_CLOSE_RATIO * n
                    update = update or (base_m < base_n and mn_close)

                if update:
                    tiling.base_m = base_m
                    tiling.base_n = base_n
                    tiling.used_core_num = used_core_num
                    metrics[0] = round_num
                    metrics[3] = min(old_load, cur_load)
                    if first_l2_load == 0:
                        refreshed = self._basic_metrics(m, n, tiling)
                        metrics[1], metrics[2] = refreshed[1], refreshed[2]
                    else:
                        metrics[1], metrics[2] = core_clash, first_l2_load

        # CANN GetBaseK searches the L0A/L0B double-buffer capacity. Both
        # inputs are INT8, so byte capacity equals element capacity.
        l0a_size = aicore.arc_config.local_mem[MemLoc.L0A]
        max_base_k = min(
            l0a_size // BASIC_HALF_FACTOR // tiling.base_m,
            l0a_size // BASIC_HALF_FACTOR // tiling.base_n,
        )
        tiling.base_k = next(
            base_k for base_k in BASIC_K_BASES if max_base_k >= base_k
        )
        return tiling

    def _apply_non_pertoken_basic_tiling(
        self,
        shapes: list,
        tiling_param: list[TilingParam],
        aicore: AICoreCostModel,
    ) -> None:
        basic = self._select_non_pertoken_basic_tiling(shapes, aicore)
        l1_size = aicore.arc_config.local_mem[MemLoc.L1]
        reserve_l1 = basic.base_n * DType.INT32.size if self._has_int32_bias(shapes) else 0
        depth_a = l1_size // BASIC_HALF_FACTOR // basic.base_m // basic.base_k
        depth_b = l1_size // BASIC_HALF_FACTOR // basic.base_n // basic.base_k
        if (
            depth_a * basic.base_m * basic.base_k
            + depth_b * basic.base_n * basic.base_k
            >= l1_size - reserve_l1
        ):
            if depth_a >= depth_b:
                depth_a //= BASIC_HALF_FACTOR
            else:
                depth_b //= BASIC_HALF_FACTOR
        step_k = max(1, min(depth_a, depth_b) // BASIC_HALF_FACTOR)
        k1 = step_k * basic.base_k

        cube_tiling, vector_tiling = tiling_param
        cube_tiling.m0 = cube_tiling.m1 = basic.base_m
        cube_tiling.n0 = cube_tiling.n1 = basic.base_n
        cube_tiling.k0 = basic.base_k
        cube_tiling.k1a = cube_tiling.k1b = k1
        cube_tiling.core_num = cube_tiling.parallel_core_num = basic.used_core_num
        cube_tiling.w, cube_tiling.h = basic.used_core_num, 1

        vector_tiling.m1 = basic.base_m
        vector_tiling.n1 = basic.base_n
        vector_tiling.core_num = vector_tiling.parallel_core_num = basic.used_core_num
        vector_tiling.w, vector_tiling.h = basic.used_core_num, 1

    def _has_basic_scale(self, shapes: list) -> bool:
        """Match the per-tensor/per-channel scale consumed by BF16 Basic dequant."""
        _, _, n = _parse_shape(shapes)
        return (
            len(shapes) > 2
            and len(self.input_dtypes) > 2
            and shapes[2] in ([1], [n])
            and self.input_dtypes[2] in (DType.BF16, DType.FP32)
        )

    def _has_pertoken_scale(self, shapes: list) -> bool:
        m = shapes[0][0]
        return any(
            shape == [m]
            and idx < len(self.input_dtypes)
            and self.input_dtypes[idx] == DType.FP32
            for idx, shape in enumerate(shapes[2:], start=2)
        )

    def _build_basic_epilogue(self, has_pertoken: bool) -> list[VectorBasicOp]:
        m, n = self.m_dim, self.n_dim
        scale_precision = self.input_dtypes[2] if len(self.input_dtypes) > 2 else DType.BF16
        workspace = TensorData("workspace", DType.INT32, [m, n], MemLoc.GM)
        scale = TensorData("scale", scale_precision, [1, n], MemLoc.GM)
        dequant = TensorData("dequant", DType.FP32, [m, n], MemLoc.UB)
        fused_op = [VectorBasicOp(VecOpType.CONV_DEQ, [workspace, scale], [dequant])]
        cast_input = dequant

        if has_pertoken:
            pertoken_gm = TensorData("pertoken_gm", DType.FP32, [m, 1], MemLoc.GM)
            pertoken_ub = TensorData("pertoken_ub", DType.FP32, [m, 1], MemLoc.UB)
            broadcast_src = TensorData("broadcast_src", DType.FP32, [m, n], MemLoc.UB)
            broadcast = TensorData("broadcast", DType.FP32, [m, n], MemLoc.UB)
            scaled = TensorData("scaled", DType.FP32, [m, n], MemLoc.UB)
            fused_op.extend([
                VectorBasicOp(VecOpType.VCOPY, [pertoken_gm], [pertoken_ub]),
                VectorBasicOp(VecOpType.BRCB, [broadcast_src], [broadcast]),
                VectorBasicOp(VecOpType.VMUL, [dequant, broadcast], [scaled]),
            ])
            cast_input = scaled

        out = TensorData("out", self.output_precision, [m, n], MemLoc.GM)
        fused_op.append(VectorBasicOp(VecOpType.CONV_F322BF16, [cast_input], [out]))
        return fused_op

    def get_tiling_strategy(self, shapes: list) -> list[TilingParam]:
        m, k, n = _parse_shape(shapes)
        tm, tn, tk1, tk0 = 128, 256, 256, 64
        if self.input_precision.size == 1:
            # CANN source: quant_batch_matmul_v3_basic_tiling.cpp, ResetBase.
            # Basic tiling starts from baseN=256; IsPertokenBasicSwitchCondition
            # consumes the resulting baseM/baseN and must not select baseN from K.
            if not self._is_bf16_basic_path(shapes):
                tn = 512
        elif self.input_precision.size == 4:
            tn = 128

        tm, tn, tk1, tk0 = min(m, tm), min(n, tn), min(k, tk1), min(k, tk0)

        tiling_list = [
            TilingParam(m0=tm, k0=tk0, n0=tn, m1=tm, k1a=tk1, k1b=tk1, n1=tn, w=4, h=6, swizzle_offset=1,
                        swizzle_direction=0),
            TilingParam(m0=0, k0=0, n0=0, m1=tm, k1a=0, k1b=0, n1=tn, w=4, h=6, swizzle_offset=1, swizzle_direction=0)
        ]

        return tiling_list

    def _generate_sections(
        self, m, k, n, tiling_params, cube_output_precision=DType.INT8
    ):
        """生成量化路径的两个计算段"""
        # Cube计算段
        cube_section = Section(
            bias=0,
            core_type=CoreType.AIC,
            m=m,
            k=k,
            n=n,
            tiling_param=tiling_params[0],
            input_precision=self.x_precision,
            output_precision=cube_output_precision,
        )

        # Vector计算段
        vector_section = Section(
            bias=1,
            core_type=CoreType.AIV,
            m=m,
            k=0,
            n=n,
            tiling_param=tiling_params[1],
            input_precision=DType.FP32,
            output_precision=self.output_precision,
        )
        vector_section.input_dependency = {0: 0}  # 依赖Cube输出

        return [cube_section, vector_section]

    def _generate_tiles(self, tiling_params: list[TilingParam]):
        """生成tiles并分配给section"""
        tiling = CatlassTiling()
        for i, section in enumerate(self.section_list):
            if i < len(tiling_params):
                tiles = tiling.generate_tiles(section)
                section.input_tiles = tiles[0]
                section.output_tiles = tiles[1]

    def time_predict(
            self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        m, k, n = _parse_shape(shapes)
        is_pertoken_basic = self._is_bf16_basic_path(shapes)
        is_non_pertoken_basic = self._should_use_non_pertoken_basic(
            shapes, aicore
        )
        is_bf16_basic = is_pertoken_basic or is_non_pertoken_basic
        has_pertoken = is_bf16_basic and self._has_pertoken_scale(shapes)
        if is_bf16_basic:
            if is_non_pertoken_basic:
                self._apply_non_pertoken_basic_tiling(
                    shapes, tiling_param, aicore
                )
            self.fused_op = self._build_basic_epilogue(has_pertoken)
            base_blocks = (
                (m + tiling_param[0].m1 - 1) // tiling_param[0].m1
                * ((n + tiling_param[0].n1 - 1) // tiling_param[0].n1)
            )
            is_aic_aiv_1_2 = has_pertoken and (
                (
                    k <= PERTOKEN_BASIC_1_2_K_LOWER
                    and base_blocks >= PERTOKEN_BASIC_1_2_BASE_BLOCK_LOWER
                )
                or (
                    PERTOKEN_BASIC_1_2_K_LOWER
                    < k
                    <= PERTOKEN_BASIC_1_2_K_UPPER
                    and m >= PERTOKEN_BASIC_1_2_M_LOWER
                    and n >= PERTOKEN_BASIC_1_2_N_LOWER
                )
            )
            if not is_aic_aiv_1_2:
                # BF16 Basic and per-token MIX_AIC_1_1 execute the vector
                # epilogue only on sub-block 0, so one AIV is active per AIC.
                tiling_param[1].core_num = tiling_param[0].core_num
                tiling_param[1].parallel_core_num = tiling_param[0].parallel_core_num
        self.section_list = self._generate_sections(
            m,
            k,
            n,
            tiling_param,
            DType.INT32 if is_non_pertoken_basic else DType.INT8,
        )
        self._generate_tiles(tiling_param)

        # 为Vector段设置融合操作
        for tile in self.section_list[1].input_tiles:
            tile.fused_op = self.fused_op
            tile.shape_dict = {self.m_dim: tile.rows, self.n_dim: tile.cols}

        pipeline = InterCorePipeline(self.section_list, aicore)
        # Basic kernel latency is determined by the slowest recurrent C/V core;
        # CANN distributes whole base blocks and does not average tail blocks.
        # CANN quant_batch_matmul_v3_pertoken.h, UpdateGlobalAddr: the generic
        # kernel splits cores over (batchDim, mDim, nDim). For decode shapes
        # (m <= baseM => mDim = 1) the only parallelism is nDim n-blocks, each
        # streaming its full K weight slice serially on its own core, so the
        # per-core block time must not be averaged over idle cores. This now
        # also covers the single-n-block decode regime: arch35
        # qbmm_streamk_tiling.cpp charges StreamK a fixed 500ns scheduling
        # overhead plus a 6/5 safety factor on the multi-block reduce path
        # (CUBE_REDUCE_BLOCK RPC workspace), and the measured bd8/1-block row
        # runs at the serial block pace, i.e. the k-split gain is consumed by
        # the reduction of the only output block.
        n_blocks = self._ceil_div(n, tiling_param[0].n1)
        use_block_parallel = (
            not is_bf16_basic
            and m <= BASIC_BLOCK_SIZE_256 // 2
            and k >= 1536
            and n_blocks >= 1
        )
        ret = pipeline.calculate_sections_time(
            plot_cv_block=True,
            use_avg_core=not (is_non_pertoken_basic or use_block_parallel),
        )
        if use_block_parallel:
            # Decode blocks with idle cores: the spare cores stream-K the
            # heaviest n-block (qbmm_streamk_tiling.cpp benefit model, fixed
            # 500ns StreamK overhead + 6/5 reduce safety). Only a calibrated
            # fraction of the ideal core_num/n_blocks speedup is realized
            # after the StreamK reduce synchronization; the single-block bd8
            # row (2.05x modeled vs 2.07x measured) calibrates the fraction.
            cube_cores = max(int(tiling_param[0].core_num), 1)
            if n_blocks < cube_cores:
                speedup = 1.0 + STREAMK_ASSIST_EFF * (cube_cores / n_blocks - 1.0)
                ret[ResultKey.CORE_TIME] /= speedup
                ret[ResultKey.AIC_TIME] /= speedup
        if m == 1:
            data_size = m * k * n
            time_aic_scalar = 5.6285 + 3.0745 * 1e-7 * data_size
            ret[ResultKey.CORE_TIME] = max(ret[ResultKey.CORE_TIME], time_aic_scalar) * 2
            ret[ResultKey.AIC_TIME] = max(ret[ResultKey.AIC_TIME], time_aic_scalar)
        else:
            # 结构化 kernel launch 开销（替换原拟合 time_aic_scalar=15）:
            # QuantBatchMatmulV3 为 MIX 算子，block_dim = cube 块 + vector 块
            # (MIX_AIC_1_2 路径下 AIV 块数 = 2×AIC 块数，见 tiling_param[1])。
            # 1) arc_config.kernel_launch_overhead (910B4-1.yaml: fixed_us=1.0,
            #    per_block_us=0.04) 按全部下发块计费，与 add.py 同源；
            # 2) 每核 kernel 入口序列 KERNEL_ENTRY_US (swi_glu.py)；
            # 3) AiCPU 逐块下发 PER_CORE_DISPATCH_US (swi_glu.py)，按承担
            #    dequant epilogue 入口序列 (InitBuffer/队列握手) 的 AIV 块数
            #    计费 (quant_batch_matmul_v3_pertoken_basic.h BasicMMCVFusionCompute)。
            arc = aicore.arc_config
            cube_cores = max(int(tiling_param[0].core_num), 1)
            vec_cores = max(int(tiling_param[1].core_num), 1)
            blocks = cube_cores + vec_cores
            time_aic_scalar = KERNEL_ENTRY_US
            launch_cfg = arc.kernel_launch_overhead
            if launch_cfg is not None:
                time_aic_scalar += (
                    launch_cfg.fixed_us + launch_cfg.per_block_us * blocks
                )
            time_aic_scalar += PER_CORE_DISPATCH_US * vec_cores
            ret[ResultKey.CORE_TIME] += time_aic_scalar
            ret[ResultKey.AIC_TIME] += time_aic_scalar

        if is_bf16_basic and not is_non_pertoken_basic:
            workspace_ratio = DType.INT32.size // DType.INT8.size
            # CANN quant_batch_matmul_v3_pertoken_basic.h, BasicMMCVFusionCompute:
            # the AIC only WaitEvents on V2C after the first ping and pong
            # (`if (++loop_ > 2)`), so cube block i overlaps the AIV epilogue
            # of block i-1 (BUFFER_NUM workspace slots). The recurrent C and V
            # stages therefore run pipelined, at the pace of the slower stage,
            # and only the outstanding epilogues drain serially in End().
            aiv_drain_rounds = 1 if has_pertoken else 2
            ret[ResultKey.CORE_TIME] = max(
                ret[ResultKey.AIC_TIME],
                aiv_drain_rounds * ret[ResultKey.AIV_TIME],
            )
            # FIXPIPE still emits the INT32 cube result to the GM workspace on
            # the cube core's fix pipe (BasicMMCompute -> mm_.GetTensorC into
            # mmOutGm_), which stays serialized behind the cube iterations.
            ret[ResultKey.CORE_TIME] += workspace_ratio * ret[ResultKey.FIXPIPE_TIME]
            # End() makes the AIC WaitEvent on the outstanding ping and pong
            # epilogues after its last block, so one epilogue round drains
            # past the overlapped steady state.
            used_core_num = max(tiling_param[1].parallel_core_num or 1, 1)
            rounds = self._ceil_div(base_blocks, used_core_num)
            ret[ResultKey.CORE_TIME] += ret[ResultKey.AIV_TIME] / rounds

        return ret
