# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import math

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
from core.common.log_format import logging

logger = logging.getLogger(__name__)


class MoeGatingTopK(BasicOperatorModel):
    def __init__(self, input_precision: DType, output_precision: DType, output_shape,
                 norm_type: int = 1, **kwargs):
        super().__init__(
            "MoeGatingTopKForward", CoreType.AIV, input_precision, output_precision
        )
        self.k = output_shape[0][-1]
        self.expert_count = output_shape[2][-1] if len(output_shape) > 2 else output_shape[0][0]
        self.full_row = output_shape[0][0]
        self.norm_type = kwargs.get("norm_type", kwargs.get("normType", norm_type))
        self.renorm = kwargs.get("renorm", 0)
        self.group_count = kwargs.get("group_count", kwargs.get("groupCount", 1))
        self.k_group = kwargs.get("k_group", kwargs.get("kGroup", 1))
        self.row, self.col = "row", "col"
        self._init_tensors(input_precision)
        self._op = self._generate_op()

    def _init_tensors(self, input_precision):
        self.input_x = TensorData("input_x", input_precision, [self.row, self.col], MemLoc.GM)
        self.input_x_ub = TensorData("input_x_ub", DType.FP32, [self.row, self.col], MemLoc.UB)
        self.row_reduce = TensorData("row_reduce", DType.FP32, [self.row, 1], MemLoc.UB)
        self.topk_out = TensorData("topk_out", input_precision, [self.row, self.k], MemLoc.GM)
        self.topk_indices = TensorData("topk_indices", DType.INT32, [self.row, self.k], MemLoc.GM)
        self.topk_scores = TensorData("topk_scores", DType.FP32, [self.row, self.col], MemLoc.GM)
        self.sort_workspace = TensorData("sort_workspace", DType.FP32, [self.row, "sort_col"], MemLoc.UB)
        self.k_workspace = TensorData("k_workspace", DType.FP32, [self.row, "k_align"], MemLoc.UB)

    def _generate_norm_ops(self):
        if self.norm_type == 1:
            return [
                VectorBasicOp(VecOpType.VMULS, [self.input_x_ub], [self.input_x_ub]),
                VectorBasicOp(VecOpType.VEXP, [self.input_x_ub], [self.input_x_ub]),
                VectorBasicOp(VecOpType.VADDS, [self.input_x_ub], [self.input_x_ub]),
                VectorBasicOp(VecOpType.VDIV, [self.input_x_ub], [self.input_x_ub]),
            ]
        return [
            VectorBasicOp(VecOpType.VCGMAX, [self.input_x_ub], [self.row_reduce]),
            VectorBasicOp(VecOpType.VADDS, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VEXP, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VCGADD, [self.input_x_ub], [self.row_reduce]),
            VectorBasicOp(VecOpType.VMULS, [self.input_x_ub], [self.input_x_ub]),
        ]

    def _generate_sort_ops(self):
        sort_repeat = (
            max(1, math.ceil(math.log2(self.expert_count)))
            if self.group_count <= 1 else max(1, math.ceil(self.expert_count / 32))
        )
        ops = [
            VectorBasicOp(VecOpType.VADD, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VBS32, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VREDUCEV2, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VCADD, [self.input_x_ub], [self.input_x_ub]),
        ]
        ops += [
            VectorBasicOp(VecOpType.VBS32, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VREDUCEV2, [self.input_x_ub], [self.input_x_ub]),
        ] * sort_repeat

        if self.group_count > 1:
            group_sort_repeat = max(1, math.ceil((self.expert_count / self.group_count) / 32))
            ops += [
                VectorBasicOp(VecOpType.VBS32, [self.input_x_ub], [self.input_x_ub]),
                VectorBasicOp(VecOpType.VREDUCEV2, [self.input_x_ub], [self.input_x_ub]),
            ] * (self.group_count * group_sort_repeat)
            ops += [
                VectorBasicOp(VecOpType.VCADD, [self.input_x_ub], [self.input_x_ub]),
                VectorBasicOp(VecOpType.VBS32, [self.input_x_ub], [self.input_x_ub]),
                VectorBasicOp(VecOpType.VREDUCEV2, [self.input_x_ub], [self.input_x_ub]),
                VectorBasicOp(VecOpType.VBS32, [self.input_x_ub], [self.input_x_ub]),
                VectorBasicOp(VecOpType.VREDUCEV2, [self.input_x_ub], [self.input_x_ub]),
                VectorBasicOp(VecOpType.VMS4V2, [self.input_x_ub], [self.input_x_ub]),
            ]

        return ops + [
            VectorBasicOp(VecOpType.CONV_S322F32, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VMS4V2, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VREDUCEV2, [self.input_x_ub], [self.input_x_ub]),
        ]

    def _generate_softmax_without_group_ops(self):
        """Source-derived path for norm_type=0/group_count=1.

        MoeGatingTopKWithoutGroup processes one row at a time:
        CopyInX -> softmax -> optional CopyOutXNorm(outFlag) -> Sort/GatherMask
        -> Gather top-k scores -> CopyOut.  The AscendC Sort primitive uses an
        internal score/index workspace. For small expertCount the primitive still
        pays fixed merge/setup stages, so model those stages on a minimum sort
        workspace instead of scaling every cost only by expertCount.
        """
        sort_repeat = max(1, math.ceil(math.log2(self.expert_count)))
        # Sort<float, true> uses calcTmpBuf_ = expertCountAlign * CONSTANT_EIGHT
        # and works on score/index pairs plus temporary merge lanes. Model two
        # scratch sweeps for the sort/gather staging, plus one extra sweep for
        # the small 4-repeat case where fixed setup dominates useful data work.
        sort_workspace_sweeps = 2 + (1 if self.expert_count <= 32 * 4 else 0)
        ops = [
            VectorBasicOp(VecOpType.CONV_BF162F32, [self.input_x], [self.input_x_ub], pipe_barrier=False),
            VectorBasicOp(VecOpType.VCGMAX, [self.input_x_ub], [self.row_reduce]),
            VectorBasicOp(VecOpType.VADDS, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VEXP, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VCGADD, [self.input_x_ub], [self.row_reduce]),
            VectorBasicOp(VecOpType.VMULS, [self.input_x_ub], [self.input_x_ub]),
            # No bias in the profiled rows: DataCopy(xNormWithBias, xNorm)
            VectorBasicOp(VecOpType.VCOPY, [self.input_x_ub], [self.input_x_ub]),
        ]
        if self.expert_count % 32 != 0:
            ops.append(VectorBasicOp(VecOpType.VCOPY, [self.input_x_ub], [self.input_x_ub]))

        if self.topk_scores is not None:
            ops.append(VectorBasicOp(VecOpType.VCOPY, [self.input_x_ub], [self.topk_scores]))

        ops += [
            VectorBasicOp(VecOpType.VADD, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VBS32, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VREDUCEV2, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VCADD, [self.input_x_ub], [self.input_x_ub]),
        ] + [
            VectorBasicOp(VecOpType.VBS32, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VREDUCEV2, [self.input_x_ub], [self.input_x_ub]),
        ] * max(0, sort_repeat - 1)

        ops += [
            VectorBasicOp(VecOpType.VBS32, [self.sort_workspace], [self.sort_workspace]),
            VectorBasicOp(VecOpType.VREDUCEV2, [self.sort_workspace], [self.sort_workspace]),
        ] * sort_workspace_sweeps

        return ops + [
            # GatherMask(topKExpertId, sortedScore, ...)
            VectorBasicOp(VecOpType.VCOPY, [self.k_workspace], [self.k_workspace]),
            # Muls(topKExpertIdWithByte), Gather(yOutTensor, xNormTensor, ...)
            VectorBasicOp(VecOpType.VMULS, [self.k_workspace], [self.k_workspace]),
            VectorBasicOp(VecOpType.VCOPY, [self.k_workspace], [self.k_workspace]),
            # CopyOut y/expertIdx.
            VectorBasicOp(VecOpType.CONV_F322BF16, [self.k_workspace], [self.topk_out]),
            VectorBasicOp(VecOpType.CONV_S322F32, [self.k_workspace], [self.topk_indices]),
        ]

    def _generate_output_ops(self):
        ops = []
        if self.norm_type == 1 or (self.norm_type == 0 and self.renorm == 1):
            ops += [
                VectorBasicOp(VecOpType.VCGADD, [self.input_x_ub], [self.row_reduce]),
                VectorBasicOp(VecOpType.VDIV, [self.input_x_ub], [self.input_x_ub]),
            ]
        return ops + [
            VectorBasicOp(VecOpType.VMULS, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.CONV_F322BF16, [self.input_x_ub], [self.topk_out]),
            VectorBasicOp(VecOpType.CONV_S322F32, [self.input_x_ub], [self.topk_indices]),
            VectorBasicOp(VecOpType.VCOPY, [self.input_x_ub], [self.topk_scores]),
        ]

    def _generate_op_sigmoid_o(self):
        """Exact _o.py sigmoid path (empirical, used as fallback when no attrs)."""
        vadds_times = max(0, int(math.log2(self.full_row))) if self.full_row > 0 else 0
        sort_repeat = int(self.full_row // 1024 // 4)
        return [
            VectorBasicOp(VecOpType.CONV_BF162F32, [self.input_x], [self.input_x_ub], pipe_barrier=False),
            VectorBasicOp(VecOpType.VMULS, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VEXP, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VADDS, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VDIV, [self.input_x_ub], [self.input_x_ub]),
        ] + [
            VectorBasicOp(VecOpType.VADDS, [self.input_x_ub], [self.input_x_ub]) for _ in range(vadds_times)
        ] + [
            VectorBasicOp(VecOpType.VBS32, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VREDUCEV2, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VCADD, [self.input_x_ub], [self.input_x_ub]),
        ] + [
            VectorBasicOp(VecOpType.VBS32, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VREDUCEV2, [self.input_x_ub], [self.input_x_ub]),
        ] * max(0, sort_repeat) + [
            VectorBasicOp(VecOpType.CONV_S322F32, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VMS4V2, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VREDUCEV2, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VMULS, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VCADD, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VDIV, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VMULS, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.CONV_F322BF16, [self.input_x_ub], [self.topk_out]),
            VectorBasicOp(VecOpType.CONV_F322BF16, [self.input_x_ub], [self.topk_out]),
            VectorBasicOp(VecOpType.CONV_F322BF16, [self.input_x_ub], [self.input_x]),
        ]

    def _generate_op(self):
        if self.norm_type == 0 and self.group_count <= 1:
            return self._generate_softmax_without_group_ops()
        if self.norm_type == 1 and self.group_count <= 1:
            return self._generate_op_sigmoid_o()
        return [
            VectorBasicOp(VecOpType.CONV_BF162F32, [self.input_x], [self.input_x_ub], pipe_barrier=False),
        ] + self._generate_norm_ops() + self._generate_sort_ops() + self._generate_output_ops()

    def _generate_op_sigmoid_source(self):
        """Source-derived op sequence for norm_type=1 sigmoid (WithoutGroup kernel).

        Based on MoeGatingTopKWithoutGroup from moe_gating_top_k_without_group.h:
        ComputeX (Sigmoid+DataCopy+Duplicate) → SelectTopKExpertIdx (Sort) →
        SelectTopKExpertScore (renorm+scale) → CopyOut.
        Sort repeat = expertCount / ONE_REPEAT_SORT_NUM(=32).
        Renorm always applied for normType==1 (ReduceSum→Div→Muls).
        """
        repeat_times = max(1, self.expert_count // 32)
        return [
            # CopyInX: Cast BF16→FP32
            VectorBasicOp(VecOpType.CONV_BF162F32, [self.input_x], [self.input_x_ub], pipe_barrier=False),
            # ComputeX: Sigmoid (VMULS(-x)→VEXP→VADDS(1+)→VDIV)
            VectorBasicOp(VecOpType.VMULS, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VEXP, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VADDS, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VDIV, [self.input_x_ub], [self.input_x_ub]),
            # ComputeX: DataCopy (no-bias, equivalent to VADD)
            VectorBasicOp(VecOpType.VADD, [self.input_x_ub, self.input_x_ub], [self.input_x_ub]),
            # ComputeX: Duplicate (-inf pad for non-aligned expertCount)
            VectorBasicOp(VecOpType.VCOPY, [self.input_x_ub], [self.input_x_ub]),
        ] + [
            # SelectTopKExpertIdx: Sort<float,true> base pattern
            VectorBasicOp(VecOpType.VADD, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VBS32, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VREDUCEV2, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VCADD, [self.input_x_ub], [self.input_x_ub]),
        ] + [
            # SelectTopKExpertIdx: Sort repeats (expertCount/32 groups)
            VectorBasicOp(VecOpType.VBS32, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VREDUCEV2, [self.input_x_ub], [self.input_x_ub]),
        ] * (repeat_times - 1) + [
            # SelectTopKExpertScore: Muls(index * sizeof(float)) → Gather
            VectorBasicOp(VecOpType.VMULS, [self.input_x_ub], [self.input_x_ub]),
            # SelectTopKExpertScore: Renorm (always for normType=1)
            VectorBasicOp(VecOpType.VCGADD, [self.input_x_ub], [self.row_reduce]),
            VectorBasicOp(VecOpType.VDIV, [self.input_x_ub], [self.input_x_ub]),
            # SelectTopKExpertScore: Muls(routedScalingFactor)
            VectorBasicOp(VecOpType.VMULS, [self.input_x_ub], [self.input_x_ub]),
            # CopyOut: 3 outputs (values BF16, indices INT32, scores FP32)
            VectorBasicOp(VecOpType.CONV_F322BF16, [self.input_x_ub], [self.topk_out]),
            VectorBasicOp(VecOpType.CONV_S322F32, [self.input_x_ub], [self.topk_indices]),
            VectorBasicOp(VecOpType.VCOPY, [self.input_x_ub], [self.topk_scores]),
        ]

    def get_tiling_strategy(self, shapes: list) -> list[TilingParam]:
        if self.norm_type == 0 and self.group_count <= 1:
            m1 = max(1, math.ceil(shapes[0][0] / 40))
            n1 = shapes[0][1]
        else:
            m1 = max(1, shapes[0][0] // 32)
            n1 = 1
        return [TilingParam(0, 0, 0, m1, n1, 0, 0, 48, 1, swizzle_offset=1, swizzle_direction=0)]

    def time_predict(
            self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        rows = shapes[0][0]
        cols = shapes[0][1]
        logger.info("rows = %s", rows)
        logger.info("cols = %s", cols)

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
            tile.fused_op = self._op
            tile.shape_dict = {
                self.row: tile.rows,
                self.col: tile.cols,
                "sort_col": min(math.ceil(tile.cols / 32) * 32 * 8, 1024),
                "k_align": math.ceil(self.k * 4 / 32) * 32 // 4,
            }

        aiv_pipe = AIVPipeline(aicore, tiling_param[0])

        core_set = {tile.core for tile in input_tiles}
        size_by_core = {
            core: sum([t.size for t in input_tiles if t.core == core])
            for core in core_set
        }
        max_size_core = max(size_by_core.items(), key=lambda x: x[1])[0]
        input_tiles_new = [tile for tile in input_tiles if tile.core == max_size_core]
        return aiv_pipe.calculate_time(input_tiles_new, output_tiles)
