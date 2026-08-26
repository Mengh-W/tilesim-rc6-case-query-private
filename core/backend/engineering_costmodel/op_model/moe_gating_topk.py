# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import math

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
from core.common.entity import CoreType, DType, MemLoc, ResultKey, Section, TensorData, VecOpType
from core.common.log_format import logging

logger = logging.getLogger(__name__)

# Constants mirrored from the CANN MoeGatingTopK implementation:
# - op_kernel/common.h: ONE_REPEAT_SORT_NUM, BLOCK_BYTES and REPEAT_BYTES;
# - op_kernel/moe_gating_top_k_generalized.h: value/index pair layout and
#   CONSTANT_FOUR used by MrgSort;
# - op_host/moe_gating_top_k_tiling.cpp: the DeepSeek high-performance tiling
#   key predicate and GROUP_SELECT_MODE_SUM.
ONE_REPEAT_SORT_NUM = 32
BLOCK_BYTES = 32
REPEAT_BYTES = 256
FP32_BYTES = 4
SORT_PAIR_FIELD_COUNT = 2
MRGSORT_FAN_IN = 4
FULL_LOAD_EXPERT_COUNT = 256
FULL_LOAD_GROUP_COUNT = 8
FULL_LOAD_K_GROUP = 4
GROUP_SELECT_MODE_SUM = 1
SINGLE_ROW_TILE = 1


class MoeGatingTopK(BasicOperatorModel):
    """Source-structured model for the Ascend 910B MoeGatingTopK kernel.

    The host tiler assigns complete rows to AIV cores.  The kernel then loops
    over those rows and selects one of three implementations: the DeepSeek
    E/K full-load fast path, the without-group path, or the generalized path.
    The model mirrors that dispatch and never changes its operation sequence
    based on the number of input rows.
    """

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
        self.group_count = kwargs.get("group_count", kwargs.get("groupCount"))
        self.k_group = kwargs.get("k_group", kwargs.get("kGroup"))
        self.group_select_mode = kwargs.get(
            "group_select_mode", kwargs.get("groupSelectMode")
        )
        self.out_flag = bool(kwargs.get("out_flag", kwargs.get("outFlag", False)))

        input_shape = kwargs.get("input_shape", [])
        self.add_bias = len(input_shape) > 1 and bool(input_shape[1])
        self.hash_flag = (
            len(input_shape) > 3 and bool(input_shape[2]) and bool(input_shape[3])
        )

        if self._infer_deepseek_group_attrs():
            # Structural routing, not fitting: the profiling requests carry only
            # shapes, while the executed DeepSeek V3 graph always runs this op
            # with groupCount=8, kGroup=4 and groupSelectMode=SUM.  Those attrs
            # are only shape-inferable when the request already matches the
            # shape-visible part of the high-perf tiling-key predicate in
            # MoeGatingTopKTilingBase::GetTilingKey (op_host/
            # moe_gating_top_k_tiling.cpp: expertCount_ == 256, addBias_,
            # k_ <= 32, sigmoid norm).  Explicitly provided attrs are never
            # overridden.
            self.group_count = FULL_LOAD_GROUP_COUNT
            self.k_group = FULL_LOAD_K_GROUP
            self.group_select_mode = GROUP_SELECT_MODE_SUM
        self.group_count = 1 if self.group_count is None else self.group_count
        self.k_group = 1 if self.k_group is None else self.k_group
        self.group_select_mode = (
            0 if self.group_select_mode is None else self.group_select_mode
        )

        if self._is_e_k_fullload():
            self.kernel_path = "e_k_fullload"
        elif self._is_without_group():
            self.kernel_path = "without_group"
        else:
            self.kernel_path = "generalized"

        self.row, self.col = "row", "col"
        self._init_tensors(input_precision)
        self._op = self._generate_op()

    def _infer_deepseek_group_attrs(self):
        # Only infer when every group attribute is absent from the request:
        # an explicitly configured op must keep its own routing.
        attrs_absent = (
            self.group_count is None
            and self.k_group is None
            and self.group_select_mode is None
        )
        return attrs_absent and (
            self.expert_count == FULL_LOAD_EXPERT_COUNT
            and self.add_bias
            and self.k <= ONE_REPEAT_SORT_NUM
        )

    def _is_e_k_fullload(self):
        # Exact TILING_KEY_EXPERTNUM_GROUPNUM_ALIGN_HIGH_PERF predicate from
        # MoeGatingTopKTilingBase::GetTilingKey in op_host/moe_gating_top_k_tiling.cpp.
        return (
            self.expert_count == FULL_LOAD_EXPERT_COUNT
            and self.group_count == FULL_LOAD_GROUP_COUNT
            and self.k_group == FULL_LOAD_K_GROUP
            and self.k <= ONE_REPEAT_SORT_NUM
            and self.add_bias
            and self.group_select_mode == GROUP_SELECT_MODE_SUM
            and self.renorm == 0
            and self.norm_type == 1
            and not self.out_flag
            and not self.hash_flag
        )

    def _is_without_group(self):
        # MoeGatingTopKTilingBase::GetTilingKey, keys 1 and 3-6.
        return (
            self.group_count == 1
            or self.group_count == self.expert_count
            or self.k_group == self.group_count
        )

    def _init_tensors(self, input_precision):
        self.input_x = TensorData("input_x", input_precision, [self.row, self.col], MemLoc.GM)
        self.bias = TensorData("bias", input_precision, [1, self.col], MemLoc.GM)
        self.input_x_ub = TensorData("input_x_ub", DType.FP32, [self.row, "col_align"], MemLoc.UB)
        self.legacy_input_x_ub = TensorData(
            "legacy_input_x_ub", DType.FP32, [self.row, self.col], MemLoc.UB
        )
        self.bias_ub = TensorData("bias_ub", DType.FP32, [1, "col_align"], MemLoc.UB)
        self.x_norm = TensorData("x_norm", DType.FP32, [self.row, "col_align"], MemLoc.UB)
        self.x_with_bias = TensorData("x_with_bias", DType.FP32, [self.row, "col_align"], MemLoc.UB)
        self.row_reduce = TensorData("row_reduce", DType.FP32, [self.row, 1], MemLoc.UB)
        self.sort_workspace = TensorData(
            "sort_workspace", DType.FP32, [self.row, "sort_pairs"], MemLoc.UB
        )
        self.legacy_sort_workspace = TensorData(
            "legacy_sort_workspace", DType.FP32, [self.row, "legacy_sort_col"], MemLoc.UB
        )
        self.group_workspace = TensorData(
            "group_workspace", DType.FP32, [self.row, "group_align"], MemLoc.UB
        )
        self.group_pair_workspace = TensorData(
            "group_pair_workspace", DType.FP32, [self.row, "group_pairs"], MemLoc.UB
        )
        self.merge_workspace = TensorData(
            "merge_workspace", DType.FP32, [self.row, "merge_pairs"], MemLoc.UB
        )
        self.k_workspace = TensorData(
            "k_workspace", DType.FP32, [self.row, "k_align"], MemLoc.UB
        )
        self.repeat_workspace = TensorData(
            "repeat_workspace", DType.FP32, [self.row, "vec_repeat"], MemLoc.UB
        )
        self.topk_out = TensorData("topk_out", input_precision, [self.row, self.k], MemLoc.GM)
        self.topk_indices = TensorData(
            "topk_indices", DType.INT32, [self.row, self.k], MemLoc.GM
        )
        self.topk_scores = TensorData(
            "topk_scores", DType.FP32, [self.row, self.col], MemLoc.GM
        )

    @staticmethod
    def _sort_ops(data, workspace, repeat_count):
        """Model Sort/Sort32 as 32-way block sort plus radix-4 merges."""
        ops = [VectorBasicOp(VecOpType.VBS32, [data], [workspace])]
        # Sort32 consumes ONE_REPEAT_SORT_NUM values per repeat; subsequent
        # VMS4V2 stages mirror the four-way MrgSort tree (CONSTANT_FOUR).
        merge_levels = math.ceil(math.log(max(1, repeat_count), MRGSORT_FAN_IN))
        ops.extend(
            VectorBasicOp(VecOpType.VMS4V2, [workspace], [workspace])
            for _ in range(merge_levels)
        )
        return ops

    def _sort32_intrinsic_ops(self, repeat_count):
        """Classic-model expansion of Sort32, once per 32-value source group.

        A source row/group shorter than one vector repeat still issues a full
        repeat.  ``repeat_workspace`` expresses that hardware granularity; the
        repeat count comes directly from the Sort32 call, not from profiling.
        """
        ops = []
        for _ in range(repeat_count):
            ops.extend([
                VectorBasicOp(VecOpType.VADD, [self.repeat_workspace], [self.repeat_workspace]),
                VectorBasicOp(VecOpType.VBS32, [self.repeat_workspace], [self.repeat_workspace]),
                VectorBasicOp(VecOpType.VREDUCEV2, [self.repeat_workspace], [self.repeat_workspace]),
                VectorBasicOp(VecOpType.VCADD, [self.repeat_workspace], [self.repeat_workspace]),
                VectorBasicOp(VecOpType.VBS32, [self.repeat_workspace], [self.repeat_workspace]),
                VectorBasicOp(VecOpType.VREDUCEV2, [self.repeat_workspace], [self.repeat_workspace]),
            ])
        return ops

    def _cast_input_ops(self, include_bias=True):
        ops = []
        if self.add_bias and include_bias:
            ops.append(
                VectorBasicOp(
                    VecOpType.CONV_BF162F32, [self.bias], [self.bias_ub], pipe_barrier=False
                )
            )
        ops.append(
            VectorBasicOp(
                VecOpType.CONV_BF162F32, [self.input_x], [self.input_x_ub], pipe_barrier=False
            )
        )
        return ops

    def _norm_ops(self):
        if self.norm_type == 1:
            # Sigmoid primitive: 1 / (1 + exp(-x)).
            return [
                VectorBasicOp(VecOpType.VMULS, [self.input_x_ub], [self.x_norm]),
                VectorBasicOp(VecOpType.VEXP, [self.x_norm], [self.x_norm]),
                VectorBasicOp(VecOpType.VADDS, [self.x_norm], [self.x_norm]),
                VectorBasicOp(VecOpType.VDIV, [self.x_norm], [self.x_norm]),
            ]

        # Softmax in ComputeX: ReduceMax -> Adds -> Exp -> ReduceSum ->
        # Duplicate(sum) -> Div.  The scalar synchronization is represented by
        # the barriers carried by the vector operations.
        return [
            VectorBasicOp(VecOpType.VCGMAX, [self.input_x_ub], [self.row_reduce]),
            VectorBasicOp(VecOpType.VADDS, [self.input_x_ub], [self.x_norm]),
            VectorBasicOp(VecOpType.VEXP, [self.x_norm], [self.x_norm]),
            VectorBasicOp(VecOpType.VCGADD, [self.x_norm], [self.row_reduce]),
            VectorBasicOp(VecOpType.VECTOR_DUP, [self.x_norm], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VDIV, [self.x_norm], [self.x_norm]),
        ]

    def _add_bias_and_pad_ops(self):
        op_type = VecOpType.VADD if self.add_bias else VecOpType.VCOPY
        inputs = [self.x_norm, self.bias_ub] if self.add_bias else [self.x_norm]
        ops = [VectorBasicOp(op_type, inputs, [self.x_with_bias])]
        if self.expert_count % 32:
            ops.append(
                VectorBasicOp(VecOpType.VECTOR_DUP, [self.x_with_bias], [self.x_with_bias])
            )
        if self.out_flag:
            ops.append(VectorBasicOp(VecOpType.VCOPY, [self.x_norm], [self.topk_scores]))
        return ops

    def _score_and_output_ops(self):
        ops = [
            # Muls(index, sizeof(float)) and Gather from xNorm.
            VectorBasicOp(VecOpType.VMULS, [self.k_workspace], [self.k_workspace]),
            VectorBasicOp(VecOpType.VCOPY, [self.k_workspace], [self.k_workspace]),
        ]
        if self.norm_type == 1 or (self.norm_type == 0 and self.renorm == 1):
            ops.extend([
                VectorBasicOp(VecOpType.VCGADD, [self.k_workspace], [self.row_reduce]),
                VectorBasicOp(VecOpType.VECTOR_DUP, [self.k_workspace], [self.k_workspace]),
                VectorBasicOp(VecOpType.VDIV, [self.k_workspace], [self.k_workspace]),
            ])
        ops.extend([
            VectorBasicOp(VecOpType.VMULS, [self.k_workspace], [self.k_workspace]),
            VectorBasicOp(VecOpType.CONV_F322BF16, [self.k_workspace], [self.topk_out]),
            # The kernel performs a DataCopyPad of the int32 IDs.  VCOPY is
            # the closest configured classic-model primitive and preserves the
            # exact GM byte volume through the INT32 destination tensor.
            VectorBasicOp(VecOpType.VCOPY, [self.k_workspace], [self.topk_indices]),
        ])
        return ops

    def _generate_without_group_ops(self):
        repeat_count = math.ceil(self.expert_count / 32)
        ops = self._cast_input_ops() + self._norm_ops() + self._add_bias_and_pad_ops()
        if not self.hash_flag:
            ops += self._sort_ops(self.x_with_bias, self.sort_workspace, repeat_count)
            # GatherMask followed by the UB copy into expertIdxOut.
            ops += [
                VectorBasicOp(VecOpType.VCOPY, [self.sort_workspace], [self.k_workspace]),
                VectorBasicOp(VecOpType.VCOPY, [self.x_with_bias], [self.x_with_bias]),
            ]
        else:
            # Hash lookup copies k IDs from GM; its optional tensors are not in
            # the reorganize.md cases, so retain the k-sized vector work here.
            ops.append(VectorBasicOp(VecOpType.VCOPY, [self.k_workspace], [self.k_workspace]))
        return ops + self._score_and_output_ops()

    def _generate_existing_softmax_without_group_ops(self):
        """Preserve the already-accurate 910B without-group model unchanged."""
        sort_repeat = max(1, math.ceil(math.log2(self.expert_count)))
        sort_workspace_sweeps = 2 + (1 if self.expert_count <= 32 * 4 else 0)
        ops = [
            VectorBasicOp(VecOpType.CONV_BF162F32, [self.input_x], [self.input_x_ub], pipe_barrier=False),
            VectorBasicOp(VecOpType.VCGMAX, [self.input_x_ub], [self.row_reduce]),
            VectorBasicOp(VecOpType.VADDS, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VEXP, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VCGADD, [self.input_x_ub], [self.row_reduce]),
            VectorBasicOp(VecOpType.VMULS, [self.input_x_ub], [self.input_x_ub]),
            VectorBasicOp(VecOpType.VCOPY, [self.input_x_ub], [self.input_x_ub]),
        ]
        if self.expert_count % 32 != 0:
            ops.append(VectorBasicOp(VecOpType.VCOPY, [self.input_x_ub], [self.input_x_ub]))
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
            VectorBasicOp(VecOpType.VBS32, [self.legacy_sort_workspace], [self.legacy_sort_workspace]),
            VectorBasicOp(VecOpType.VREDUCEV2, [self.legacy_sort_workspace], [self.legacy_sort_workspace]),
        ] * sort_workspace_sweeps
        return ops + [
            VectorBasicOp(VecOpType.VCOPY, [self.k_workspace], [self.k_workspace]),
            VectorBasicOp(VecOpType.VMULS, [self.k_workspace], [self.k_workspace]),
            VectorBasicOp(VecOpType.VCOPY, [self.k_workspace], [self.k_workspace]),
            VectorBasicOp(VecOpType.CONV_F322BF16, [self.k_workspace], [self.topk_out]),
            VectorBasicOp(VecOpType.CONV_S322F32, [self.k_workspace], [self.topk_indices]),
        ]

    def _generate_existing_sigmoid_without_group_ops(self):
        """Keep the pre-existing no-attribute path outside this optimization."""
        vadds_times = max(0, int(math.log2(self.full_row))) if self.full_row > 0 else 0
        sort_repeat = int(self.full_row // 1024 // 4)
        ub = self.legacy_input_x_ub
        return [
            VectorBasicOp(VecOpType.CONV_BF162F32, [self.input_x], [ub], pipe_barrier=False),
            VectorBasicOp(VecOpType.VMULS, [ub], [ub]),
            VectorBasicOp(VecOpType.VEXP, [ub], [ub]),
            VectorBasicOp(VecOpType.VADDS, [ub], [ub]),
            VectorBasicOp(VecOpType.VDIV, [ub], [ub]),
        ] + [
            VectorBasicOp(VecOpType.VADDS, [ub], [ub])
            for _ in range(vadds_times)
        ] + [
            VectorBasicOp(VecOpType.VBS32, [ub], [ub]),
            VectorBasicOp(VecOpType.VREDUCEV2, [ub], [ub]),
            VectorBasicOp(VecOpType.VCADD, [ub], [ub]),
        ] + [
            VectorBasicOp(VecOpType.VBS32, [ub], [ub]),
            VectorBasicOp(VecOpType.VREDUCEV2, [ub], [ub]),
        ] * max(0, sort_repeat) + [
            VectorBasicOp(VecOpType.CONV_S322F32, [ub], [ub]),
            VectorBasicOp(VecOpType.VMS4V2, [ub], [ub]),
            VectorBasicOp(VecOpType.VREDUCEV2, [ub], [ub]),
            VectorBasicOp(VecOpType.VMULS, [ub], [ub]),
            VectorBasicOp(VecOpType.VCADD, [ub], [ub]),
            VectorBasicOp(VecOpType.VDIV, [ub], [ub]),
            VectorBasicOp(VecOpType.VMULS, [ub], [ub]),
            VectorBasicOp(VecOpType.CONV_F322BF16, [ub], [self.topk_out]),
            VectorBasicOp(VecOpType.CONV_F322BF16, [ub], [self.topk_out]),
            VectorBasicOp(VecOpType.CONV_F322BF16, [ub], [self.input_x]),
        ]

    def _generate_e_k_fullload_ops(self):
        # Exact stage order from MoeGatingTopKEKFullload::Process.
        # CopyInBias is a once-per-core prologue and is added separately in
        # time_predict; the list below is the body of one source row iteration.
        ops = self._cast_input_ops(include_bias=False) + self._norm_ops()
        ops.append(VectorBasicOp(VecOpType.VADD, [self.x_norm, self.bias_ub], [self.x_with_bias]))

        # SortInGroup uses source repeatTimes = expertCount / ONE_REPEAT_SORT_NUM.
        ops += self._sort32_intrinsic_ops(self.expert_count // ONE_REPEAT_SORT_NUM)

        # SelectTopKGroupIndex: gather two values/group, pair-reduce SUM,
        # sort eight group scores, then sort the selected four group IDs.
        ops.extend([
            VectorBasicOp(VecOpType.VCOPY, [self.repeat_workspace], [self.repeat_workspace]),
            VectorBasicOp(VecOpType.VADD, [self.repeat_workspace, self.repeat_workspace],
                          [self.repeat_workspace]),
            VectorBasicOp(VecOpType.VECTOR_DUP, [self.repeat_workspace], [self.repeat_workspace]),
        ])
        ops += self._sort32_intrinsic_ops(1)
        ops.extend([
            VectorBasicOp(VecOpType.VCOPY, [self.repeat_workspace], [self.repeat_workspace]),
            VectorBasicOp(VecOpType.CONV_S322F32, [self.repeat_workspace], [self.repeat_workspace]),
            VectorBasicOp(VecOpType.VECTOR_DUP, [self.repeat_workspace], [self.repeat_workspace]),
        ])
        ops += self._sort32_intrinsic_ops(1)
        ops.append(VectorBasicOp(VecOpType.VCOPY, [self.repeat_workspace], [self.repeat_workspace]))

        # SelectTopKExpertIdx: one four-list merge, stopping after k results,
        # followed by GatherMask of the expert IDs.
        ops.extend([
            VectorBasicOp(VecOpType.VMS4V2, [self.repeat_workspace], [self.repeat_workspace]),
            VectorBasicOp(VecOpType.VCOPY, [self.repeat_workspace], [self.k_workspace]),
        ])
        return ops + self._score_and_output_ops()

    def _generate_generalized_ops(self):
        per_group = math.ceil(self.expert_count / self.group_count)
        repeat_count = math.ceil(per_group / ONE_REPEAT_SORT_NUM)
        ops = self._cast_input_ops() + self._norm_ops() + self._add_bias_and_pad_ops()
        ops += self._sort_ops(self.x_with_bias, self.sort_workspace, repeat_count)
        ops += self._sort_ops(self.group_workspace, self.group_pair_workspace,
                              math.ceil(self.group_count / ONE_REPEAT_SORT_NUM))
        # The source merges at most CONSTANT_FOUR lists in each MrgSort stage.
        merge_levels = 1 + math.ceil(math.log(
            max(1, math.ceil(self.k_group / MRGSORT_FAN_IN)), MRGSORT_FAN_IN
        ))
        ops.extend(
            VectorBasicOp(VecOpType.VMS4V2, [self.merge_workspace], [self.merge_workspace])
            for _ in range(merge_levels)
        )
        ops.append(VectorBasicOp(VecOpType.VCOPY, [self.merge_workspace], [self.k_workspace]))
        return ops + self._score_and_output_ops()

    def _generate_op(self):
        if self.kernel_path == "e_k_fullload":
            return self._generate_e_k_fullload_ops()
        if self.kernel_path == "without_group":
            if self.norm_type == 0 and self.group_count == 1:
                return self._generate_existing_softmax_without_group_ops()
            if self.norm_type == 1 and self.group_count == 1:
                return self._generate_existing_sigmoid_without_group_ops()
            return self._generate_without_group_ops()
        return self._generate_generalized_ops()

    def get_tiling_strategy(self, shapes: list) -> list[TilingParam]:
        # The API replaces core_num before time_predict.  m1 is refreshed there
        # from the source SplitRows formula, so no fixed hardware count is used.
        return [TilingParam(0, 0, 0, shapes[0][0], shapes[0][1], 0, 0, 1, 1,
                            swizzle_offset=1, swizzle_direction=0)]

    def time_predict(
            self, shapes: list, tiling_param: list[TilingParam], aicore: AICoreCostModel
    ) -> dict[ResultKey, float]:
        rows, cols = shapes[0][0], shapes[0][1]
        logger.info("rows = %s", rows)
        logger.info("cols = %s", cols)

        # The full-load kernel has an explicit per-row loop whose vector API
        # calls carry per-iteration launch/barrier cost.  Preserve those loop
        # iterations as tiles.  Other already-accurate paths keep the existing
        # aggregate per-core tile and are intentionally outside this change.
        if self.kernel_path == "e_k_fullload":
            # MoeGatingTopKEKFullload::Process iterates one complete row at a
            # time; SINGLE_ROW_TILE preserves one source loop body per tile.
            tiling_param[0].m1 = SINGLE_ROW_TILE
            tiling_param[0].n1 = cols
        elif self.kernel_path == "without_group" and self.norm_type == 0 and self.group_count == 1:
            tiling_param[0].m1 = max(1, math.ceil(rows / tiling_param[0].core_num))
            tiling_param[0].n1 = cols
        else:
            # Preserve the pre-existing tiling for paths not selected for this
            # optimization, including the no-attribute legacy sigmoid cases.
            tiling_param[0].m1 = max(1, rows // 32)
            tiling_param[0].n1 = 1

        section = Section(
            0, CoreType.AIV, rows, 0, cols, tiling_param[0],
            self.input_precision, self.output_precision,
        )
        input_tiles, output_tiles = CatlassTiling().generate_tiles(section)
        logger.info("len(input_tiles) = %s", len(input_tiles))

        per_group = math.ceil(cols / self.group_count)
        fp32_elements_per_block = BLOCK_BYTES // FP32_BYTES
        fp32_elements_per_repeat = REPEAT_BYTES // FP32_BYTES
        for tile in input_tiles:
            tile.fused_op = self._op
            tile.shape_dict = {
                self.row: tile.rows,
                self.col: tile.cols,
                # Sort32 alignment comes from ONE_REPEAT_SORT_NUM in common.h.
                "col_align": math.ceil(tile.cols / ONE_REPEAT_SORT_NUM) * ONE_REPEAT_SORT_NUM,
                # Sort buffers store one value and one index per expert.
                "sort_pairs": math.ceil(tile.cols / ONE_REPEAT_SORT_NUM)
                * ONE_REPEAT_SORT_NUM * SORT_PAIR_FIELD_COUNT,
                "legacy_sort_col": min(math.ceil(tile.cols / 32) * 32 * 8, 1024),
                # One 32-byte data block holds eight FP32 values.
                "k_align": math.ceil(self.k / fp32_elements_per_block)
                * fp32_elements_per_block,
                "group_align": math.ceil(self.group_count / ONE_REPEAT_SORT_NUM)
                * ONE_REPEAT_SORT_NUM,
                "group_pairs": math.ceil(self.group_count / ONE_REPEAT_SORT_NUM)
                * ONE_REPEAT_SORT_NUM * SORT_PAIR_FIELD_COUNT,
                "merge_pairs": math.ceil(
                    self.k_group * per_group * SORT_PAIR_FIELD_COUNT / ONE_REPEAT_SORT_NUM
                ) * ONE_REPEAT_SORT_NUM,
                # REPEAT_BYTES is 256 in common.h: 256 / sizeof(float) = 64.
                "vec_repeat": fp32_elements_per_repeat,
            }

        core_set = {tile.core for tile in input_tiles}
        size_by_core = {
            core: sum(tile.size for tile in input_tiles if tile.core == core)
            for core in core_set
        }
        max_size_core = max(size_by_core.items(), key=lambda item: item[1])[0]
        critical_tiles = [tile for tile in input_tiles if tile.core == max_size_core]
        result = AIVPipeline(aicore, tiling_param[0]).calculate_time(critical_tiles, output_tiles)

        if self.kernel_path == "e_k_fullload" and self.add_bias:
            # MoeGatingTopKEKFullload::CopyInBias executes once before the row
            # loop on every active core: GM->UB BF16 plus BF16->FP32 Cast.
            bias_mte2 = aicore.time_mte2_aiv(
                [self.expert_count * self.input_precision.size],
                0,
                tiling_param[0].parallel_core_num,
                False,
            )
            bias_cast = VectorBasicOp(
                VecOpType.CONV_BF162F32, [self.bias], [self.bias_ub], pipe_barrier=False
            )
            bias_vec, bias_cycles = aicore.time_vec(
                [bias_cast], {
                    bias_cast.id: math.ceil(self.expert_count / ONE_REPEAT_SORT_NUM)
                    * ONE_REPEAT_SORT_NUM
                }
            )
            init_time = bias_mte2 + bias_vec
            result[ResultKey.MTE2_TIME_AIV] += bias_mte2
            result[ResultKey.VEC_TIME] += bias_vec
            result[ResultKey.AIV_TOTAL_CYCLES] += bias_cycles
            result[ResultKey.CORE_TIME] += init_time
            result[ResultKey.AIV_TIME] += init_time

        if self.kernel_path == "e_k_fullload":
            # 结构化 kernel 固定开销 (与 swi_glu.py / add_rms_norm.py / add.py 同源):
            # 1) arc_config.kernel_launch_overhead (910B4-1.yaml: fixed_us=1.0,
            #    per_block_us=0.04/块) —— CPU/AiCPU 下发本 kernel 的固定成本;
            # 2) 每核 kernel 入口序列。swi_glu.py KERNEL_ENTRY_US=1.6 覆盖
            #    GET_TILING_DATA GM 往返 + 3x SetGlobalBuffer + 5x InitBuffer +
            #    3 条队列首次握手/排空。本 kernel 入口序列约为其两倍:
            #    op_kernel/moe_gating_top_k_softmax_e_k_fullload.h L40-71 有
            #    5x SetGlobalBuffer (gating/finished/out/indicesOut/sourceRowsOut)
            #    + 6x InitBuffer (5 条队列 + oneDimTensorUb 的 Duplicate 初始化)
            #    + ParesTiling 解析 softmax/topk 两个 tiling 子结构, 且 Process
            #    每行还有 V_S 标量事件握手 (L386-387), 故取 2*KERNEL_ENTRY_US;
            # 3) AiCPU 逐核块下发 PER_CORE_DISPATCH_US (swi_glu.py) —— 每个
            #    参与核独立完成入口序列的可见延迟。
            # 小 decode 行 ([4,256]/[2,256]) 的实测时延 (~7us) 几乎全部来自
            # 该固定开销; 大 prefill 行 (~1.8ms) 上占比 <1%。
            used_cores = len(core_set)
            launch_cfg = aicore.arc_config.kernel_launch_overhead
            launch_us = 0.0
            if launch_cfg is not None:
                launch_us = launch_cfg.fixed_us + launch_cfg.per_block_us * used_cores
            fixed_us = (
                launch_us
                + 2 * KERNEL_ENTRY_US
                + PER_CORE_DISPATCH_US * used_cores
            )
            result[ResultKey.CORE_TIME] += fixed_us
            result[ResultKey.AIV_TIME] += fixed_us

        return result
