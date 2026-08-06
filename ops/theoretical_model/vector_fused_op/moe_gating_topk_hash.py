# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

ROW, COL, TOP_K, input_ids_dtype, tid2eid_dtype = T.define_symbol(5)


# ============================================================================
# vllm-ascend 源码参考 (repo: vllm-project/vllm-ascend, branch: main)
#
# 算子定义:
#   csrc/moe/moe_gating_top_k_hash/op_host/moe_gating_top_k_hash_def.cpp
# Tiling:
#   csrc/moe/moe_gating_top_k_hash/op_host/moe_gating_top_k_hash_tiling.h
#   csrc/moe/moe_gating_top_k_hash/op_host/moe_gating_top_k_hash_tiling.cpp
#   csrc/moe/moe_gating_top_k_hash/op_host/moe_gating_top_k_hash_tiling_arch35.h
# Kernel:
#   csrc/moe/moe_gating_top_k_hash/op_kernel/moe_gating_top_k_hash.cpp
#   csrc/moe/moe_gating_top_k_hash/op_kernel/arch35/moe_gating_top_k_hash_regbase.h
# Python 调用方:
#   vllm_ascend/ops/fused_moe/experts_selector.py
#
# 本模型当前只覆盖 DeepSeek V4 使用的 hash 路径:
#   bias=None, input_ids/tid2eid 均存在, norm_type=2, out_flag=False。
#   k 由属性给出；shape 模式下同时要求 k == tid2eid.shape[1]。
# ============================================================================


def moe_gating_topk_hash(
    x: Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    input_ids: Tensor(shape=[ROW], dtype=input_ids_dtype, mem_loc=MemLoc.GM),
    # 真实 tid2eid 的 shape 为 [hash_table_size, TOP_K]，但每个 token 只根据
    # input_ids 读取其中一行。理论模型以 [ROW, TOP_K] 表示实际访问量，避免
    # 把未访问的整张 hash 表错误计入 MTE2。
    tid2eid_access: Tensor(shape=[ROW, TOP_K], dtype=tid2eid_dtype, mem_loc=MemLoc.GM),
    y: Tensor(shape=[ROW, TOP_K], dtype=DType.FP32, mem_loc=MemLoc.GM),
    expert_idx: Tensor(shape=[ROW, TOP_K], dtype=DType.INT32, mem_loc=MemLoc.GM),
):
    """DeepSeek V4 MoeGatingTopKHash hash 分支的理论极限 DSL。

    真实主路径:
      sqrt(log(exp(x) + 1))
        -> input_ids[row]
        -> tid2eid[key, :k]
        -> gather normalized scores
        -> reduce_sum + eps
        -> div + routed_scaling_factor
        -> y/expert_idx

    当前 DSL/Core 层限制（这里只做局部代理，不修改 core）:
      1. TensorOp 没有 Gather。这里以 TOP_K 大小的一次 copy 代理 Gather 的
         VCOPY 开销；它表达计算开销，不额外产生 GM 流量。
      2. +1、+eps 和 routed_scaling_factor 都是指令立即数。当前 evaluator
         会把 *S 指令的标量 Tensor 当作 GM 输入，因此暂不显式加入这些
         标量指令，避免虚构 GM 搬运；VEC 时间会略低估。
      3. input_ids[row] 是逐行标量 GM 读取，tid2eid 是间接随机行读取。
         DSL 用 null_op 表达逻辑字节量，无法反映随机访问、cache 命中和
         32-byte transaction 对 24-byte(k=6,int32) 行的放大。后续若评估
         公共层改动，可增加 gather/indirect-load 以及立即数语义。
    """
    input_ids_ub = Tensor(shape=[ROW], dtype=input_ids_dtype, mem_loc=MemLoc.UB)

    exp_fp32 = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    log_fp32 = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    norm_fp32 = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)

    selected_fp32 = Tensor(shape=[ROW, TOP_K], dtype=DType.FP32, mem_loc=MemLoc.UB)
    selected_sum = Tensor(shape=[ROW, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    selected_sum_broadcast = Tensor(shape=[ROW, TOP_K], dtype=DType.FP32, mem_loc=MemLoc.UB)
    y_ub = Tensor(shape=[ROW, TOP_K], dtype=DType.FP32, mem_loc=MemLoc.UB)
    expert_idx_ub = Tensor(shape=[ROW, TOP_K], dtype=DType.INT32, mem_loc=MemLoc.UB)

    # Hash 路由输入的实际访问量。
    T.TensorOp.null_op(input_ids_ub, input_ids)
    # tid2eid_access 在下面首次 copy 时搬入；若先加 null_op，当前 DSL 会因
    # UB Tensor 身份未贯通而把同一段数据重复计入一次 GM_2_UB。

    # norm_type=2: sqrt(log(exp(x) + 1))。立即数 +1 暂不显式建模。
    T.TensorOp.exp(exp_fp32, x)
    T.TensorOp.log(log_fp32, exp_fp32)
    T.TensorOp.sqrt(norm_fp32, log_fp32)

    # Hash expert id 直接来自 tid2eid；copy 兼作 INT32 输出传递。
    T.TensorOp.copy(expert_idx_ub, tid2eid_access)

    # 根据 expert_idx 从 norm_fp32 Gather k 个分数。
    # copy 的输出规模为 [ROW, TOP_K]，表示从完整 norm_fp32 中 Gather 的结果。
    T.TensorOp.copy(selected_fp32, norm_fp32)
    T.TensorOp.reduce_sum(selected_sum, selected_fp32, config={"reduce_axis": 1})
    T.TensorOp.broadcast(selected_sum_broadcast, selected_sum)
    T.TensorOp.div(y_ub, selected_fp32, selected_sum_broadcast)

    T.TensorOp.store(y_ub)
    T.TensorOp.store(expert_idx_ub)


@op_registry.register(OpType.MoeGatingTopKHash, BackendType.THEO)
class TheoMoeGatingTopKHash(TheoreticalOperator):
    """DeepSeek V4 MoeGatingTopKHash hash 路径理论极限模型."""

    operator_dsl = moe_gating_topk_hash

    def _input_check(self):
        input_dict = getattr(self.op_input, "input_dict", None)
        if input_dict:
            required = [
                "num_tokens",
                "num_experts",
                "top_k",
                "input_dtype",
                "input_ids_dtype",
                "tid2eid_dtype",
            ]
            missing = [key for key in required if key not in input_dict]
            if missing:
                raise ValueError(f"[TheoOp.{self.op_name}]: missing keys: {missing}")
            self._check_common(
                int(input_dict["num_tokens"]),
                int(input_dict["num_experts"]),
                int(input_dict["top_k"]),
                DType.from_str(input_dict["input_dtype"]),
                DType.from_str(input_dict["input_ids_dtype"]),
                DType.from_str(input_dict["tid2eid_dtype"]),
            )
            return

        shapes = self.op_input.input_shapes
        dtypes = self.op_input.input_dtypes
        output_shapes = self.op_input.output_shapes
        output_dtypes = self.op_input.output_dtypes

        if len(shapes) != 4 or len(dtypes) != 4:
            raise ValueError(f"[TheoOp.{self.op_name}]: expected x, bias, input_ids and tid2eid")
        if shapes[1] != [] or dtypes[1] != DType.UNDEFINED:
            raise ValueError(f"[TheoOp.{self.op_name}]: current model only supports absent bias")
        if len(shapes[0]) != 2:
            raise ValueError(f"[TheoOp.{self.op_name}]: x must have shape [num_tokens, num_experts]")
        if shapes[2] != [shapes[0][0]]:
            raise ValueError(f"[TheoOp.{self.op_name}]: input_ids must have shape [num_tokens]")
        if len(shapes[3]) != 2:
            raise ValueError(f"[TheoOp.{self.op_name}]: tid2eid must be 2D")

        num_tokens, num_experts = shapes[0]
        top_k = shapes[3][1]
        self._check_common(num_tokens, num_experts, top_k, dtypes[0], dtypes[2], dtypes[3])

        if len(output_shapes) != 3 or len(output_dtypes) != 3:
            raise ValueError(f"[TheoOp.{self.op_name}]: expected y, expert_idx and out outputs")
        if output_shapes[0] != [num_tokens, top_k] or output_dtypes[0] != DType.FP32:
            raise ValueError(f"[TheoOp.{self.op_name}]: y must be [num_tokens, top_k] FP32")
        if output_shapes[1] != [num_tokens, top_k] or output_dtypes[1] != DType.INT32:
            raise ValueError(f"[TheoOp.{self.op_name}]: expert_idx must be [num_tokens, top_k] INT32")
        if output_shapes[2] != [num_tokens, num_experts] or output_dtypes[2] != DType.FP32:
            raise ValueError(f"[TheoOp.{self.op_name}]: out must be [num_tokens, num_experts] FP32")

    @staticmethod
    def _check_common(
        num_tokens: int,
        num_experts: int,
        top_k: int,
        input_dtype: DType,
        input_ids_dtype: DType,
        tid2eid_dtype: DType,
    ):
        if num_tokens <= 0 or num_experts <= 0:
            raise ValueError("[TheoOp.TheoMoeGatingTopKHash]: token and expert counts must be positive")
        if top_k <= 0 or top_k > num_experts:
            raise ValueError("[TheoOp.TheoMoeGatingTopKHash]: top_k must be in [1, num_experts]")
        if input_dtype != DType.FP32:
            raise ValueError("[TheoOp.TheoMoeGatingTopKHash]: current DeepSeek V4 model requires FP32 x")
        if input_ids_dtype not in {DType.INT32, DType.INT64}:
            raise ValueError("[TheoOp.TheoMoeGatingTopKHash]: input_ids must be INT32 or INT64")
        if tid2eid_dtype not in {DType.INT32, DType.INT64}:
            raise ValueError("[TheoOp.TheoMoeGatingTopKHash]: tid2eid must be INT32 or INT64")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, "input_dict", None)
        if input_dict:
            return {
                "ROW": int(input_dict["num_tokens"]),
                "COL": int(input_dict["num_experts"]),
                "TOP_K": int(input_dict["top_k"]),
                "input_ids_dtype": DType.from_str(input_dict["input_ids_dtype"]),
                "tid2eid_dtype": DType.from_str(input_dict["tid2eid_dtype"]),
            }

        return {
            "ROW": self.op_input.input_shapes[0][0],
            "COL": self.op_input.input_shapes[0][1],
            "TOP_K": self.op_input.input_shapes[3][1],
            "input_ids_dtype": self.op_input.input_dtypes[2],
            "tid2eid_dtype": self.op_input.input_dtypes[3],
        }
