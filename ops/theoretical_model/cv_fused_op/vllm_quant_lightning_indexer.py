# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

TQ, SK, NQ, D, TOP_K, BATCH, BLOCK_TABLE_SIZE = T.define_symbol(7)


# ============================================================================
# vllm-ascend 源码参考 (repo: vllm-project/vllm-ascend)
#
# 算子定义:
#   csrc/attention/vllm_quant_lightning_indexer/op_host/
#     vllm_quant_lightning_indexer_def.cpp
# Tiling:
#   csrc/attention/vllm_quant_lightning_indexer/op_host/
#     vllm_quant_lightning_indexer_tiling.{h,cpp}
# A2/A3 Kernel:
#   csrc/attention/vllm_quant_lightning_indexer/op_kernel/arch32/
# A5/950 Kernel:
#   csrc/attention/vllm_quant_lightning_indexer/op_kernel/arch35/
# Python 调用:
#   vllm_ascend/attention/dsa_v1.py
#   vllm_ascend/attention/context_parallel/dsa_cp.py
#
# 当前模型覆盖 vLLM DeepSeek DSA 的 910B/A3 主路径:
#   query/key INT8, weights/scales FP16, TND + PA_BSND,
#   NQ=64, NK=1, D=128, sparse_mode=3, cmp_ratio=4,
#   return_value=False。
# ============================================================================


def vllm_quant_lightning_indexer(
    query: Tensor(shape=[TQ * NQ, D], dtype=DType.INT8, mem_loc=MemLoc.GM),
    # key_access 表示依据 actual_seq_lengths_key/block_table 实际访问的
    # [SK, D] 数据，而不是整个物理 PageAttention cache 的容量。
    key_access: Tensor(shape=[D, SK], dtype=DType.INT8, mem_loc=MemLoc.GM),
    weights: Tensor(shape=[TQ, NQ], dtype=DType.FP16, mem_loc=MemLoc.GM),
    query_scale: Tensor(shape=[TQ, NQ], dtype=DType.FP16, mem_loc=MemLoc.GM),
    key_scale_access: Tensor(shape=[SK], dtype=DType.FP16, mem_loc=MemLoc.GM),
    actual_seq_q: Tensor(shape=[BATCH], dtype=DType.INT32, mem_loc=MemLoc.GM),
    actual_seq_k: Tensor(shape=[BATCH], dtype=DType.INT32, mem_loc=MemLoc.GM),
    block_table: Tensor(shape=[BLOCK_TABLE_SIZE], dtype=DType.INT32, mem_loc=MemLoc.GM),
    metadata: Tensor(shape=[1024], dtype=DType.INT32, mem_loc=MemLoc.GM),
    # arch32 上 Cube 将 INT32 QK 结果写入 GM workspace，AIV 随后读回。
    qk_workspace: Tensor(shape=[TQ * NQ, SK], dtype=DType.INT32, mem_loc=MemLoc.GM),
    sparse_indices: Tensor(shape=[TQ, 1, TOP_K], dtype=DType.INT32, mem_loc=MemLoc.GM),
):
    """VllmQuantLightningIndexer 的 AIC+AIV 理论极限 DSL。

    真实计算为:
      INT8 Q@K^T -> 反量化 -> ReLU -> 乘 weights
      -> 沿 NQ heads 归约 -> 对 SK 做 TopK -> INT32 indices。

    当前 DSL/Core 层限制（暂不修改公共实现）:
      1. PageAttention 的 block_table 间接访问无法表达。本模型由 SK 表示
         实际参与计算的 key token 数，并把 key/cache scale 建成访问视图；
         不模拟物理 cache 容量、随机 page 命中或重复 page 访问。
      2. 真实 kernel 使用 1AIC:2AIV、双缓冲 workspace 和 AIC/AIV 跨核
         event 流水。理论后端可识别 GEMM(AIC) 与后续向量操作(AIV)，但
         不能完整复现 metadata 指定的不均匀分核与逐 block preload。
      3. 反量化广播、ReLU、head 加权归约以等规模 FP32 向量指令近似。
         weights/query_scale/key_scale 的 GM 字节量显式保留，但 DSL 没有
         广播乘加融合指令，故指令序列与真实 VF kernel并非一一对应。
      4. TensorOp.bitsort 按 bitonic sort + merge 估算完整 SK 排序；真实
         kernel 是分块候选 TopK 和多级 merge，当前结果通常偏保守。
      5. metadata 前置算子运行在 AICPU，不包含在本算子延迟内；这里仅
         计算主 kernel 对 metadata[1024] 的读取。
      6. 当前 plain_cast 后端会跳过元素字节数相同的转换，因此这里的
         INT32->FP32 cast 不产生 VEC 时间；真实 kernel 存在对应的数据
         类型转换/解释开销，当前结果会略低估。后续应在公共 cast 模型中
         按 dtype 而非仅按字节宽度判断，此处暂不修改 core。
    """
    weights_ub = Tensor(shape=[TQ, NQ], dtype=DType.FP16, mem_loc=MemLoc.UB)
    query_scale_ub = Tensor(shape=[TQ, NQ], dtype=DType.FP16, mem_loc=MemLoc.UB)
    key_scale_ub = Tensor(shape=[SK], dtype=DType.FP16, mem_loc=MemLoc.UB)
    actual_seq_q_ub = Tensor(shape=[BATCH], dtype=DType.INT32, mem_loc=MemLoc.UB)
    actual_seq_k_ub = Tensor(shape=[BATCH], dtype=DType.INT32, mem_loc=MemLoc.UB)
    block_table_ub = Tensor(shape=[BLOCK_TABLE_SIZE], dtype=DType.INT32, mem_loc=MemLoc.UB)
    metadata_ub = Tensor(shape=[1024], dtype=DType.INT32, mem_loc=MemLoc.UB)

    qk_i32 = Tensor(shape=[TQ * NQ, SK], dtype=DType.INT32, mem_loc=MemLoc.L0C)
    qk_i32_ub = Tensor(shape=[TQ, NQ, SK], dtype=DType.INT32, mem_loc=MemLoc.UB)
    qk_fp32 = Tensor(shape=[TQ, NQ, SK], dtype=DType.FP32, mem_loc=MemLoc.UB)
    scaled_fp32 = Tensor(shape=[TQ, NQ, SK], dtype=DType.FP32, mem_loc=MemLoc.UB)
    relu_fp32 = Tensor(shape=[TQ, NQ, SK], dtype=DType.FP32, mem_loc=MemLoc.UB)
    score_fp32 = Tensor(shape=[TQ, 1, SK], dtype=DType.FP32, mem_loc=MemLoc.UB)
    sorted_score = Tensor(shape=[TQ, 1, SK], dtype=DType.FP32, mem_loc=MemLoc.UB)
    sorted_indices = Tensor(shape=[TQ, 1, SK], dtype=DType.INT32, mem_loc=MemLoc.UB)
    topk_indices = Tensor(shape=[TQ, 1, TOP_K], dtype=DType.INT32, mem_loc=MemLoc.UB)

    # 保留辅助输入的逻辑 GM 访问量。
    T.TensorOp.null_op(weights_ub, weights)
    T.TensorOp.null_op(query_scale_ub, query_scale)
    T.TensorOp.null_op(key_scale_ub, key_scale_access)
    T.TensorOp.null_op(actual_seq_q_ub, actual_seq_q)
    T.TensorOp.null_op(actual_seq_k_ub, actual_seq_k)
    T.TensorOp.null_op(block_table_ub, block_table)
    T.TensorOp.null_op(metadata_ub, metadata)

    # AIC: [TQ*NQ,D] @ [D,SK] -> INT32。
    T.TensorOp.gemm(qk_i32, query, key_access, config={})

    # AIV: 反量化、ReLU、weights 加权以及沿 64 heads 归约。
    T.TensorOp.store(qk_i32)
    T.TensorOp.null_op(qk_i32_ub, qk_workspace)
    T.TensorOp.cast(qk_fp32, qk_i32_ub)
    T.TensorOp.mul(scaled_fp32, qk_fp32, qk_fp32)
    T.TensorOp.relu(relu_fp32, scaled_fp32)
    T.TensorOp.mul(scaled_fp32, relu_fp32, relu_fp32)
    T.TensorOp.reduce_sum(score_fp32, scaled_fp32, config={"reduce_axis": 1})

    # 分块 TopK 暂以完整 bitsort + index materialization 代理。
    T.TensorOp.bitsort(sorted_score, score_fp32)
    T.TensorOp.sort_indices(sorted_indices, score_fp32)
    T.TensorOp.copy(topk_indices, sorted_indices)
    T.TensorOp.store(topk_indices)


@op_registry.register(OpType.LightningIndexer, BackendType.THEO)
class TheoVllmQuantLightningIndexer(TheoreticalOperator):
    """vLLM Quant Lightning Indexer 的 910B/A3 理论模型."""

    operator_dsl = vllm_quant_lightning_indexer

    def _input_check(self):
        input_dict = getattr(self.op_input, "input_dict", None)
        if input_dict:
            required = [
                "num_query_tokens",
                "num_key_tokens",
                "num_query_heads",
                "head_dim",
                "sparse_count",
                "batch_size",
                "block_table_size",
            ]
            missing = [key for key in required if key not in input_dict]
            if missing:
                raise ValueError(f"[TheoOp.{self.op_name}]: missing keys: {missing}")
            self._check_common(
                int(input_dict["num_query_tokens"]),
                int(input_dict["num_key_tokens"]),
                int(input_dict["num_query_heads"]),
                int(input_dict["head_dim"]),
                int(input_dict["sparse_count"]),
                int(input_dict["batch_size"]),
                int(input_dict["block_table_size"]),
            )
            return

        shapes = self.op_input.input_shapes
        dtypes = self.op_input.input_dtypes
        outputs = self.op_input.output_shapes
        output_dtypes = self.op_input.output_dtypes
        if len(shapes) != 9 or len(dtypes) != 9:
            raise ValueError(f"[TheoOp.{self.op_name}]: expected 9 inputs")
        if len(outputs) != 2 or len(output_dtypes) != 2:
            raise ValueError(f"[TheoOp.{self.op_name}]: expected sparse_indices and sparse_values")

        query, key, weights, q_scale, k_scale, seq_q, seq_k, block_table, metadata = shapes
        if len(query) != 3 or len(key) != 4:
            raise ValueError(f"[TheoOp.{self.op_name}]: query must be TND and key must be PA_BSND")
        tq, nq, head_dim = query
        if key[2:] != [1, head_dim]:
            raise ValueError(f"[TheoOp.{self.op_name}]: key must have one head and the same head_dim")
        if weights != [tq, nq] or q_scale != [tq, nq]:
            raise ValueError(f"[TheoOp.{self.op_name}]: weights/query scale shape mismatch")
        if k_scale != key[:-1]:
            raise ValueError(f"[TheoOp.{self.op_name}]: key scale shape mismatch")
        if seq_q != seq_k or len(seq_q) != 1:
            raise ValueError(f"[TheoOp.{self.op_name}]: sequence length tensors must have shape [batch]")
        if len(block_table) != 2 or metadata != [1024]:
            raise ValueError(f"[TheoOp.{self.op_name}]: block_table/metadata shape mismatch")
        if outputs[1] != [0] or output_dtypes[1] != DType.FP32:
            raise ValueError(f"[TheoOp.{self.op_name}]: return_value=False requires sparse_values=[0] FP32")
        if len(outputs[0]) != 3 or outputs[0][:2] != [tq, 1]:
            raise ValueError(f"[TheoOp.{self.op_name}]: sparse_indices must be [T, 1, sparse_count]")
        sparse_count = outputs[0][2]
        if output_dtypes[0] != DType.INT32:
            raise ValueError(f"[TheoOp.{self.op_name}]: sparse_indices must be INT32")

        expected_dtypes = [
            DType.INT8, DType.INT8, DType.FP16, DType.FP16, DType.FP16,
            DType.INT32, DType.INT32, DType.INT32, DType.INT32,
        ]
        if dtypes != expected_dtypes:
            raise ValueError(f"[TheoOp.{self.op_name}]: unsupported 910B/A3 dtype combination")

        # Shape 模式只能从物理 cache 推导容量，不能知道各 batch 的有效 SK。
        # 若需要准确 causal/variable-length 计算，应使用 input_dict。
        key_capacity = key[0] * key[1]
        self._check_common(tq, key_capacity, nq, head_dim, sparse_count, seq_q[0], block_table[0] * block_table[1])

    @staticmethod
    def _check_common(tq: int, sk: int, nq: int, head_dim: int, top_k: int, batch: int, block_table_size: int):
        if min(tq, sk, nq, head_dim, top_k, batch, block_table_size) <= 0:
            raise ValueError("[TheoOp.TheoVllmQuantLightningIndexer]: all dimensions must be positive")
        if nq != 64 or head_dim != 128:
            raise ValueError("[TheoOp.TheoVllmQuantLightningIndexer]: current model requires NQ=64 and D=128")
        if top_k > sk:
            raise ValueError("[TheoOp.TheoVllmQuantLightningIndexer]: sparse_count must not exceed key tokens")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, "input_dict", None)
        if input_dict:
            return {
                "TQ": int(input_dict["num_query_tokens"]),
                "SK": int(input_dict["num_key_tokens"]),
                "NQ": int(input_dict["num_query_heads"]),
                "D": int(input_dict["head_dim"]),
                "TOP_K": int(input_dict["sparse_count"]),
                "BATCH": int(input_dict["batch_size"]),
                "BLOCK_TABLE_SIZE": int(input_dict["block_table_size"]),
            }

        query, key, _, _, _, seq_q, _, block_table, _ = self.op_input.input_shapes
        return {
            "TQ": query[0],
            "SK": key[0] * key[1],
            "NQ": query[1],
            "D": query[2],
            "TOP_K": self.op_input.output_shapes[0][2],
            "BATCH": seq_q[0],
            "BLOCK_TABLE_SIZE": block_table[0] * block_table[1],
        }
