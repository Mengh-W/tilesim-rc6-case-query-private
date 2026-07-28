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
#
# 计算流程按 arch32 kernel 源码建模:
#   a. QK^T INT8 累加结果留在 L0C (ComputeQk);
#   b. fixpipe 随路完成 dequant(INT32->FP16) + ReLU (FixpSToL1,
#      reluPre=1), S 落在 L1, 不经过 GM;
#   c. 64 heads 的带权归约在 Cube 上由第二个小 matmul 完成
#      (ComputeWs: weights' [16,g] @ S [g,s2], k=gSize=64);
#   d. 只有归约后的 score [TQ, SK] FP32 经 FixpResToGm 写入 GM
#      workspace (mm1ResGm), AIV 再读回;
#   e. AIV 逐元素工作只有 kScale cast + mul ([TQ, SK] 规模),
#      随后是分块 Sort32+MrgSort 与 topk-2048 归并。
# 注意: 不是 "Cube 把 INT32 QK [TQ*NQ,SK] 写 GM 由 AIV 读回做归约";
# 那样会把 workspace 读写流量和 AIV 逐元素工作量虚高 NQ=64 倍。
#
# 当前 DSL/Core 层限制（暂不修改公共实现）:
#   1. Ws 归约小 matmul (TQ*SK*NQ 个 FP16 MAC, 约主 GEMM 的 1/D) 未单独
#      建模: DSL 的 gemm 计价按输入 shape 计 GM->L2 流量, 若显式声明会把
#      本不出 L1 的 S 误计为 GM 流量, 引入的误差大于其本身 (cube 占比
#      <1%)。score 的产生只用 store 表达其 fixpipe 写出。
#   2. S 的 fixpipe 过程 (dequant+ReLU 随路, L0C->L1) 用一份同形状 FP16
#      L0C tensor 的 store 等效计价 FIXPIPE pipe 占用; data_transfer 中
#      显示为 L0C_2_L2, 与真实的 L0C->L1 路径不同, 仅 pipe 时间等效。
#      字节数按输出侧 FP16 (2B/elem) 计; 若真实 fixpipe 带宽受 L0C 读侧
#      (INT32 4B/elem) 限制, 该步最多再低估 2x。
#   3. score 读回按 L2->UB 计价 (store 后驻留 L2), 真实 kernel 从 GM
#      workspace 读回; L2 带宽更高, 结果轻微偏乐观。
#   4. PageAttention block_table 间接寻址、1AIC:2AIV 流水、AICPU metadata
#      前置算子、稀疏 mode=3 的 causal 三角削减与 cmp_ratio 压缩不可
#      表达: SK 应喂 "压缩后且考虑 causal 的实际 key token 数"。
#   5. TensorOp.bitsort 按 bitonic sort + merge 估算完整 SK 排序; 真实
#      kernel 是分块 Sort32 和多级 merge 且只在有效 key 范围内排序,
#      sparse_count > SK 时模型仍按完整 SK 计价, 通常偏保守。
#   6. 索引物化 (ExtractIndex 为轻量 gather) 用同宽 cast (FP32->INT32)
#      代理, 当前 core 的 plain_cast 对同字节宽转换免费, 该步开销为 0,
#      轻微偏乐观; 待 core 按 dtype 而非字节宽判断后可恢复真实开销。
# ============================================================================


def vllm_quant_lightning_indexer(
    query: Tensor(shape=[TQ * NQ, D], dtype=DType.INT8, mem_loc=MemLoc.GM),
    # key_access 表示依据 actual_seq_lengths_key/block_table 实际访问的
    # key 数据, 以转置视图 [D, SK] 声明 (仅为满足 GEMM 的 B=[K,N] 约定,
    # 字节量与真实 PA cache 按 block 的 [SK,D] 相同), 而不是整个物理
    # PageAttention cache 的容量。
    key_access: Tensor(shape=[D, SK], dtype=DType.INT8, mem_loc=MemLoc.GM),
    weights: Tensor(shape=[TQ, NQ], dtype=DType.FP16, mem_loc=MemLoc.GM),
    query_scale: Tensor(shape=[TQ, NQ], dtype=DType.FP16, mem_loc=MemLoc.GM),
    # 全部 query token 实际访问的 kScale 总量 (per-key-token 粒度,
    # 每个 query token 读取自己可见的 actS2 个 scale)。
    key_scale_access: Tensor(shape=[TQ, SK], dtype=DType.FP16, mem_loc=MemLoc.GM),
    actual_seq_q: Tensor(shape=[BATCH], dtype=DType.INT32, mem_loc=MemLoc.GM),
    actual_seq_k: Tensor(shape=[BATCH], dtype=DType.INT32, mem_loc=MemLoc.GM),
    block_table: Tensor(shape=[BLOCK_TABLE_SIZE], dtype=DType.INT32, mem_loc=MemLoc.GM),
    metadata: Tensor(shape=[1024], dtype=DType.INT32, mem_loc=MemLoc.GM),
    sparse_indices: Tensor(shape=[TQ, 1, TOP_K], dtype=DType.INT32, mem_loc=MemLoc.GM),
):
    """VllmQuantLightningIndexer 的 AIC+AIV 理论极限 DSL。

    真实计算流程 (arch32, 910B/A3):
      AIV Vec0: weights' = weights * qScale ([TQ,NQ] FP16, 广播供 cube 使用)
      AIC:      INT8 Q@K^T -> L0C; fixpipe 随路 dequant+ReLU -> S(FP16) 落 L1;
                第二个 matmul 完成 64 heads 带权归约 -> score [TQ,SK] FP32;
                score 经 fixpipe 写 GM workspace
      AIV Vec1: 读回 score, kScale cast(FP16->FP32) + mul,
                分块 Sort32+MrgSort + topk 归并, ExtractIndex 输出 INT32 indices
    """
    weights_ub = Tensor(shape=[TQ, NQ], dtype=DType.FP16, mem_loc=MemLoc.UB)
    query_scale_ub = Tensor(shape=[TQ, NQ], dtype=DType.FP16, mem_loc=MemLoc.UB)
    key_scale_ub = Tensor(shape=[TQ, 1, SK], dtype=DType.FP16, mem_loc=MemLoc.UB)
    key_scale_fp32 = Tensor(shape=[TQ, 1, SK], dtype=DType.FP32, mem_loc=MemLoc.UB)
    actual_seq_q_ub = Tensor(shape=[BATCH], dtype=DType.INT32, mem_loc=MemLoc.UB)
    actual_seq_k_ub = Tensor(shape=[BATCH], dtype=DType.INT32, mem_loc=MemLoc.UB)
    block_table_ub = Tensor(shape=[BLOCK_TABLE_SIZE], dtype=DType.INT32, mem_loc=MemLoc.UB)
    metadata_ub = Tensor(shape=[1024], dtype=DType.INT32, mem_loc=MemLoc.UB)

    qk_i32 = Tensor(shape=[TQ * NQ, SK], dtype=DType.INT32, mem_loc=MemLoc.L0C)
    # fixpipe dequant+ReLU 后的 S 的等效计价载体 (真实落 L1, 不出片)
    s_deq_fp16 = Tensor(shape=[TQ * NQ, SK], dtype=DType.FP16, mem_loc=MemLoc.L0C)
    # head 归约后的 score (真实经 FixpResToGm 写 GM workspace, AIV 读回)
    score_l0c = Tensor(shape=[TQ, 1, SK], dtype=DType.FP32, mem_loc=MemLoc.L0C)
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

    # AIV Vec0: weights' = weights * qScale (真实 kernel ProcessVec0)。
    T.TensorOp.mul(weights_ub, weights_ub, query_scale_ub)

    # AIC: [TQ*NQ,D] @ [D,SK] -> INT32, 累加结果留 L0C。
    T.TensorOp.gemm(qk_i32, query, key_access, config={})

    # AIC fixpipe: dequant(INT32->FP16)+ReLU 随路 (FixpSToL1), S 落 L1。
    # 用一份 FP16 规模的 store 等效计价 FIXPIPE pipe 占用。
    T.TensorOp.store(s_deq_fp16)

    # AIC: 64 heads 带权归约 (ComputeWs 小 matmul, cube 计算约为主 GEMM 的
    # 1/D, 省略, 见头部注释), 结果 score [TQ,SK] FP32 经 fixpipe 写出
    # (FixpResToGm), AIV 随后从 L2 读回。
    T.TensorOp.store(score_l0c)

    # AIV Vec1: kScale cast(FP16->FP32) + broadcast 乘 (真实 kernel 的
    # 逐元素部分, [TQ,SK] 规模)。
    T.TensorOp.cast(key_scale_fp32, key_scale_ub)
    T.TensorOp.mul(score_fp32, score_l0c, key_scale_fp32)

    # 分块 TopK: 单遍全量 bitsort 代理 Sort32 + 多级 MrgSort (同量级);
    # 索引物化 (ExtractIndex) 用同宽 cast 代理。
    T.TensorOp.bitsort(sorted_score, score_fp32)
    T.TensorOp.cast(sorted_indices, sorted_score)
    T.TensorOp.copy(topk_indices, sorted_indices)
    T.TensorOp.store(topk_indices)


# OpType.LightningIndexerV2 保留为历史别名, 解析到同一个修正版实现。
@op_registry.register([OpType.LightningIndexer, OpType.LightningIndexerV2], BackendType.THEO)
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

        # Shape 模式与 kernel tiling 对齐 (vllm_quant_lightning_indexer_tiling.cpp):
        # 名义 S2 = maxBlockNumPerBatch * block_size = block_table.shape[1] * key.shape[1],
        # 而不是物理 cache 容量 key.shape[0] * block_size (仅用于寻址, 与计算量无关)。
        # 各 batch 的有效 SK 由 actual_seq_k 的值 (除以 cmp_ratio) 决定, shape 不可见;
        # 这里的 s2Size 是 shape 层面最紧的上界, 也是 kernel 在 actual_seq 缺省时的
        # 默认迭代上限。若需要准确 causal/variable-length 计算, 应使用 input_dict。
        nominal_s2 = block_table[1] * key[1]
        self._check_common(tq, nominal_s2, nq, head_dim, sparse_count, seq_q[0], block_table[0] * block_table[1])

    @staticmethod
    def _check_common(tq: int, sk: int, nq: int, head_dim: int, top_k: int, batch: int, block_table_size: int):
        if min(tq, sk, nq, head_dim, top_k, batch, block_table_size) <= 0:
            raise ValueError("[TheoOp.TheoVllmQuantLightningIndexer]: all dimensions must be positive")
        if nq != 64 or head_dim != 128:
            raise ValueError("[TheoOp.TheoVllmQuantLightningIndexer]: current model requires NQ=64 and D=128")
        # 真实 kernel 允许 sparse_count > 有效 key 数: 超出部分输出 -1 填充
        # (CleanInvalidOutput), 理论模型对 bitsort+截取的计价不依赖 top_k <= sk。
        # 但 910B/910_93 tiling 硬性要求 0 < sparse_count <= SPARSE_LIMIT(2048)
        # (vllm_quant_lightning_indexer_tiling.h:81 / tiling.cpp:225), 此处对齐。
        if top_k > 2048:
            raise ValueError(
                "[TheoOp.TheoVllmQuantLightningIndexer]: sparse_count must be <= 2048 (SPARSE_LIMIT on 910B/910_93)"
            )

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
            # 与 kernel tiling 一致: block_table.shape[1] * block_size, 见 _input_check
            "SK": block_table[1] * key[1],
            "NQ": query[1],
            "D": query[2],
            "TOP_K": self.op_input.output_shapes[0][2],
            "BATCH": seq_q[0],
            "BLOCK_TABLE_SIZE": block_table[0] * block_table[1],
        }
