# DeepSeek-V4 全量算子盘点与单卡 Critical Path Shape

> 配置基准：FLASH 预设（`pypto-lib/models/deepseek/v4/config.py`）
> 部署策略：Attention DP / MoE EP=8 / LM Head TP=8
> 评估场景：Decode（T=8，DECODE_BATCH=4 × DECODE_SEQ=2）

---

## 1. 全量算子盘点

### 1.1 三分类总表

| # | 算子 | 族 | 已建模 | 需要建模 | 说明 |
|---|------|----|--------|----------|------|
| 1 | qkv_proj_rope | ATT | ✅ P0 | ✅ 需要 | 每层 attention 入口，43 次/forward |
| 2 | sparse_attn_swa | ATT | ✅ P0 | ✅ 需要 | SWA layer（0,1），2 次/forward |
| 3 | sparse_attn_hca | ATT | ✅ P0 | ✅ 需要 | HCA + CSA layer（2-42），41 次/forward |
| 4 | gate | MOE | ✅ P0 | ✅ 需要 | 每层 MoE 入口，43 次/forward |
| 5 | expert_shared | MOE | ✅ P0 | ✅ 需要 | 每层 MoE，43 次/forward |
| 6 | expert_routed | MOE | ✅ P0 | ✅ 需要 | 每层 MoE，43 次/forward |
| 7 | moe_dispatch_combine | MOE | ✅ P0 | ✅ 需要 | 每层 MoE，43 次/forward |
| 8 | lm_head | IO | ✅ P0 | ✅ 需要 | 尾部，1 次/forward |
| 9 | hc_pre | HC | ❌ | ✅ 需要 | 每层 2 次（attention+moe）+ 尾部，86 次/forward |
| 10 | hc_post | HC | ❌ | ✅ 需要 | 同上，86 次/forward |
| 11 | hc_head | HC | ❌ | ✅ 需要 | 尾部，1 次/forward |
| 12 | rmsnorm | NORM | ❌ | ✅ 需要 | 多处使用（attention/moe/final），可 placeholder |
| 13 | compressor_ratio4 | ATT | ❌ | ✅ 需要 | CSA 专属，21 次/forward |
| 14 | compressor_ratio128 | ATT | ❌ | ✅ 需要 | HCA 专属，20 次/forward |
| 15 | indexer | ATT | ❌ | ✅ 需要 | CSA 专属，21 次/forward |
| 16 | indexer_compressor | ATT | ❌ | ✅ 需要 | CSA 专属，21 次/forward |
| 17 | wo_proj | ATT | ❌ | ❌ 不需要 | 已融入 sparse_attn_swa/hca，不重复建模 |
| 18 | embed | IO | ❌ | ❌ 不需要 | 不在 v4 目录，上游处理，zero-latency pass-through |
| 19 | mtp_projection | IO | ❌ | ❌ 不需要 | 不在主 forward 链，MTP 独立分支 |

### 1.2 分类汇总

| 类别 | 数量 | 算子 |
|------|------|------|
| **已建模 + 需要** | 8 | qkv_proj_rope, sparse_attn_swa, sparse_attn_hca, gate, expert_shared, expert_routed, moe_dispatch_combine, lm_head |
| **未建模 + 需要** | 8 | hc_pre, hc_post, hc_head, rmsnorm, compressor_ratio4, compressor_ratio128, indexer, indexer_compressor |
| **不需要建模** | 3 | wo_proj（已融入）, embed（上游）, mtp_projection（不在主链） |
| **建模了但不需要** | 0 | 无。8 个已建模算子全部在单卡 critical path 上，均需要 |

### 1.3 未建模算子的处理策略

| 算子 | 策略 | 理由 |
|------|------|------|
| hc_pre | **later_model** | 每层 2 次，HC 线性投影 + sinkhorn，计算量中等，不能 ignore |
| hc_post | **later_model** | 同上 |
| hc_head | **later_model** | 尾部 1 次，结构与 hc_pre 类似 |
| rmsnorm | **placeholder** | 计算量小（D 维 reduce + scale），可用固定 latency placeholder |
| compressor_ratio4 | **later_model** | CSA 层 KV 压缩，21 次/forward，计算量不可忽略 |
| compressor_ratio128 | **later_model** | HCA 层 KV 压缩，20 次/forward |
| indexer | **later_model** | CSA 层 Hadamard 投影 + 索引 KV，21 次/forward |
| indexer_compressor | **later_model** | CSA 层索引器输出再压缩，21 次/forward |

> **注**：`later_model` 表示第二轮需要补建模；`placeholder` 表示可用固定 latency 占位。第一轮 baseline 评估时，未建模 op 必须显式 placeholder 或 ignore，不允许 silent fallback。

---

## 2. 部署策略

### 2.1 并行策略

| 路径 | 并行策略 | 切分维度 | 说明 |
|------|----------|----------|------|
| Attention | **DP**（Data Parallel） | batch 维 | 每卡独立处理自己的 micro-batch，无通信 |
| MoE | **EP**（Expert Parallel） | expert 维 | 256 个 routed experts 切到 8 卡，每卡 32 个 local experts |
| LM Head | **TP**（Tensor Parallel） | vocab 维 | 129280 vocab 切到 8 卡，每卡 16160 列 |

### 2.2 关键部署参数（FLASH 预设）

| 参数 | 值 | 说明 |
|------|-----|------|
| EP_WORLD_SIZE | 8 | MoE EP 卡数 |
| LM_HEAD_TP_SIZE | 8 | LM Head TP 卡数 |
| N_LOCAL | 32 | 每卡 local routed experts = 256 / 8 |
| VOCAB_PER_TP | 16160 | 每卡 vocab 分片 = 129280 / 8 |
| DECODE_TOKENS (T) | 8 | decode tokens per step = 4 batch × 2 seq |
| DECODE_RECV_MAX | 16 | per-expert recv buffer 深度 |

### 2.3 单卡 critical path 公式

```
T_decode_total =
    2  * T_swa_layer
  + 21 * T_csa_layer
  + 20 * T_hca_layer
  + T_tail
```

其中：

```
T_swa_layer = T_swa_attention + T_moe
T_csa_layer = T_csa_attention + T_moe
T_hca_layer = T_hca_attention + T_moe
T_tail      = T_hc_head + T_rmsnorm + T_lm_head
```

**Attention 路径**（三种）：

```
T_swa_attention = T_hc_pre + T_qkv_proj_rope + T_sparse_attn_swa + T_hc_post
T_hca_attention = T_hc_pre + T_qkv_proj_rope + T_compressor_128 + T_sparse_attn_hca + T_hc_post
T_csa_attention = T_hc_pre + T_qkv_proj_rope + T_compressor_4 + T_indexer + T_indexer_compressor + T_sparse_attn_hca + T_hc_post
```

**MoE 路径**（所有 layer 共用）：

```
T_moe_serial = T_hc_pre + T_gate + T_expert_shared + T_dispatch + T_expert_routed + T_combine + T_hc_post

T_moe_dag    = T_hc_pre + T_gate + max(T_expert_shared, T_dispatch + T_expert_routed) + T_combine + T_hc_post
```

---

## 3. 单卡 Critical Path 算子 Shape

### 3.1 全局模型参数

| 参数 | 符号 | 值 | 说明 |
|------|------|-----|------|
| hidden_size | D | 4096 | 隐藏维度 |
| num_attention_heads | H | 64 | 注意力头数 |
| head_dim | HEAD_DIM | 512 | MLA value-head 维度 |
| qk_rope_head_dim | ROPE_DIM | 64 | RoPE 维度 |
| nope_head_dim | NOPE_DIM | 448 | = HEAD_DIM - ROPE_DIM |
| q_lora_rank | Q_LORA | 1024 | Q LoRA 秩 |
| o_lora_rank | O_LORA | 1024 | O LoRA 秩 |
| o_groups | O_GROUPS | 8 | grouped output projection |
| vocab_size | VOCAB | 129280 | 词表大小 |
| moe_intermediate_size | MOE_INTER | 2048 | FFN 中间维度 |
| n_routed_experts | N_EXPERTS | 256 | 全局 routed experts |
| n_shared_experts | - | 1 | 共享 experts |
| num_experts_per_tok | TOPK | 6 | top-k 路由 |
| hc_mult | HC_MULT | 4 | HC stack 宽度 |
| sliding_window | WIN | 128 | SWA 窗口 |
| BLOCK_SIZE | - | 128 | paged-KV page 大小 |
| decode_tokens | T | 8 | decode tokens |

### 3.2 Attention 路径算子 Shape（DP，每卡独立）

> Attention 走 DP，每卡处理的 token 数 = T = 8，shape 不因 DP 切分而变化。

#### 3.2.1 hc_pre（attention）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| x_hc（输入） | [T, HC_MULT, D] | [8, 4, 4096] | BF16 | HC stack 输入 |
| hc_attn_fn | [MIX_HC, HC_DIM] | [24, 16384] | FP32 | HC 投影权重，MIX_HC=(2+HC_MULT)*HC_MULT=24 |
| x_mixed（输出） | [T, D] | [8, 4096] | BF16 | 混合后 hidden |
| post_attn（输出） | [T, HC_MULT] | [8, 4] | FP32 | post 系数 |
| comb_attn（输出） | [T, HC_MULT²] | [8, 16] | FP32 | comb 系数 |

#### 3.2.2 qkv_proj_rope ★（已建模）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| x_mixed（输入） | [T, D] | [8, 4096] | BF16 | 来自 hc_pre |
| attn_norm_w | [D] | [4096] | BF16 | RMSNorm 权重 |
| wq_a | [D, Q_LORA] | [4096, 1024] | BF16 | Q LoRA A 矩阵 |
| wq_b | [Q_LORA, H*HEAD_DIM] | [1024, 32768] | INT8 | Q LoRA B 矩阵（W8A8） |
| wq_b_scale | [H*HEAD_DIM] | [32768] | FP32 | per-channel scale |
| wkv | [D, HEAD_DIM] | [4096, 512] | BF16 | KV 投影权重 |
| gamma_cq | [Q_LORA] | [1024] | BF16 | Q RMSNorm 权重 |
| gamma_ckv | [HEAD_DIM] | [512] | BF16 | KV RMSNorm 权重 |
| freqs_cos | [MAX_SEQ_LEN, ROPE_DIM] | [8192, 64] | BF16 | RoPE cos 表 |
| freqs_sin | [MAX_SEQ_LEN, ROPE_DIM] | [8192, 64] | BF16 | RoPE sin 表 |
| q（输出） | [T, H, HEAD_DIM] | [8, 64, 512] | BF16 | Q 张量 |
| kv（输出） | [T, HEAD_DIM] | [8, 512] | BF16 | KV 张量（MLA 单 head） |
| qr_scale（输出） | [T, 1] | [8, 1] | FP32 | Q 反量化 scale |

#### 3.2.3 compressor_ratio128（HCA 专属，未建模）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| cmp_kv（输入） | [CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM] | [动态, 128, 1, 512] | BF16 | 压缩 KV cache |
| hca_cmp_wkv | [MAIN_OUT_DIM, D] | [4, 4096] | BF16 | 压缩投影权重，MAIN_OUT_DIM=HEAD_DIM/128=4 |
| hca_compress_state | [BLOCK_NUM, BLOCK_SIZE, STATE_DIM] | [动态, 8, 4] | FP32 | 压缩状态（ratio=128） |
| cmp_k_out（输出） | [CMP_BLOCK_NUM, BLOCK_SIZE, 1, MAIN_OUT_DIM] | [动态, 128, 1, 4] | BF16 | 压缩 K 输出 |
| cmp_v_out（输出） | 同上 | 同上 | BF16 | 压缩 V 输出 |

#### 3.2.4 compressor_ratio4（CSA 专属，未建模）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| cmp_kv（输入） | 同上 | 同上 | BF16 | 压缩 KV cache |
| csa_cmp_wkv | [MAIN_OUT_DIM, D] | [128, 4096] | BF16 | 压缩投影权重，MAIN_OUT_DIM=HEAD_DIM/4=128 |
| csa_compress_state | [BLOCK_NUM, BLOCK_SIZE, STATE_DIM] | [动态, 4, 128] | FP32 | 压缩状态（ratio=4） |
| cmp_k_out（输出） | [CMP_BLOCK_NUM, BLOCK_SIZE, 1, MAIN_OUT_DIM] | [动态, 128, 1, 128] | BF16 | 压缩 K 输出 |
| cmp_v_out（输出） | 同上 | 同上 | BF16 | 压缩 V 输出 |

#### 3.2.5 indexer（CSA 专属，未建模）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| x_mixed（输入） | [T, D] | [8, 4096] | BF16 | 来自 hc_pre |
| csa_idx_wq_b | [Q_LORA, IDX_N_HEADS*IDX_HEAD_DIM] | [1024, 8192] | INT8 | 索引器 Q 投影 |
| csa_weights_proj | [D, IDX_N_HEADS] | [4096, 64] | BF16 | 权重投影 |
| csa_hadamard_idx | [IDX_HEAD_DIM, IDX_HEAD_DIM] | [128, 128] | BF16 | Hadamard 矩阵 |
| idx_kv_cache | [IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, IDX_HEAD_DIM] | [动态, 128, 1, 128] | BF16 | 索引 KV cache |
| idx_q（输出） | [T, IDX_N_HEADS, IDX_HEAD_DIM] | [8, 64, 128] | BF16 | 索引 Q |
| idx_score（输出） | [T, IDX_N_HEADS] | [8, 64] | FP32 | 索引分数 |

> IDX_N_HEADS=64, IDX_HEAD_DIM=128, INDEX_TOPK=512

#### 3.2.6 indexer_compressor（CSA 专属，未建模）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| idx_score（输入） | [T, IDX_N_HEADS] | [8, 64] | FP32 | 来自 indexer |
| csa_inner_wkv | [INNER_OUT_DIM, D] | [128, 4096] | BF16 | inner 压缩投影 |
| csa_inner_compress_state | [BLOCK_NUM, BLOCK_SIZE, INNER_STATE_DIM] | [动态, 4, 128] | FP32 | inner 压缩状态 |
| inner_k（输出） | [CMP_BLOCK_NUM, BLOCK_SIZE, 1, INNER_OUT_DIM] | [动态, 128, 1, 128] | BF16 | inner K |
| inner_v（输出） | 同上 | 同上 | BF16 | inner V |

#### 3.2.7 sparse_attn_swa ★（已建模，SWA layer 0,1）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| q（输入） | [T, H, HEAD_DIM] | [8, 64, 512] | BF16 | 来自 qkv_proj_rope |
| kv_cache（InOut） | [B*ORI_MAX_BLOCKS, BLOCK_SIZE, 1, HEAD_DIM] | [动态, 128, 1, 512] | BF16 | paged KV cache |
| block_table | [B, ORI_MAX_BLOCKS] | [4, 动态] | INT32 | paged block table |
| attn_sink | [H] | [64] | FP32 | sink attention |
| wo_a | [O_GROUPS, O_LORA, O_GROUP_IN] | [8, 1024, 512] | BF16 | O LoRA A（已融入） |
| wo_b | [D, O_GROUPS*O_LORA] | [4096, 8192] | INT8 | O LoRA B（已融入） |
| attn_out（输出） | [T, D] | [8, 4096] | BF16 | 含 wo_proj 后输出 |

> **注**：wo_proj 已融入 sparse_attn_swa，baseline 不重复计数。O_GROUP_IN = HEAD_DIM / O_GROUPS = 64。

#### 3.2.8 sparse_attn_hca ★（已建模，HCA + CSA layer）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| q（输入） | [T, H, HEAD_DIM] | [8, 64, 512] | BF16 | 来自 qkv_proj_rope |
| kv_cache（InOut） | 同 SWA | 同 SWA | BF16 | paged KV cache |
| cmp_k_out（输入） | [CMP_BLOCK_NUM, BLOCK_SIZE, 1, MAIN_OUT_DIM] | [动态, 128, 1, 4或128] | BF16 | 来自 compressor |
| cmp_v_out（输入） | 同上 | 同上 | BF16 | 来自 compressor |
| idx_q（CSA 输入） | [T, IDX_N_HEADS, IDX_HEAD_DIM] | [8, 64, 128] | BF16 | 来自 indexer（仅 CSA） |
| idx_score（CSA 输入） | [T, IDX_N_HEADS] | [8, 64] | FP32 | 来自 indexer（仅 CSA） |
| inner_k（CSA 输入） | [CMP_BLOCK_NUM, BLOCK_SIZE, 1, INNER_OUT_DIM] | [动态, 128, 1, 128] | BF16 | 来自 indexer_compressor（仅 CSA） |
| inner_v（CSA 输入） | 同上 | 同上 | BF16 | 同上（仅 CSA） |
| attn_sink | [H] | [64] | FP32 | sink attention |
| wo_a / wo_b | 同 SWA | 同 SWA | BF16/INT8 | O 投影（已融入） |
| attn_out（输出） | [T, D] | [8, 4096] | BF16 | 含 wo_proj 后输出 |

#### 3.2.9 hc_post（attention）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| wo_out（输入） | [T, D] | [8, 4096] | BF16 | 来自 sparse_attn（含 wo_proj） |
| x_hc（residual） | [T, HC_MULT, D] | [8, 4, 4096] | BF16 | 残差连接 |
| post_attn | [T, HC_MULT] | [8, 4] | FP32 | 来自 hc_pre |
| comb_attn | [T, HC_MULT²] | [8, 16] | FP32 | 来自 hc_pre |
| x_attn（输出） | [T, HC_MULT, D] | [8, 4, 4096] | BF16 | attention 子层输出 |

### 3.3 MoE 路径算子 Shape（EP=8，每卡 32 local experts）

> MoE 走 EP，routed experts 切到 8 卡。gate 对全局 256 experts 计算 score，但 routed expert 只处理本地 32 个 expert 的 token。

#### 3.3.1 hc_pre（moe）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| x_attn（输入） | [T, HC_MULT, D] | [8, 4, 4096] | BF16 | 来自 attention |
| hc_ffn_fn | [MIX_HC, HC_DIM] | [24, 16384] | FP32 | HC 投影权重 |
| x_mixed_moe（输出） | [T, D] | [8, 4096] | BF16 | 混合后 hidden |
| post_ffn（输出） | [T, HC_MULT] | [8, 4] | FP32 | post 系数 |
| comb_ffn（输出） | [T, HC_MULT²] | [8, 16] | FP32 | comb 系数 |

#### 3.3.2 gate ★（已建模）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| x_mixed_moe（输入） | [T, D] | [8, 4096] | BF16 | 来自 hc_pre |
| norm_w | [D] | [4096] | BF16 | RMSNorm 权重 |
| gate_w | [N_EXPERTS, D] | [256, 4096] | FP32 | gate 权重（全局 256 experts） |
| gate_bias | [N_EXPERTS] | [256] | FP32 | gate bias |
| tid2eid | [VOCAB, TOPK] | [129280, 6] | INT32 | hash 路由查表 |
| input_ids | [T] | [8] | INT64 | token id（用于 tid2eid） |
| x_norm_i8（输出） | [T, D] | [8, 4096] | INT8 | 量化后 hidden |
| x_norm_scale（输出） | [T, 1] | [8, 1] | FP32 | 反量化 scale |
| indices（输出） | [T, TOPK] | [8, 6] | INT32 | 选中的 expert id（全局） |
| weights（输出） | [T, TOPK] | [8, 6] | FP32 | 路由权重 |

#### 3.3.3 expert_shared ★（已建模）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| x_norm_i8（输入） | [T, D] | [8, 4096] | INT8 | 来自 gate |
| x_norm_scale（输入） | [T, 1] | [8, 1] | FP32 | 来自 gate |
| shared_w1 | [MOE_INTER, D] | [2048, 4096] | INT8 | gate 投影权重 |
| shared_w1_scale | [MOE_INTER] | [2048] | FP32 | per-channel scale |
| shared_w3 | [MOE_INTER, D] | [2048, 4096] | INT8 | up 投影权重 |
| shared_w3_scale | [MOE_INTER] | [2048] | FP32 | per-channel scale |
| shared_w2 | [D, MOE_INTER] | [4096, 2048] | INT8 | down 投影权重 |
| shared_w2_scale | [D] | [4096] | FP32 | per-channel scale |
| sh（输出） | [T, D] | [8, 4096] | BF16 | shared expert 输出 |
| act_scale（输出） | [T, 1] | [8, 1] | FP32 | 输出量化 scale |

> shared expert 每卡都有完整副本（replicated），不切分。

#### 3.3.4 moe_dispatch ★（已建模，dispatch 部分）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| x_norm_i8（输入） | [T, D] | [8, 4096] | INT8 | 来自 gate |
| x_norm_scale（输入） | [T, 1] | [8, 1] | FP32 | 来自 gate |
| indices（输入） | [T, TOPK] | [8, 6] | INT32 | 来自 gate |
| weights（输入） | [T, TOPK] | [8, 6] | FP32 | 来自 gate |
| recv_x_out（输出） | [N_LOCAL * RECV_MAX, D] | [512, 4096] | INT8 | 本地 expert 接收的 token |
| recv_scale_out（输出） | [N_LOCAL * RECV_MAX, W_PAD] | [512, 8] | FP32 | 接收 token 的 scale |
| recv_w_out（输出） | [N_LOCAL * RECV_MAX, W_PAD] | [512, 8] | FP32 | 接收 token 的权重 |
| recv_count_out（输出） | [N_LOCAL] | [32] | INT32 | 每 expert 接收计数 |

> N_LOCAL=32, RECV_MAX=16, W_PAD=8。dispatch 涉及 HCCL all-to-all 通信（跨 8 卡）。

#### 3.3.5 expert_routed ★（已建模）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| recv_x_out（输入） | [N_LOCAL * RECV_MAX, D] | [512, 4096] | INT8 | 来自 dispatch |
| recv_scale_out（输入） | [N_LOCAL * RECV_MAX, W_PAD] | [512, 8] | FP32 | 来自 dispatch |
| recv_w_out（输入） | [N_LOCAL * RECV_MAX, W_PAD] | [512, 8] | FP32 | 来自 dispatch |
| recv_count_out（输入） | [N_LOCAL] | [32] | INT32 | 来自 dispatch |
| routed_w1 | [N_LOCAL, MOE_INTER, D] | [32, 2048, 4096] | INT8 | gate 投影（per local expert） |
| routed_w1_scale | [N_LOCAL, MOE_INTER] | [32, 2048] | FP32 | per-channel scale |
| routed_w3 | [N_LOCAL, MOE_INTER, D] | [32, 2048, 4096] | INT8 | up 投影 |
| routed_w3_scale | [N_LOCAL, MOE_INTER] | [32, 2048] | FP32 | per-channel scale |
| routed_w2 | [N_LOCAL, D, MOE_INTER] | [32, 4096, 2048] | INT8 | down 投影 |
| routed_w2_scale | [N_LOCAL, D] | [32, 4096] | FP32 | per-channel scale |
| recv_y（输出） | [N_LOCAL * RECV_MAX, D] | [512, 4096] | BF16 | routed expert 输出 |

> 权重 dtype：FLASH 预设 expert_dtype="fp4"（W4A8 MXFP4），当前 DSL 模型按 INT8 近似。

#### 3.3.6 moe_combine ★（已建模，combine 部分）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| recv_y（输入） | [N_LOCAL * RECV_MAX, D] | [512, 4096] | BF16 | 来自 expert_routed |
| sh（输入） | [T, D] | [8, 4096] | BF16 | 来自 expert_shared |
| indices（输入） | [T, TOPK] | [8, 6] | INT32 | 来自 gate |
| weights（输入） | [T, TOPK] | [8, 6] | FP32 | 来自 gate |
| ffn_out（输出） | [T, D] | [8, 4096] | BF16 | 加权求和输出 |

> combine 涉及 HCCL all-to-all 通信（跨 8 卡，将 routed_y 发回原 rank）。

#### 3.3.7 hc_post（moe）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| ffn_out（输入） | [T, D] | [8, 4096] | BF16 | 来自 combine |
| x_attn（residual） | [T, HC_MULT, D] | [8, 4, 4096] | BF16 | 残差连接 |
| post_ffn | [T, HC_MULT] | [8, 4] | FP32 | 来自 hc_pre |
| comb_ffn | [T, HC_MULT²] | [8, 16] | FP32 | 来自 hc_pre |
| x_next（输出） | [T, HC_MULT, D] | [8, 4, 4096] | BF16 | 下一层输入 |

### 3.4 尾部算子 Shape

#### 3.4.1 hc_head

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| x_next_hc（输入） | [T, HC_MULT, D] | [8, 4, 4096] | BF16 | 最后一层输出 |
| hc_head_fn | [MIX_HC, HC_DIM] | [24, 16384] | FP32 | HC head 投影权重 |
| x_head（输出） | [T, D] | [8, 4096] | BF16 | head 投影输出 |

#### 3.4.2 rmsnorm（final）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| x_head（输入） | [T, D] | [8, 4096] | BF16 | 来自 hc_head |
| final_norm_w | [D] | [4096] | BF16 | RMSNorm 权重 |
| hidden_norm（输出） | [T, D] | [8, 4096] | BF16 | 归一化后 hidden |

#### 3.4.3 lm_head ★（已建模，TP=8）

| 张量 | 全局 shape | 单卡 shape | dtype | 说明 |
|------|-----------|-----------|-------|------|
| hidden_norm（输入） | [T, D] | [8, 4096] | BF16 | 来自 rmsnorm |
| lm_head_weight | [VOCAB, D] | [16160, 4096] | INT8 | TP 分片权重（VOCAB_PER_TP=VOCAB/TP） |
| logits（输出） | [T, VOCAB_PER_TP] | [8, 16160] | BF16 | 本地 TP 分片 logits |

> LM Head 走 TP，每卡算自己的 16160 列。all-gather hidden + all-gather logits 在 wrapper 中处理，DSL 只表达本地分片。

---

## 4. 单卡 Critical Path 完整算子序列

### 4.1 SWA Layer（layer 0, 1，共 2 层）

```
hc_pre_attn → qkv_proj_rope★ → sparse_attn_swa★ → hc_post_attn
→ hc_pre_moe → gate★ → [expert_shared★ ‖ dispatch★ → expert_routed★] → combine★ → hc_post_moe
```

### 4.2 CSA Layer（layer 2,4,...,42，共 21 层）

```
hc_pre_attn → qkv_proj_rope★ → compressor_ratio4 → indexer → indexer_compressor → sparse_attn_hca★ → hc_post_attn
→ hc_pre_moe → gate★ → [expert_shared★ ‖ dispatch★ → expert_routed★] → combine★ → hc_post_moe
```

### 4.3 HCA Layer（layer 3,5,...,41，共 20 层）

```
hc_pre_attn → qkv_proj_rope★ → compressor_ratio128 → sparse_attn_hca★ → hc_post_attn
→ hc_pre_moe → gate★ → [expert_shared★ ‖ dispatch★ → expert_routed★] → combine★ → hc_post_moe
```

### 4.4 尾部

```
hc_head → rmsnorm → lm_head★
```

### 4.5 完整 forward 算子调用次数

| 算子 | SWA×2 | CSA×21 | HCA×20 | 尾部×1 | 总计 |
|------|-------|--------|--------|--------|------|
| hc_pre | 4 | 42 | 40 | 0 | 86 |
| qkv_proj_rope ★ | 2 | 21 | 20 | 0 | 43 |
| compressor_ratio4 | 0 | 21 | 0 | 0 | 21 |
| compressor_ratio128 | 0 | 0 | 20 | 0 | 20 |
| indexer | 0 | 21 | 0 | 0 | 21 |
| indexer_compressor | 0 | 21 | 0 | 0 | 21 |
| sparse_attn_swa ★ | 2 | 0 | 0 | 0 | 2 |
| sparse_attn_hca ★ | 0 | 21 | 20 | 0 | 41 |
| hc_post | 4 | 42 | 40 | 0 | 86 |
| gate ★ | 2 | 21 | 20 | 0 | 43 |
| expert_shared ★ | 2 | 21 | 20 | 0 | 43 |
| moe_dispatch ★ | 2 | 21 | 20 | 0 | 43 |
| expert_routed ★ | 2 | 21 | 20 | 0 | 43 |
| moe_combine ★ | 2 | 21 | 20 | 0 | 43 |
| hc_head | 0 | 0 | 0 | 1 | 1 |
| rmsnorm | 0 | 0 | 0 | 1 | 1 |
| lm_head ★ | 0 | 0 | 0 | 1 | 1 |

---

## 5. 已建模算子 smoke test 配置 vs 生产配置对比

| 算子 | smoke T | 生产 T | smoke D | 生产 D | smoke 关键参数 | 生产关键参数 |
|------|---------|--------|---------|--------|---------------|-------------|
| qkv_proj_rope | 8 | 8 | 128 | 4096 | H=4, HEAD_DIM=32 | H=64, HEAD_DIM=512 |
| sparse_attn_swa | 8 | 8 | 64 | 4096 | H=4, HEAD_DIM=32 | H=64, HEAD_DIM=512 |
| sparse_attn_hca | 8 | 8 | 64 | 4096 | H=4, HEAD_DIM=32 | H=64, HEAD_DIM=512 |
| gate | 8 | 8 | 256 | 4096 | N_EXPERTS=16, TOPK=6 | N_EXPERTS=256, TOPK=6 |
| expert_shared | 8 | 8 | 128 | 4096 | MOE_INTER=64 | MOE_INTER=2048 |
| expert_routed | 8 | 8 | 128 | 4096 | MOE_INTER=64, N_LOCAL=2 | MOE_INTER=2048, N_LOCAL=32 |
| moe_dispatch_combine | 8 | 8 | 256 | 4096 | K_TOPK=6, E_LOCAL=2, EP=2 | K_TOPK=6, E_LOCAL=32, EP=8 |
| lm_head | 8 | 8 | 128 | 4096 | VOCAB_TP=128 | VOCAB_TP=16160 |

> **注**：smoke test 用小规模配置验证 import/lowering/eval 闭环，生产配置需要通过入口类的 `_dynamic_shape_assign` 注入真实参数。smoke latency 不能直接作为 baseline，需要用生产 shape 重新跑。

---

## 6. 文件索引

### 6.1 已建模算子（8 个）

| 算子 | DSL kernel | 入口类 | smoke test | migration test |
|------|-----------|--------|------------|----------------|
| qkv_proj_rope | [qkv_proj_rope.py](file:///Users/wangxingkai/PycharmProjects/tilesim/ops/eng/_deepseek_v4_hot_ops/qkv_proj_rope.py) | [qkv_proj_rope.py](file:///Users/wangxingkai/PycharmProjects/tilesim/ops/eng/qkv_proj_rope/operator.py) | test_dsl_qkv_proj_rope_smoke.py | test_dsl_qkv_proj_rope_migration.py |
| sparse_attn_swa | [sparse_attn_swa.py](file:///Users/wangxingkai/PycharmProjects/tilesim/ops/eng/_deepseek_v4_hot_ops/sparse_attn_swa.py) | [sparse_attn_swa.py](file:///Users/wangxingkai/PycharmProjects/tilesim/ops/eng/sparse_attn_swa/operator.py) | test_dsl_sparse_attn_swa_smoke.py | test_dsl_sparse_attn_swa_migration.py |
| sparse_attn_hca | [sparse_attn_hca.py](file:///Users/wangxingkai/PycharmProjects/tilesim/ops/eng/_deepseek_v4_hot_ops/sparse_attn_hca.py) | [sparse_attn_hca.py](file:///Users/wangxingkai/PycharmProjects/tilesim/ops/eng/sparse_attn_hca/operator.py) | test_dsl_sparse_attn_hca_smoke.py | test_dsl_sparse_attn_hca_migration.py |
| gate | [gate.py](file:///Users/wangxingkai/PycharmProjects/tilesim/ops/eng/_deepseek_v4_hot_ops/gate.py) | [gate.py](file:///Users/wangxingkai/PycharmProjects/tilesim/ops/eng/gate/operator.py) | test_dsl_gate_smoke.py | test_dsl_gate_migration.py |
| expert_shared | [expert_shared.py](file:///Users/wangxingkai/PycharmProjects/tilesim/ops/eng/_deepseek_v4_hot_ops/expert_shared.py) | [expert_shared.py](file:///Users/wangxingkai/PycharmProjects/tilesim/ops/eng/expert_shared/operator.py) | test_dsl_expert_shared_smoke.py | test_dsl_expert_shared_migration.py |
| expert_routed | [expert_routed.py](file:///Users/wangxingkai/PycharmProjects/tilesim/ops/eng/_deepseek_v4_hot_ops/expert_routed.py) | [expert_routed.py](file:///Users/wangxingkai/PycharmProjects/tilesim/ops/eng/expert_routed/operator.py) | test_dsl_expert_routed_smoke.py | test_dsl_expert_routed_migration.py |
| moe_dispatch_combine | [moe_dispatch_combine.py](file:///Users/wangxingkai/PycharmProjects/tilesim/ops/eng/_deepseek_v4_hot_ops/moe_dispatch_combine.py) | [moe_dispatch_combine.py](file:///Users/wangxingkai/PycharmProjects/tilesim/ops/eng/moe_dispatch_combine/operator.py) | test_dsl_moe_dispatch_smoke.py | test_dsl_moe_dispatch_migration.py |
| lm_head | [lm_head.py](file:///Users/wangxingkai/PycharmProjects/tilesim/ops/eng/_deepseek_v4_hot_ops/lm_head.py) | [lm_head.py](file:///Users/wangxingkai/PycharmProjects/tilesim/ops/eng/lm_head/operator.py) | test_dsl_lm_head_migration.py | test_dsl_lm_head_migration.py |

### 6.2 PyPTO 源码参考

| 算子 | pypto 源码 |
|------|-----------|
| qkv_proj_rope | [qkv_proj_rope.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/qkv_proj_rope.py) |
| sparse_attn_swa | [decode_sparse_attn_swa.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/decode_sparse_attn_swa.py) |
| sparse_attn_hca | [decode_sparse_attn_hca.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/decode_sparse_attn_hca.py) |
| gate | [gate.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/gate.py) |
| expert_shared | [expert_shared.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/expert_shared.py) |
| expert_routed | [expert_routed.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/expert_routed.py) |
| moe_dispatch_combine | [moe.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/moe.py) |
| lm_head | [lm_head.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/lm_head.py) |
| hc_pre | [hc_pre.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/hc_pre.py) |
| hc_post | [hc_post.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/hc_post.py) |
| hc_head | [hc_head.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/hc_head.py) |
| rmsnorm | [rmsnorm.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/rmsnorm.py) |
| compressor_ratio4 | [decode_compressor_ratio4.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/decode_compressor_ratio4.py) |
| compressor_ratio128 | [decode_compressor_ratio128.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/decode_compressor_ratio128.py) |
| indexer | [decode_indexer.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/decode_indexer.py) |
| indexer_compressor | [decode_indexer_compressor.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/decode_indexer_compressor.py) |
| config | [config.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/config.py) |
| decode_layer | [decode_layer.py](file:///Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/decode_layer.py) |
