---
title: DeepSeek-V4 完整模型 DAG
version: 1.0
generated_at: 2026-07-05
source: pypto-lib/models/deepseek/v4
modeled_operators: 8
total_operators: 19
description: |
  机器可读优先的 DeepSeek-V4 模型有向无环图（DAG）文档。
  以 tensor 为数据流、以算子为节点。标记 8 个 ★ P0 已建模算子。
  覆盖 forward 主干 + 三种 layer（SWA/CSA/HCA）内部展开 + MoE 内部展开。
---

# DeepSeek-V4 完整模型 DAG

> 文档目标：为 AI agent 提供一份可直接解析的结构化 DAG。
> 节点 = 算子，边 = tensor 数据流。所有 tensor 名、算子名、路径均对齐
> `pypto-lib/models/deepseek/v4/` 源码。

## 目录

1. [节点定义表](#1-节点定义表)
2. [Tensor 定义表](#2-tensor-定义表)
3. [边列表 DAG edges](#3-边列表-dag-edges)
4. [Forward 主干 DAG](#4-forward-主干-dag)
5. [Layer 内部 DAG（SWA/CSA/HCA）](#5-layer-内部-dag)
6. [MoE block DAG](#6-moe-block-dag所有-layer-共用)
7. [尾部 DAG](#7-尾部-dag)
8. [已建模算子清单](#8-已建模算子清单)
9. [Decode vs Prefill 差异](#9-decode-vs-prefill-差异)
10. [层调度表](#10-层调度表)

---

## 1. 节点定义表

共 19 个算子节点。`modeled=true` 的 8 个 ★ P0 算子在 tilesim 中已有 DSL kernel。

| node_id | op_name | family | priority | modeled | pypto_path | function | inputs | outputs |
|---|---|---|---|---|---|---|---|---|
| `embed` | embed | io | none | false | (不在 v4 目录) | input_ids → hidden embedding | `input_ids` | `x_hc[0]` |
| `hc_pre_attn` | hc_pre | hc | none | false | `v4/hc_pre.py` | attention 前的 HC 解混 + post/comb 系数 | `x_hc`, `hc_attn_fn`, `hc_attn_scale`, `hc_attn_base` | `x_mixed`, `post_attn`, `comb_attn` |
| `qkv_proj_rope` | qkv_proj_rope ★ | att | P0 | true | `v4/qkv_proj_rope.py` | RMSNorm + WQ LoRA + WKV + ROPE | `x_mixed`, `attn_norm_w`, `wq_a`, `wq_b`, `wq_b_scale`, `wkv`, `gamma_cq`, `gamma_ckv`, `freqs_cos`, `freqs_sin`, `position_ids` | `q`, `kv_cache`(inout), `rope_cos_t`, `rope_sin_t` |
| `compressor_ratio4` | compressor_ratio4 | att | none | false | `v4/decode_compressor_ratio4.py` / `v4/prefill_compressor_ratio4.py` | CSA 主路 KV 压缩（ratio=4） | `kv_cache`, `cmp_wkv`, `cmp_wgate`, `cmp_ape`, `cmp_norm_w`, `cmp_slot_mapping`, `state_slot_mapping` | `cmp_k_out`, `cmp_v_out`, `compress_state`(inout) |
| `compressor_ratio128` | compressor_ratio128 | att | none | false | `v4/decode_compressor_ratio128.py` / `v4/prefill_compressor_ratio128.py` | HCA 高压缩 KV 压缩（ratio=128） | `kv_cache`, `cmp_wkv`, `cmp_wgate`, `cmp_ape`, `cmp_norm_w`, `cmp_slot_mapping`, `state_slot_mapping` | `cmp_k_out`, `cmp_v_out`, `compress_state`(inout) |
| `indexer` | indexer | att | none | false | `v4/decode_indexer.py` / `v4/prefill_indexer.py` | CSA 索引器：从 q 选 topk 块索引 | `q`, `idx_wq_b`, `idx_wq_b_scale`, `weights_proj`, `hadamard_idx`, `idx_slot_mapping` | `idx_q`, `idx_score`, `idx_kv_cache`(inout) |
| `indexer_compressor` | indexer_compressor | att | none | false | `v4/decode_indexer_compressor.py` / `v4/prefill_indexer_compressor.py` | CSA 内层压缩：基于 idx 选 inner KV | `idx_q`, `idx_score`, `inner_wkv`, `inner_wgate`, `inner_ape`, `inner_norm_w`, `inner_state_slot_mapping` | `inner_k`, `inner_v`, `inner_compress_state`(inout) |
| `sparse_attn_swa` | sparse_attn_swa ★ | att | P0 | true | `v4/decode_sparse_attn_swa.py` | 滑动窗口稀疏 attention | `q`, `kv_cache`, `block_table`, `cmp_kv`(zero), `cmp_block_table`, `attn_sink`, `kv_seq_lens` | `attn_out` |
| `sparse_attn_hca` | sparse_attn_hca ★ | att | P0 | true | `v4/decode_sparse_attn_hca.py` | HCA/CSA 通用稀疏 attention（带压缩 KV 池） | `q`, `kv_cache`, `block_table`, `cmp_kv`, `cmp_block_table`, `cmp_k_out`, `cmp_v_out`, `idx_q`(CSA), `idx_score`(CSA), `inner_k`(CSA), `inner_v`(CSA), `attn_sink`, `kv_seq_lens` | `attn_out` |
| `wo_proj` | wo_proj | att | none | false | `v4/decode_attention_*.py` (内联) | 输出投影 O-LoRA | `attn_out`, `wo_a`, `wo_b`, `wo_b_scale` | `wo_out` |
| `hc_post_attn` | hc_post | hc | none | false | `v4/hc_post.py` | attention 后 HC 重混 + 残差 | `wo_out`, `x_hc`(residual), `post_attn`, `comb_attn` | `x_attn` |
| `hc_pre_moe` | hc_pre | hc | none | false | `v4/hc_pre.py` | MoE 前的 HC 解混 | `x_attn`, `hc_ffn_fn`, `hc_ffn_scale`, `hc_ffn_base` | `x_mixed_moe`, `post_ffn`, `comb_ffn` |
| `gate` | gate ★ | moe | P0 | true | `v4/gate.py` | RMSNorm + router + topk + normalize + INT8 quant | `x_mixed_moe`, `norm_w`, `gate_w`, `gate_bias`, `layer_id`, `num_tokens`, `tid2eid`, `input_ids` | `x_norm`, `x_norm_i8`, `x_norm_scale`, `indices`, `weights` |
| `expert_shared` | expert_shared ★ | moe | P0 | true | `v4/expert_shared.py` | 共享专家 SwiGLU（MXFP8） | `x_norm_i8`, `x_norm_scale`, `shared_w1`, `shared_w1_scale`, `shared_w3`, `shared_w3_scale`, `shared_w2`, `shared_w2_scale` | `sh` |
| `moe_dispatch` | moe_dispatch_combine ★（dispatch 阶段） | moe | P0 | true | `v4/moe.py::dispatch` | 跨 rank scatter token 到 dst 的 per-local-expert recv 池 | `indices`, `x_norm_i8`, `x_norm_scale`, `weights`, `pub_counts`, `count_done`, `data_done`, `recv_x`, `recv_scale`, `recv_w`, `recv_r_route` | `recv_x_out`, `recv_scale_out`, `recv_w_out`, `recv_r_route_out`, `recv_count_out` |
| `expert_routed` | expert_routed ★ | moe | P0 | true | `v4/expert_routed.py` | 路由专家 SwiGLU（MXFP4，按 recv_count 截断） | `recv_x_out`, `recv_scale_out`, `recv_w_out`, `recv_count_out`, `routed_w1`, `routed_w1_scale`, `routed_w3`, `routed_w3_scale`, `routed_w2`, `routed_w2_scale` | `recv_y` |
| `moe_combine` | moe_dispatch_combine ★（combine 阶段） | moe | P0 | true | `v4/moe.py::combine` | 跨 rank gather recv_y 到 routed_y_buf + reduce（sh + Σ routed） | `recv_y`, `recv_r_route_out`, `sh`, `pub_counts`, `routed_y_buf`, `combine_done` | `ffn_out` |
| `hc_post_moe` | hc_post | hc | none | false | `v4/hc_post.py` | MoE 后 HC 重混 + 残差 | `ffn_out`, `x_attn`(residual), `post_ffn`, `comb_ffn` | `x_next` |
| `hc_head` | hc_head | io | none | false | `v4/hc_head.py` | 尾部 HC 解混到单流 | `x_hc[L-1]` | `x_head` |
| `rmsnorm` | rmsnorm | norm | none | false | `v4/rmsnorm.py` | RMSNorm（尾部归一化） | `x_head`, `norm_w` | `x_out` |
| `lm_head` | lm_head ★ | io | P0 | true | `v4/lm_head.py` | 最终词表投影 | `x_out`, `lm_head_w` | `logits` |
| `mtp_projection` | mtp_projection | io | none | false | `v4/mtp_projection.py` | MTP 分支投影，不在主链 | `x_out`, `mtp_w` | `mtp_hidden` |

> 注：`moe_dispatch` 与 `moe_combine` 在 tilesim 中合并为单一 DSL kernel `moe_dispatch_combine`，由同一个入口类驱动；在 DAG 中按数据流分成两个节点便于阅读。

---

## 2. Tensor 定义表

符号说明：`T`=token 数（decode 时 = B·S，prefill 时 = prompt len），`B`=batch，`S`=seq，`D`=hidden_size，`H`=num_heads，`HC_MULT`=HC 倍数，`HEAD_DIM`=head dim，`N_LOCAL`=每 rank 本地专家数，`N_RANKS`=EP world，`RECV_MAX`=recv 池行数，`MOE_INTER`=FFN 中间维，`VOCAB`=词表大小，`TOPK`=每 token 路由专家数。

| tensor_name | shape (符号化) | dtype | producer | consumers |
|---|---|---|---|---|
| `input_ids` | [T] | INT64 | (host) | `embed`, `gate` |
| `x_hc[0]` | [T, HC_MULT, D] | BF16 | `embed` | `hc_pre_attn`(L0) |
| `x_hc[L]` | [T, HC_MULT, D] | BF16 | `hc_post_moe`(L-1) | `hc_pre_attn`(L) |
| `hc_attn_fn` | [MIX_HC, HC_DIM] | FP32 | (host weight) | `hc_pre_attn` |
| `hc_attn_scale` | [3] | FP32 | (host weight) | `hc_pre_attn` |
| `hc_attn_base` | [MIX_HC] | FP32 | (host weight) | `hc_pre_attn` |
| `x_mixed` | [T, D] | BF16 | `hc_pre_attn` | `qkv_proj_rope` |
| `post_attn` | [T, HC_MULT] | FP32 | `hc_pre_attn` | `hc_post_attn` |
| `comb_attn` | [T, HC_MULT * HC_MULT] | FP32 | `hc_pre_attn` | `hc_post_attn` |
| `attn_norm_w` | [D] | BF16 | (host weight) | `qkv_proj_rope` |
| `wq_a` | [D, Q_LORA] | BF16 | (host weight) | `qkv_proj_rope` |
| `wq_b` | [Q_LORA, H * HEAD_DIM] | INT8 | (host weight) | `qkv_proj_rope` |
| `wq_b_scale` | [H * HEAD_DIM] | FP32 | (host weight) | `qkv_proj_rope` |
| `wkv` | [D, HEAD_DIM] | BF16 | (host weight) | `qkv_proj_rope` |
| `gamma_cq` | [Q_LORA] | BF16 | (host weight) | `qkv_proj_rope` |
| `gamma_ckv` | [HEAD_DIM] | BF16 | (host weight) | `qkv_proj_rope` |
| `freqs_cos` | [MAX_SEQ_LEN, ROPE_HEAD_DIM] | BF16 | (host) | `qkv_proj_rope` |
| `freqs_sin` | [MAX_SEQ_LEN, ROPE_HEAD_DIM] | BF16 | (host) | `qkv_proj_rope` |
| `position_ids` | [T] | INT32 | (host) | `qkv_proj_rope` |
| `rope_cos_t` | [T, ROPE_HEAD_DIM] | BF16 | `qkv_proj_rope` | `sparse_attn_swa` / `sparse_attn_hca` |
| `rope_sin_t` | [T, ROPE_HEAD_DIM] | BF16 | `qkv_proj_rope` | `sparse_attn_swa` / `sparse_attn_hca` |
| `q` | [T, H, HEAD_DIM] | BF16 | `qkv_proj_rope` | `sparse_attn_swa` / `sparse_attn_hca`, `indexer`(CSA) |
| `kv_cache` | [B * ORI_MAX_BLOCKS, BLOCK_SIZE, 1, HEAD_DIM] | BF16 | `qkv_proj_rope`(inout) | `sparse_attn_swa` / `sparse_attn_hca`, `compressor_ratio4`, `compressor_ratio128` |
| `block_table` | [B, ORI_MAX_BLOCKS] | INT32 | (host) | `sparse_attn_swa` / `sparse_attn_hca` |
| `cmp_kv` | [CSA_CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM] | BF16 | `compressor_ratio4` / `compressor_ratio128` | `sparse_attn_hca` |
| `cmp_block_table` | [B, CSA_CMP_MAX_BLOCKS] | INT32 | (host) | `sparse_attn_hca` |
| `cmp_k_out` | [T, H, HEAD_DIM] | BF16 | `compressor_ratio4` / `compressor_ratio128` | `sparse_attn_hca` |
| `cmp_v_out` | [T, H, HEAD_DIM] | BF16 | `compressor_ratio4` / `compressor_ratio128` | `sparse_attn_hca` |
| `idx_q` | [T, CSA_IDX_N_HEADS, CSA_IDX_HEAD_DIM] | BF16 | `indexer` | `indexer_compressor`, `sparse_attn_hca` |
| `idx_score` | [T, CSA_IDX_N_HEADS, IDX_TOPK] | FP32 | `indexer` | `sparse_attn_hca` |
| `idx_kv_cache` | [CSA_IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, CSA_IDX_HEAD_DIM] | BF16 | `indexer`(inout) | `indexer_compressor` |
| `idx_block_table` | [B, CSA_IDX_CACHE_MAX_BLOCKS] | INT32 | (host) | `indexer_compressor` |
| `inner_k` | [T, CSA_IDX_N_HEADS, CSA_IDX_HEAD_DIM] | BF16 | `indexer_compressor` | `sparse_attn_hca` |
| `inner_v` | [T, CSA_IDX_N_HEADS, CSA_IDX_HEAD_DIM] | BF16 | `indexer_compressor` | `sparse_attn_hca` |
| `attn_sink` | [H] | FP32 | (host) | `sparse_attn_swa` / `sparse_attn_hca` |
| `kv_seq_lens` | [B] | INT32 | (host) | `sparse_attn_hca` |
| `attn_out` | [T, H, HEAD_DIM] | BF16 | `sparse_attn_swa` / `sparse_attn_hca` | `wo_proj` |
| `wo_a` | [O_GROUPS, O_LORA, O_GROUP_IN] | BF16 | (host weight) | `wo_proj` |
| `wo_b` | [D, O_GROUPS * O_LORA] | INT8 | (host weight) | `wo_proj` |
| `wo_b_scale` | [D] | FP32 | (host weight) | `wo_proj` |
| `wo_out` | [T, D] | BF16 | `wo_proj` | `hc_post_attn` |
| `x_attn` | [T, HC_MULT, D] | BF16 | `hc_post_attn` | `hc_pre_moe` |
| `hc_ffn_fn` | [MIX_HC, HC_DIM] | FP32 | (host weight) | `hc_pre_moe` |
| `hc_ffn_scale` | [3] | FP32 | (host weight) | `hc_pre_moe` |
| `hc_ffn_base` | [MIX_HC] | FP32 | (host weight) | `hc_pre_moe` |
| `x_mixed_moe` | [T, D] | BF16 | `hc_pre_moe` | `gate` |
| `post_ffn` | [T, HC_MULT] | FP32 | `hc_pre_moe` | `hc_post_moe` |
| `comb_ffn` | [T, HC_MULT * HC_MULT] | FP32 | `hc_pre_moe` | `hc_post_moe` |
| `norm_w` | [D] | BF16 | (host weight) | `gate`, `rmsnorm` |
| `gate_w` | [N_EXPERTS_GLOBAL, D] | FP32 | (host weight) | `gate` |
| `gate_bias` | [N_EXPERTS_GLOBAL] | FP32 | (host weight) | `gate` |
| `tid2eid` | [VOCAB, TOPK] | INT32 | (host) | `gate` |
| `x_norm` | [T, D] | BF16 | `gate` | (旁路；下游用 i8 版本) |
| `x_norm_i8` | [T, D] | INT8 | `gate` | `expert_shared`, `moe_dispatch` |
| `x_norm_scale` | [T, 1] | FP32 | `gate` | `expert_shared`, `moe_dispatch` |
| `indices` | [T, TOPK] | INT32 | `gate` | `moe_dispatch` |
| `weights` | [T, TOPK] | FP32 | `gate` | `moe_dispatch` |
| `sh` | [T, D] | BF16 | `expert_shared` | `moe_combine` |
| `recv_x_out` | [N_LOCAL, RECV_MAX, D] | INT8 | `moe_dispatch` | `expert_routed` |
| `recv_scale_out` | [N_LOCAL, RECV_MAX] | FP32 | `moe_dispatch` | `expert_routed` |
| `recv_w_out` | [N_LOCAL, RECV_MAX] | FP32 | `moe_dispatch` | `expert_routed` |
| `recv_r_route_out` | [N_LOCAL, RECV_MAX] | INT32 | `moe_dispatch` | `expert_routed`, `moe_combine` |
| `recv_count_out` | [N_LOCAL, 1] | INT32 | `moe_dispatch` | `expert_routed` |
| `recv_y` | [N_LOCAL, RECV_MAX, D] | BF16 | `expert_routed` | `moe_combine` |
| `ffn_out` | [T, D] | BF16 | `moe_combine` | `hc_post_moe` |
| `x_next` | [T, HC_MULT, D] | BF16 | `hc_post_moe` | `hc_pre_attn`(L+1) 或 `hc_head`(尾部) |
| `x_head` | [T, D] | BF16 | `hc_head` | `rmsnorm` |
| `x_out` | [T, D] | BF16 | `rmsnorm` | `lm_head`, `mtp_projection` |
| `logits` | [T, VOCAB] | BF16 | `lm_head` | (output) |
| `mtp_hidden` | [T, D] | BF16 | `mtp_projection` | (MTP 分支下游，不在主链) |

分布式窗口 tensor（HCCL 通道，非主数据流）：

| tensor_name | shape | dtype | producer | consumers |
|---|---|---|---|---|
| `pub_counts` | [N_RANKS * N_RANKS, N_LOCAL] | INT32 | `moe_dispatch` | `moe_combine` |
| `count_done` | [N_RANKS, 1] | INT32 | `moe_dispatch`(notify) | `moe_dispatch`(wait) |
| `data_done` | [N_RANKS, 1] | INT32 | `moe_dispatch`(notify) | `moe_dispatch`(wait) |
| `recv_x` | [N_LOCAL * RECV_MAX, D] | INT8 | `moe_dispatch`(remote_store) | `moe_dispatch`(stage_out) |
| `recv_scale` | [N_LOCAL * RECV_MAX, W_PAD] | FP32 | `moe_dispatch`(remote_store) | `moe_dispatch`(stage_out) |
| `recv_w` | [N_LOCAL * RECV_MAX, W_PAD] | FP32 | `moe_dispatch`(remote_store) | `moe_dispatch`(stage_out) |
| `recv_r_route` | [N_LOCAL * RECV_MAX, IDX_PAD] | INT32 | `moe_dispatch`(remote_store) | `moe_dispatch`(stage_out) |
| `routed_y_buf` | [N_ROUTES, D] | BF16 | `moe_combine`(put) | `moe_combine`(reduce) |
| `combine_done` | [N_RANKS, 1] | INT32 | `moe_combine`(notify) | `moe_combine`(wait) |

---

## 3. 边列表（DAG edges）

格式：`src_node --tensor--> dst_node`。同一节点的多条输入/输出按行展开。

### 3.1 Forward 主干边

```
embed --x_hc[0]--> hc_pre_attn[L0]
hc_post_moe[L-1] --x_hc[L]--> hc_pre_attn[L]
hc_post_moe[L-1] --x_hc[L]--> hc_post_attn[L]   # residual
hc_post_moe[Last-1] --x_hc[L_last]--> hc_head
hc_head --x_head--> rmsnorm
rmsnorm --x_out--> lm_head
rmsnorm --x_out--> mtp_projection   # MTP 旁路
lm_head --logits--> (output)
```

### 3.2 Attention 子图边（共用骨架）

```
hc_pre_attn --x_mixed--> qkv_proj_rope
hc_pre_attn --post_attn--> hc_post_attn
hc_pre_attn --comb_attn--> hc_post_attn
qkv_proj_rope --q--> sparse_attn_{swa|hca}
qkv_proj_rope --kv_cache(inout)--> sparse_attn_{swa|hca}
qkv_proj_rope --rope_cos_t--> sparse_attn_{swa|hca}
qkv_proj_rope --rope_sin_t--> sparse_attn_{swa|hca}
sparse_attn_{swa|hca} --attn_out--> wo_proj
wo_proj --wo_out--> hc_post_attn
hc_post_attn --x_attn--> hc_pre_moe
```

### 3.3 SWA 专属边

```
(none beyond common attention skeleton)
```

### 3.4 HCA 专属边

```
qkv_proj_rope --kv_cache--> compressor_ratio128
compressor_ratio128 --cmp_k_out--> sparse_attn_hca
compressor_ratio128 --cmp_v_out--> sparse_attn_hca
compressor_ratio128 --compress_state(inout)--> compressor_ratio128   # self-loop state
```

### 3.5 CSA 专属边

```
qkv_proj_rope --kv_cache--> compressor_ratio4
compressor_ratio4 --cmp_k_out--> sparse_attn_hca
compressor_ratio4 --cmp_v_out--> sparse_attn_hca
qkv_proj_rope --q--> indexer
indexer --idx_q--> indexer_compressor
indexer --idx_q--> sparse_attn_hca
indexer --idx_score--> sparse_attn_hca
indexer --idx_kv_cache(inout)--> indexer_compressor
indexer_compressor --inner_k--> sparse_attn_hca
indexer_compressor --inner_v--> sparse_attn_hca
indexer_compressor --inner_compress_state(inout)--> indexer_compressor
```

### 3.6 MoE 子图边

```
hc_pre_moe --x_mixed_moe--> gate
hc_pre_moe --post_ffn--> hc_post_moe
hc_pre_moe --comb_ffn--> hc_post_moe
gate --x_norm_i8--> expert_shared
gate --x_norm_scale--> expert_shared
gate --x_norm_i8--> moe_dispatch
gate --x_norm_scale--> moe_dispatch
gate --indices--> moe_dispatch
gate --weights--> moe_dispatch
expert_shared --sh--> moe_combine
moe_dispatch --recv_x_out--> expert_routed
moe_dispatch --recv_scale_out--> expert_routed
moe_dispatch --recv_w_out--> expert_routed
moe_dispatch --recv_count_out--> expert_routed
moe_dispatch --recv_r_route_out--> moe_combine
expert_routed --recv_y--> moe_combine
moe_combine --ffn_out--> hc_post_moe
hc_post_moe --x_next--> hc_pre_attn[L+1]   # 或 hc_head（尾层）
```

### 3.7 边数汇总

| 子图 | 边数 |
|---|---|
| Forward 主干 | 7 |
| Attention 共用骨架 | 10 |
| SWA 专属 | 0 |
| HCA 专属 | 5 |
| CSA 专属 | 10 |
| MoE 子图 | 17 |
| **单层总边数（SWA）** | 27 |
| **单层总边数（HCA）** | 32 |
| **单层总边数（CSA）** | 37 |
| **全模型边数（43 层，含尾部 7 条）** | ≈ 1407（按 2 SWA + 20 CSA + 21 HCA 估算） |

---

## 4. Forward 主干 DAG

```
input_ids [T, INT64]
     │
     ▼
  embed                       (不在 v4 目录，仅占位)
     │
     ▼
x_hc[0] [T, HC_MULT, D, BF16]
     │
     ▼
┌────────────────────────────────────────────┐
│  for layer_id in 0..42:                    │
│      [Attention block]  (SWA / CSA / HCA)  │
│      [MoE block]                           │
│      x_hc[L] → x_next (= x_hc[L+1])        │
└────────────────────────────────────────────┘
     │
     ▼
x_next_hc[42] [T, HC_MULT, D, BF16]
     │
     ▼
  hc_head                     (尾部 HC 解混)
     │
     ▼
  x_head [T, D, BF16]
     │
     ▼
  rmsnorm                     (最终归一化)
     │
     ▼
  x_out [T, D, BF16]
     │
     ├────────────────► mtp_projection (MTP 旁路, 不在主链)
     │
     ▼
  lm_head ★ P0                (已建模)
     │
     ▼
  logits [T, VOCAB, BF16]
```

执行顺序约束：
- `embed` → `layer[0]` → `layer[1]` → … → `layer[42]` → `hc_head` → `rmsnorm` → `lm_head`
- 每个 layer 内：`attention_block` → `moe_block`（`x_attn` 是它们之间的衔接 tensor）
- MoE 内部：`hc_pre_moe` → `gate` →（`expert_shared` ∥ `moe_dispatch`）→ `expert_routed` → `moe_combine` → `hc_post_moe`

---

## 5. Layer 内部 DAG

按 `MODEL_CONFIG.compress_ratios[layer_id]` 选择三种路径之一：

- `ratio == 0` → SWA
- `ratio == 4` → CSA（= HCA + indexer 链）
- `ratio == 128` → HCA

### 5.1 SWA layer（layer 0, 1）

```
x_hc [T, HC_MULT, D]
  │
  ▼
hc_pre_attn            ──► x_mixed, post_attn, comb_attn
  │
  ▼
qkv_proj_rope ★ P0     ──► q, kv_cache(inout), rope_cos_t, rope_sin_t
  │
  ▼
sparse_attn_swa ★ P0   ◄── q, kv_cache, block_table, attn_sink
  │                    ──► attn_out
  ▼
wo_proj                ◄── attn_out, wo_a, wo_b, wo_b_scale
  │                    ──► wo_out
  ▼
hc_post_attn           ◄── wo_out, x_hc(residual), post_attn, comb_attn
  │                    ──► x_attn
  ▼
[MoE block]   (见 §6)
```

### 5.2 CSA layer（layer 2, 4, …, 40, 42）

CSA = HCA + indexer 链；`sparse_attn_hca` 同时消费 compressor 输出与 indexer 输出。

```
x_hc [T, HC_MULT, D]
  │
  ▼
hc_pre_attn            ──► x_mixed, post_attn, comb_attn
  │
  ▼
qkv_proj_rope ★ P0     ──► q, kv_cache(inout), rope_cos_t, rope_sin_t
  │
  ├──────────────────► compressor_ratio4  ──► cmp_k_out, cmp_v_out
  │                                         (compress_state inout)
  ▼
indexer                ◄── q, idx_wq_b, idx_wq_b_scale, weights_proj, hadamard_idx
  │                    ──► idx_q, idx_score, idx_kv_cache(inout)
  ▼
indexer_compressor     ◄── idx_q, inner_wkv, inner_wgate, inner_ape, inner_norm_w
  │                    ──► inner_k, inner_v, inner_compress_state(inout)
  ▼
sparse_attn_hca ★ P0   ◄── q, kv_cache, block_table,
  │                            cmp_kv, cmp_block_table,
  │                            cmp_k_out, cmp_v_out,
  │                            idx_q, idx_score,
  │                            inner_k, inner_v,
  │                            attn_sink, kv_seq_lens
  │                    ──► attn_out
  ▼
wo_proj                ──► wo_out
  │
  ▼
hc_post_attn           ──► x_attn
  │
  ▼
[MoE block]   (见 §6)
```

### 5.3 HCA layer（layer 3, 5, …, 41）

HCA = 高压缩 attention（ratio=128），无 indexer 链。

```
x_hc [T, HC_MULT, D]
  │
  ▼
hc_pre_attn            ──► x_mixed, post_attn, comb_attn
  │
  ▼
qkv_proj_rope ★ P0     ──► q, kv_cache(inout), rope_cos_t, rope_sin_t
  │
  ├──────────────────► compressor_ratio128 ──► cmp_k_out, cmp_v_out
  │                                         (compress_state inout)
  ▼
sparse_attn_hca ★ P0   ◄── q, kv_cache, block_table,
  │                            cmp_kv, cmp_block_table,
  │                            cmp_k_out, cmp_v_out,
  │                            attn_sink, kv_seq_lens
  │                    ──► attn_out
  ▼
wo_proj                ──► wo_out
  │
  ▼
hc_post_attn           ──► x_attn
  │
  ▼
[MoE block]   (见 §6)
```

---

## 6. MoE block DAG（所有 layer 共用）

```
x_attn [T, HC_MULT, D, BF16]
  │
  ▼
hc_pre_moe                         ──► x_mixed_moe [T,D,BF16]
                                   ──► post_ffn [T,HC_MULT,FP32]
                                   ──► comb_ffn [T,HC_MULT*HC_MULT,FP32]
  │
  ▼
gate ★ P0                          ──► x_norm      [T,D,BF16]
                                   ──► x_norm_i8   [T,D,INT8]
                                   ──► x_norm_scale[T,1,FP32]
                                   ──► indices     [T,TOPK,INT32]
                                   ──► weights     [T,TOPK,FP32]
  │
  ├──────────────────────────┬──────────────────────────────────┐
  ▼                          ▼                                  ▼
expert_shared ★ P0       moe_dispatch ★ P0              (indices/weights
  ◄── x_norm_i8,            ◄── indices, x_norm_i8,        仅参与路由计算,
      x_norm_scale,              x_norm_scale, weights         不产生新主链 tensor)
      shared_w{1,2,3}+scale      pub_counts, count_done,
  │                              data_done, recv_x,
  │                              recv_scale, recv_w,
  │                              recv_r_route
  │                          ──► recv_x_out      [N_LOCAL,RECV_MAX,D,INT8]
  │                          ──► recv_scale_out  [N_LOCAL,RECV_MAX,FP32]
  │                          ──► recv_w_out      [N_LOCAL,RECV_MAX,FP32]
  │                          ──► recv_r_route_out[N_LOCAL,RECV_MAX,INT32]
  │                          ──► recv_count_out  [N_LOCAL,1,INT32]
  │                                  │
  ▼                                  ▼
  sh [T,D,BF16]               expert_routed ★ P0
                              ◄── recv_x_out, recv_scale_out,
                                  recv_w_out, recv_count_out,
                                  routed_w{1,2,3}+scale
                              ──► recv_y [N_LOCAL,RECV_MAX,D,BF16]
                                      │
  │                                   ▼
  └─────────────────────────► moe_combine ★ P0
                              ◄── recv_y, recv_r_route_out, sh,
                                  pub_counts, routed_y_buf, combine_done
                              ──► ffn_out [T,D,BF16]
                                      │
                                      ▼
                              hc_post_moe
                              ◄── ffn_out, x_attn(residual),
                                  post_ffn, comb_ffn
                              ──► x_next / x_hc[L+1] [T,HC_MULT,D,BF16]
```

分布式屏障说明（来自 `moe.py`）：
- `count_done` / `data_done` / `combine_done` 是按 `moe_epoch` 单调递增的 per-source 计数器，用于隔离同一窗口在多次串行 MoE 调用之间的复用。
- `pub_counts` 存的是当前 MoE 的精确路由计数（非计数器），全量覆盖发布（包括 0）。

---

## 7. 尾部 DAG

```
x_next_hc[42] [T, HC_MULT, D, BF16]
  │
  ▼
hc_head                          (尾部 HC 解混到单流)
  │
  ▼
x_head [T, D, BF16]
  │
  ▼
rmsnorm                          (最终 RMSNorm)
  │
  ▼
x_out / hidden_norm [T, D, BF16]
  │
  ├────────────────────► mtp_projection (MTP 旁路)
  │
  ▼
lm_head ★ P0                    (已建模)
  │
  ▼
logits [T, VOCAB, BF16]
```

---

## 8. 已建模算子清单

8 个 ★ P0 算子在 tilesim 中已有 DSL kernel、入口类、smoke test、migration test。

约定路径前缀：
- DSL kernel: `/Users/wangxingkai/PycharmProjects/tilesim/ops/eng/_deepseek_v4_hot_ops/{op_name}.py`
- 入口类: `/Users/wangxingkai/PycharmProjects/tilesim/ops/eng/{op_name}/operator.py`
- Smoke test: `/Users/wangxingkai/PycharmProjects/tilesim/tests/ut/ops/eng/test_dsl_{op_name}_smoke.py`
- Migration test: `/Users/wangxingkai/PycharmProjects/tilesim/tests/ut/ops/eng/test_dsl_{op_name}_migration.py`

| op_name | priority | family | pypto_path | tilesim_dsl_path | entry_class | smoke_test | migration_test | latency (ms) |
|---|---|---|---|---|---|---|---|---|
| qkv_proj_rope | P0 | att | `pypto-lib/models/deepseek/v4/qkv_proj_rope.py` | `dsl_kernels/deepseek_v4_hot_ops/qkv_proj_rope.py` | `EngQkvProjRope` | `test_dsl_qkv_proj_rope_smoke.py` | `test_dsl_qkv_proj_rope_migration.py` | 0.7481 |
| sparse_attn_swa | P0 | att | `pypto-lib/models/deepseek/v4/decode_sparse_attn_swa.py` | `dsl_kernels/deepseek_v4_hot_ops/sparse_attn_swa.py` | `EngSparseAttnSwa` | `test_dsl_sparse_attn_swa_smoke.py` | `test_dsl_sparse_attn_swa_migration.py` | 1.5032 |
| sparse_attn_hca | P0 | att | `pypto-lib/models/deepseek/v4/decode_sparse_attn_hca.py` | `dsl_kernels/deepseek_v4_hot_ops/sparse_attn_hca.py` | `EngSparseAttnHca` | `test_dsl_sparse_attn_hca_smoke.py` | `test_dsl_sparse_attn_hca_migration.py` | 1.4813 |
| gate | P0 | moe | `pypto-lib/models/deepseek/v4/gate.py` | `dsl_kernels/deepseek_v4_hot_ops/gate.py` | `EngGate` | `test_dsl_gate_smoke.py` | `test_dsl_gate_migration.py` | 1.3528 |
| expert_shared | P0 | moe | `pypto-lib/models/deepseek/v4/expert_shared.py` | `dsl_kernels/deepseek_v4_hot_ops/expert_shared.py` | `EngExpertShared` | `test_dsl_expert_shared_smoke.py` | `test_dsl_expert_shared_migration.py` | 0.9047 |
| expert_routed | P0 | moe | `pypto-lib/models/deepseek/v4/expert_routed.py` | `dsl_kernels/deepseek_v4_hot_ops/expert_routed.py` | `EngExpertRouted` | `test_dsl_expert_routed_smoke.py` | `test_dsl_expert_routed_migration.py` | 0.9166 |
| moe_dispatch_combine | P0 | moe | `pypto-lib/models/deepseek/v4/moe.py::dispatch` + `combine` | `dsl_kernels/deepseek_v4_hot_ops/moe_dispatch_combine.py` | `EngMoeDispatchCombine` | `test_dsl_moe_dispatch_combine_smoke.py` | `test_dsl_moe_dispatch_combine_migration.py` | 1.1781 |
| lm_head | P0 | io | `pypto-lib/models/deepseek/v4/lm_head.py` | `dsl_kernels/deepseek_v4_hot_ops/lm_head.py` | `EngLmHead` | `test_dsl_lm_head_smoke.py` | `test_dsl_lm_head_migration.py` | 0.8857 |

未建模算子（11 个）：`embed`, `hc_pre`(attn/moe 共用), `compressor_ratio4`, `compressor_ratio128`, `indexer`, `indexer_compressor`, `wo_proj`, `hc_post`(attn/moe 共用), `hc_head`, `rmsnorm`, `mtp_projection`。

> 注：`hc_pre` / `hc_post` 在 attention 与 MoE 中各调用一次，按算子实例计为同一算子节点的两次实例化；`moe_dispatch` 与 `moe_combine` 在 tilesim 中合并为单一 DSL kernel `moe_dispatch_combine`，但在 DAG 中按数据流分成两个节点。

---

## 9. Decode vs Prefill 差异

DeepSeek-V4 在 `v4/` 目录下为 decode 与 prefill 分别提供算子实现（前缀 `decode_` / `prefill_`）。下表对比两条路径的关键差异点。

| 维度 | Decode 路径 | Prefill 路径 |
|---|---|---|
| T 大小 | `T = B * S`（小，典型 B·S ≤ 8·1） | `T = prompt_len`（大，可达数千） |
| 主入口 | `decode_layer.py::decode_layer` | `prefill_layer.py::prefill_layer` |
| Attention kernel | `decode_sparse_attn_swa.py` / `decode_sparse_attn_hca.py` | `prefill_sparse_attn.py` + `prefill_attention_{swa,csa,hca}.py` |
| hc_pre 实现 | `hc_pre.py`（FP32 后处理系数） | 同源 `hc_pre.py`，但 T 维度大；tiling 不同 |
| KV cache 形状 | `[B * ORI_MAX_BLOCKS, BLOCK_SIZE, 1, HEAD_DIM]`（每 token 1 行） | `[B, MAX_SEQ_LEN, H, HEAD_DIM]`（连续 prompt） |
| block_table 维度 | `[B, ORI_MAX_BLOCKS]`（按块索引，ORI_MAX_BLOCKS 小） | `[B, MAX_BLOCKS]`（块数随 prompt 长度增长） |
| CSA 状态存储 | `csa_compress_state`, `csa_inner_compress_state`, `idx_kv_cache`（按 slot_mapping 写入持久化） | 同结构，但状态在 prefill 末尾一次性写入 |
| 稀疏索引 | topk 在 decode 时基于 `idx_score` 选历史块 | topk 在 prefill 时基于 prompt 内 token 选块 |
| MoE tokens | `MOE_TOKENS` 固定（受 `RECV_MAX` 约束），`num_tokens` 可截断 | `num_tokens = T`（prefill 全量），可能跨多 MoE epoch |
| RECV_MAX | `N_LOCAL * RECV_MAX` 池容量按 decode 最坏情况预算 | 同池结构；prefill 需要分批迭代以避开 RECV_MAX 上限 |
| RoPE | 每 token 单独查 `freqs_cos/sin[pos]`（per-token gather） | 整段 prompt 批量查表 |
| 分布式窗口复用 | 多层 decode 串行复用同一 HCCL 窗口，靠 `moe_epoch` 隔离 | 通常单层调用，`moe_epoch=1` |
| MTP 分支 | Decode 阶段推测解码时启用 | Prefill 阶段不启用 |

---

## 10. 层调度表

DeepSeek-V4 共 43 层（layer_id 0..42），按 `compress_ratios[layer_id]` 调度 attention 类型。

| layer_id | attention_kind | compress_ratio | 调用算子链 | 备注 |
|---|---|---|---|---|
| 0, 1 | SWA | 0 | `qkv_proj_rope` → `sparse_attn_swa` → `wo_proj` | 滑动窗口，无 compressor / indexer |
| 2, 4, 6, …, 40, 42 | CSA | 4 | `qkv_proj_rope` → `compressor_ratio4` → `indexer` → `indexer_compressor` → `sparse_attn_hca` → `wo_proj` | CSA = HCA + indexer 链；共 21 层（偶数层 2..42） |
| 3, 5, 7, …, 41 | HCA | 128 | `qkv_proj_rope` → `compressor_ratio128` → `sparse_attn_hca` → `wo_proj` | 高压缩 attention；共 20 层（奇数层 3..41） |

调度判据（来自 `decode_layer.py::_attention_kind_for_layer`）：
```python
ratio = MODEL_CONFIG.compress_ratios[layer_id]
if ratio == 0:   attention_kind = "swa"
elif ratio == 128: attention_kind = "hca"
elif ratio == 4:   attention_kind = "csa"
```

所有层共用同一个 MoE block 结构（§6），仅权重张量（`routed_w{1,2,3}`, `shared_w{1,2,3}`, `gate_w`, `gate_bias`）按 `layer_id` 切换。

层间衔接：
- `layer[L].hc_post_moe.x_next` → `layer[L+1].hc_pre_attn.x_hc`
- `layer[42].hc_post_moe.x_next` → `hc_head.x_hc[42]`（进入尾部 DAG）

---

## 附：路径速查

| 资源 | 路径 |
|---|---|
| pypto 源码根 | `/Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4/` |
| tilesim DSL kernel 目录 | `/Users/wangxingkai/PycharmProjects/tilesim/ops/eng/_deepseek_v4_hot_ops/` |
| tilesim 入口类目录 | `/Users/wangxingkai/PycharmProjects/tilesim/ops/eng/{op_name}/a2a3/` |
| Smoke / Migration test 目录 | `/Users/wangxingkai/PycharmProjects/tilesim/tests/ut/ops/eng/` |
| 本文档 | `/Users/wangxingkai/PycharmProjects/tilesim/ops/eng/_deepseek_v4_hot_ops/DAG_AGENT.md` |
