# DeepSeek-V4 重点算子 TileSim 建模总结

本目录为 DeepSeek-V4 模型性能建模用的重点算子集合，对应 pypto-lib `models/deepseek/v4` 实现。仅覆盖端到端耗时占比高的 P0/P1 算子，用于性能瓶颈定位、tile 调参、ROI 估算，不追求逐指令对齐。

## 目录结构

```
deepseek_v4_hot_ops/
├── README.md                    # 建模策略文档（116 行）
├── MODELING_SUMMARY.md          # 本文档
├── __init__.py
├── qkv_proj_rope.py             # P0  322 行
├── sparse_attn_swa.py           # P0  434 行
├── sparse_attn_hca.py           # P0  488 行
├── expert_routed.py             # P0  333 行
├── expert_shared.py             # P0  350 行
├── gate.py                      # P1  266 行
├── moe_dispatch_combine.py      # P1  151 行
└── lm_head.py                   # P1  188 行
                                 # 共 2532 行 DSL，8 个算子
```

## 算子清单

| 优先级 | 算子 | 行数 | task 数 | 核心流程 |
|---|---|---|---|---|
| P0 | qkv_proj_rope.py | 322 | 8 | Q LoRA split-K + RMSNorm + INT8 量化 + qproj INT8 GEMM + dequant；KV split-K + RMSNorm + RoPE |
| P0 | sparse_attn_swa.py | 434 | 7 | qk_pv → softmax_blk → pv_blk → merge_norm_rope → proj_a → quant → proj_b_mm → proj_b_act |
| P0 | sparse_attn_hca.py | 488 | 8 | 在 SWA 基础上增加 `gather_kv` task，merge 循环用 `T.serial(SPARSE_BLOCKS-1)` |
| P0 | expert_routed.py | 333 | 7 | x_quant → gate_proj_mm → up_proj_mm → gate_up_act (SwiGLU) → h_quant → w2_proj_mm → w2_dequant |
| P0 | expert_shared.py | 350 | 7 | 同上，去掉 E 维，更细 tiling |
| P1 | gate.py | 266 | 5 | rms_norm → quant → matmul → score (sqrtsoftplus) → topk |
| P1 | moe_dispatch_combine.py | 151 | 4 | dispatch_scatter → a2a_send → a2a_recv → combine_gather_reduce |
| P1 | lm_head.py | 188 | 3 | quant → matmul (TP sharded) → dequant |

## 源码参考映射

每个算子建模时参考的 PyPTO 源码文件：

| 算子 | PyPTO 源码 | 备注 |
|---|---|---|
| qkv_proj_rope | `pypto-lib/models/deepseek/v4/qkv_proj_rope.py` | MLA Q/KV LoRA + RoPE |
| sparse_attn_swa | `pypto-lib/models/deepseek/v4/decode_sparse_attn_swa.py` + `prefill_sparse_attn.py` | decode + prefill 同结构 |
| sparse_attn_hca | `pypto-lib/models/deepseek/v4/decode_sparse_attn_hca.py` | HCA 压缩路径 |
| expert_routed | `pypto-lib/models/deepseek/v4/expert_routed.py` | 路由专家 FFN |
| expert_shared | `pypto-lib/models/deepseek/v4/expert_shared.py` | 共享专家 FFN |
| gate | `pypto-lib/models/deepseek/v4/gate.py` | MoE 门控 |
| moe_dispatch_combine | `pypto-lib/models/deepseek/v4/moe.py` | EP dispatch/combine |
| lm_head | `pypto-lib/models/deepseek/v4/lm_head.py` | TP 分片词表投影 |
| 配置参考 | `pypto-lib/models/deepseek/v4/config.py` | FLASH/PRO 预设数值 |

完整路径前缀：`/Users/wangxingkai/PycharmProjects/`

TileSim DSL 模板参考：

| 模板文件 | 用途 |
|---|---|
| `tilesim/ops/eng/matmul_l0/a2a3/dsl.py` | matmul K-tile 累加模板 |
| `tilesim/ops/eng/<op>/a2a3/dsl.py` | RMSNorm / dynamic_quant / moe_gating_topk 模板 |
| `tilesim/ops/eng/flash_attention/a2a3/` | 已删除，原 online softmax 模型待重构后恢复 |
| `tilesim/ops/eng/hc_pre_linear/a2a3/dsl.py` | DeepSeek-V4 已有单 kernel 对齐模型 |

建模 skill 文档：

- [工程算子建模指南](../../../docs/guides/operator_modeling_guide.md)
- [TileLang 源码建模步骤](../../../docs/skills/tilelang_accuracy_validation/references/tilelang_modeling.md)

## 各算子功能说明

### qkv_proj_rope（P0）
MLA Q/KV LoRA 投影 + YaRN RoPE：
- **Q 路径**：x[D] → wq_a[D,Q_LORA] → qr → RMSNorm + per-token INT8 量化 → qr_i8 → wq_b[Q_LORA, H*HEAD_DIM] → q → dequant
- **KV 路径**：x[D] → wkv[D, HEAD_DIM] → kv → RMSNorm + interleaved A3 RoPE → kv_rotated

### sparse_attn_swa（P0）
SWA 窗口注意力 + grouped output projection（W8A8C16）：
- Q[T,H,HEAD_DIM] + KV[2,ATTN_K_TILE,HEAD_DIM]（2 个 block：ring page + mtp overlay）
- per (t, head_tile, block) online softmax：qk → scale → bias → softmax → pv
- merge_norm：2-block online merge + sink_norm + inverse RoPE → o_packed
- grouped o_proj：proj_a → per-group INT8 quant → proj_b_mm → proj_b_act

### sparse_attn_hca（P0）
HCA 压缩状态 flash attention + grouped o_proj。与 SWA 的差异：
- SPARSE_BLOCKS 符号化（FLASH: ceil(200/128)=2；PRO 可能更多）
- 新增 `gather_kv` task：按 cmp_sparse_indices 从 ori_kv / mtp_kv_overlay / cmp_kv 收集 block 1+ 的 KV
- merge_norm 循环改为 `for sb in T.serial(SPARSE_BLOCKS - 1)`

### expert_routed（P0）
MoE 路由专家 SwiGLU FFN（W8A8 量化 + A8 requant），单专家本地视角：
- x → INT8 量化 → x_i8
- gate: x_i8 @ w1_i8^T → dequant → BF16
- up: x_i8 @ w3_i8^T → dequant → BF16
- SwiGLU: silu(gate) * up（含 SWIGLU_LIMIT clamp）→ h_fp32
- h → INT8 量化 (A8 requant) → h_i8
- down: h_i8 @ w2_i8^T → dequant → out BF16

### expert_shared（P0）
MoE 共享专家 SwiGLU FFN，所有 token 都走共享专家。结构与 expert_routed 相同，去掉 E 维，更细 tiling。

### gate（P1）
MoE 门控：RMSNorm + per-token INT8 量化 + gate matmul + sqrtsoftplus + topk：
- RMSNorm：x → mean(x²) → 1/sqrt → x*rstd*gamma → x_norm
- INT8 量化 → x_norm_i8
- gate matmul：w_gate @ x_norm_i8^T → dequant → gate_fp32
- sqrtsoftplus：score = sqrt(softplus(gate_fp32))
- topk：选 top-K 专家，归一化权重

### moe_dispatch_combine（P1）
MoE EP 通信 dispatch + combine：
- **dispatch**：按 expert_ids scatter token → HCCL all-to-all 发送
- **combine**：HCCL all-to-all 回送 expert FFN 输出 → 按 (token, topk) 加权求和
- HCCL all-to-all 不建模通信延迟，只表达数据搬运量

### lm_head（P1）
LM head TP 分片投影：per-token INT8 量化 + TP sharded matmul + dequant：
- VOCAB_TP = VOCAB / LM_HEAD_TP_SIZE = 129280 / 8 = 16160
- TP all-reduce 在算子入口类中处理，DSL 只表达本地分片

## 统一建模策略

### PyPTO API 近似表

| PyPTO 写法 | TileSim 表达 | 备注 |
|---|---|---|
| `pl.matmul(a, b)` | `T.compute.gemm(a_l0a, b_l0b, l0c)` | 高阶 cube，按一次 MMAD 计 |
| `pl.matmul_acc(acc, a, b)` | `T.compute.gemm(..., init=(kb==0))` | 后续 K-tile 累加 |
| `pl.assemble(atomic=Add)` | 多个 split-K 写到不同 GM slot | 暂不建模 atomic，记 TODO |
| `pl.pipeline(stage=N)` | 不显式建模双缓冲 | 影响 overlap，后端 Eval 处理 |
| `pl.spmd(N)` | `T.task(grid=(N,))` | 展开 task grid |
| `pl.slice(x, [M,N], [m,n], valid_shape=[...])` | `T.copy` + `valid_shape` 参数 | 必须 explicit，否则 costmodel 多算搬运 |

### 工程可达模型表达

- 用 `T.task(..., core_type="AIC"|"AIV"|"MIX")` 表达调度域
- 用 `T.alloc.l1/l0a/l0b/l0c/ub` 表达局部存储
- 用 `T.copy` 表达 GM↔L1/UB、L1→L0A/L0B、L0C→GM 等搬运
- 用 `T.compute.gemm/mmad/exp/...` 表达计算 TileOp
- 跨 task 同步用 `T.QueuePipe` / `T.BroadcastPipe`，不要用裸 GM 地址别名

### Decode / Prefill 双路径

PyPTO 用 `pl.dynamic("T_DYN")` 同时支持 decode（T=B*S=8）和 prefill（T=128）。本目录算子用同一个 DSL 函数 + 符号 `T_TOKENS` 切换，不显式复制两套函数。

## 已知近似与 TODO

| 项 | 处理 | 影响 |
|---|---|---|
| `atomic=Add` split-K | 写到不同 GM slot，不建模 RMW | MMAD 数量正确，atomic 串行开销丢失 |
| `pl.pipeline(stage=2)` 双缓冲 | 不显式表达 | overlap 差异在 Eval 后端补 |
| RoPE 旋转 | 一次 vec cast + mul + add | 不拆 interleaved A3 细节 |
| Hadamard 旋转（indexer） | 未建模 | indexer 已不在 P0/P1 |
| bitonic topk sort | 未建模 | gate 中以单次 vec reduce 近似 |
| HCCL all-to-all | 用 GM copy 近似 | 真实通信带宽需后端 channel costmodel |
| sparse_attn CSA indexer 路径 | 未建模 | 用 SWA + HCA 两路径加权近似 |
| expert_routed 多专家并行 | E=1 本地视角 | 算子入口类负责注入 E 个并行 kernel |

## 未建模算子（占比 <2%）

- `rmsnorm.py`（attention 前归一化，可复用 `dsl_kernels/vec_ops.py::rms_norm_l0`）
- `hc_pre.py` / `hc_post.py` / `hc_head.py`（HC 残差混合；Cube 部分参考 `deepseek_v4/hc_pre_linear.py`，Sinkhorn 部分见 `ops/theo/common/hc_pre_sinkhorn.py`）
- `compressor_ratio4` / `compressor_ratio128`
- `indexer` / `indexer_compressor`
- `mtp_projection`
- `sparse_attn`（CSA 完整稀疏路径，topk 选取 + 跨段 KV 拼接，结构最复杂；可先用 SWA + HCA 两路径加权近似）

## 验证流程

1. **smoke**：每个 kernel 能 lowering 到 TS-MIR，Eval 返回 `latency > 0`
2. **指令数量**：MMAD / FIXPIPE / MTE 数量与 PyPTO generated C++ 对齐
3. **数据量**：GM→L1/UB 字节数 = `valid_shape` 之积 × dtype 字节数
4. **组件时间**：AIC CUBE / AIV VEC / MTE busy time 与 CAModel 对齐

当前进度：8 个 DSL kernel 均可 import，并已补充 lowering + Eval smoke，至少覆盖 `latency > 0`。`gate` 和 `lm_head` 已提供算子入口类并通过注册发现；完整 CAModel 对齐仍作为后续 TODO。

## 检视建议重点

1. **近似策略一致性**：检查各算子是否严格遵循 PyPTO API 近似表（特别是 `valid_shape` 标注、`init=(kb==0)` 累加模式）
2. **task 切分合理性**：AIC（cube）/AIV（vec）划分是否符合 PyPTO 源码调度意图
3. 每个 CV 组使用独立的四槽 workspace。生产者按原槽号表达式发布 `push(token=..., slot=...)`，读者按 token 取同一槽里的有效切片。多组运行这些 DSL 时，可向 `tilesim.simulate_operator` 传入 `core_mapping=AxisMapping(cv_group_dim="tc")`（`AxisMapping` 位于 `core.backend.planning`），使同一 `tc` 的生产和消费落在同一组。
4. **符号默认值**：`T.define_symbol(N)` 声明的符号需调用方注入，检查是否覆盖所有可调参数
5. **HCA 与 SWA 的差异**：HCA 的 `gather_kv` task 和 `SPARSE_BLOCKS` 符号化是否正确表达
6. **expert_routed/shared 的 7 stage**：SwiGLU（silu(gate)*up）+ A8 requant 流程是否完整
7. **gate 的 sqrtsoftplus**：公式 `sqrt(softplus(x))` 是否与 config.py `scoring_func="sqrtsoftplus"` 对齐
