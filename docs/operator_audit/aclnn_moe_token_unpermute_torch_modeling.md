# aclnnMoeTokenUnpermute Torch Modeling Audit

## 通路结论
- 通路分类：修改前为 `unsupported`；修改后为 `op_mapper reachable`，通过 `moe_token_unpermute` composite expansion 可达。
- pytorch_examples 是否可达：未发现专门示例；`/Users/zzh/Documents/tilesim/examples/api/operator_api/pytorch_examples` 没有 `MoeTokenUnpermute` 或 `moe_token_unpermute` 示例。
- golden_adapter 是否可达：ATK_CIDA 有 exact ACLNN 用例和 CPU reference，但 tilesim 当前没有 golden_adapter route。本轮不修改 golden_adapter。
- op_mapper/expansion 是否可达：修改后可达。新增 `moe_token_unpermute` expansion，并将 `MoeTokenUnpermute`、`aclnnMoeTokenUnpermute`、`moetokenunpermute` 等名称归一到该 route。
- 是否仅存在后端 OpType：否。修改前 tilesim 未发现该算子的后端 theoretical model 或 torch frontend route。
- 别名/命名判断：`aclnnMoeTokenUnpermute` 是 CANN MoE 自定义 ACLNN 算子；不是普通 PyTorch `aten.permute`/`aten.index_select`，需要显式 fused route。

## Golden/示例入口

ATK_CIDA exact 入口：

- `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/moe/aclnnMoeTokenUnpermute/execute_aclnnMoeTokenUnpermute.py`
- `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/moe/aclnnMoeTokenUnpermute/execute_aclnnMoeTokenUnpermute_probsnone.py`
- `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/moe/aclnnMoeTokenUnpermute/model_aclnnMoeTokenUnpermute.json`
- `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/moe/aclnnMoeTokenUnpermute/model_aclnnMoeTokenUnpermuteProbsNone.json`

ATK CPU reference 的核心逻辑：

```text
unpermuted_tokens = zeros([num_unpermuted_tokens, hidden])
unpermuted_tokens.index_copy_(0, sorted_indices, permuted_tokens)
unpermuted_tokens = unpermuted_tokens.reshape(-1, topk, hidden)
if probs is not None:
    unpermuted_tokens = unpermuted_tokens * probs.unsqueeze(-1)
out = unpermuted_tokens.sum(dim=1)
```

本地 CANN 示例和文档：

- `/Users/zzh/Documents/ops-transformer/moe/moe_token_unpermute/docs/aclnnMoeTokenUnpermute.md`
- `/Users/zzh/Documents/ops-transformer/moe/moe_token_unpermute/examples/test_aclnn_moe_token_unpermute.cpp`

## tilesim 当前建模数学语义

修改前：

```text
aclnnMoeTokenUnpermute / MoeTokenUnpermute / moe_token_unpermute -> unsupported
```

修改后：

```text
MoeTokenUnpermute/aclnnMoeTokenUnpermute -> moe_token_unpermute
moe_token_unpermute(probs=None) -> GATHER -> VIEW -> REDUCE_SUM
moe_token_unpermute(probs)      -> GATHER -> VIEW -> BROADCAST -> MUL -> REDUCE_SUM
support_level = approx
```

无 `probs` 时：

```text
gathered = GATHER(permutedTokens, sortedIndices, axis=0)
viewed = VIEW(gathered, shape=[tokens_num, 1, hidden_size])
out = REDUCE_SUM(viewed, reduce_axis=1)
```

有 `probs` 时：

```text
gathered = GATHER(permutedTokens, sortedIndices, axis=0)
viewed = VIEW(gathered, shape=[tokens_num, topK_num, hidden_size])
probs_bc = BROADCAST(probs, shape=[tokens_num, topK_num, hidden_size])
weighted = MUL(viewed, probs_bc)
out = REDUCE_SUM(weighted, reduce_axis=1)
```

shape 规则：

- `permutedTokens`: `[tokens_num * topK_num, hidden_size]`
- `sortedIndices`: `[tokens_num * topK_num]`
- `probsOptional`: `[tokens_num, topK_num]`；为空时 `topK_num=1`
- `out`: `[tokens_num, hidden_size]`

## CANN 源码核心数学语义

本地源码路径：

- `/Users/zzh/Documents/ops-transformer/moe/moe_token_unpermute/docs/aclnnMoeTokenUnpermute.md`
- `/Users/zzh/Documents/ops-transformer/moe/moe_token_unpermute/op_host/moe_token_unpermute_def.cpp`
- `/Users/zzh/Documents/ops-transformer/moe/moe_token_unpermute/op_host/moe_token_unpermute_infershape.cpp`
- `/Users/zzh/Documents/ops-transformer/moe/moe_token_unpermute/op_kernel/moe_token_unpermute.cpp`
- `/Users/zzh/Documents/ops-transformer/moe/moe_token_unpermute/op_kernel/moe_token_unpermute.h`

CANN 文档公式：

```text
T[k] = T[S[k]]
if probs is not None:
    T[k] = T[k] * P[i][j]
O[i] = sum_{k=i*topK}^{(i+1)*topK - 1} T[k]
```

`op_def` 约束：

- `permuted_tokens`: `BFLOAT16/FLOAT16/FLOAT32`，ND。
- `sorted_indices`: `INT32`，ND。
- `probs`: optional，`BFLOAT16/FLOAT16/FLOAT32`，ND。
- `padded_mode`: optional，默认 `false`，文档说明当前仅支持 `false`。
- `restore_shape`: optional，文档说明当前仅支持 `nullptr`。
- `unpermuted_tokens`: dtype 跟 `permuted_tokens` 一致。

`infershape` 语义：

```text
if probs is None:
    tokens_num = sortedIndices.shape[0]
else:
    tokens_num = probs.shape[0]
out.shape = [tokens_num, permutedTokens.shape[1]]
out.dtype = permutedTokens.dtype
```

kernel 语义：

- `moe_token_unpermute.cpp` 按 dtype 和 `haveProbs` tiling key 选择 `KernelMoeTokenUnpermute<T1, int32_t, T3, PROBS>`。
- `PROBS=false` 时只 gather 并累加；`PROBS=true` 时每个 topK token 先乘对应 `probs` 标量再累加。
- kernel 对每个输出 token 读取连续 `topK` 个 `sortedIndices`；如果 `acl_token_idx < num_out_tokens` 才读入，否则该贡献视为 0。
- hidden 维会分片处理；fp16/bf16 分支使用 fp32 中间 accumulator，再 cast 回输出 dtype。

## 差异分析
- 差异等级：修改前 `P3`，route 缺失；修改后为 `P1/P2` 近似。
- 缺失语义：
  - CANN kernel 中 `acl_token_idx < num_out_tokens` 的 padded/out-of-range 过滤未精确建模。
  - `paddedMode=true` 和 `restoreShapeOptional` 未建模；文档当前也说明只支持 `false`/`nullptr`。
  - hidden 维分片、buffer 对齐、DataCopyPad、dtype cast/rounding 微操作未建模。
  - Ascend 950 上转调 `aclnnMoeFinalizeRoutingV2`，以及 310P/Kirin dtype 分支未区分。
  - ATK reference 使用 `index_copy_` 构造中间张量；tilesim 近似用 `GATHER` 表达等价主数据移动，没有建模中间 zero/init/index_copy 成本。
- 对建模的影响：
  - 新链路覆盖主要数学语义：按 `sortedIndices` 收集、可选概率缩放、沿 topK 累加。
  - 对 padding、out-of-range index、dtype rounding 和产品分支敏感的性能/数值场景仍是近似。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/moe_token_unpermute.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：

```text
probs=None: GATHER -> VIEW -> REDUCE_SUM
probs存在:  GATHER -> VIEW -> BROADCAST -> MUL -> REDUCE_SUM
```

- 兼容性说明：
  - 不新增 `TileOpCode`，只复用已有 `GATHER`、`VIEW`、`BROADCAST`、`MUL`、`REDUCE_SUM`。
  - 不修改 backend theoretical model 或 engineering model。
  - 不把 `MoeTokenUnpermuteGrad` 或 `MoeTokenPermuteGrad` 与本算子混用。
  - `map_op("moe_token_unpermute")` 返回 `support_level="approx"`。

## 新老建模对比
- shape/dtype/attrs：smoke 使用 `permutedTokens=(8,16)` fp16，`sortedIndices=(8)` int32，`probs=(4,2)` fp16，`paddedMode=false`，输出 `out=(4,16)` fp16。
- 旧建模链路：

```text
unsupported
```

- 旧建模 latency：无可运行 route，未采集。
- 新建模链路：

```text
GATHER -> VIEW -> BROADCAST -> MUL -> REDUCE_SUM
```

`probs=None` 分支：

```text
GATHER -> VIEW -> REDUCE_SUM
```

- 新建模 latency：未运行端到端 latency；本轮验证到 op chain 生成层。

## 验证

已运行：

```text
/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/moe_token_unpermute.py core/frontend/adaptor/pytorch/expansions/moe_token_permute_grad.py core/frontend/adaptor/pytorch/expansions/__init__.py core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py
```

结果：通过。

直接 smoke：

```text
normalize_aten_name("aclnnMoeTokenUnpermute") -> "moe_token_unpermute"
classify_op("moe_token_unpermute") -> OpKind.COMPOSITE
map_op("moe_token_unpermute", probs) -> support_level="approx"
op chain with probs -> GATHER -> VIEW -> BROADCAST -> MUL -> REDUCE_SUM
op chain probs=None -> GATHER -> VIEW -> REDUCE_SUM
```

结果：通过。

尝试运行 pytest：

```text
/opt/anaconda3/envs/ZZH/bin/python -m pytest tests/ut/tools/pt_to_ir/test_op_mapper.py -q
```

结果：失败，当前环境缺少 `pytest`，报错 `No module named pytest`。

## 结论/待确认

`aclnnMoeTokenUnpermute` 的 CANN 文档、ATK CPU reference 和 kernel 语义一致，主公式足够明确。本轮已为 tilesim torch chain 增加保守近似建模，覆盖 `probs` 和 `probs=None` 两条主路径。剩余风险集中在 padded/out-of-range 过滤、`restoreShapeOptional`、hidden 分片、dtype cast/rounding 和产品特定 fallback 分支，因此仍标记为 `approx`。
