# aclnnMoeTokenUnpermuteGrad Torch Modeling Audit

## 通路结论
- 通路分类：修改前为 `unsupported`；修改后为 `op_mapper reachable`，通过 `moe_token_unpermute_grad` composite expansion 可达。
- pytorch_examples 是否可达：未发现专门示例；`/Users/zzh/Documents/tilesim/examples/api/operator_api/pytorch_examples` 没有 `MoeTokenUnpermuteGrad` 或 `moe_token_unpermute_grad` 示例。
- golden_adapter 是否可达：ATK_CIDA 有 exact ACLNN 用例和 CPU reference，但 tilesim 当前没有 golden_adapter route。本轮不修改 golden_adapter。
- op_mapper/expansion 是否可达：修改后可达。新增 `moe_token_unpermute_grad` expansion，并将 `MoeTokenUnpermuteGrad`、`aclnnMoeTokenUnpermuteGrad`、`moetokenunpermutegrad` 等名称归一到该 route。
- 是否仅存在后端 OpType：否。修改前 tilesim 未发现该算子的后端 theoretical model 或 torch frontend route。
- 别名/命名判断：`aclnnMoeTokenUnpermuteGrad` 是 CANN MoE 自定义 ACLNN 算子，不是普通 PyTorch aten op；需要显式 fused route。

## Golden/示例入口

ATK_CIDA exact 入口：

- `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/moe/aclnnMoeTokenUnpermuteGrad/execute_aclnnMoeTokenUnpermuteGrad.py`
- `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/moe/aclnnMoeTokenUnpermuteGrad/execute_aclnnMoeTokenUnpermuteGrad_probsnone.py`
- `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/moe/aclnnMoeTokenUnpermuteGrad/model_aclnnMoeTokenUnpermuteGrad.json`
- `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/moe/aclnnMoeTokenUnpermuteGrad/model_aclnnMoeTokenUnpermuteGradProbsNone.json`

ATK CPU reference 的核心逻辑：

```text
if probs is not None:
    gathered = permutedTokens.index_select(0, sortedIndices)
    gathered = gathered.reshape(-1, topK, hidden)
    probsGradOut = sum(unpermutedTokensGrad.unsqueeze(1) * gathered, dim=-1)

    permuted_src = (unpermutedTokensGrad.unsqueeze(1) * probs.unsqueeze(-1)).reshape(-1, hidden)
    permutedTokensGradOut = zeros([sortedIndices.numel(), hidden])
    permutedTokensGradOut.index_add_(0, sortedIndices, permuted_src)
else:
    permutedTokensGradOut = zeros([sortedIndices.numel(), hidden])
    permutedTokensGradOut.index_copy_(0, sortedIndices, unpermutedTokensGrad)
```

本地 CANN 示例和文档：

- `/Users/zzh/Documents/ops-transformer/moe/moe_token_unpermute_grad/docs/aclnnMoeTokenUnpermuteGrad.md`
- `/Users/zzh/Documents/ops-transformer/moe/moe_token_unpermute_grad/examples/test_aclnn_moe_token_unpermute_grad.cpp`

## tilesim 当前建模数学语义

修改前：

```text
aclnnMoeTokenUnpermuteGrad / MoeTokenUnpermuteGrad / moe_token_unpermute_grad -> unsupported
```

修改后：

```text
MoeTokenUnpermuteGrad/aclnnMoeTokenUnpermuteGrad -> moe_token_unpermute_grad
moe_token_unpermute_grad(probs=None) -> VEC_DUP -> INDEX_PUT
moe_token_unpermute_grad(probs)      -> VEC_DUP -> BROADCAST -> BROADCAST -> MUL -> VIEW -> INDEX_PUT
                                       -> GATHER -> VIEW -> BROADCAST -> MUL -> REDUCE_SUM
support_level = approx
```

无 `probs` 时仅建模 `permutedTokensGradOut`：

```text
zero = VEC_DUP(0, shape=[tokens_num * topK_num, hidden])
permutedTokensGradOut = INDEX_PUT(zero, unpermutedTokensGrad, sortedIndices, dim=0)
```

有 `probs` 时建模两个输出：

```text
grad_bc = BROADCAST(unpermutedTokensGrad, [tokens_num, topK_num, hidden])
probs_bc = BROADCAST(probs, [tokens_num, topK_num, hidden])
weighted = MUL(grad_bc, probs_bc)
weighted_flat = VIEW(weighted, [tokens_num * topK_num, hidden])
permutedTokensGradOut = INDEX_PUT(zero, weighted_flat, sortedIndices, dim=0)

gathered = GATHER(permutedTokens, sortedIndices, axis=0)
gathered_view = VIEW(gathered, [tokens_num, topK_num, hidden])
prob_prod = MUL(BROADCAST(unpermutedTokensGrad), gathered_view)
probsGradOut = REDUCE_SUM(prob_prod, reduce_axis=2)
```

shape 规则：

- `permutedTokens`: `[tokens_num * topK_num, hidden_size]`
- `unpermutedTokensGrad`: `[tokens_num, hidden_size]`
- `sortedIndices`: `[tokens_num * topK_num]`
- `probsOptional`: `[tokens_num, topK_num]`
- `permutedTokensGradOut`: `[tokens_num * topK_num, hidden_size]`
- `probsGradOut`: `[tokens_num, topK_num]`

## CANN 源码核心数学语义

本地源码路径：

- `/Users/zzh/Documents/ops-transformer/moe/moe_token_unpermute_grad/docs/aclnnMoeTokenUnpermuteGrad.md`
- `/Users/zzh/Documents/ops-transformer/moe/moe_token_unpermute_grad/op_host/moe_token_unpermute_grad_def.cpp`
- `/Users/zzh/Documents/ops-transformer/moe/moe_token_unpermute_grad/op_host/moe_token_unpermute_grad_infershape.cpp`
- `/Users/zzh/Documents/ops-transformer/moe/moe_token_unpermute_grad/op_kernel/moe_token_unpermute_grad.cpp`
- `/Users/zzh/Documents/ops-transformer/moe/moe_token_unpermute_grad/op_kernel/moe_token_unpermute_grad_prob_none.h`
- `/Users/zzh/Documents/ops-transformer/moe/moe_token_unpermute_grad/op_kernel/moe_token_unpermute_grad_prob_not_none.h`

CANN 文档公式：

```text
probs is not None:
    gathered = permutedTokens[sortedIndices].reshape(-1, topK_num, hiddenSize)
    probsGrad = sum(unpermutedTokensGrad.unsqueeze(1) * gathered, dim=hidden)
    permutedTokensGrad[sortedIndices[i]] =
        (unpermutedTokensGrad.unsqueeze(1) * probs.unsqueeze(-1)).reshape(-1, hiddenSize)[i]

probs is None:
    permutedTokensGrad[sortedIndices[i]] = unpermutedTokensGrad[i]
```

`op_def`/`infershape` 语义：

- `permuted_tokens`、`unpermuted_tokens_grad`：`BFLOAT16/FLOAT16/FLOAT32`，ND。
- `sorted_indices`：`INT32`，ND。
- `probs`：optional，`BFLOAT16/FLOAT16/FLOAT32`，ND。
- `permuted_tokens_grad` dtype 跟 `permuted_tokens` 一致，shape 为 `[sortedIndices.len, hidden]`。
- `probs_grad` shape 跟 `probs` 一致；dtype 跟 `probs` 一致，混精时可不同于 `permuted_tokens`。

kernel 分支：

- `moe_token_unpermute_grad.cpp` 通过 tiling key 区分 `padded_mode` 和 `probs` 是否存在。
- `MoeTokenUnpermuteGradProbNone`：读取 `unpermuted_tokens_grad`，按 `sortedIndices` 写到 `permuted_tokens_grad`，对 `offset < numOutTokens` 的 index 写出。
- `MoeTokenUnpermuteGradProbNotNone`：
  - `permutedTokensGradOut` 分支：对每个 topK 位置计算 `unpermutedTokensGrad * probs`，再写到 `sortedIndices` 指定位置。
  - `probsGradOut` 分支：读取 `permutedTokens[sortedIndices]`，与 `unpermutedTokensGrad` 相乘，并沿 hidden 维 reduce sum。
  - fp16/bf16 使用 fp32 中间 buffer，再 cast 回输出 dtype。

## 差异分析
- 差异等级：修改前 `P3`，route 缺失；修改后为 `P1/P2` 近似。
- 缺失语义：
  - CANN kernel 中 `offset < numOutTokens` 的 padded/out-of-range 过滤未精确建模。
  - `paddedMode=true` 和 `restoreShapeOptional` 未建模；文档约束当前主要支持 `false`/`nullptr`。
  - hidden 维分片、buffer 对齐、DataCopyPad、dtype cast/rounding 微操作未建模。
  - Ascend 950 上转调 `aclnnMoeFinalizeRoutingV2Grad` 的分支未区分。
  - `INDEX_PUT` 近似表达 indexed write；ATK with-probs reference 使用 `index_add_`，但 CANN/文档约束 sortedIndices 不重复，主语义可按非累加写近似。
- 对建模的影响：
  - 新链路覆盖两个主要输出的核心数学：`permutedTokensGradOut` 的 weighted scatter，以及 `probsGradOut` 的 hidden reduce。
  - 对 padding、重复/越界 index、dtype rounding 和产品分支敏感的性能/数值场景仍是近似。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/moe_token_unpermute_grad.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：

```text
probs=None:
VEC_DUP -> INDEX_PUT

probs存在:
VEC_DUP -> BROADCAST -> BROADCAST -> MUL -> VIEW -> INDEX_PUT
        -> GATHER -> VIEW -> BROADCAST -> MUL -> REDUCE_SUM
```

- 兼容性说明：
  - 不新增 `TileOpCode`，只复用已有 `VEC_DUP`、`INDEX_PUT`、`BROADCAST`、`MUL`、`VIEW`、`GATHER`、`REDUCE_SUM`。
  - 不修改 backend theoretical model 或 engineering model。
  - expansion 支持 `node.outputs=["permuted_grad", "probs_grad"]` 的双输出命名；未提供第二输出名时用 `<output>_probs_grad` 作为内部输出名。
  - `map_op("moe_token_unpermute_grad")` 返回 `support_level="approx"`。

## 新老建模对比
- shape/dtype/attrs：smoke 使用 `permutedTokens=(8,16)` fp16，`unpermutedTokensGrad=(4,16)` fp16，`sortedIndices=(8)` int32，`probs=(4,2)` fp16，输出 `permutedTokensGradOut=(8,16)`、`probsGradOut=(4,2)`。
- 旧建模链路：

```text
unsupported
```

- 旧建模 latency：无可运行 route，未采集。
- 新建模链路：

```text
VEC_DUP -> BROADCAST -> BROADCAST -> MUL -> VIEW -> INDEX_PUT
        -> GATHER -> VIEW -> BROADCAST -> MUL -> REDUCE_SUM
```

`probs=None` 分支：

```text
VEC_DUP -> INDEX_PUT
```

- 新建模 latency：未运行端到端 latency；本轮验证到 op chain 生成层。

## 验证

已运行：

```text
/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/moe_token_unpermute_grad.py core/frontend/adaptor/pytorch/expansions/moe_token_unpermute.py core/frontend/adaptor/pytorch/expansions/moe_token_permute_grad.py core/frontend/adaptor/pytorch/expansions/__init__.py core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py
```

结果：通过。

直接 smoke：

```text
normalize_aten_name("aclnnMoeTokenUnpermuteGrad") -> "moe_token_unpermute_grad"
classify_op("moe_token_unpermute_grad") -> OpKind.COMPOSITE
map_op("moe_token_unpermute_grad", probs) -> support_level="approx"
op chain with probs -> VEC_DUP -> BROADCAST -> BROADCAST -> MUL -> VIEW -> INDEX_PUT -> GATHER -> VIEW -> BROADCAST -> MUL -> REDUCE_SUM
op chain probs=None -> VEC_DUP -> INDEX_PUT
```

结果：通过。

尝试运行 pytest：

```text
/opt/anaconda3/envs/ZZH/bin/python -m pytest tests/ut/tools/pt_to_ir/test_op_mapper.py -q
```

结果：失败，当前环境缺少 `pytest`，报错 `No module named pytest`。

## 结论/待确认

`aclnnMoeTokenUnpermuteGrad` 的 CANN 文档、ATK CPU reference 和 kernel 分支语义一致，本轮已为 tilesim torch chain 增加保守近似建模。新 expansion 覆盖无 `probs` 的 `permutedTokensGradOut` scatter，以及有 `probs` 时的 `permutedTokensGradOut` 和 `probsGradOut` 双输出主公式。剩余风险集中在 padded/out-of-range 过滤、`restoreShapeOptional`、hidden 分片、dtype cast/rounding 和产品特定 fallback 分支，因此标记为 `approx`。
