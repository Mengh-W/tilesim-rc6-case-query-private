# aclnnMultinomial Torch Modeling Audit

## 通路结论
- 通路分类：`unsupported`。tilesim torch chain 当前没有 `aclnnMultinomial`、`Multinomial` 或 `multinomial` 的可用入口。
- pytorch_examples 是否可达：不可达。`/Users/zzh/Documents/tilesim/examples/api/operator_api/pytorch_examples` 未发现 `multinomial` 示例。
- golden_adapter 是否可达：不可达。本轮在 `/Users/zzh/Documents/ATK_CIDA-main` 未找到 `aclnnMultinomial`/`Multinomial`/`multinomial` exact 用例。
- op_mapper/expansion 是否可达：不可达。`/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch` 未注册 `multinomial` 或 ACLNN 命名别名。
- 是否仅存在后端 OpType：否。tilesim 只有随机数基础能力如 `RANDOM_UNIFORM`，没有 `Multinomial` 的 isolated theoretical model。
- 别名/命名判断：PyTorch 侧通常对应 `torch.multinomial`/`aten.multinomial`；CANN ACLNN 名为 `aclnnMultinomial`。本轮不把它别名到 `randint`、`randperm` 或 `random_uniform`。

## Golden/示例入口

本轮没有找到可直接喂给 tilesim 的 ATK_CIDA golden route。

本地 CANN 源搜索结果：

```text
rg -n "Multinomial|multinomial|aclnnMultinomial" /Users/zzh/Documents/ops-nn /Users/zzh/Documents/ops-transformer
```

只在 `/Users/zzh/Documents/ops-nn/index/top_k_top_p_sample_v2/tests/ut/op_kernel/test_top_k_top_p_sample_v2.cpp` 的测试名 `top_k_top_p_sample_v2_test_sortAllmultinomial` 中出现 `multinomial` 字样，没有 exact `aclnnMultinomial` 源码、op_host 或 op_kernel。

公开 CANN 文档：

- `https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/API/aolapi/context/ops-math/aclnnMultinomial.md`
- `https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/800alpha002/apiref/aolapi/context/aclnnMultinomial.md`

## tilesim 当前建模数学语义

当前 tilesim torch chain 没有该算子的数学建模：

```text
aclnnMultinomial / Multinomial / multinomial -> unsupported
```

已有相关但不等价的基础能力：

- `randint`、`randperm` 映射为 `TileOpCode.RANDOM_UNIFORM`。
- `cumsum` 映射为 `TileOpCode.CUMSUM`。
- `sort/topk` 有 `SORT_INDICES`/`TOPK`。

这些基础 op 不能单独表达 `multinomial`：

- `RANDOM_UNIFORM` 只表示随机数生成，不表示按权重分布采样。
- `CUMSUM` 可作为 replacement=true 的 CDF 子步骤，但缺少 `searchsorted`/区间命中/抽样循环语义。
- `replacement=false` 通常还需要无放回采样的重权重、Gumbel/top-k 或类似算法；仅用 `RANDOM_UNIFORM`/`TOPK` 不能保证等价。

## CANN 源码核心数学语义

本地没有 exact CANN 源码可读；以下来自公开 CANN 文档的接口语义。

接口：

```text
aclnnMultinomialGetWorkspaceSize(
    const aclTensor* self,
    int64_t numSamples,
    bool replacement,
    int64_t seed,
    int64_t offset,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)

aclnnMultinomial(workspace, workspaceSize, executor, stream)
```

文档语义：

- 输入 `self` 为概率/权重张量，shape 为 `[N, C]` 或 `[C]`，取值需要大于等于 0。
- 从每个多项分布中抽取 `numSamples` 个样本，并将样本 index 写入 `out`。
- `replacement` 决定是否有放回。
- `seed` 和 `offset` 控制随机数序列。
- `out` dtype 为 `INT64`，shape 为 `[N, numSamples]` 或 `[numSamples]`。
- `replacement=false` 时，`numSamples <= C`。
- 8.5 文档中 `numSamples` 为正数；8.0 alpha 文档写非负整数。这一点存在版本差异。

可抽象的数学语义：

```text
for each row r in self:
    distribution = self[r] / sum(self[r])
    out[r, :] = sample indices from distribution
    if replacement is false:
        sample without replacement
```

但公开文档没有说明实际 kernel 使用 CDF-search、Gumbel/top-k、alias method、rejection sampling 还是其他算法。

## 差异分析
- 差异等级：`P3`。主要问题是 route 和可验证源码语义缺失；不是已有建模错误。
- 缺失语义：
  - 没有 torch/golden 前端入口。
  - 没有 CANN exact 本地源码或 ATK CPU reference。
  - 没有 `replacement=true/false` 两类采样算法建模。
  - 没有 `seed/offset` 随机序列语义。
  - 没有概率归一化、非负/全零校验、无放回约束、输出 int64 index 的完整链路。
- 对建模的影响：
  - 如果粗暴映射到 `RANDOM_UNIFORM`，会忽略输入概率分布，属于 P0 语义错误。
  - 如果粗暴用 `CUMSUM -> RANDOM_UNIFORM`，只能覆盖有放回 CDF 采样的一部分，仍缺少 searchsorted/index 命中和无放回分支。
  - 在没有 kernel/golden 细节时，本轮不新增建模比新增错误模型更稳。

## 修改方案
- 修改文件：本轮不修改代码，仅新增审计报告 `/Users/zzh/Documents/tilesim/docs/operator_audit/aclnn_multinomial_torch_modeling.md`。
- 新 op chain：无。本轮没有新增 `op_mapper`/`expansion`。
- 兼容性说明：
  - 不新增 `TileOpCode`。
  - 不把 `multinomial` 映射到 `RANDOM_UNIFORM`、`randint` 或 `randperm`。
  - 不触碰 backend theoretical model 或 engineering model。

如果后续要建模，建议至少先明确 `replacement` 分支：

```text
replacement=true 近似候选:
REDUCE_SUM -> DIV/BROADCAST -> CUMSUM -> RANDOM_UNIFORM -> SEARCHSORTED/COMPARE -> index output

replacement=false 近似候选:
RANDOM_UNIFORM/Gumbel noise -> LOG/DIV or key transform -> TOPK/SORT -> index output
```

但当前 tilesim 没有明确 `SEARCHSORTED` op，也没有 CANN kernel 证明其算法，因此不在本轮实现。

## 新老建模对比
- shape/dtype/attrs：未提供用户指定 shape。本轮按 CANN 文档参考 `self=[N,C]` 或 `[C]`，`out=[N,numSamples]` 或 `[numSamples]`，`out.dtype=INT64`，attrs 为 `numSamples/replacement/seed/offset`。
- 旧建模链路：

```text
unsupported
```

- 旧建模 latency：无可运行 route，未采集。
- 新建模链路：

```text
unsupported
```

- 新建模 latency：无代码修改，未采集。

## 验证

已运行搜索验证：

```text
rg -n "Multinomial|multinomial|aclnnMultinomial" examples/api/operator_api/pytorch_examples core/frontend/adaptor/pytorch core ops/theoretical_model
rg -n "Multinomial|multinomial|aclnnMultinomial" /Users/zzh/Documents/ATK_CIDA-main
rg -n "Multinomial|multinomial|aclnnMultinomial" /Users/zzh/Documents/ops-nn /Users/zzh/Documents/ops-transformer
```

结果：

- tilesim torch frontend/examples/theoretical model 未发现可达 route。
- ATK_CIDA 未发现 exact golden route。
- 本地 CANN 源未发现 exact `aclnnMultinomial` 源码。
- 已查公开 CANN 文档，确认接口参数和高层功能。

本轮只新增 Markdown 报告，没有修改 Python 代码；未运行 `py_compile`。未运行 pytest。

## 结论/待确认

`aclnnMultinomial` 当前在 tilesim torch chain 中不支持，分类为 `unsupported/P3`。由于本地缺少 exact CANN 源码和 ATK golden，公开文档也只给出高层采样语义，本轮不新增建模。后续若要支持，建议先获取 kernel/golden 细节，并确认 `replacement=true/false` 的算法分支，再决定是否新增 `SEARCHSORTED` 类基础 op 或用 `CUMSUM/RANDOM_UNIFORM/TOPK` 做显式近似。
