# aclnnCrossEntropyLoss Torch Modeling Audit

## 通路结论
- 通路分类：修改前为 `unsupported`；修改后为 `op_mapper reachable`，通过 `cross_entropy_loss` composite expansion 可达。
- pytorch_examples 是否可达：未发现专门示例；现有 examples 中没有 `cross_entropy`/`CrossEntropyLoss` 入口。
- golden_adapter 是否可达：不可达。`/Users/zzh/Documents/ATK_CIDA-main/ascend` 与 `/Users/zzh/Documents/ATK_CIDA-main/gdd` 精确搜索未发现 `aclnnCrossEntropyLoss`、`CrossEntropyLoss` 或 `cross_entropy_loss` golden。
- op_mapper/expansion 是否可达：修改后可达。`torch.nn.functional.cross_entropy` 归一到 `cross_entropy_loss`；`torch.nn.CrossEntropyLoss` module 名称 `crossentropyloss` 也归一到同一路径。
- 是否仅存在后端 OpType：否。tilesim 修改前既无 torch frontend route，也未发现单独后端理论模型能代表 `CrossEntropyLoss`。
- 别名/命名判断：PyTorch FX 常见函数名为 `cross_entropy`；`torch.export` aten 名称为 `aten.cross_entropy_loss.default`；CANN proto 名称为 `CrossEntropyLoss`，ACLNN API 名称为 `aclnnCrossEntropyLoss`。

## Golden/示例入口

本轮没有找到 ATK_CIDA golden route，因此不把 golden_adapter 作为建模依据。

本机 PyTorch smoke 显示：

- `torch.fx.symbolic_trace(torch.nn.functional.cross_entropy)` 产生 `call_function[target=torch.nn.functional.cross_entropy]`。
- `torch.export.export` 产生 `call_function[target=torch.ops.aten.cross_entropy_loss.default]`。

因此新增 `ATEN_ALIASES`：

- `cross_entropy -> cross_entropy_loss`
- `crossentropyloss -> cross_entropy_loss`

## tilesim 当前建模数学语义

修改前：

- `rg` 未发现 `CrossEntropyLoss`、`cross_entropy`、`nll_loss`、`log_softmax` 的 torch-chain 建模入口。
- `op_mapper` strict mode 下会把 `cross_entropy_loss` 视作未知算子并报 `Unsupported PyTorch op`。
- 旧建模链路：无。

修改后：

- 新增 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/cross_entropy_loss.py`。
- 新建模覆盖 CANN/PyTorch 共同的二维 logits、index target forward loss 主输出：

```text
REDUCE_MAX -> BROADCAST -> SUB -> EXP -> REDUCE_SUM -> LOG -> ADD
-> BROADCAST -> SUB -> GATHER -> MULS -> REDUCE_SUM -> DIVS
```

核心公式：

```text
row_max = max(input, axis=1, keepdim=True)
lse = log(sum(exp(input - row_max), axis=1, keepdim=True)) + row_max
log_prob = input - broadcast(lse)
nll_n = -gather(log_prob_n, target_n)
loss = reduction(nll)
```

fp16/bf16 输入会先 `CAST` 到 fp32 计算，最后再 cast 回 loss 输出 dtype，贴近 CANN kernel 中以 fp32 local buffer 做核心计算的路径。

如果存在 `weight` 输入，新建模额外执行：

```text
GATHER(weight, target) -> MUL(nll, weight_y)
```

`reduction="mean"` 且有 `weight` 时，用 `REDUCE_SUM(weight_y)` 作为分母；无 weight 时用 batch size 做 `DIVS`。

`label_smoothing > 0` 时，新增平滑分支：

```text
REDUCE_SUM(log_prob, axis=1) -> MULS(-1/C)
MULS(hard_loss, 1 - label_smoothing)
MULS(smooth_loss, label_smoothing)
ADD
```

## CANN 源码核心数学语义

本地源码路径：

- `/Users/zzh/Documents/ops-nn/loss/cross_entropy_loss/docs/aclnnCrossEntropyLoss.md`
- `/Users/zzh/Documents/ops-nn/loss/cross_entropy_loss/op_graph/cross_entropy_loss_proto.h`
- `/Users/zzh/Documents/ops-nn/loss/cross_entropy_loss/op_host/cross_entropy_loss_infershape.cpp`
- `/Users/zzh/Documents/ops-nn/loss/cross_entropy_loss/op_kernel/cross_entropy_loss.h`

CANN 文档与 proto 约束：

- `input`: `FLOAT`/`FLOAT16`/`BFLOAT16`，shape `[N, C]`。
- `target`: `INT32`/`INT64`，shape `[N]`，只支持 class index，不支持概率 target。
- `weightOptional`: 可选 `FLOAT`，shape `[C]`。
- `reductionOptional`: `"none"`、`"mean"`、`"sum"`。
- `lossOut`: `reduction="none"` 时 `[N]`，否则 `[1]`。
- `logProbOut`: `[N, C]`，是反向计算需要的 `log_softmax` 输出。
- `zlossOut`、`lseForZlossOut`: 当前文档说明 zloss 相关功能暂不支持。

CANN kernel 核心流程：

```text
rowMax = reduce_max(row)
batchSum = reduce_sum(exp(row - rowMax))
logBatchSum = log(batchSum) + rowMax
logProb = row - logBatchSum
batchLogProb = logProb[target]
lnLocal = batchLogProb * weight[target]
loss = -sum(lnLocal) / sum(weight[target])  # mean, no label smoothing
loss = -sum(lnLocal)                        # sum, no label smoothing
loss_n = -lnLocal_n                         # none, no label smoothing
```

`ignore_index` 分支会把被忽略样本的 `batchWeight` 和 `batchLogProb` 置零；`label_smoothing` 分支会额外累加所有 class 的 `log_prob` 平滑项。

## 差异分析
- 差异等级：修改前为 `P3`，torch-chain route 缺失；修改后仍为 `P1/P2` 近似建模。
- 缺失语义：
  - `ignore_index` 的 mask 与有效权重分母没有精确建模。
  - ACLNN 的 `logProbOut`、`zlossOut`、`lseForZlossOut` 多输出契约没有完整落到 torch frontend，多数 PyTorch route 只观察 loss 主输出。
  - CANN kernel 的分块、全核同步、arch35/big-C/full-load tiling 分支没有建模。
  - 高维 PyTorch `cross_entropy`、概率 target 输入不在 CANN `aclnnCrossEntropyLoss` 文档支持范围，本轮不扩展。
- 对建模的影响：
  - 常见 `[N,C]` logits + `[N]` class index + `label_smoothing=0` 路径，数学链路能表达核心计算量。
  - 带 `ignore_index`、特殊输出或 CANN tiling 细节的 case，latency 与语义仍只能作为近似。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/cross_entropy_loss.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：

```text
REDUCE_MAX -> BROADCAST -> SUB -> EXP -> REDUCE_SUM -> LOG -> ADD
-> BROADCAST -> SUB -> GATHER -> MULS -> optional weight/smoothing
-> REDUCE_SUM -> DIVS/DIV
```

- 兼容性说明：
  - 只新增 torch frontend expansion，不新增 `TileOpCode`，不改后端 costmodel，不碰 engineering model。
  - `map_op("cross_entropy_loss")` 返回 `support_level="approx"`，原因中显式记录 `ignore_index`、ACLNN 多输出和 tiling 分支未精确建模。

## 新老建模对比
- shape/dtype/attrs：`input=(2,5)` fp32，`target=(2)` int64，`reduction="mean"`，`label_smoothing=0.0`，`ignore_index=-100`。
- 旧建模链路：无，strict mode 为 unsupported。
- 旧建模 latency：无可运行 route，未采集。
- 新建模链路：

```text
REDUCE_MAX -> BROADCAST -> SUB -> EXP -> REDUCE_SUM -> LOG -> ADD
-> BROADCAST -> SUB -> GATHER -> MULS -> REDUCE_SUM -> DIVS
```

- 新建模 latency：未运行端到端 latency；本轮验证到 op chain 生成层。

## 验证

已运行：

```text
/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/cross_entropy_loss.py core/frontend/adaptor/pytorch/expansions/__init__.py core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py
```

结果：通过。

直接 smoke：

```text
normalize_aten_name("cross_entropy") -> "cross_entropy_loss"
normalize_aten_name("crossentropyloss") -> "cross_entropy_loss"
classify_op("cross_entropy_loss") -> OpKind.COMPOSITE
map_op("cross_entropy_loss") -> support_level="approx"
op chain -> REDUCE_MAX -> BROADCAST -> SUB -> EXP -> REDUCE_SUM -> LOG -> ADD -> BROADCAST -> SUB -> GATHER -> MULS -> REDUCE_SUM -> DIVS
```

结果：通过。

未运行 pytest：当前 conda 环境 `/opt/anaconda3/envs/ZZH/bin/python` 缺少 `pytest`，报错 `No module named pytest`。

## 结论/待确认

`aclnnCrossEntropyLoss` 修改前在 tilesim torch chain 中没有有效建模；CANN 源码语义足够明确，且 proto 声明兼容 PyTorch `CrossEntropyLoss`，因此可以保守新增 composite expansion。

新增模型适合估算常用二维 logits/index target 的 cross entropy 主 loss 计算；对于 `ignore_index` 精确 mask、ACLNN 多输出、zloss、概率 target、高维 PyTorch 输入和 CANN tiling 分支，仍需后续单独补模型或保持近似标注。
