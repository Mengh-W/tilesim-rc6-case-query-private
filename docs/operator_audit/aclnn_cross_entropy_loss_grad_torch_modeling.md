# aclnnCrossEntropyLossGrad Torch Modeling Audit

## 通路结论
- 通路分类：修改前为 `unsupported`；修改后为 `op_mapper reachable`，但仅限显式 `cross_entropy_loss_grad` fused route。
- pytorch_examples 是否可达：未发现专门示例；现有 examples 中没有 `CrossEntropyLossGrad` 或 `cross_entropy_loss_grad` 入口。
- golden_adapter 是否可达：不可达。`/Users/zzh/Documents/ATK_CIDA-main/ascend` 与 `/Users/zzh/Documents/ATK_CIDA-main/gdd` 精确搜索未发现 `aclnnCrossEntropyLossGrad`、`CrossEntropyLossGrad` 或 `cross_entropy_loss_grad` golden。
- op_mapper/expansion 是否可达：修改后 `cross_entropy_loss_grad` 可达；`cross_entropy_loss_backward` 与 `crossentropylossgrad` 归一到同一路径。
- 是否仅存在后端 OpType：否。tilesim 修改前没有可用 torch frontend route，也没有单独后端理论模型能代表该 fused grad。
- 别名/命名判断：本机 PyTorch aten 列表没有 fused `cross_entropy_loss_grad`，只有 `_log_softmax_backward_data` 与 `nll_loss_backward` 等拆分 backward；本轮没有把这些拆分 op 强行 alias 到 fused Grad。

## Golden/示例入口

ATK_CIDA 未找到精确入口，因此不标记 golden_adapter 可达。

本地 CANN 测试 golden 可作为数学语义参考：

- `/Users/zzh/Documents/ops-nn/loss/cross_entropy_loss_grad/tests/assets/golden.py`
- `/Users/zzh/Documents/ops-nn/loss/cross_entropy_loss_grad/tests/ut/op_kernel/cross_entropy_loss_grad_data/gen_data.py`

golden 主公式与文档一致：

```text
nll_loss_grad = loss_out_grad * weight[target]
pred_sub = exp(log_prob) * nll_loss_grad[:, None]
one_hot_grad[i, target[i]] = nll_loss_grad[i]
x_grad = pred_sub - one_hot_grad
```

## tilesim 当前建模数学语义

修改前：

- `rg` 未发现 `CrossEntropyLossGrad`、`cross_entropy_loss_grad`、`nll_loss_backward`、`log_softmax_backward` 的 torch-chain 建模入口。
- strict mode 下 `cross_entropy_loss_grad` 为 unsupported。
- 旧建模链路：无。

修改后：

- 新增 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/cross_entropy_loss_grad.py`。
- 主分支建模 CANN/PyTorch golden 的 fused 反向核心：

```text
EXP -> BROADCAST -> DIVS/DIV -> optional GATHER(weight,target)
-> optional MUL(weight)
-> BROADCAST -> MUL -> VEC_DUP -> INDEX_PUT -> SUB
```

无 weight、`reduction="mean"` 的 smoke 链路为：

```text
EXP -> BROADCAST -> DIVS -> BROADCAST -> MUL -> VEC_DUP -> INDEX_PUT -> SUB
```

语义：

```text
prob = exp(log_prob)
loss_out_grad = grad_loss / N                 # mean, no weight, approximate no ignore
nll_grad = loss_out_grad
pred_sub = prob * broadcast(nll_grad)
one_hot = scatter(target, nll_grad)
x_grad = pred_sub - one_hot
```

有 weight、`reduction="mean"` 时：

```text
weight_y = gather(weight, target)
denom = reduce_sum(weight_y)
loss_out_grad = grad_loss / denom
nll_grad = loss_out_grad * weight_y
```

fp16/bf16 输入会先把 `grad_loss` 与 `log_prob` cast 到 fp32 计算，最后再 cast 回输出 dtype。

## CANN 源码核心数学语义

本地源码路径：

- `/Users/zzh/Documents/ops-nn/loss/cross_entropy_loss_grad/docs/aclnnCrossEntropyLossGrad.md`
- `/Users/zzh/Documents/ops-nn/loss/cross_entropy_loss_grad/op_graph/cross_entropy_loss_grad_proto.h`
- `/Users/zzh/Documents/ops-nn/loss/cross_entropy_loss_grad/op_kernel/cross_entropy_loss_grad_base.h`
- `/Users/zzh/Documents/ops-nn/loss/cross_entropy_loss_grad/op_kernel/cross_entropy_loss_grad_weight_none.h`
- `/Users/zzh/Documents/ops-nn/loss/cross_entropy_loss_grad/op_kernel/cross_entropy_loss_grad_weight_not_none.h`

CANN 文档/proto 约束：

- `gradLoss`: `FLOAT16`/`FLOAT`/`BFLOAT16`；`reduction="none"` 时 `[N]`，`mean/sum` 时 scalar。
- `logProb`: `FLOAT16`/`FLOAT`/`BFLOAT16`，shape `[N,C]`，来自 forward 的 `log_softmax`。
- `target`: `INT64`，shape `[N]`。
- `weightOptional`: 可选 `FLOAT`，shape `[C]`。
- `labelSmoothing`: 文档公式包含 smoothing，但参数说明写明当前仅支持 `0.0`。
- `gradZlossOptional`、`lseForZlossOptional`、`lseSquareScaleForZloss`: 当前暂不支持 zloss 功能。
- 输出 `out`: shape `[N,C]`，dtype 与 `gradLoss/logProb` 一致。

kernel 主分支：

```text
ComputeIgnoreMask(target)
loss_out_grad = grad_loss * (1 - labelSmoothing) * ignoreMask
mean: loss_out_grad /= sum(weight[target] * ignoreMask)
nll_loss_grad = loss_out_grad * weight[target]
tmp = exp(logProb) * nll_loss_grad
tmp[target] -= nll_loss_grad
xGrad = tmp
```

weight none 分支等价于 `weight[target]=1`，mean 分母为 `sum(ignoreMask)`。

## 差异分析
- 差异等级：修改前为 `P3` route 缺失；修改后为 `P1/P2` 近似建模。
- 缺失语义：
  - `ignore_index` 的 mask 与有效分母没有精确建模；当前用 batch size 或 `sum(weight[target])` 近似无 ignore 的情况。
  - `label_smoothing` 的 smooth-loss additive branch 未完整建模；CANN 文档当前也限制 `labelSmoothing=0.0`。
  - zloss 分支未建模；CANN 文档标注当前暂不支持。
  - CANN kernel 的多核同步、分块、arch35/full-load/weight-none/weight-not-none tiling 分支没有建模。
  - PyTorch 默认 autograd 拆分为 `_log_softmax_backward_data` 与 `nll_loss_backward` 时，本轮没有把这两个拆分 op 合并成 fused route。
- 对建模的影响：
  - 显式 fused Grad 输入 `[gradLoss, logProb, target, optional weight]` 可以估算主计算量。
  - 如果实际 torch graph 只出现拆分 backward，需要另行审计 `_log_softmax_backward_data` 与 `nll_loss_backward`，不能用本报告冒充已覆盖。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/cross_entropy_loss_grad.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：

```text
EXP -> BROADCAST -> DIVS/DIV -> GATHER/MUL(optional weight)
-> BROADCAST -> MUL -> VEC_DUP -> INDEX_PUT -> SUB -> optional CAST
```

- 兼容性说明：
  - 只新增 frontend expansion，不新增 `TileOpCode`，不改后端 costmodel，不碰 engineering model。
  - `map_op("cross_entropy_loss_grad")` 返回 `support_level="approx"`，并明确不 alias PyTorch 拆分 backward。

## 新老建模对比
- shape/dtype/attrs：`gradLoss=scalar` fp32，`logProb=(2,5)` fp32，`target=(2)` int64，`reduction="mean"`，无 weight，`label_smoothing=0.0`。
- 旧建模链路：无，strict mode 为 unsupported。
- 旧建模 latency：无可运行 route，未采集。
- 新建模链路：

```text
EXP -> BROADCAST -> DIVS -> BROADCAST -> MUL -> VEC_DUP -> INDEX_PUT -> SUB
```

- 新建模 latency：未运行端到端 latency；本轮验证到 op chain 生成层。

## 验证

已运行：

```text
/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/cross_entropy_loss.py core/frontend/adaptor/pytorch/expansions/cross_entropy_loss_grad.py core/frontend/adaptor/pytorch/expansions/__init__.py core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py
```

结果：通过。

直接 smoke：

```text
normalize_aten_name("cross_entropy_loss_backward") -> "cross_entropy_loss_grad"
normalize_aten_name("crossentropylossgrad") -> "cross_entropy_loss_grad"
classify_op("cross_entropy_loss_grad") -> OpKind.COMPOSITE
map_op("cross_entropy_loss_grad") -> support_level="approx"
op chain -> EXP -> BROADCAST -> DIVS -> BROADCAST -> MUL -> VEC_DUP -> INDEX_PUT -> SUB
fp16 branch -> CAST, CAST, ..., CAST
weighted mean branch -> GATHER + REDUCE_SUM + DIV
```

结果：通过。

未运行 pytest：当前 conda 环境 `/opt/anaconda3/envs/ZZH/bin/python` 缺少 `pytest`，报错 `No module named pytest`。

## 结论/待确认

`aclnnCrossEntropyLossGrad` 修改前在 tilesim torch chain 中没有有效建模；CANN 文档、proto、kernel 和测试 golden 的主公式足够明确，因此可以保守新增显式 fused Grad expansion。

新增模型适合显式 `cross_entropy_loss_grad` route 的 `[N,C] logProb + [N] target` 主分支，尤其是 `label_smoothing=0.0`、无 `ignore_index` 命中、无 zloss 的常见 case。PyTorch 默认拆分 backward、精确 ignore mask、smoothing additive 分支和 CANN tiling 细节仍需后续单独建模。
