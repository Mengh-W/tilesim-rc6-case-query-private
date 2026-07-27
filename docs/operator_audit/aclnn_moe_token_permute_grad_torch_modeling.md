# aclnnMoeTokenPermuteGrad Torch Modeling Audit

## 通路结论
- 通路分类：修改前为 `unsupported`；修改后为 `op_mapper reachable`，通过 `moe_token_permute_grad` composite expansion 可达。
- pytorch_examples 是否可达：未发现专门示例；`/Users/zzh/Documents/tilesim/examples/api/operator_api/pytorch_examples` 没有 `MoeTokenPermuteGrad` 或 `moe_token_permute_grad` 示例。
- golden_adapter 是否可达：未确认可达。`/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/moe` 中只有 `aclnnMoeTokenPermute`、`aclnnMoeTokenUnpermute`、`aclnnMoeTokenUnpermuteGrad`，没有 exact `aclnnMoeTokenPermuteGrad` 目录；本轮不把 `UnpermuteGrad` 当作该算子的 golden route。
- op_mapper/expansion 是否可达：修改后可达。新增 `moe_token_permute_grad` expansion，并将 `MoeTokenPermuteGrad`、`aclnnMoeTokenPermuteGrad`、`moetokenpermutegrad` 等名称归一到该 route。
- 是否仅存在后端 OpType：否。修改前 tilesim 未发现该算子的后端 theoretical model 或 torch frontend route。
- 别名/命名判断：用户输入的 `aclnnMoeTokenOermuteGrad` 判断为 `aclnnMoeTokenPermuteGrad` 的拼写误差；本地 CANN 文档和源码确认为 `aclnnMoeTokenPermuteGrad`。

## Golden/示例入口

本轮没有找到 tilesim 可直接使用的 ATK_CIDA golden_adapter 入口。

本地 CANN 示例和文档：

- `/Users/zzh/Documents/ops-transformer/moe/moe_token_permute_grad/docs/aclnnMoeTokenPermuteGrad.md`
- `/Users/zzh/Documents/ops-transformer/moe/moe_token_permute_grad/examples/test_aclnn_moe_token_permute_grad.cpp`

CANN 两段式接口：

```text
aclnnMoeTokenPermuteGradGetWorkspaceSize(
    permutedOutputGrad, sortedIndices, numTopk, paddedMode, out, workspaceSize, executor)
aclnnMoeTokenPermuteGrad(workspace, workspaceSize, executor, stream)
```

## tilesim 当前建模数学语义

修改前：

```text
aclnnMoeTokenPermuteGrad / MoeTokenPermuteGrad / moe_token_permute_grad -> unsupported
```

修改后：

```text
MoeTokenPermuteGrad/aclnnMoeTokenPermuteGrad -> moe_token_permute_grad
moe_token_permute_grad -> GATHER -> VIEW -> REDUCE_SUM
support_level = approx
```

新 expansion 表达 CANN 文档主公式：

```text
sorted_grad = GATHER(permutedOutputGrad, sortedIndices, axis=0)
sorted_grad_view = VIEW(sorted_grad, shape=(-1, numTopk, hiddenSize))
inputGrad = REDUCE_SUM(sorted_grad_view, reduce_axis=1)
```

shape 规则：

- `permutedOutputGrad`: `[tokens_num * numTopk, hidden_size]`
- `sortedIndices`: `[tokens_num * numTopk]`
- `out/inputGrad`: `[tokens_num, hidden_size]`
- 中间 `VIEW`: `[tokens_num, numTopk, hidden_size]`

## CANN 源码核心数学语义

本地源码路径：

- `/Users/zzh/Documents/ops-transformer/moe/moe_token_permute_grad/docs/aclnnMoeTokenPermuteGrad.md`
- `/Users/zzh/Documents/ops-transformer/moe/moe_token_permute_grad/op_host/moe_token_permute_grad_def.cpp`
- `/Users/zzh/Documents/ops-transformer/moe/moe_token_permute_grad/op_host/moe_token_permute_grad_infershape.cpp`
- `/Users/zzh/Documents/ops-transformer/moe/moe_token_permute_grad/op_kernel/moe_token_permute_grad.cpp`
- `/Users/zzh/Documents/ops-transformer/moe/moe_token_permute_grad/op_kernel/moe_token_permute_grad.h`

CANN 文档公式：

```text
inputGrad = permutedOutputGrad.indexSelect(0, sortedIndices)
inputGrad = inputGrad.reshape(-1, numTopk, hiddenSize)
inputGrad = inputGrad.sum(dim=1)
```

`op_def` 约束：

- `permuted_output_grad`: `BFLOAT16/FLOAT16/FLOAT32`，ND。
- `sorted_indices`: `INT32`，ND。
- `num_topk`: required attr，`numTopk <= 512`。
- `padded_mode`: optional attr，默认 `false`，文档说明当前仅支持 `false`。
- `input_grad`: dtype 跟 `permuted_output_grad` 一致。

`infershape` 语义：

```text
tokens_num = permuted_output_grad.shape[0] / num_topk
out.shape = [tokens_num, permuted_output_grad.shape[1]]
out.dtype = permuted_output_grad.dtype
```

kernel 语义：

- `moe_token_permute_grad.cpp` 按 dtype tiling key 选择 `KernelMoeTokenUnpermute<bf16/half/float, int32, same dtype, false>`。
- `PROBS=false`，所以不乘概率，只做 index gather 和 topK 累加。
- 对每个输出 token，读取连续的 `numTopk` 个 `sortedIndices`；如果 `acl_token_idx < num_out_tokens`，从 `permuted_output_grad[acl_token_idx, :]` 读入。
- 第一个有效 token 初始化 accumulator，后续有效 token 累加，最后写 `input_grad[out_token, :]`。
- hidden 维按 tiling 分片处理，fp16/bf16 分支有中间 fp32 accumulator/cast。

## 差异分析
- 差异等级：修改前 `P3`，route 缺失；修改后为 `P1/P2` 近似。
- 缺失语义：
  - CANN kernel 中 `acl_token_idx < num_out_tokens` 的 padded/out-of-range 过滤未精确建模。
  - hidden 维分片、buffer 对齐、DataCopyPad、dtype cast/rounding 微操作未建模。
  - A2/A3/950 不同产品分支，以及 Ascend 950 上转调 `aclnnMoeInitRoutingV2Grad` 的路径未区分。
  - 没有建模 `paddedMode=true`；文档当前也说明只支持 `false`。
- 对建模的影响：
  - 主数学公式已由 `GATHER -> VIEW -> REDUCE_SUM` 覆盖，能表达反向传播的核心数据移动和 topK 累加。
  - 对包含 padding/out-of-range index 或关注 dtype round/copy 微成本的场景，仍是近似。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/moe_token_permute_grad.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：

```text
GATHER -> VIEW -> REDUCE_SUM
```

- 兼容性说明：
  - 不新增 `TileOpCode`，只复用已有 `GATHER`、`VIEW`、`REDUCE_SUM`。
  - 不修改 backend theoretical model 或 engineering model。
  - 不把 `MoeTokenUnpermuteGrad` 误 alias 到 `MoeTokenPermuteGrad`。
  - `map_op("moe_token_permute_grad")` 返回 `support_level="approx"`，并说明未覆盖 padding 过滤、hidden split、dtype cast 和 CANN tiling 分支。

## 新老建模对比
- shape/dtype/attrs：smoke 使用 `permutedOutputGrad=(8,16)` fp16，`sortedIndices=(8)` int32，`numTopk=2`，`paddedMode=false`，输出 `inputGrad=(4,16)` fp16。
- 旧建模链路：

```text
unsupported
```

- 旧建模 latency：无可运行 route，未采集。
- 新建模链路：

```text
GATHER -> VIEW -> REDUCE_SUM
```

- 新建模 latency：未运行端到端 latency；本轮验证到 op chain 生成层。

## 验证

已运行：

```text
/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/moe_token_permute_grad.py core/frontend/adaptor/pytorch/expansions/__init__.py core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py
```

结果：通过。

直接 smoke：

```text
normalize_aten_name("aclnnMoeTokenPermuteGrad") -> "moe_token_permute_grad"
classify_op("moe_token_permute_grad") -> OpKind.COMPOSITE
map_op("moe_token_permute_grad") -> support_level="approx"
op chain -> GATHER -> VIEW -> REDUCE_SUM
VIEW _output_shape -> (4, 2, 16)
REDUCE_SUM reduce_axis -> 1
```

结果：通过。

尝试运行 pytest：

```text
/opt/anaconda3/envs/ZZH/bin/python -m pytest tests/ut/tools/pt_to_ir/test_op_mapper.py -q
```

结果：失败，当前环境缺少 `pytest`，报错 `No module named pytest`。

## 结论/待确认

`aclnnMoeTokenPermuteGrad` 的 CANN 主公式足够明确，且只需要 gather、view 和 topK 维 reduce sum；本轮已为 tilesim torch chain 增加保守近似建模。它不覆盖 padded/out-of-range index 过滤、hidden 维分片、dtype cast/rounding、DataCopyPad 和 CANN tiling 分支，因此标记为 `approx` 而不是完全 semantic。
