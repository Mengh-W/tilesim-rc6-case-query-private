# aclnnUnique2 Torch Modeling Audit

## 通路结论
- 通路分类：修改前为 `unsupported`；修改后为 `op_mapper reachable`，通过 `unique2` expansion 进入 torch chain。
- pytorch_examples 是否可达：未发现 `examples/api/operator_api/pytorch_examples` 中有 `Unique2`、`aclnnUnique2` 或 `torch.unique` 的直接样例。
- golden_adapter 是否可达：未发现 tilesim `golden_adapter.py` 中存在 `Unique2` 专用入口。
- op_mapper/expansion 是否可达：修改后 `core/frontend/adaptor/pytorch/op_mapper.py` 将 `Unique2`、`aclnnUnique2`、`unique2`、`aclnnunique2`、`aclnn_unique2` 归一到 `unique2`，并由 `core/frontend/adaptor/pytorch/expansions/unique2.py` 展开。
- 是否仅存在后端 OpType：否。审计前未发现可复用的后端 `OpType`/theoretical model；本次也没有新增后端 opcode。
- 别名/命名判断：CANN API 名为 `aclnnUnique2`，ATK/ops-nn 测试注册名包含 `aclnn_unique2` 和 `function_aclnn_unique2`，torch 侧语义最接近 `torch.unique`。

## Golden/示例入口

ATK_CIDA 主仓库中未找到 `Unique2` 专用 golden 路径。本地 ops-nn ST executor 位于 `/Users/zzh/Documents/ops-nn/index/scatter_elements/tests/st/aclnnUnique2/executor_aclnnUnique2.py`，CPU 侧使用：

```python
valueOut, inverseOut, countsOut = torch.unique(input, sorted, returnInverse, True)
```

该 executor 的 `after_call` 会从 device 输出读取 `valueOut`、`inverseOut`，再构造一个与 `valueOut` 同 shape 的零 `counts_tensor`。因此它能辅助确认 `valueOut`/`inverseOut` 的 torch 对标方向，但不能作为 `countsOut` 数值语义的完整 golden。

## tilesim 当前建模数学语义

修改前，tilesim torch chain 中没有 `aclnnUnique2`/`unique2` 的 mapper、expansion、PyTorch example 或 golden adapter 入口，因此无法通过 torch chain 触发理论建模。

修改后新增的近似 expansion 将 `self` 展平成一维，并用已有基础 op 表达去重的主要数学阶段：

```text
VIEW -> BITSORT -> SORT_INDICES -> GATHER -> NOT_EQUAL -> CUMSUM -> GATHER
```

当 `returnInverse=True` 或 `returnCounts=True` 时，继续追加：

```text
VEC_DUP -> INDEX_PUT
```

当 `returnCounts=True` 时，再追加：

```text
REDUCE_SUM
```

语义抽象如下：

- `VIEW`：将输入 `self` flatten 到一维。
- `BITSORT`/`SORT_INDICES`：对 flatten 后的值排序，并保留原始下标。
- `GATHER(adjacent_previous)` + `NOT_EQUAL`：比较相邻排序值，得到唯一值边界 mask，首元素强制为唯一边界。
- `CUMSUM`：将边界 mask 转为每个排序位置的 unique id，近似对应 CANN 中 `AdjacentDifference + Cumsum` 的 inverse 编号阶段。
- `GATHER(unique_compact)`：按边界压缩出 `valueOut`。
- `INDEX_PUT(scatter_mode="sorted_to_original")`：按 `sortedIndices` 将 unique id scatter 回原输入位置，得到 `inverseOut`。
- `REDUCE_SUM(reduce_mode="segment_count")`：按 unique id 统计每个唯一值出现次数，近似得到 `countsOut`。

该建模标记为 `support_level="approx"`，因为 tilesim 当前基础 op 无法精确表达动态唯一值长度、真实 segment compaction、不同硬件分支以及若干边界值比较细节。

## CANN 源码核心数学语义

CANN 文档 `/Users/zzh/Documents/ops-nn/index/scatter_elements/docs/aclnnUnique2.md` 说明 `aclnnUnique2` 对输入 `self` 去重，返回：

- `valueOut`：一维唯一值输出，dtype 与 `self` 一致。
- `inverseOut`：当 `returnInverse=True` 或 `returnCounts=True` 时有意义，shape 与 `self` 一致，dtype 为 `INT64`。
- `countsOut`：当 `returnCounts=True` 时有意义，shape 与 `valueOut` 一致，dtype 为 `INT64`。

源码 `/Users/zzh/Documents/ops-nn/index/scatter_elements/op_api/aclnn_unique2.cpp` 的主流程为：

```text
Contiguous(self)
if SupportAicore4Unique2(self):
  Reshape(flatten)
  Sort(flatten, dim=0, descending=false, return_indices=true)
  UniqueConsecutive(sortedValues, returnCounts)
  if returnCounts: Cast(dummyCountsOut, INT64) -> ViewCopy(countsOut)
  if returnInverse:
    AdjacentDifference(sortedValues) -> Cumsum -> ScatterElements(sortedIndices) -> Reshape(self shape) -> Cast/ViewCopy(inverseOut)
else:
  UniqueWithCountsAndSorting(selfContiguous, sorted, returnInverse, returnCounts)
```

其中 AICore 分支的数学骨架与本次 tilesim expansion 的 `flatten -> sort -> adjacent boundary -> cumsum -> scatter inverse -> count` 对齐。AICPU/兜底分支调用 `UniqueWithCountsAndSorting`，其排序策略、动态输出有效长度和特殊值比较由 CANN 内部实现决定，本次未展开到 tilesim 后端新模型。

## 差异分析
- 差异等级：修改前为 `P3`，即 torch-chain route 缺失；修改后仍保留 `P1/P2` 近似风险。
- 缺失语义：动态唯一值有效长度无法精确建模；`sorted=false` 的输出顺序与当前 sort-first 近似不完全一致；`UniqueWithCountsAndSorting` 兜底分支未单独建模；`+0/-0`、NaN、浮点比较、真实 cast/viewcopy、空 tensor fast path、硬件 dtype gate 未完整表达。
- 对建模的影响：相比完全不支持，新模型能让 tilesim torch chain 体现 `Unique2` 的主要计算代价和多输出数据流；但不能作为逐元素 golden，也不应解读为精确 latency model。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/unique2.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
  - `/Users/zzh/Documents/tilesim/docs/operator_audit/aclnn_unique2_torch_modeling.md`
- 新 op chain：

```text
VIEW -> BITSORT -> SORT_INDICES -> GATHER -> NOT_EQUAL -> CUMSUM -> GATHER
```

可选输出开启时：

```text
VIEW -> BITSORT -> SORT_INDICES -> GATHER -> NOT_EQUAL -> CUMSUM -> GATHER -> VEC_DUP -> INDEX_PUT -> REDUCE_SUM
```

- 兼容性说明：仅新增 `unique2` expansion 和别名归一，不修改后端 `OpType`、theoretical model 或 engineering model；对已有 op_mapper 路径没有替换性影响。

## 新老建模对比
- shape/dtype/attrs：smoke 使用 `self` shape `(2, 4)`、`valueOut` shape `(8,)`、`inverseOut` shape `(2, 4)`、`countsOut` shape `(8,)`，输入 dtype `INT32`，`sorted=True`、`returnInverse=True`、`returnCounts=True`。
- 旧建模链路：无 torch-chain 建模入口。
- 旧建模 latency：无可跑入口，未记录。
- 新建模链路：

```text
VIEW -> BITSORT -> SORT_INDICES -> GATHER -> NOT_EQUAL -> CUMSUM -> GATHER -> VEC_DUP -> INDEX_PUT -> REDUCE_SUM
```

- 新建模 latency：未跑完整 cost/latency；本次只做 mapper/expansion smoke，确认 op chain 可生成。

## 结论/待确认

`aclnnUnique2` 原先在 tilesim torch chain 中不可达。本次基于 ops-nn 文档和 `aclnn_unique2.cpp` 的 AICore 主流程新增了保守的近似 frontend expansion，使其至少能表达 flatten、sort、唯一值边界、inverse scatter 和 counts 统计这些核心数学阶段。

已验证：

```text
/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/unique2.py core/frontend/adaptor/pytorch/expansions/__init__.py core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py
direct smoke: unique2 smoke ok ['VIEW', 'BITSORT', 'SORT_INDICES', 'GATHER', 'NOT_EQUAL', 'CUMSUM', 'GATHER', 'VEC_DUP', 'INDEX_PUT', 'REDUCE_SUM']
```

`pytest` 在当前 conda 环境中不可用：

```text
/opt/anaconda3/envs/ZZH/bin/python: No module named pytest
```

本次未做在线搜索；结论基于 tilesim、ATK_CIDA 本地搜索结果和本地 ops-nn 源码。
