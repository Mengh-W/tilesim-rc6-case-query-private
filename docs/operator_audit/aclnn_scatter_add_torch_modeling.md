# aclnnScatterAdd Torch Modeling Audit

## 通路结论
- 通路分类：`op_mapper reachable`。修改前也可达，但旧路由把 `scatter_add` 直接映射成 `TileOpCode.GATHER`，属于方向错误的粗近似；修改后通过 expansion 建模为 `COPY -> INDEX_PUT`。
- pytorch_examples 是否可达：未发现 `examples/api/operator_api/pytorch_examples` 中有直接 `scatter_add`/`aclnnScatterAdd` 示例。
- golden_adapter 是否可达：未发现 tilesim `golden_adapter.py` 中有专门映射；但 ATK_CIDA golden 存在 `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/index/aclnnScatterAdd/executor_aclnn_scatter_add.py`，数学语义可作为对照。
- op_mapper/expansion 是否可达：可达。`aclnnScatterAdd`、`ScatterAdd`、`scatter_add_` 等别名归一到 `scatter_add`，由 `core/frontend/adaptor/pytorch/expansions/scatter.py` 展开。
- 是否仅存在后端 OpType：否。本次讨论的是 torch 前端链路，不是孤立后端 OpType。
- 别名/命名判断：`aclnnScatterAdd` 固定对应 PyTorch `torch.scatter_add`，不是通用 `scatter(reduce=...)` 的任意 reduce 分支。

## Golden/示例入口

ATK_CIDA 的 golden executor 将入参 `self` 改名为 PyTorch `input`，把 `index` 转成 `torch.int64`，然后调用：

```python
torch.scatter_add(input, dim, index, src)
```

expand executor 还会先执行 `index.expand(src.shape)`，说明它覆盖了 index 可广播到 src 的测试场景。该 golden 语义是：以 `self` 为初值，在 `dim` 指定维度上按照 `index` 把 `src` 累加到输出对应位置。

## tilesim 当前建模数学语义

修改前：

- `core/frontend/adaptor/pytorch/op_mapper.py` 中 `scatter_add` 位于 `DIRECT_MAP`，对应 `TileOpCode.GATHER`。
- 该链路只有单个 `GATHER`，建模方向是“从输入按索引取值”，而 `scatter_add` 的真实方向是“把 src 按索引写回/累加到 self 的副本”。因此它缺少 `self` 初值拷贝、indexed write、重复 index 累加这些核心语义。

修改后：

- `scatter_add`、`scatter_add_` 注册为 expansion。
- op chain：

```text
COPY -> INDEX_PUT
```

- `COPY` 表示 `out = self`，保留 `includeSelf=true` 的初始值参与累加语义。
- `INDEX_PUT` 输入为 `[out, src, index]`，attrs 中记录 `dim`、`reduction="add"`、`accumulate=True`。
- 支持级别仍标为 `approx`，因为 tilesim 没有精确表达 CANN 对重复 index 的排序/确定性分支、`LinearIndex` 转换、transpose/no-transpose 分支、空 index fast path 和部分 dtype cast 分支。

## CANN 源码核心数学语义

本地 ops-nn 文档 `/Users/zzh/Documents/ops-nn/index/scatter_add/docs/aclnnScatterAdd.md` 对功能的描述是：将 `src` 中的值按 `dim` 和 `index` 填入 `self`，若多个 `src` 值填入 `self` 同一位置，则在该位置累加。

`/Users/zzh/Documents/ops-nn/index/scatter_elements_v2/op_api/aclnn_scatter.cpp` 中：

```text
aclnnScatterAddGetWorkspaceSize(...)
  -> ExecScatterReduceGetWorkspaceSize(..., REDUCE_ADD, includeSelf=true, ...)
```

核心数学可抽象为：

```text
out = self
for each src coordinate p:
    q = p with q[dim] = index[p]
    out[q] += src[p]
```

CANN host 侧还会根据 shape/dtype/SOC 选择 `ScatterAddWithSorted`、`ScatterElements`、`ScatterAdd`、`LinearIndex`、transpose/no-transpose、cast 等分支；这些是实现路线与性能/确定性差异，不改变主公式中的“include self + add reduction”。

## 差异分析
- 差异等级：`P0`。旧 `GATHER` 建模的读写方向和输出值语义不对。
- 缺失语义：旧模型缺少 `self` 到 `out` 的初始化、按 `index` 写回、重复 index 累加、`dim` 属性和 `includeSelf=true`。
- 对建模的影响：旧链路会把 `scatter_add` 估成 gather 类操作，既不能表达输出初值来自 `self`，也不能表达同一位置累加；对数学语义和成本组成都会产生明显偏差。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/scatter.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：`COPY -> INDEX_PUT`。
- 兼容性说明：保留 `scatter`/`scatter_` 的 replace/add 近似能力，同时把固定 add 语义的 `scatter_add`/`scatter_add_` 单独注册为 expansion。`aclnnScatterAdd` 等 ACLNN 别名归一到 `scatter_add`。

## 新老建模对比
- shape/dtype/attrs：`self=(3,4) FP32`，`index=(3,2) INT64`，`src=(3,2) FP32`，`dim=1`。
- 旧建模链路：`GATHER`。
- 旧建模 latency：未重新采集；本次修改前未保留端到端 latency 基线。
- 新建模链路：`COPY -> INDEX_PUT`，末级 attrs 包含 `reduction="add"`、`accumulate=True`。
- 新建模 latency：未跑完整 cost latency；已用直接 smoke 验证新 op chain 和 attrs。

## 结论/待确认

`aclnnScatterAdd` 原先不是“不支持”，而是 torch chain 可达但建模明显不正确：用 `GATHER` 代表 indexed accumulation 会把算子方向建反。现在改成 `COPY -> INDEX_PUT(accumulate=True)` 后，已经覆盖 golden 与 CANN 中最核心的 `torch.scatter_add` / `REDUCE_ADD + includeSelf=true` 语义。

剩余风险是近似层面的：重复 index 的确定性/排序细节、CANN 多分支选择、`LinearIndex`、transpose/no-transpose、空 index fast path 和 dtype cast 未精确拆分。如果后续需要成本更细，可以继续把这些分支条件拆到 attrs 或更细的 basic op chain 中。

验证：

```text
/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/scatter.py core/frontend/adaptor/pytorch/expansions/__init__.py core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py
```

结果：通过。

```text
/opt/anaconda3/envs/ZZH/bin/python -m pytest tests/ut/tools/pt_to_ir/test_op_mapper.py -q
```

结果：当前环境无 `pytest`，报 `No module named pytest`，未安装新依赖。
