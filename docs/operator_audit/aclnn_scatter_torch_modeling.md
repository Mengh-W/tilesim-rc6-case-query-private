# aclnnScatter Torch Modeling Audit

## 通路结论
- 通路分类：原始状态为 `backend OpType only` 加 torch-chain `unsupported`；本次新增后为 `op_mapper reachable`。
- pytorch_examples 是否可达：未发现 `examples/api/operator_api/pytorch_examples` 中存在 `aclnnScatter` 或 `scatter` 示例入口。
- golden_adapter 是否可达：未发现 `/Users/zzh/Documents/ATK_CIDA-main` 中存在 `aclnnScatter`；ATK 只命中 `aclnnScatterAdd`。
- op_mapper/expansion 是否可达：本次新增 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/scatter.py`，并在 `op_mapper.py` 中加入 `aclnnScatter`/`aclnnInplaceScatter` 等别名。
- 是否仅存在后端 OpType：旧状态下 tilesim 有 `OpType.ScatterElements` 和 `OpType.ScatterNdUpdate`，但没有 torch/golden frontend 路由，不能证明 torch-chain 支持。
- 别名/命名判断：`Scatter`、`aclnnScatter`、`scatter_`、`aclnn_scatter`、`aclnnInplaceScatter`、`aclnn_inplace_scatter` 归一为 `scatter`。

## Golden/示例入口

- tilesim 搜索：
  - `core/common/entity.py` 中存在 `ScatterElements`、`ScatterNdUpdate` 后端枚举。
  - `ops/theoretical_model/vector_fused_op/scatter_elements.py` 是空 DSL 占位；`scatter_nd_update.py` 是 isolated backend 理论模型，不是 torch-chain 入口。
  - `op_mapper.py` 原本只有 `scatter_add` 的直接近似和若干已有 expansion 内部使用 `INDEX_PUT`。
- ATK_CIDA 搜索：只发现 `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/index/aclnnScatterAdd`，没有 `aclnnScatter` 主接口 golden。
- 本地 CANN 搜索：
  - `/Users/zzh/Documents/ops-nn/index/scatter_elements_v2/docs/aclnnScatter&aclnnInplaceScatter.md`
  - `/Users/zzh/Documents/ops-nn/index/scatter_elements_v2/op_api/aclnn_scatter.cpp`
  - `/Users/zzh/Documents/ops-nn/index/scatter_elements_v2/op_api/aclnn_scatter.h`

## tilesim 当前建模数学语义

旧状态：

- `aclnnScatter` 未在 `ATEN_ALIASES` 中注册。
- `scatter` 未在 `DIRECT_MAP` 或 `EXPANSIONS` 中注册。
- 后端虽然出现 `ScatterElements`/`ScatterNdUpdate` 名字，但前端不可达；其中 `ScatterElements` 理论 DSL 还是空实现。

本次新增：

```text
COPY -> INDEX_PUT
```

数学含义：

```text
out = copy(self)
out.scatter_(dim, index, src, reduce)
```

其中 `reduce=0` 记录为 `reduction=none, accumulate=False`；`reduce=1` 记录为 `reduction=add, accumulate=True`；`reduce=2/3/4/5` 会记录 `mul/max/min/mean` attrs，但当前没有精确低阶 scatter-reduce 建模。

## CANN 源码核心数学语义

CANN 文档给出的 3D 示例：

```text
self[index[i][j][k]][j][k] += src[i][j][k]  # dim == 0 && reduction == 1
self[i][index[i][j][k]][k] *= src[i][j][k]  # dim == 1 && reduction == 2
self[i][j][index[i][j][k]] = src[i][j][k]   # dim == 2 && reduction == 0
```

核心限制：

- `self`、`index`、`src` 维度数量相同。
- `index.size(d) <= src.size(d)`。
- 当 `d != dim` 时，`index.size(d) <= self.size(d)`。
- `dim` 范围为 `[-self.dim(), self.dim()-1]`。
- `index` 的 `dim` 维值范围在 `[0, self.size(dim)-1]`。
- `reduce` 编码：`0 none`、`1 add`、`2 mul`，host 源码还保留实验性的 `3 max`、`4 min`、`5 mean`。

host 关键分支：

- 非 inplace `aclnnScatter` 会在输出不同 buffer 时先复制 `self`，再 scatter。
- 空 `index` 快路径直接 ViewCopy `self`。
- 可能走 `ScatterElementsNoTranspose`、`ScatterAddWithSorted`、`ScatterUpdate`、普通 `ScatterElements` 等分支。
- 某些路径会做 `Transpose`、`LinearIndex`、BF16/UINT8 cast、AICORE/AICPU 分支选择。

## 差异分析
- 差异等级：旧状态 `P3`，后端名字存在但 torch-chain 不可达；显式 `aclnnScatter` 会 unsupported。
- 缺失语义：缺少 `dim/index/src/reduce` 的 scatter write 路由，缺少非 inplace copy 初始化，缺少 reduce 模式记录。
- 对建模的影响：完全 unsupported 会漏掉 scatter 型数据写入；直接用 `scatter_add` 或 `ScatterNdUpdate` 都会混淆语义。本次 `COPY -> INDEX_PUT` 能覆盖 replace/add 主路径的主要数据搬运，但不能精确覆盖 duplicate-index 顺序、mul/max/min/mean reduce 和 CANN 分支。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/scatter.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：`COPY -> INDEX_PUT`
- 兼容性说明：
  - `scatter_` 与 `aclnnInplaceScatter` 也归一到 `scatter`；如果输出名与输入 `self` 相同，expansion 可跳过 `COPY`，只保留 `INDEX_PUT`。
  - `reduce=0/1` 的主语义通过 `INDEX_PUT` 的 `accumulate` 和 `reduction` attrs 表达。
  - `reduce=2/3/4/5` 只记录 attrs，不等价于精确 scatter-mul/max/min/mean。

## 新老建模对比
- shape/dtype/attrs：smoke 使用 `self=(3,4) FP32`，`index=(3,2) INT64`，`src=(3,2) FP32`，`out=(3,4) FP32`，`dim=1`，`reduce=1`。
- 旧建模链路：无 torch-chain 入口；仅有不可达的后端枚举/理论模型。
- 旧建模 latency：未运行；旧链路 unsupported。
- 新建模链路：`COPY -> INDEX_PUT`。
- 新建模 latency：未运行完整 tilesim workload；本轮只验证 mapper expansion smoke。

## 结论/待确认

本次将 `aclnnScatter` 从 torch-chain 缺失补成 approximate composite expansion。主路径可以表达非 inplace `self` 初始化和按 `dim/index` 写入 `src` 的成本；`reduce=add` 通过 `INDEX_PUT(accumulate=True)` 表达，`reduce=none` 通过 `accumulate=False` 表达。

残余风险是 duplicate index 的写入顺序、`mul/max/min/mean` reduce、`ScatterAddWithSorted`/`ScatterUpdate`/`NoTranspose` 分支、`LinearIndex`、transpose 和 dtype cast 没有精确展开。若后续 workload 依赖这些分支，需要再细化专门的 scatter-reduce 或 sorted-scatter 模型。

验证：

```text
/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/scatter.py core/frontend/adaptor/pytorch/expansions/__init__.py core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py
通过

direct smoke:
scatter
COPY -> INDEX_PUT
reduce=1, reduction=add, accumulate=True
通过

/opt/anaconda3/envs/ZZH/bin/python -m pytest tests/ut/tools/pt_to_ir/test_op_mapper.py -q
失败：No module named pytest
```
