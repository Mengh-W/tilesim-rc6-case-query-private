# aclnnTopK Torch Modeling Audit

## 通路结论

- 通路分类：`op_mapper reachable`。
- pytorch_examples 是否可达：未找到专门的 `torch.topk` 示例；但 PyTorch adaptor 直接支持 canonical op `topk`。
- golden_adapter 是否可达：未找到 ATK_CIDA exact golden。`/Users/zzh/Documents/ATK_CIDA-main/ascend`、`/Users/zzh/Documents/ATK_CIDA-main/gdd` 中只命中 MoE 相关变量名 `topk`，没有 `aclnnTopk`/`aclnnTopK` golden 入口。
- op_mapper/expansion 是否可达：可达。`/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:199` 将 `topk` 直接映射到 `TileOpCode.TOPK`。
- 是否仅存在后端 OpType：否。torch route 已可达；另有 `/Users/zzh/Documents/tilesim/core/common/entity.py:231` 的 `OpType.TopKV2 = ({"TopKV2", "TopK"}, CoreType.AIV)`，但本轮 torch 链实际走的是 `TileOpCode.TOPK` direct mapping。
- 别名/命名判断：CANN 源码文件使用 `aclnnTopk` 大小写；用户给出的 `aclnnTopK` 与其语义对应。MoE `MoeGatingTopK`、`TopKTopPSample`、`ApplyTopKTopP` 不是本算子。

## Golden/示例入口

本轮没有找到 ATK_CIDA exact golden。tilesim torch 链通过 `topk` direct mapping 可达：

```text
classify_op("topk") -> OpKind.DIRECT
map_op("topk").tile_op -> TileOpCode.TOPK
```

修改前 `topk` 不在 `APPROX_DIRECT_OPS` 中，因此 `map_op("topk")` 会返回 `support_level="semantic"`。这和当前成本模型的粗粒度程度不一致。

修改后：

```text
classify_op("topk") -> OpKind.DIRECT
map_op("topk").tile_op -> TileOpCode.TOPK
map_op("topk").support_level -> "approx"
map_op("topk").approx_reason -> "coarse model: top-k values and indices as TOPK, without dim/k/largest/sorted branch costs"
```

## tilesim 当前建模数学语义

torch adaptor 当前把 `topk` 降成单个 `TileOpCode.TOPK`：

- `op_mapper.py:199`：`"topk": TileOpCode.TOPK`。
- `op_mapper.py:70`：本轮新增 approximate reason。
- `/Users/zzh/Documents/tilesim/core/backend/tile_op_costmodel/plain_ops/vec_op.py:181` 将 `TileOpCode.BITSORT`、`TileOpCode.TOPK`、`TileOpCode.SORT_INDICES` 共用 `plain_bitsort`。
- `plain_bitsort` 的成本模型取 `input_tile.shape[-1]` 作为 `sort_size`，按 32 元 bitonic sort block 和 4 路 merge stage 估算 cycles。

这说明当前模型是可用的 top-k/sort 类成本代理，但不是完整语义建模：

- 没有读取 `k`，不能体现 `k << dim_size` 与 `k ~= dim_size` 的成本差异。
- 没有读取 `dim`，默认按最后一维估算。
- 没有区分 `largest=True/False`。
- 没有区分 `sorted=True/False`。
- 没有表达非尾轴 `Transpose -> TopK -> Transpose`。
- 没有表达 CANN 中 `Sort`、`SortAndTopK`、radix TopK、copy shortcut、indices cast 等分支。
- 两输出语义由 PyTorch graph/shape 侧承接，backend cost 侧没有分别建模 values 和 indices 的写回成本。

## CANN 源码核心数学语义

本轮使用本地 `/Users/zzh/Documents/ops-nn/index/gather_elements/op_api/aclnn_topk.cpp` 作为 CANN 来源，未做在线搜索。`/Users/zzh/Documents/ops-math` 在本机不存在；本算子本体未在 `ops-transformer` 中找到。

`/Users/zzh/Documents/ops-nn/index/gather_elements/op_api/aclnn_topk.cpp:123` 校验 `dim` 和 `k`：

- 0 维 tensor 下 `dim` 只能为 `0` 或 `-1`。
- 非 0 维 tensor 下 `dim` 需在 `[-rank, rank-1]`。
- `dim` 会通过 `MakeWrapDim` 规范化负轴。
- `k` 需满足 `0 <= k <= self.size(dim)`。

`/Users/zzh/Documents/ops-nn/index/gather_elements/op_api/aclnn_topk.cpp:153` 校验 dtype：

- `values` dtype 跟随 `self`。
- `indices` dtype 为 `INT64`。
- 输入 dtype 支持范围按平台变化，包含常见浮点和整数类型，部分平台支持 `BF16/UINT*`。

`/Users/zzh/Documents/ops-nn/index/gather_elements/op_api/aclnn_topk.cpp:643` 的 ACLNN 入口为：

```c++
aclnnTopkGetWorkspaceSize(self, k, dim, largest, sorted, valuesOut, indicesOut, workspaceSize, executor)
```

核心分支：

- 先对输入做 `Contiguous`，再规范化 `positiveDim` 和 `lastDim`。
- `IsTopkAxisOneCopy` 和 `IsTopKCopy` 下走 copy/indices 生成快捷路径。
- `IsTopKUseNoTranspose` 为真时，直接 `l0op::Topk(selfCast, k, positiveDim, largest, sorted, indicesDType, ...)`。
- 非尾轴通常先 `Transpose` 到尾轴，执行 `Sort`、`SortAndTopK`、radix TopK 或 `Topk`，再把 values/indices 转回原轴顺序。
- 尾轴场景也会按 `k`、`sorted`、dtype、shape 选择 `Sort`、`SortAndTopK`、radix TopK 或 `Topk`。
- 最后校验输出 shape，将 values 写入 `valuesOut`，indices 必要时 cast 到 `INT64` 后写入 `indicesOut`。

因此 CANN 的数学语义是沿指定 `dim` 选出 `k` 个最大或最小元素，返回 `values` 与原轴上的 `indices`；`sorted` 控制返回的 top-k 是否排序。实现成本则高度依赖 `k/dim/largest/sorted/dtype/shape/platform`。

## 差异分析

- 差异等级：`P2`。当前 `TileOpCode.TOPK` 能表达 top-k 类算子的大方向，torch route 可达；但成本粒度过粗，且此前误标为 `semantic`。
- 缺失语义：`k` 成本影响、指定 `dim`、`largest`、`sorted`、非尾轴 transpose、full-sort/copy/radix/sort-and-topk 分支、indices cast/writeback。
- 对建模的影响：对常见最后一维 top-k 可作为粗略 latency proxy；对非尾轴、小 `k`、`sorted=False`、`k==dim_size`、大 shape radix TopK 等场景可能偏差明显。将支持等级标成 `approx` 能避免上层误认为它是完整语义/成本建模。

## 修改方案

- 修改文件：`/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`。
- 新 op chain：仍为 `TOPK`。
- 兼容性说明：不改变 `DIRECT_MAP`，不改变 graph lowering，不影响 `classify_op("topk") == OpKind.DIRECT`。只在 `APPROX_DIRECT_OPS` 中增加 `topk` 的 coarse reason，使 `map_op("topk")` 返回 `support_level="approx"`。

本轮修改：

```python
"topk": "coarse model: top-k values and indices as TOPK, without dim/k/largest/sorted branch costs",
```

## 新老建模对比

- shape/dtype/attrs：未指定具体 shape；语义参数为 `self, k, dim, largest, sorted`，输出为 `values, indices`。
- 旧建模链路：`topk -> TileOpCode.TOPK`，`support_level="semantic"`。
- 旧建模 latency：未跑具体 shape；成本函数为 `plain_bitsort`。
- 新建模链路：`topk -> TileOpCode.TOPK`，`support_level="approx"`，附带 coarse reason。
- 新建模 latency：不变。只修正支持等级标注，不改变成本公式。

## 结论/待确认

`aclnnTopK` 在 tilesim torch chain 中已经可达，当前单个 `TileOpCode.TOPK` 模型可作为 top-k/sort 类粗粒度成本代理。本轮没有重写建模，只修正 `op_mapper` 的支持等级：从隐式 `semantic` 改为明确 `approx`。

后续若要进一步逼近 CANN，需要让 `TOPK` 成本模型至少读取 `k` 和 `dim`，并区分 `sorted=False`、`k==dim_size` full sort/copy、非尾轴 transpose、radix TopK、SortAndTopK 等分支。

验证记录：

- `rg` 搜索 tilesim PyTorch examples、PyTorch adaptor、`core/common/entity.py`、`ops/theoretical_model`、`core/backend/tile_op_costmodel`。
- `rg` 搜索 ATK_CIDA，未找到 exact golden。
- 读取本地 CANN `/Users/zzh/Documents/ops-nn/index/gather_elements/op_api/aclnn_topk.cpp`。
- `/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/op_mapper.py` 通过。
- direct smoke 确认 `classify_op("topk") == OpKind.DIRECT`，`map_op("topk").tile_op == TileOpCode.TOPK`，`support_level == "approx"`。
- 未运行 `pytest`；当前环境此前已确认缺少 `pytest`。
