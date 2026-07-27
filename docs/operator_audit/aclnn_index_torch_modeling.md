# aclnnIndex Torch Modeling Audit

## 通路结论
- 通路分类：`op_mapper reachable`。`torch.export` 的 `aten.index.Tensor` 会归一为 `index`，tilesim 已经通过 `DIRECT_MAP["index"] -> TileOpCode.GATHER` 可达。
- pytorch_examples 是否可达：未发现专门示例；examples 里没有 `aclnnIndex`/`aten.index` 单算子示例。
- golden_adapter 是否可达：未确认可达。本轮没有找到可直接喂入 tilesim golden_adapter 的 ATK_CIDA `aclnnIndex` 精确入口。
- op_mapper/expansion 是否可达：可达，直接映射为 `GATHER`。本轮把该 direct mapping 的 `support_level` 从默认 semantic 修正为 `approx`。
- 是否仅存在后端 OpType：不是仅后端存在。后端确有孤立 `OpType.Index` 理论模型，但 torch chain 实际走的是 `TileOpCode.GATHER` direct path。
- 别名/命名判断：本机 `torch.export` 对 `x[idx]` 产生 `torch.ops.aten.index.Tensor`；`normalize_aten_name("aten.index.Tensor") -> "index"`，无需新增 alias。

## Golden/示例入口

本机 smoke：

```text
torch.export x[idx] -> call_function[target=torch.ops.aten.index.Tensor]
normalize_aten_name("aten.index.Tensor") -> "index"
```

本轮没有把 ATK_CIDA 作为 golden_adapter route 依据。局部搜索中能看到本地 CANN `ops-nn/experimental/index/index/tests` 覆盖了 `aclnnIndex` API/host 测试，但这些不等价于 tilesim 的 golden_adapter 可达。

## tilesim 当前建模数学语义

修改前：

```text
index -> TileOpCode.GATHER
support_level = semantic  # DIRECT_MAP 默认值
```

问题在于 `aclnnIndex` 是 PyTorch advanced indexing 语义，不是单轴普通 gather。直接 `GATHER` 可以代表“按索引读取并物化输出”的主要搬运成本，但缺少多索引 broadcast、元数据、负索引归一化、bool/AICPU 分支等细节。

后端相关实现：

- `/Users/zzh/Documents/tilesim/core/common/entity.py` 中有 `OpType.Index = {"Index"}`。
- `/Users/zzh/Documents/tilesim/ops/theoretical_model/vector_fused_op/index.py` 中的孤立理论模型按 indices/output 搬运量估算。
- `/Users/zzh/Documents/tilesim/core/backend/tile_op_costmodel/theo_tensor_op/vec_op_theo.py` 把 `TileOpCode.GATHER` 建模为 `VCOPY` proxy。

修改后：

```text
index -> TileOpCode.GATHER
support_level = approx
approx_reason = advanced indexing as gather/data movement
```

新老 op chain 没有变化，仍为单个 `GATHER`；变化是把可达语义从“默认精确”改为“明确近似”。

## CANN 源码核心数学语义

本地源码路径：

- `/Users/zzh/Documents/ops-nn/experimental/index/index/README.md`
- `/Users/zzh/Documents/ops-nn/experimental/index/index/op_api/aclnn_index.cpp`
- `/Users/zzh/Documents/ops-nn/experimental/index/index/op_graph/experimental_index_proto.h`
- `/Users/zzh/Documents/ops-nn/experimental/index/index/op_host/index_infershape.cpp`
- `/Users/zzh/Documents/ops-nn/experimental/index/index/op_kernel/index_kernel.h`

CANN 约束与分支：

- `self` dtype 支持浮点、整数、bool 等多种类型，rank 0-8。
- `indices` 为动态输入列表；普通 AICore 路径支持 `INT32`/`INT64`，BOOL 索引走 AICPU 路径。
- `indices` 数量必须在 `[1, self rank]`，普通路径各 index tensor shape 需要可 broadcast。
- aclnn API 会将 `self` 和 `indices` 转连续，生成 `indexed_sizes` 与 `indexed_strides` 元数据。
- 空 tensor、标量单索引、索引数量超过 rank、bool index 等有特殊处理。

AICore kernel 核心公式：

```text
for each outOffset:
    yCoord = decode(outOffset, yShape, yStride)
    srcOffset = 0
    for each xDim:
        if xDim is indexed:
            indexValue = indices[indexOrdinal][broadcastedIndexOffset]
            if indexValue < 0:
                indexValue += xShape[xDim]
            srcOffset += indexValue * indexedStrides[xDim]
        else:
            srcOffset += yCoord[unindexedYDim] * xStride[xDim]
    y[outOffset] = x[srcOffset]
```

如果 indexed dims 为 leading continuous 且 tail size 大于 1，kernel 走块拷贝快路径；否则走逐元素 offset 计算与读写。

## 差异分析
- 差异等级：`P2/P1`。主干搬运成本可由 `GATHER/VCOPY` proxy 表示，但多个语义分支缺失。
- 缺失语义：
  - index tensor broadcast shape 推导与 `indexed_sizes/indexed_strides` 元数据生成。
  - 负索引归一化 `indexValue += dimSize`。
  - leading continuous 块拷贝快路径与 general per-element offset 计算分支。
  - BOOL index、indices 数量超过 self rank、empty/scalar 特殊路径。
  - 孤立 `OpType.Index` 理论模型没有接入 torch `op_mapper` route。
- 对建模的影响：
  - 对普通 INT32/INT64 advanced indexing，单 `GATHER` 能表达一次按索引读取/物化输出的主搬运成本。
  - 对 bool index、复杂 broadcast、多维非连续索引和负索引密集场景，当前模型只能作为粗略近似。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：无新增链路，仍为 `GATHER`。
- 兼容性说明：
  - 不新增 `TileOpCode`，不改后端 costmodel，不触碰 engineering model。
  - 仅把 `index` 加入 `APPROX_DIRECT_OPS`，使 `map_op("index")` 返回 `support_level="approx"` 与明确原因。

## 新老建模对比
- shape/dtype/attrs：`self=(4,3)` fp32，`idx=(2)` int64，`x[idx]`。
- 旧建模链路：`GATHER`。
- 旧建模 latency：未单独采集；旧 route 可运行但默认标为 semantic。
- 新建模链路：`GATHER`。
- 新建模 latency：未变化；support level 变为 `approx`。

## 验证

已运行：

```text
/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py
```

结果：通过。

直接 smoke：

```text
normalize_aten_name("aten.index.Tensor") -> "index"
classify_op("index") -> OpKind.DIRECT
map_op("index").tile_op -> GATHER
map_op("index").support_level -> approx
```

结果：通过。

未运行 pytest：当前 conda 环境 `/opt/anaconda3/envs/ZZH/bin/python` 缺少 `pytest`，报错 `No module named pytest`。

## 结论/待确认

`aclnnIndex` 在 torch chain 中已经可达，主链为 `index -> TileOpCode.GATHER`。这与 CANN AICore 主干“根据索引计算源 offset 并搬运输出”的核心行为方向一致，因此本轮不新增 expansion。

但原先默认 `semantic` 过强；CANN `Index` 包含 broadcast、多维高级索引、负索引、bool/AICPU、empty/scalar 和块拷贝快路径等分支，单 `GATHER/VCOPY` 只能作为近似。因此本轮的实际修正是把 `index` 标为 `approx`，并在测试和报告中明确边界。
