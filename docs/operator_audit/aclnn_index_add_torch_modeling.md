# aclnnIndexAdd Torch Modeling Audit

## 通路结论
- 通路分类：修改前为 `op_mapper reachable`，但建模不完整；修改后仍为 `op_mapper reachable`，通过 `index_add` composite expansion 可达。
- pytorch_examples 是否可达：未发现专门示例；examples 中没有 `aclnnIndexAdd`/`index_add` 单算子示例。
- golden_adapter 是否可达：未确认可达。本轮没有找到可直接喂入 tilesim golden_adapter 的 ATK_CIDA `aclnnIndexAdd` 精确入口。
- op_mapper/expansion 是否可达：修改前 `index_add/index_add_` 直接映射到 `TileOpCode.INDEX_PUT`；修改后 `index_add_ -> index_add`，`index_add` 走 expansion。
- 是否仅存在后端 OpType：否。`TileOpCode.INDEX_PUT` 后端已有成本模型，torch route 可达。
- 别名/命名判断：本机 `torch.export(torch.index_add(...))` 产生 `aten.index_add.default`；`index_add_` 已通过 `ATEN_ALIASES` 归一到 `index_add`。

## Golden/示例入口

本机 smoke：

```text
torch.export torch.index_add(x, 0, idx, src, alpha=2)
-> call_function[target=torch.ops.aten.index_add.default]
args = (x, 0, idx, src), kwargs = {alpha: 2}
```

本地 CANN 测试 golden：

- `/Users/zzh/Documents/ops-nn/index/inplace_index_add/tests/assets/golden.py`

核心 golden：

```text
tensor_x = torch.from_numpy(x).clone()
tensor_x.index_add_(axis, tensor_index, tensor_src, alpha=alpha_value)
return tensor_x
```

## tilesim 当前建模数学语义

修改前：

```text
index_add -> INDEX_PUT
index_add_ -> INDEX_PUT
support_level = semantic  # DIRECT_MAP 默认值
```

问题：

- `INDEX_PUT` 只表达 indexed write/update，没有显式建模 `self` 初值保留。
- 漏掉 `source * alpha`。
- 没有标记 accumulate/add 语义。
- `index_add_` 是 in-place add，重复 index 需要累加；直接 `INDEX_PUT` 容易被误读成覆盖写。

修改后：

```text
index_add/index_add_ -> COPY -> optional MULS/MUL -> INDEX_PUT(accumulate=True)
support_level = approx
```

无 tensor alpha、`alpha=2` 的链路：

```text
COPY -> MULS -> INDEX_PUT
```

`alpha=1` 时跳过缩放：

```text
COPY -> INDEX_PUT
```

语义：

```text
out = copy(self)
scaled_source = source * alpha
out.index_put_(dim, index, scaled_source, accumulate=True)
```

这比旧的单 `INDEX_PUT` 更接近 `self.index_add_(dim, index, source, alpha)`。

## CANN 源码核心数学语义

本地源码路径：

- `/Users/zzh/Documents/ops-nn/index/inplace_index_add/op_graph/inplace_index_add_proto.h`
- `/Users/zzh/Documents/ops-nn/index/inplace_index_add/op_api/inplace_index_add.cpp`
- `/Users/zzh/Documents/ops-nn/index/inplace_index_add/op_host/arch35/inplace_index_add_base_tiling.cpp`
- `/Users/zzh/Documents/ops-nn/index/inplace_index_add/op_kernel/arch35/inplace_index_add_determinstic_notquant.h`
- `/Users/zzh/Documents/ops-nn/index/inplace_index_add/tests/assets/golden.py`

CANN proto 语义：

- `var`: 输入/输出，dtype 支持 float/int/bool/bf16 等。
- `indices`: `INT32`/`INT64`，1D。
- `updates`: dtype 与 `var` 一致。
- `alpha`: 可选 tensor，dtype 与 `var` 一致，作为 updates 缩放因子。
- `axis`: required attr。
- 约束：`updates` 与 `var` 除 axis 维外 shape 相同；`indices` 长度等于 `updates` 的 axis 维；indices 非负且不能超过 `var` 对应 axis 范围。
- proto 明确兼容 PyTorch `index_add_`。

CANN kernel 主要逻辑：

```text
if alpha exists:
    updates_out = updates * alpha
else:
    updates_out = updates

SetAtomicAdd()
for each pre-axis slice and index i:
    out_offset = (..., indices[i], ...)
    var[out_offset] += updates_out[source_offset]
SetAtomicNone()
```

不同 tiling 分支包括 deterministic、SIMD、SIMT、sort、quant/non-quant 等，核心都是按 indices 把 updates 累加到 var。

## 差异分析
- 差异等级：修改前 `P0/P1`，核心 `alpha` 和累加语义缺失；修改后为 `P1/P2` 近似。
- 缺失语义：
  - 重复 index 的确定性顺序、sort 分支和 atomic add 微观成本没有精确建模。
  - SIMD/SIMT/deterministic/quant tiling 分支没有区分。
  - CANN AICPU fallback、dtype 特化、负/越界 index 检查没有建模。
  - in-place aliasing 副作用仅用 `COPY` + `INDEX_PUT(accumulate=True)` 近似。
- 对建模的影响：
  - 新链路能表达 `self` 初始化、`source * alpha` 和 indexed accumulate 三个关键步骤。
  - 对重复 index、确定性模式和大规模 sort/atomic 冲突场景，latency 仍是近似。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/index_add.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：

```text
COPY -> optional MULS/MUL -> INDEX_PUT(accumulate=True)
```

- 兼容性说明：
  - 不新增 `TileOpCode`，不改后端 costmodel，不触碰 engineering model。
  - `index_add` 从 `DIRECT_MAP` 移到 expansion；`index_add_` 仍归一到 `index_add`，并且 expansion 也注册了 `index_add_` 以防未归一化调用。
  - `map_op("index_add")` 返回 `support_level="approx"`。

## 新老建模对比
- shape/dtype/attrs：`self=(4,3)` fp32，`index=(2)` int64，`source=(2,3)` fp32，`dim=0`，`alpha=2`。
- 旧建模链路：`INDEX_PUT`。
- 旧建模 latency：未单独采集；旧 route 可运行但语义漏掉 `self` copy 和 `alpha`。
- 新建模链路：

```text
COPY -> MULS -> INDEX_PUT
```

- 新建模 latency：未运行端到端 latency；本轮验证到 op chain 生成层。

## 验证

已运行：

```text
/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/index_add.py core/frontend/adaptor/pytorch/expansions/__init__.py core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py
```

结果：通过。

直接 smoke：

```text
normalize_aten_name("index_add_") -> "index_add"
classify_op("index_add") -> OpKind.COMPOSITE
map_op("index_add") -> support_level="approx"
op chain -> COPY -> MULS -> INDEX_PUT
INDEX_PUT config -> accumulate=True, dim=0, scatter_mode="index_add"
```

结果：通过。

未运行 pytest：当前 conda 环境 `/opt/anaconda3/envs/ZZH/bin/python` 缺少 `pytest`，报错 `No module named pytest`。

## 结论/待确认

`aclnnIndexAdd`/CANN `InplaceIndexAdd` 修改前在 tilesim torch chain 中虽然可达，但单 `INDEX_PUT` 建模过粗且漏掉关键数学语义。本轮改为 `COPY -> optional source*alpha -> INDEX_PUT(accumulate=True)`，更符合 PyTorch `index_add_` 和 CANN kernel 的核心公式。

剩余风险主要在重复 index 的 atomic/sort/deterministic 分支、dtype 特化、AICPU fallback 和 in-place alias 副作用；这些仍需后续更细的 backend/tiling 模型才能精确。
