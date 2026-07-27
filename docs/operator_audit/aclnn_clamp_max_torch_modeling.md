# aclnnClampMax Torch Modeling Audit

## 通路结论
- 通路分类：`op_mapper reachable`。本次修改前，`torch.clamp_max` 导出的 `clamp_max` 是 `unsupported`；本次新增 `EXPANSIONS["clamp_max"]` 后可达。
- `pytorch_examples` 是否可达：未找到直接样例；`examples/api/operator_api/pytorch_examples` 中没有 `clamp_max` 或 `aclnnClampMax` 专用示例。
- `golden_adapter` 是否可达：未找到 `aclnnClampMax` 专用 golden_adapter。ATK_CIDA 中只命中几个 `MethodTorchClampMaxApi`/`ClampMaxAclnnApi` 类名，但文件路径和实际内容是 `aclnnInplaceBitwise*`，属于命名残留，不能作为 ClampMax golden 入口。
- `op_mapper/expansion` 是否可达：已可达。`torch.clamp(x, max=...)` 原本导出为 `clamp`，已有 `TileOpCode.MINS` 路径；`torch.clamp_max(...)` 导出为 `clamp_max`，本次新增专用 expansion。
- 是否仅存在后端 `OpType`：否。`ClipByValueV2` backend OpType 存在，但它是双边界 clip 的理论模型，不等同于 torch-chain 的 `clamp_max` 覆盖。
- 别名/命名判断：`aclnnClampMax` 对应 PyTorch/ATen 的 `clamp_max`，语义是 `out = min(self, max)`。`torch.clamp(x, max=v)` 和 `torch.clamp_max(x, v)` 在 export 中不是同一个 op 名，前者为 `clamp`，后者为 `clamp_max`。

## Golden/示例入口

用 `torch.export` 实测：

- `torch.clamp(x, max=1.5)` 导出为 `aten.clamp.default`，tilesim 节点名/规范 op 为 `clamp`，kwargs 包含 `max=1.5`。
- `torch.clamp_max(x, 1.5)` 导出为 `aten.clamp_max.default`，tilesim 节点名/规范 op 为 `clamp_max`，kwargs 包含 `max=1.5`。
- `torch.clamp_max(x, limit_tensor)` 导出为 `aten.clamp_max.Tensor`，tilesim 节点名/规范 op 为 `clamp_max`，输入为 `x` 和 `limit_tensor`。

ATK_CIDA 本地没有找到可靠的 `aclnnClampMax` case。`/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/math/aclnnInplaceBitwiseOrScalar/execute_aclnnInplaceBitwiseOrScalar.py` 和同类 bitwise 文件中虽然出现 `ClampMaxAclnnApi` 类名，但实际 `__call__` 执行 `torch.bitwise_or` 或 `torch.bitwise_and`，不应纳入 ClampMax 语义判断。

## tilesim 当前建模数学语义

修改前：

- `clamp` 已是 composite expansion，`max` 上界走 `TileOpCode.MINS`，`min` 下界走 `TileOpCode.MAXS`，见 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/clamp.py:16` 到 `:30`。
- `clamp_max` 没有出现在 `DIRECT_MAP` 或 `EXPANSIONS`，`classify_op("clamp_max")` 返回 `None`，strict mode 下报 `Unsupported PyTorch op: 'clamp_max'`。

修改后：

- scalar 上界：`clamp_max(x, max_scalar)` 降为 `TileOpCode.MINS`，即 `out = min(x, scalar)`。
- tensor 上界：`clamp_max(x, max_tensor)` 降为 `TileOpCode.MIN`，即 `out = elementwise_min(x, max_tensor)`。
- 新入口见 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/clamp.py:33` 到 `:41`。

## CANN 源码核心数学语义

本地 `/Users/zzh/Documents/ops-nn` 和 `/Users/zzh/Documents/ops-transformer` 未找到直接名为 `aclnnClampMax` 的 op_api/kernel 源码。因此这里采用两层证据：

- API/ATen 语义：`ClampMax`/`torch.clamp_max` 是只带上界的 clamp，公式为 `out_i = min(self_i, max)` 或 `out_i = min(self_i, max_i)`。
- 本地 CANN minimum kernel 旁证：`foreach_minimum_scalar` 的普通 kernel 使用 `Mins(dstLocal, srcLocal, scalarValue, ...)`，见 `/Users/zzh/Documents/ops-nn/foreach/foreach_minimum_scalar/op_kernel/foreach_minimum_scalar.cpp:24` 到 `:29`；arch35 SIMT kernel 明确实现 NaN-propagating minimum，且 `min(+0.0, -0.0) = -0.0`，见 `/Users/zzh/Documents/ops-nn/foreach/foreach_minimum_scalar/op_kernel/arch35/foreach_minimum_scalar_simt.h:61` 到 `:96`。

PyTorch 本地 smoke 也验证：`torch.clamp_max([nan, -0.0, +0.0, 2.0], 0.0)` 与 `torch.minimum(x, tensor(0.0))`、`torch.clamp(x, max=0.0)` 结果一致，均传播 NaN 并保留 `-0.0`。

## 差异分析
- 差异等级：修改前为 `P3`。核心数学很简单，已有 `MINS/MIN` basic ops 可表达；真正缺口是 `clamp_max` op 名没有入口，导致 torch-chain 中 `torch.clamp_max` strict 失败。
- 缺失语义：缺少 `clamp_max` 到 `MINS/MIN` 的 frontend lowering；不是后端 costmodel 缺失。
- 对建模的影响：`torch.clamp(x, max=...)` 可跑，但用户/ATK 侧如果用 `torch.clamp_max` 或 NPU `aclnnClampMax` 对应路径，tilesim 之前无法覆盖；本次补齐后 scalar/tensor 两种 ATen variant 都能进入 roofline。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/clamp.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：
  - scalar：`MINS`
  - tensor：`MIN`
- 兼容性说明：没有新增 `TileOpCode`，复用已有 `MINS` 和 `MIN`；`clamp` 的双边界路径保持不变。

## 新老建模对比
- shape/dtype/attrs：`shape=(1024,)`，`dtype=fp32`；scalar case 为 `max=1.5`，tensor case 为 `limit.shape=(1024,)`。
- 旧建模链路：`unsupported`，`classify_op("clamp_max") -> None`，strict mode 报 `Unsupported PyTorch op: 'clamp_max'`。
- 旧建模 latency：无，旧通路不可达。
- 新建模链路：
  - scalar：`ALLOC -> MINS -> STORE`
  - tensor：`ALLOC -> ALLOC -> MIN -> STORE`
- 新建模 latency：
  - scalar：`0.016396396396396395 us`
  - tensor：`0.016576576576576577 us`

## 结论/待确认

结论：`aclnnClampMax` 的 torch-chain 直接对应 `clamp_max`，修改前 tilesim 不支持该 ATen 名；本次已补齐为 semantic expansion。scalar 上界用 `TileOpCode.MINS`，tensor 上界用 `TileOpCode.MIN`，数学语义与 PyTorch `clamp_max`/`minimum` 一致。

待确认：本地未找到直接 `aclnnClampMax` CANN kernel 源码，源码语义主要由 ATen 语义和本地 CANN `Minimum/ForeachMinimum` kernel 旁证推断。在线公开检索也未找到可用的直接 kernel 源码引用，命中内容主要是通用 ACLNN 动态加载封装；本地 `/Users/zzh/Documents/ops-math` 不存在。
