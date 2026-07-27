# aclnnAvgpool3d Torch Modeling Audit

## 通路结论

- 通路分类：修改前 `unsupported`，修改后 `op_mapper reachable`。
- pytorch_examples 是否可达：没有专门的 `avg_pool3d` forward 示例；已有 `avg_pool3d_backward_case.py` 只覆盖 backward。
- golden_adapter 是否可达：未找到 ATK_CIDA exact golden。窄搜 `/Users/zzh/Documents/ATK_CIDA-main/ascend`、`/Users/zzh/Documents/ATK_CIDA-main/gdd` 只命中 `AdaptiveAvgPool3dBackward`，没有普通 `aclnnAvgPool3d` forward。
- op_mapper/expansion 是否可达：修改前 `classify_op("avg_pool3d")` 为 `None`；修改后 `classify_op("avg_pool3d") == OpKind.COMPOSITE`。
- 是否仅存在后端 OpType：否。tilesim 里没有独立 `OpType.AvgPool3d` THEO 模型；本轮通过 PyTorch expansion 降到已有 basic ops。
- 别名/命名判断：用户给出的 `aclnnAvgpool3d` 对应 CANN 文档/API `aclnnAvgPool3d`，PyTorch canonical op 为 `avg_pool3d`。

## Golden/示例入口

本轮未找到 ATK_CIDA exact golden，因此用 PyTorch `avg_pool3d` canonical route 加本地 CANN 源码做判断。修改前：

```text
classify_op("avg_pool3d") -> None
```

修改后：

```text
classify_op("avg_pool3d") -> OpKind.COMPOSITE
map_op("avg_pool3d").is_expanded -> True
map_op("avg_pool3d").support_level -> "approx"
op chain -> REDUCE_SUM -> DIVS
```

smoke shape `input=(1,3,8,8,8)`、`kernel_size=(2,2,2)`、`stride=(2,2,2)`、`padding=(0,0,0)`、`output=(1,3,4,4,4)` 下，`DIVS.scalar=8`。

## tilesim 当前建模数学语义

本轮新增 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/pooling.py:36` 的 `avg_pool3d` expansion：

- 参数解析：读取 `kernel_size`、`stride`、`padding`、`ceil_mode`、`count_include_pad`、`divisor_override`，支持 int、长度 1、长度 3 的 tuple/list，以及 stride 为空时默认等于 kernel。
- 新 op chain：

```text
REDUCE_SUM(avg_pool3d_window_sum)
  -> DIVS(out, scalar=divisor_override or kD*kH*kW)
```

- `REDUCE_SUM` 表示每个 3D pooling window 的窗口内求和。
- `DIVS` 表示除以池化 divisor；当 `divisor_override` 为 `None/0` 时使用 `kD*kH*kW`。
- `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:342` 将该 expansion 标为 `support_level="approx"`，原因是没有精确建模边界 divisor、layout transpose 和 CANN tiling 分支。
- `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py:119` 增加 classify 期望，另有 expansion chain 测试覆盖 `REDUCE_SUM -> DIVS` 和 divisor。

这个模型比直接 `REDUCE_SUM` 更接近平均池化数学，但仍是近似：没有为每个输出元素生成窗口 gather/index，也没有对 padding 边界处 `count_include_pad=False` 的动态 divisor 做精确处理。

## CANN 源码核心数学语义

本轮使用本地 `/Users/zzh/Documents/ops-nn/pooling/avg_pool3_d`，未做在线搜索。

`/Users/zzh/Documents/ops-nn/pooling/avg_pool3_d/docs/aclnnAvgPool3d.md:18` 给出输出 shape 公式：

```text
Dout = floor((Din + 2*padding[0] - kernelSize[0]) / stride[0] + 1)
Hout = floor((Hin + 2*padding[1] - kernelSize[1]) / stride[1] + 1)
Wout = floor((Win + 2*padding[2] - kernelSize[2]) / stride[2] + 1)
```

当 `ceilMode=true` 且 `(Dout - 1) * stride[0] >= Din + padding[0]` 时，`Dout` 需要减 1；`H/W` 同理。

核心数学公式：

```text
out(N,C,d,h,w) =
  1 / (kD*kH*kW) *
  sum_{kd=0..kD-1} sum_{kh=0..kH-1} sum_{kw=0..kW-1}
    input(N,C,strideD*d+kd,strideH*h+kh,strideW*w+kw)
```

接口 `/Users/zzh/Documents/ops-nn/pooling/avg_pool3_d/docs/aclnnAvgPool3d.md:49`：

```c++
aclnnAvgPool3dGetWorkspaceSize(
  self, kernelSize, stride, padding,
  ceilMode, countIncludePad, divisorOverride,
  out, workspaceSize, executor)
```

约束：

- `self/out` dtype 支持 `FLOAT32/FLOAT16/BFLOAT16`，部分 Atlas 推理系列不支持 `BFLOAT16`。
- `self/out` 为 4D 或 5D，shape 需匹配输出公式。
- `kernelSize` 长度为 1 或 3，值大于 0 且不超过对应 DHW 输入维。
- `stride` 长度为 0、1 或 3；长度 0 时等于 kernel。
- `padding` 长度为 1 或 3，范围为 `[0, kernelSize/2]`。
- `countIncludePad` 控制平均时是否包含 padding 0。
- `divisorOverride` 非 0 时作为平均除数。

`/Users/zzh/Documents/ops-nn/pooling/avg_pool3_d/op_api/aclnn_avgpool3d.cpp:116` 的 `PoolingOutShape` 与文档公式一致；`:150` 后校验输出 shape；`:320` 的 `BuildAvgPool3dGraph` 会把 4D reshape 到 5D，按场景选择 `NCDHW` 或 `NDHWC`，必要时 `Transpose`，再调用 `l0op::AvgPool3D`；`:391` 是 ACLNN workspace 入口。

## 差异分析

- 差异等级：修改前为 `P3/P0`，因为 torch route 缺失且无后端模型；修改后为 `P2`，已有近似数学链路但成本和边界语义仍粗。
- 缺失语义：精确窗口 gather/index、padding 边界、`count_include_pad=False` 的动态 divisor、`ceilMode` 输出边界、4D reshape、NCDHW/NDHWC transpose、big-kernel/global-pool/RegBase 分支、CANN tiling 分支。
- 对建模的影响：对于常见无 padding、`count_include_pad=True`、固定 kernel divisor 的 forward avg pool3d，`REDUCE_SUM -> DIVS` 可以表达主要数学和成本轮廓；对于 padding 边界、非默认 divisor、layout 分支和大 kernel 场景，latency 和微操作数量会偏粗。

## 修改方案

- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/pooling.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
  - `/Users/zzh/Documents/tilesim/docs/operator_audit/aclnn_avgpool3d_torch_modeling.md`
- 新 op chain：`REDUCE_SUM -> DIVS`。
- 兼容性说明：复用已有 `TileOpCode.REDUCE_SUM` 和 `TileOpCode.DIVS`，不新增 backend opcode，不触碰工程模型。`avg_pool3d_backward` 原 expansion 不变。

## 新老建模对比

- shape/dtype/attrs：smoke 使用 `input=(1,3,8,8,8)`、`output=(1,3,4,4,4)`、`dtype=float16`、`kernel_size=(2,2,2)`、`stride=(2,2,2)`、`padding=(0,0,0)`。
- 旧建模链路：`unsupported`，`classify_op("avg_pool3d") -> None`。
- 旧建模 latency：无。
- 新建模链路：`avg_pool3d -> REDUCE_SUM -> DIVS`，`support_level="approx"`。
- 新建模 latency：未跑完整 tilesim latency；本轮只做 mapper smoke 和 py_compile。

## 结论/待确认

`aclnnAvgPool3d` 原本在 tilesim torch chain 中不支持。本轮基于 CANN 明确的窗口平均池化语义，新增了保守的 PyTorch expansion，把 forward `avg_pool3d` 降到 `REDUCE_SUM -> DIVS`，并明确标注为近似建模。

后续如果要继续提高精度，需要把窗口索引/边界 divisor/layout transpose/tiling 分支引入更细的 expansion 或后端 THEO 模型；当前版本先解决 torch route 缺失和主要数学轮廓。

验证记录：

- `rg` 搜索 tilesim PyTorch examples、PyTorch adaptor、`core/common/entity.py`、`ops/theoretical_model`、`core/backend/tile_op_costmodel`。
- `rg` 窄搜 ATK_CIDA，未找到 `aclnnAvgPool3d` exact golden。
- 读取本地 CANN `/Users/zzh/Documents/ops-nn/pooling/avg_pool3_d/docs/aclnnAvgPool3d.md` 和 `op_api/aclnn_avgpool3d.cpp`。
- `/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/pooling.py core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py` 通过。
- direct smoke 确认 `classify_op("avg_pool3d") == OpKind.COMPOSITE`，`map_op("avg_pool3d")` 展开为 `REDUCE_SUM -> DIVS`，`DIVS.scalar=8`。
- 未运行 `pytest`；当前环境此前已确认缺少 `pytest`。
