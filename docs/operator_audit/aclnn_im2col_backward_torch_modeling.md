# aclnnIm2colBackward Torch Modeling Audit

## 通路结论
- 通路分类：修改前为 `golden_adapter reachable` 但 torch direct `col2im` 为 `unsupported`；修改后为 `op_mapper reachable`，通过 `col2im` composite expansion 可达。
- pytorch_examples 是否可达：未发现 dedicated `pytorch_examples/test_atk_im2col_backward.py`。
- golden_adapter 是否可达：ATK_CIDA golden 源 `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/conversion/aclnnIm2colBackward/execute_aclnnIm2colBackward.py:44` 直接调用 `torch.ops.aten.col2im(...)`。
- op_mapper/expansion 是否可达：修改前 `classify_op("col2im")` 为 `None`，strict 模式报 `Unsupported PyTorch op: 'col2im'`；修改后 `classify_op("col2im") == OpKind.COMPOSITE`。
- 是否仅存在后端 OpType：否。tilesim 后端已有 `TileOpCode.INDEX_PUT` 的理论成本路径，可作为 scatter/scatter-add 的基础；问题在 torch frontend 缺少 `col2im` 入口。
- 别名/命名判断：`aclnnIm2colBackward` 在 ATK_CIDA golden 中对应 PyTorch `aten.col2im`，`torch.export` 规范名就是 `col2im`，无需新增 `ATEN_ALIASES`。

## Golden/示例入口

ATK_CIDA 的 `aclnnIm2colBackward` golden 位于 `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/conversion/aclnnIm2colBackward/execute_aclnnIm2colBackward.py:13`，参数 `inputSize/kernelSize/dilation/padding/stride` 转为 tuple 后，在 `:44` 调用：

```python
torch.ops.aten.col2im(
    gradOutput,
    inputSize,
    kernelSize,
    dilation,
    padding,
    stride,
)
```

本地验证中，`torch.ops.aten.col2im.default(x, [8,8], [3,3], [1,1], [1,1], [2,2])` 导出为单个 `col2im` 节点：

- 输入 `(2,27,16) fp16` 输出 `(2,3,8,8)`。
- 输入 `(27,16) fp16` 输出 `(3,8,8)`。

这里 `27 = C * kH * kW = 3 * 3 * 3`，`16 = im2col` 输出窗口数。

## tilesim 当前建模数学语义

修改前：

- `op_mapper.py` 没有 `col2im` direct map 或 expansion。
- `torch.export` 可以捕获 `col2im` 节点及 attrs：`output_size/kernel_size/dilation/padding/stride`，但 IR build 在 strict 模式失败。
- 后端已有 `INDEX_PUT` 近似 scatter 写路径，但没有 torch frontend 到 `INDEX_PUT` 的 `col2im` 降解。

修改后：

- 新增 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/col2im.py:49`，注册 `@register_expansion("col2im")`。
- expansion 解析 `output_size/inputSize`、`kernel_size/kernelSize`、`dilation`、`padding`、`stride`。
- 在缺少 `node.output_shapes` 时，按输入 rank 推导输出 shape：
  - 2D 输入 `(C*kH*kW, L)` 输出 `(C, H, W)`。
  - 3D 输入 `(N, C*kH*kW, L)` 输出 `(N, C, H, W)`。
- 新 op chain：`VEC_DUP -> INDEX_PUT(accumulate=True)`。

数学语义抽象为：

- 先对输出图像做 `zero fill`。
- 对每个窗口位置 `(oh, ow)`、kernel 位置 `(kh, kw)`：
  - `h = oh * stride_h - padding_h + kh * dilation_h`
  - `w = ow * stride_w - padding_w + kw * dilation_w`
  - 若 `(h,w)` 在 `output_size` 内，则 `out[..., c, h, w] += col[..., c*kH*kW + kh*kW + kw, oh*outW + ow]`

## CANN 源码核心数学语义

未在本机 `/Users/zzh/Documents/ops-nn`、`/Users/zzh/Documents/ops-transformer` 或公开 `ops-math` 主 `conversion/im2col` 目录中找到 exact `aclnnIm2colBackward` op_api 源码。ATK_CIDA golden 使用 PyTorch `aten.col2im`，语义足够明确；同时，公开 `ops-math` experimental `Col2Im` 提供了同类 CANN 实现作为交叉验证。本轮使用的公开副本来自 `https://gitcode.com/Linjx0/ops-math.git`，放在 `/private/tmp/ops-math-im2col-audit`。

`/private/tmp/ops-math-im2col-audit/experimental/conversion/col2_im/README.md` 描述：

- 输入列矩阵 shape 为 `(N, C*kH*kW, L)` 或 `(C*kH*kW, L)`。
- 输出图像 shape 为 `(N, C, H, W)` 或 `(C, H, W)`。
- `col2im` 是 `im2col` 的反向/逆向重组；重叠窗口位置需要累加。

同目录测试 golden `/private/tmp/ops-math-im2col-audit/experimental/conversion/col2_im/tests/ut/op_kernel/col2_im_data/gen_data.py:27` 到 `:55` 清楚写出：

- `cols.reshape(N, C, kernel_h, kernel_w, L)`
- 初始化 `output = zeros((N, C, height, width))`
- 对每个窗口位置取 patch，然后 `output[:, :, h:h+kernel_h, w:w+kernel_w] += patch`

kernel 入口 `/private/tmp/ops-math-im2col-audit/experimental/conversion/col2_im/op_kernel/col2_im.cpp:31` 到 `:44` 根据 dtype 选择 `Col2Im<float>` 或 `Col2Im<half>` 并执行 `op.Process()`。这确认它不是 gather 读取，而是写回图像并处理重叠累加。

## 差异分析
- 差异等级：P0/P2/P3。P0 是 direct `col2im` 原先 unsupported；P3 是 golden 已有 direct ATen 入口但 torch mapper 无入口；P2 是新实现只用 `INDEX_PUT` 近似 scatter-add 成本，未展开具体 index generation/atomic add/tiling。
- 缺失语义：修改前缺少 `output_size/kernel_size/dilation/padding/stride` 的反向滑窗投影、输出清零、重叠累加。
- 对建模的影响：修改前 ATK_CIDA direct golden 无法走 strict torch-chain；修改后可运行，但 latency 仍不是 exact CANN kernel 模型。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/col2im.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：`VEC_DUP -> INDEX_PUT(accumulate=True, scatter_mode="col2im")`
- 兼容性说明：只新增 `col2im` expansion，不新增 opcode，不触碰 engineering model。`INDEX_PUT` config 保留完整 attrs，便于后续细化为显式 `RANGE/index arithmetic/INDEX_PUT` 或专门 theoretical `col2im` cost path。

## 新老建模对比
- shape/dtype/attrs：`gradOutput=(2,27,16) fp16`，`inputSize=(8,8)`，`kernelSize=(3,3)`，`dilation=(1,1)`，`padding=(1,1)`，`stride=(2,2)`，输出 `(2,3,8,8)`。
- 旧建模链路：`col2im` unsupported。
- 旧建模 latency：不可用，strict 模式报 `Unsupported PyTorch op: 'col2im'`。
- 新建模链路：`VEC_DUP -> INDEX_PUT(accumulate=True, scatter_mode="col2im")`。
- 新建模 latency：3D 输入 `(2,27,16)` 为 `0.013187 us`；2D 输入 `(27,16)` 为 `0.013164 us`。

## 结论/待确认

`aclnnIm2colBackward` 的 torch-chain direct 路径原先缺失。本轮依据 ATK_CIDA golden 的 `aten.col2im`、PyTorch 导出语义，以及公开 `ops-math` experimental `Col2Im` 的 zero-init + overlap add 语义，补了保守的 `col2im -> VEC_DUP -> INDEX_PUT(accumulate=True)` expansion。

这个修改是近似建模，不是 exact CANN kernel 成本模型。因为没有找到 exact `aclnnIm2colBackward` 的 op_api/kernel 源码，报告和 mapper 都明确标为 `support_level="approx"`；后续若获得正式 CANN 源码，可以进一步检查 dtype 分支、padding/dilation/stride 边界和 overlap-add 具体调度。
