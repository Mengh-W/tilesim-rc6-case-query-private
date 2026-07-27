# aclnnIm2col Torch Modeling Audit

## 通路结论
- 通路分类：修改前为 `golden_adapter reachable` 但 torch direct `im2col` 为 `unsupported`；修改后为 `op_mapper reachable`，通过 `im2col` composite expansion 可达。
- pytorch_examples 是否可达：未发现 dedicated `pytorch_examples/test_atk_im2col.py`；但 `torch.nn.functional.unfold` 和 direct `torch.ops.aten.im2col.default` 在 `torch.export` 中都会导出为 `im2col`。
- golden_adapter 是否可达：ATK_CIDA golden 源 `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/conversion/aclnnIm2col/executor_method_torch_Im2col.py:33` 直接调用 `torch.ops.aten.im2col(input_self, input_kernelSize, input_dilation, input_padding, input_stride)`。
- op_mapper/expansion 是否可达：修改前 `classify_op("im2col")` 为 `None`，strict 模式报 `Unsupported PyTorch op: 'im2col'`；修改后 `classify_op("im2col") == OpKind.COMPOSITE`。
- 是否仅存在后端 OpType：否。tilesim 后端已有 `TileOpCode.GATHER` 的理论成本路径，可作为 indexed materialization 的基础；问题在 torch frontend 缺少 `im2col` 入口。
- 别名/命名判断：`torch.nn.functional.unfold(...)` 和 `torch.ops.aten.im2col.default(...)` 都规范化为 `im2col`，无需新增 `ATEN_ALIASES`。

## Golden/示例入口

ATK_CIDA 的 `aclnnIm2col` golden 位于 `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/conversion/aclnnIm2col/executor_method_torch_Im2col.py:10`，参数从 `kernelSize/dilation/padding/stride` 转为 Python tuple 后，在 `:33` 调用：

`torch.ops.aten.im2col(input_self, input_kernelSize, input_dilation, input_padding, input_stride)`。

本地验证中：

- direct `aten.im2col.default(x, [3,3], [1,1], [1,1], [2,2])` 导出节点名为 `im2col`。
- `torch.nn.functional.unfold(x, kernel_size=(3,3), dilation=(1,1), padding=(1,1), stride=(2,2))` 也导出为同一个 `im2col` 节点。
- 样例 shape `self=(2,3,8,8) fp16` 输出为 `(2,27,16)`，其中 `27 = C * kH * kW`，`16 = outH * outW = 4 * 4`。

## tilesim 当前建模数学语义

修改前：

- `op_mapper.py` 没有 `im2col` direct map 或 expansion。
- `torch.export` 可以捕获 `im2col` 节点及 attrs：`kernel_size/dilation/padding/stride`，但 IR build 在 strict 模式失败。
- 后端 `core/backend/tile_op_costmodel/theo_tensor_op/vec_op_theo.py` 已把 `TileOpCode.GATHER` 建模为 output-size `VCOPY`，但没有 torch frontend 到 `GATHER` 的 im2col 降解。

修改后：

- 新增 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/im2col.py:65`，注册 `@register_expansion("im2col")`。
- expansion 解析 `kernel_size/kernelSize`、`dilation`、`padding`、`stride`，并在缺少 `node.output_shapes` 时按 CANN/PyTorch 公式推导 3D/4D 输出 shape。
- 新建模链路为单个 `TileOpCode.GATHER`：
  - `gather_mode="im2col"`
  - `kernel_size=(kH,kW)`
  - `dilation=(dH,dW)`
  - `padding=(pH,pW)`
  - `stride=(sH,sW)`
  - `boundary_mode="zero"` 当 padding 非 0，否则为 `valid`
- `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py` 对 `im2col` 返回 `support_level="approx"`，因为当前 cost model 没有展开 index generation、padding copy 和 CANN kernel tiling 分支。

## CANN 源码核心数学语义

本机没有 `/Users/zzh/Documents/ops-math` 目录；本轮从公开 `ops-math` 副本拉取到 `/private/tmp/ops-math-im2col-audit`，其文档指向官方源码 `https://gitcode.com/cann/ops-math/tree/master/conversion/im2col`。

CANN 文档 `/private/tmp/ops-math-im2col-audit/conversion/im2col/docs/aclnnIm2col.md:18` 到 `:25` 描述：

- 对 `(N,C,H,W)` 或 `(C,H,W)` 输入，从空间维度抽取滑动 `kernel_size` 窗口。
- 每个窗口展平为列，输出 shape 为 4D 输入时 `(N, C * prod(kernel_size), L)`，3D 输入时 `(C * prod(kernel_size), L)`。
- `L = prod_d floor((spatial_size[d] + 2 * padding[d] - dilation[d] * (kernel_size[d] - 1) - 1) / stride[d] + 1)`。

CANN op_api `/private/tmp/ops-math-im2col-audit/conversion/im2col/op_api/aclnn_im2col.cpp:103` 到 `:139` 检查输出 shape：

- 3D 输入输出 `{C * kH * kW, outH * outW}`。
- 4D 输入输出 `{N, C * kH * kW, outH * outW}`。

同一文件 `/private/tmp/ops-math-im2col-audit/conversion/im2col/op_api/aclnn_im2col.cpp:242` 到 `:291` 的执行流程：

- `Contiguous(self)`
- 3D 输入先 `UnsqueezeNd(axis=0)`
- `ReFormat(..., FORMAT_NCHW)`
- padding 从 `(pH,pW)` 扩成 `{pH,pH,pW,pW}`
- `l0op::Im2col(...)`
- 3D 输入再 `SqueezeNd(axis=0)`
- `ReFormat`、`Cast` 到 `out` dtype，最后 `ViewCopy`

kernel 侧 `/private/tmp/ops-math-im2col-audit/conversion/im2col/op_kernel/im2col_apt.cpp:146` 到 `:165` 标注为 `KERNEL_TYPE_AIV_ONLY`，并按 `SIMT`、`NCHW CutNC`、`NCHW CutHW`、`NHWC` 等分支执行。具体 gather cut kernel 中可见 `CalcOneUBIdxAndGather` 等索引/gather 路径。

## 差异分析
- 差异等级：P0/P2/P3。P0 是 direct `im2col` 原先 unsupported；P3 是 golden 已有 direct ATen 入口但 torch mapper 无入口；P2 是新实现只按 output-size `GATHER/VCOPY` 估算，成本粒度仍粗。
- 缺失语义：修改前缺少 `kernel_size/dilation/padding/stride` 的滑窗抽取、3D/4D 输出 shape、padding 置零边界语义。
- 对建模的影响：修改前 ATK_CIDA direct golden 或用户写 `F.unfold` 都无法走 strict torch-chain；修改后可运行，但不能代表 CANN AIV kernel 的 exact tiling、SIMT/NCHW/NHWC 分支、index 生成开销或 padding data-copy 微操作。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/im2col.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：`GATHER(gather_mode="im2col")`
- 兼容性说明：只新增 `im2col` expansion，不新增 opcode，不触碰 engineering model。`GATHER` 的 config 保留完整 attrs，便于后续如果要细化成 `RANGE -> index arithmetic -> GATHER/PAD` 或专门 `IM2COL` cost path。

## 新老建模对比
- shape/dtype/attrs：`self=(2,3,8,8) fp16`，`kernel_size=(3,3)`，`dilation=(1,1)`，`padding=(1,1)`，`stride=(2,2)`，输出 `(2,27,16)`。
- 旧建模链路：`im2col` unsupported。
- 旧建模 latency：不可用，strict 模式报 `Unsupported PyTorch op: 'im2col'`。
- 新建模链路：`GATHER(gather_mode="im2col", boundary_mode="zero")`。
- 新建模 latency：direct `aten.im2col` 为 `0.000803 us`；`torch.nn.functional.unfold` 导出的同一节点也是 `0.000803 us`。

## 结论/待确认

`aclnnIm2col` 的 torch-chain direct 路径原先缺失。本轮依据 ATK_CIDA golden、CANN 文档和公开 `ops-math` 源码，补了一个保守的 `im2col -> GATHER` expansion，使 direct `aten.im2col` 和 `F.unfold` 能进入 tilesim。

这个修改不是精确 kernel 成本模型：它保留数学 attrs 和输出 shape，但成本仍是现有 `GATHER` 的 output-size `VCOPY` 近似。后续若要提高 P2 粒度，可以把它继续拆成显式 `RANGE/index arithmetic/boundary SELECT/GATHER`，或新增专门的 theoretical im2col cost path。
