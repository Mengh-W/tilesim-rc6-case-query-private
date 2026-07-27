# aclnnReplicationPad3dBackward Torch Modeling Audit

## 通路结论
- 通路分类：`op_mapper reachable`。PyTorch export 可产生 `aten::replication_pad3d_backward.default`，tilesim 规范名为 `replication_pad3d_backward`。
- pytorch_examples 是否可达：没有独立 example 文件；本轮用原生 `torch.ops.aten.replication_pad3d_backward.default` 构造了 direct smoke。
- golden_adapter 是否可达：未找到 exact `aclnnReplicationPad3dBackward` golden。ATK_CIDA 的 `aclnnReplicationPad3d` forward case 标记了部分 tensor `backward=true`，但没有独立 backward API/golden 路径，不能视为 exact backward golden。
- op_mapper/expansion 是否可达：可达。修补前 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:65` 和 `:165` 将 `replication_pad3d_backward` 作为 `TileOpCode.PAD` approximation；修补后移除该 direct map，改由 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/replication_pad3d.py:136` 到 `:180` 的 composite expansion 覆盖。
- 是否仅存在后端 OpType：否。没有 exact fused `ReplicationPad3dBackward` backend `OpType`；当前通过已有 `TileOpCode.VEC_DUP`、`RANGE`、`SUBS`、`MINS`、`MAXS`、`INDEX_PUT` 组合建模。
- 别名/命名判断：本轮关注的是 backward `aten::replication_pad3d_backward(Tensor grad_output, Tensor self, SymInt[6] padding) -> Tensor`，不要和 forward `ReplicationPad3d` 的 `GATHER` 路线混为一谈。

## Golden/示例入口

ATK_CIDA 搜索没有找到 exact `aclnnReplicationPad3dBackward` 或 `replication_pad3d_backward` golden。能找到的是 forward：

- `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/conversion/aclnnReplicationPad3d/execute_aclnnReplicationPad3d.py:12` 到 `:35`
- `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/conversion/aclnnReplicationPad3d/aclnnReplicationPad3d_Smoke.json`

因此本轮 backward 数学参考采用 PyTorch 原生 ATen schema：

```text
aten::replication_pad3d_backward(Tensor grad_output, Tensor self, SymInt[6] padding) -> Tensor
```

direct export smoke 中，节点信息为：

```text
op = replication_pad3d_backward
input_shapes = [(1, 2, 7, 11, 9), (1, 2, 4, 4, 6)]
output_shapes = [(1, 2, 4, 4, 6)]
kwargs = {"padding": [1, 2, 3, 4, 1, 2], "_aten_target": "aten.replication_pad3d_backward.default"}
```

## tilesim 当前建模数学语义

修补前：

`replication_pad3d_backward -> TileOpCode.PAD`

这只是 pad-like movement 的 latency approximation。它没有表达 backward 的关键数学语义：forward 中多个 padded 输出坐标可能 clamp 到同一个输入边界坐标，因此 backward 必须把多个 `grad_output` 累加到同一个 `grad_input` 元素。

修补后，新链路为：

`VEC_DUP -> RANGE -> SUBS -> MINS -> MAXS -> RANGE -> SUBS -> MINS -> MAXS -> RANGE -> SUBS -> MINS -> MAXS -> INDEX_PUT(accumulate=True)`

对输入 `self` 的最后三维 `(D, H, W)`，padding `(left, right, top, bottom, front, back)`，以及 `grad_output` 坐标 `(do, ho, wo)`，建模为：

```text
src_d = clamp(do - front, 0, D - 1)
src_h = clamp(ho - top, 0, H - 1)
src_w = clamp(wo - left, 0, W - 1)

grad_input[..., src_d, src_h, src_w] += grad_output[..., do, ho, wo]
```

实现细节：

- `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/replication_pad3d.py:29` 到 `:34` 从第二个输入 `self` 取源 `(D,H,W)`。
- `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/replication_pad3d.py:74` 到 `:108` 在 `grad_output` shape 上生成三轴 clamp 后索引。
- `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/replication_pad3d.py:147` 到 `:155` 先用 `VEC_DUP` 创建 `grad_input` 的 zero buffer。
- `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/replication_pad3d.py:159` 到 `:179` 用 `INDEX_PUT`，并设置 `accumulate=True`、`index_mode="nd"`、`index_rank=3`。

## CANN 源码核心数学语义

本地 `/Users/zzh/Documents/ops-nn` 和 `/Users/zzh/Documents/ops-transformer` 未找到 `aclnnReplicationPad3dBackward` 或 `replication_pad3d_backward` kernel/host source。

在线搜索也未找到可直接核对的官方 backward 源码页面。由于 backward 公式是 forward `ReplicationPad3d` 的标准梯度，且 PyTorch ATen 数值 smoke 可直接验证，本轮按理论梯度建模：

- forward：`out[..., do, ho, wo] = self[..., clamp(do-front), clamp(ho-top), clamp(wo-left)]`
- backward：对所有映射到同一源坐标的 `grad_output` 做 sum accumulation。

这个规则也解释了为什么单个 `PAD` 不能作为语义模型：它最多表示一次输出形状搬运，无法表达 many-to-one 的边界梯度累加。

## 差异分析
- 差异等级：修补前为 `P0/P1`。`PAD` approximation 没有输出值级 backward 公式，且漏掉边界 many-to-one accumulation。修补后降为 `P2`：数学语义可表达，但 `INDEX_PUT` 的 atomic/scatter 冲突、真实访存模式和 CANN tiling 未细化。
- 缺失语义：修补前缺 `zero-init`、三轴 clamp index、scatter-add accumulation；修补后仍缺具体 kernel tiling、atomic 冲突成本、连续/非连续输入分支。
- 对建模的影响：旧模型容易低估或误表征 backward；新模型把 backward 的核心数据流和输出累加关系纳入 tilesim。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/replication_pad3d.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
  - `/Users/zzh/Documents/tilesim/docs/operator_audit/aclnn_replication_pad3d_backward_torch_modeling.md`
- 新 op chain：`VEC_DUP -> 3 * (RANGE -> SUBS -> MINS -> MAXS) -> INDEX_PUT(accumulate=True)`。
- 兼容性说明：只改变 `replication_pad3d_backward`，forward `replication_pad3d` 的 `GATHER` expansion 保持不变；generic `pad`、`replication_pad1d/2d` 和其他 layout op 不受影响。

## 新老建模对比
- shape/dtype/attrs：`grad_output=(1,2,7,11,9) fp16`，`self=(1,2,4,4,6) fp16`，`padding=[1,2,3,4,1,2]`。
- 旧建模链路：`PAD`，`support_level="approx"`，`approx_reason="latency approximation: backward indexed accumulation"`。
- 旧建模 latency：`1897.8792341848011 us`，这是修补前 direct smoke 记录。
- 新建模链路：`VEC_DUP -> RANGE -> SUBS -> MINS -> MAXS -> RANGE -> SUBS -> MINS -> MAXS -> RANGE -> SUBS -> MINS -> MAXS -> INDEX_PUT`。
- 新建模 latency：`213975.2252252252 us`，`skipped_ops=[]`。该值更高是因为模型显式计入了三份输出形状 index 生成和 scatter-add。

## 结论/待确认

`aclnnReplicationPad3dBackward` 原先不是 route missing，而是 route 可达但建模明显不正确：单个 `PAD` 无法表示边界复制反传的 many-to-one 累加。本轮已做最小理论修补，把它改成基于 forward clamp indices 的 `INDEX_PUT(accumulate=True)`。

待确认项：如果后续找到 CANN backward kernel source 或硬件 trace，应校准 scatter/atomic 冲突和 tiling 成本；当前版本的数学语义已经比旧 `PAD` 代理准确。

## 验证记录
- `py_compile`：`/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/replication_pad3d.py core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py` 通过。
- direct mapper smoke：`classify_op("replication_pad3d_backward") == OpKind.COMPOSITE`，`map_op(...)` 返回 `is_expanded=True`，op chain 为 `VEC_DUP -> 3 * (RANGE -> SUBS -> MINS -> MAXS) -> INDEX_PUT`。
- 数值 smoke：小 shape 上手写 scatter-add 公式与 `torch.ops.aten.replication_pad3d_backward.default` 对比，`allclose=True`，`max_abs_diff=0.0`。
- full `pt_to_roofline` smoke：新链路 strict 模式通过，`skipped_ops=[]`，latency `213975.2252252252 us`。
- pytest：`/opt/anaconda3/envs/ZZH/bin/python -m pytest tests/ut/tools/pt_to_ir/test_op_mapper.py -q` 失败，原因是当前 conda 环境 `No module named pytest`。
- 本地 CANN 源码：未在 `/Users/zzh/Documents/ops-nn`、`/Users/zzh/Documents/ops-transformer` 找到 backward source。
- 在线搜索：执行，但未找到可直接核对的官方 backward 源码页面。
