# aclnnReplicationPad3d Torch Modeling Audit

## 通路结论
- 通路分类：`golden_adapter reachable`。ATK_CIDA 的 `ascend_function_replication_pad3d` 可由 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/golden_adapter.py:741` 到 `:744` 转成 `torch.nn.functional.pad(..., mode="replicate")`，并进入 torch/export/IR 链路。
- pytorch_examples 是否可达：未在 `/Users/zzh/Documents/tilesim/examples/api/operator_api/pytorch_examples` 找到独立手写 example；但 `golden_main.py` 可直接运行 ATK_CIDA 的 ACLNN conversion case。
- golden_adapter 是否可达：可达。ATK_CIDA 入口为 `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/conversion/aclnnReplicationPad3d/execute_aclnnReplicationPad3d.py:12` 到 `:35`，`api_type` 为 `ascend_function_replication_pad3d`。
- op_mapper/expansion 是否可达：可达。`/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:323` 到 `:328` 会把 exported `pad(..., mode="replicate")` 的 3D case，以及 legacy `replication_pad3d` 节点转入 `EXPANSIONS["replication_pad3d"]`。
- 是否仅存在后端 OpType：否。没有 exact fused `ReplicationPad3d` backend `OpType`；当前通过已有 `TileOpCode.RANGE`、`SUBS`、`MINS`、`MAXS`、`GATHER` 组合建模。
- 别名/命名判断：ATK 的 `aclnnReplicationPad3d` 对应 PyTorch `torch.nn.ReplicationPad3d` / `F.pad(..., mode="replicate")`。不要和 `reflection_pad3d`、generic constant `pad` 或 `replication_pad3d_backward` 混用。

## Golden/示例入口

ATK_CIDA 的 forward reference 位于：

`/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/conversion/aclnnReplicationPad3d/execute_aclnnReplicationPad3d.py:27` 到 `:35`

其语义是：

```python
data_padding = torch.nn.ReplicationPad3d(self.padding)
output = data_padding(self.input)
```

ATK smoke case `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/conversion/aclnnReplicationPad3d/aclnnReplicationPad3d_Smoke.json:1` 到 `:80` 使用 `api_type="ascend_function_replication_pad3d"`，首个 case 的输入为 `int64`、shape `(16, 16, 20, 17)`，padding 由 6 个整数组成。

本轮 strict smoke：

```bash
/opt/anaconda3/envs/ZZH/bin/python examples/api/operator_api/pytorch_examples/golden_main.py \
  --root /Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/conversion/aclnnReplicationPad3d \
  --cases-per-api 1 --strict \
  --output-csv /private/tmp/aclnn_replication_pad3d_golden_strict.csv
```

通过：`SUMMARY total=1 ok=1 failed=0`，没有 skipped op。

## tilesim 当前建模数学语义

exact fused `ReplicationPad3d` 没有单独 `TileOpCode`，但 forward 已有 semantic composite expansion：

`/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/replication_pad3d.py:66` 到 `:88`

对输入最后三维 `(D, H, W)` 和 padding `(left, right, top, bottom, front, back)`，当前模型构造：

`RANGE -> SUBS -> MINS -> MAXS`

分别生成输出的 `d/h/w` 坐标并计算：

```text
src_d = clamp(out_d - front, 0, D - 1)
src_h = clamp(out_h - top, 0, H - 1)
src_w = clamp(out_w - left, 0, W - 1)
```

最后通过：

```text
GATHER(input, src_d, src_h, src_w)
```

生成输出。整体 op chain 是：

`RANGE -> SUBS -> MINS -> MAXS -> RANGE -> SUBS -> MINS -> MAXS -> RANGE -> SUBS -> MINS -> MAXS -> GATHER`

因此对应的逐元素数学语义为：

```text
out[..., d, h, w] =
    input[..., clamp(d - front, 0, D - 1),
             clamp(h - top, 0, H - 1),
             clamp(w - left, 0, W - 1)]
```

`_input_spatial_shape()` 取输入最后三维，支持 rank 4 或 5；前置 batch/channel 维保持不变。`_padding()` 支持一个整数扩展成 6 个值，或显式 6-value padding。输出 shape 由 exporter 提供的 `shape_expr` 承载。

`/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:323` 到 `:328` 特判 `pad(..., mode="replicate")`，避免把它误落到 generic `TileOpCode.PAD`。普通 constant padding 仍保持 direct `PAD`，见同文件 `:159` 到 `:160` 和 `:330` 到 `:338`。

成本层面，`RANGE` 在 `/Users/zzh/Documents/tilesim/core/backend/tile_op_costmodel/plain_ops/vec_op.py:145` 到 `:160` 以对输出 tensor 的一次 vector pass 建模；`GATHER` 在 `/Users/zzh/Documents/tilesim/core/backend/tile_op_costmodel/theo_tensor_op/vec_op_theo.py:46` 到 `:92` 以 `VCOPY` 代理，因此这是语义正确、成本较粗的理论模型。

## CANN 源码核心数学语义

本地 `/Users/zzh/Documents/ops-nn` 与 `/Users/zzh/Documents/ops-transformer` 没有找到 `aclnnReplicationPad3d` 的 kernel/host source，因此没有本地 kernel 可进一步查看 tiling 或数据搬运细节。

在线官方 CANN Community Edition 8.5.0.alpha001 文档 `aclnnReplicationPad3d` 给出的接口语义是“使用输入边界填充输入 tensor 的最后三维”：

- `self` shape 支持 4-5 维。
- `padding` 长度为 6，顺序为左、右、上、下、前、后。
- 输出除最后三维以外的维度与输入相同。
- 输出最后三维分别为：

```text
Dout = D + front + back
Hout = H + top + bottom
Wout = W + left + right
```

这与当前 clamp-index 后 ND gather 的公式一致：所有越过左/上/前边界的输出位置读取源坐标 `0`，越过右/下/后边界的输出位置读取源坐标 `D-1/H-1/W-1`。

## 差异分析
- 差异等级：`P2`。
- 缺失语义：forward 输出值、边界复制、padding 顺序和 4D/5D 最后三维规则均已覆盖。未建模的是 CANN kernel 的具体 tiling、连续/非连续输入处理、workspace、以及 gather 的真实随机访存/地址计算开销。
- 对建模的影响：当前 `RANGE + clamp + GATHER` 比单个 `PAD` 更能表达 replication 的边界索引语义；但 `GATHER -> VCOPY` 是成本代理，可能低估不连续访问和三份索引张量生成的真实带宽/访存代价。

`replication_pad3d_backward` 仍在 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:165` 作为 `TileOpCode.PAD` 的 approximation；它是 indexed accumulation，不属于本轮 forward 审计结论。

## 修改方案
- 修改文件：仅新增本报告 `/Users/zzh/Documents/tilesim/docs/operator_audit/aclnn_replication_pad3d_torch_modeling.md`。
- 新 op chain：无。本轮复核后的已有链路为 `3 * (RANGE -> SUBS -> MINS -> MAXS) -> GATHER`。
- 兼容性说明：不修改现有 expansion。`map_op("pad", ...)` 仅在 `mode="replicate"` 且 padding 为 6 项时进入该 semantic expansion；其他 pad mode 保留原有 direct `PAD` 行为。

## 新老建模对比
- shape/dtype/attrs：ATK case 0，输入 `(16, 16, 20, 17) int64`，`padding=(15, 13, 12, 9, 13, 12)`；按 `(left, right, top, bottom, front, back)` 计算，输出 shape 为 `(16, 41, 41, 45)`。
- 旧建模链路：当前工作区在本轮开始前已存在 `3 * (RANGE -> SUBS -> MINS -> MAXS) -> GATHER` expansion；没有可恢复的更早 single-`PAD` latency 记录。
- 旧建模 latency：不可得。本轮未覆盖已有实现，不伪造 old latency。
- 新建模链路：未改动，仍为 `RANGE -> SUBS -> MINS -> MAXS -> RANGE -> SUBS -> MINS -> MAXS -> RANGE -> SUBS -> MINS -> MAXS -> GATHER`。
- 新建模 latency：strict golden case 为 `3.2898648648648656 us`，结果文件为 `/private/tmp/aclnn_replication_pad3d_golden_strict.csv`。

## 结论/待确认

`aclnnReplicationPad3d` 的 forward torch/golden 链路已可达，且现有 tilesim composite expansion 能正确表示最后三维复制边界的索引语义。本轮不需要修改代码。

残余风险是成本精度而非数学语义：当前 `GATHER` 使用 `VCOPY` 代理，且三个 full-output-shape index tensor 的生成未反映实际 kernel 的地址生成与访存融合。若后续有 hardware trace，可用真实 case 校准 `GATHER`/index-generation 的成本；若要审计 backward，则应单独将 `replication_pad3d_backward` 的 indexed accumulation 从单一 `PAD` approximation 细化为 scatter-add 模型。

## 验证记录
- `classify_op("replication_pad3d") == OpKind.COMPOSITE`。
- `map_op("pad", node, ...)` 在 `node.kwargs={"pad": [15,13,12,9,13,12], "mode": "replicate"}` 时返回 `is_expanded=True`。
- direct smoke 输出 op chain 为 `RANGE -> SUBS -> MINS -> MAXS -> RANGE -> SUBS -> MINS -> MAXS -> RANGE -> SUBS -> MINS -> MAXS -> GATHER`，最后一个 op 的 attrs 为 `gather_mode="nd"`、`boundary_mode="replicate"`、`index_rank=3`。
- golden strict smoke：`SUMMARY total=1 ok=1 failed=0`，`skipped_ops=[]`，latency `3.2898648648648656 us`。
- 既有单测覆盖：`/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py:207` 到 `:229` 和 `:531` 到 `:547`。
- pytest：本轮未运行；当前环境此前缺少 `pytest`，且本轮没有修改 Python 代码。
- 在线搜索：执行。在线官方文档用于补充本地未找到的 CANN API 约束；未找到对应本地 kernel source。
