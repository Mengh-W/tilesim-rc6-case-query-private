# aclnnMoeTokenPermute Torch Modeling Audit

## 通路结论
- 通路分类：`golden_adapter reachable`。tilesim 没有 exact `aclnnMoeTokenPermute`/`MoeTokenPermute` op_mapper 或后端 `OpType`，但 ATK_CIDA 的 Python golden 能通过 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/golden_adapter.py` 进入 torch/export/IR 路线。
- pytorch_examples 是否可达：未在 `/Users/zzh/Documents/tilesim/examples/api/operator_api/pytorch_examples` 找到直接示例。
- golden_adapter 是否可达：可达。ATK_CIDA 入口是 `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/moe/aclnnMoeTokenPermute/function_aclnn_moe_token_permute_api.py:10` 到 `:52`，`api_type` 为 `function_aclnn_moe_token_permute_api`。
- op_mapper/expansion 是否可达：exact op 名称不可达；分解后的 PyTorch 节点可达。本轮补齐 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:71` 和 `:176` 的 `sort -> TileOpCode.SORT_INDICES`，使 ATK golden 中的 stable sort 不再被 lenient mode 跳过。
- 是否仅存在后端 OpType：否。`rg` 未在 `/Users/zzh/Documents/tilesim/core` 和 `/Users/zzh/Documents/tilesim/ops/theoretical_model` 找到 `MoeTokenPermute` 相关 `OpType` 或 theoretical model。
- 别名/命名判断：CANN 侧 canonical 名称为 `aclnnMoeTokenPermute` / `MoeTokenPermute`；不要和 `MoeTokenPermuteGrad`、`MoeTokenPermuteWithEp`、`MoeTokenPermuteWithRoutingMap` 混用。

## Golden/示例入口

ATK_CIDA golden 在 `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/moe/aclnnMoeTokenPermute/function_aclnn_moe_token_permute_api.py:18` 到 `:35` 给出非 padded 模式的 torch 参考实现：

- 若 `indices.dim() == 1`，`topK = 1`；否则 `topK = indices.size(1)`。
- `flatten_indices = indices.view(-1)`。
- `sorted_indices = torch.argsort(flatten_indices, stable=True)`。
- `sorted_indices1 = torch.argsort(sorted_indices, stable=True)`。
- 若 `numOutTokensOptional` 非 `None` 且不为 0，则 `sorted_indices = sorted_indices[:numOutTokensOptional]`。
- `s_k = sorted_indices // topK`。
- `permuted_tokens = tokens.index_select(0, s_k)`。
- 输出 `(permuted_tokens, sorted_indices1.to(torch.int32))`。

`paddedModeOptional=True` 的 ATK 分支在同文件 `:14` 到 `:20` 是 `tokens.index_select(dim=0, index=indices.view(-1))` 并原样返回 `indices`，但 CANN 文档当前写明 padded mode 暂不支持，因此本轮以 `paddedMode=false` 为主。

## tilesim 当前建模数学语义

exact `MoeTokenPermute` 没有独立建模。torch/golden 路线依赖普通 PyTorch 节点组合：

- `view/flatten/slice/getitem` 是 metadata。
- `argsort` 映射为 `TileOpCode.SORT_INDICES`，见 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:175`。
- 本轮新增 `sort` 映射为 `TileOpCode.SORT_INDICES`，见 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:176`。这是 coarse cost model，表示 `torch.sort` 的 values+indices 排序成本。
- `floor_divide` 映射为 `TileOpCode.DIV`。
- `index_select` 映射为 `TileOpCode.GATHER`，见 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:167`。
- `to(torch.int32)` 由 IR builder 建成 `CAST`。

修补前，ATK golden smoke 在 lenient mode 中出现 `Skipping unsupported op 'sort'`，导致至少一个排序节点没有进入成本模型；修补后，同一 strict smoke 不再有 skipped op。

当前新建模链可概括为：

`SORT_INDICES -> SORT_INDICES -> DIV -> GATHER -> CAST`

其中 `SORT_INDICES` 表示 stable argsort/sort 的排序成本，`DIV` 表示 `sorted_indices // topK`，`GATHER` 表示按 `s_k` 从 `tokens` 取行，`CAST` 表示 `sortedIndicesOut` 从 `INT64` 转为 CANN 要求的 `INT32`。

## CANN 源码核心数学语义

本地 CANN 源码路径为 `/Users/zzh/Documents/ops-transformer/moe/moe_token_permute`。

文档 `/Users/zzh/Documents/ops-transformer/moe/moe_token_permute/docs/aclnnMoeTokenPermute.md:18` 到 `:43` 描述核心公式：

- `paddedMode=false` 时，`sortedIndicesFirst = argSort(flatten(Indices))`。
- `sortedIndicesOut = argSort(sortedIndicesFirst)`。
- `permuteTokensOut[sortedIndicesOut[i]] = tokens[i // topK]`。
- `paddedMode=true` 时文档给出 `permuteTokensOut[i] = tokens[indices[i]]`、`sortedIndicesOut = indices`，但同时标注暂不支持。

shape/dtype 约束在同文档 `:96` 到 `:153`：

- `tokens` 维度要求 `>=2`，第一维为 `num_tokens`，dtype 支持 `FLOAT16`、`BFLOAT16`、`FLOAT32`。
- `indices` 为 1D 或 2D，dtype 支持 `INT32`、`INT64`；非 padded 模式下 shape 为 `(num_tokens)` 或 `(num_tokens, topK)`。
- `numOutTokens` 为整数，`0` 表示不删除 token，正数表示保留排序后前 `numOutTokens` 个，负数按负切片索引处理。
- `permuteTokensOut` 第一维为 `min(num_tokens * topK, numOutTokens)` 的规范化结果，其他维乘积等于 `tokens` 除第一维外的乘积，dtype 跟随 `tokens`。
- `sortedIndicesOut` 为 1D，shape 为 `(num_tokens * topK)`，dtype 为 `INT32`。

host infer shape 在 `/Users/zzh/Documents/ops-transformer/moe/moe_token_permute/op_host/moe_token_permute_infershape.cpp:46` 到 `:68` 设置 `sortedIndicesOut` 长度为 `N * topK`，并将 `permuteTokensOut` 的第 0 维设为归一化后的 `outTokens`；`:73` 到 `:79` 设置输出 dtype 为 `tokens` dtype 和 `INT32`。

tiling 侧 `/Users/zzh/Documents/ops-transformer/moe/moe_token_permute/op_host/moe_token_permute_tiling.cpp:279` 到 `:350` 校验 `paddedMode == false`、`indices` rank 为 1/2、`tokens.shape[0] == indices.shape[0]`、`topK <= 512`、`totalLength < 16777215`，并把 `numOutTokens <= 0` 解释为 `numOutTokens + totalLength` 后 clamp 到 `[0, totalLength]`。

kernel `/Users/zzh/Documents/ops-transformer/moe/moe_token_permute/op_kernel/moe_token_permute.cpp:29` 到 `:42` 的 `GENERAL_OP_IMPL` 展示主链路：

`MoeSort* -> MoeSort* -> MoeindexCopy*`

第一轮排序处理 `indices`，第二轮排序得到反向/排名关系，再由 `MoeindexCopyOp` 拷贝 token。`/Users/zzh/Documents/ops-transformer/moe/moe_token_permute/op_kernel/moe_index_copy.h:120` 到 `:130` 显示 index copy 核心：按 `indicesLocal` 中的目标位置把每个 token 行写到 `dstGm[indicesValue * cols]`；有 `numOutTokens` 时在 `:122` 到 `:126` 只写 `indicesValue < numOutTokens` 的行。

另一个 host wrapper 分支在 `/Users/zzh/Documents/ops-transformer/moe/moe_token_permute/op_host/op_api/aclnn_moe_token_permute.cpp:46` 到 `:84`：regbase 平台会转调 `MoeInitRoutingV2`，并显式 `Contiguous` 输入、`ViewCopy` 输出。该分支不改变本轮关注的排序/索引复制数学语义。

## 差异分析
- 差异等级：修补前为 `P1`。入口可达，但 `sort` 未建模会漏掉核心排序语义和主要成本。修补后降为 `P2`：主公式的排序、索引除法、行 gather 和输出 cast 已进入模型，但仍是 coarse model，没有复刻 CANN 的多核/单核 tiling、VBS/VMS/MrgSort 细节、`numOutTokens` 条件写回微结构和 regbase `MoeInitRoutingV2` 分支。
- 缺失语义：修补后仍缺少 exact fused op 身份、`paddedMode=true` 报错分支、`topK <= 512`/`totalLength < 16777215` 约束建模、负 `numOutTokens` 的 shape 分支细节、CANN sorting workspace 和核间同步成本。
- 对建模的影响：普通 ATK_CIDA 非 padded golden 已可严格跑通，且不再跳过 `sort`；但把它视为 “PyTorch 分解链成本代理” 更准确，不能说 tilesim 已有 exact `MoeTokenPermute` fused theoretical model。

## 修改方案
- 修改文件：`/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`、`/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`、本报告。
- 新 op chain：`SORT_INDICES -> SORT_INDICES -> DIV -> GATHER -> CAST`。
- 兼容性说明：只新增 PyTorch `sort` direct mapping 到既有 `TileOpCode.SORT_INDICES`，并添加分类/映射单测；不新增 `MoeTokenPermute` exact `OpType`，不触碰工程模型，不改变 `argsort`、`index_select`、`CAST` 既有行为。

## 新老建模对比
- shape/dtype/attrs：ATK case 0，`tokens=(1,1) fp32`，`indices=(1) int64`，`numOutTokensOptional=5`，`paddedModeOptional=false`。
- 旧建模链路：golden_adapter 可导入，但 `sort` 在 lenient mode 被跳过；实际计入链路缺少至少一个排序节点。
- 旧建模 latency：`0.0207 us`。
- 新建模链路：`sort`/`argsort` 都进入 `SORT_INDICES`，strict mode 无 skipped op。
- 新建模 latency：`0.0359 us`。

另一个手写非 padded smoke：`tokens=(4,8) fp16`，`indices=(4,2) int64`，`numOutTokens=0`，`paddedMode=false`。导出记录为：

- `argsort -> SORT_INDICES`
- `argsort -> SORT_INDICES`
- `floor_divide -> DIV`
- `index_select -> GATHER`

该 smoke 的新建模 latency 为 `0.06733108108108107 us`，`skipped_ops=[]`。

## 结论/待确认

`aclnnMoeTokenPermute` 的 ATK_CIDA golden 路线是可达的，但修补前 tilesim 会漏掉 `sort`，因此旧建模不完整。本轮做了最小修补：把 `torch.sort` 接到已有 `TileOpCode.SORT_INDICES`，让 golden 中的排序核心不再被跳过。

待确认项：如果后续要覆盖真实 fused ACLNN 身份、`paddedMode=true` 的错误/未来支持分支、或 `numOutTokens`/多核 merge sort 的更细成本，应单独新增 exact composite 或后端 theoretical model；本轮只修 torch golden 分解链路。

## 验证记录
- `rg`：tilesim 前端/后端未找到 exact `MoeTokenPermute`。
- `classify_op`：`MoeTokenPermute`、`aclnnMoeTokenPermute`、`moe_token_permute`、`function_aclnn_moe_token_permute_api` 均为 `None`；`sort`、`argsort`、`index_select` 为 `OpKind.DIRECT`。
- `py_compile`：`/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py` 通过。
- direct smoke：`DIRECT_MAP["sort"] == TileOpCode.SORT_INDICES`、`classify_op("sort") == OpKind.DIRECT`、`map_op("sort").tile_op == TileOpCode.SORT_INDICES` 通过。
- golden smoke：`/opt/anaconda3/envs/ZZH/bin/python examples/api/operator_api/pytorch_examples/golden_main.py --root /Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/moe/aclnnMoeTokenPermute --cases-per-api 1 --strict --output-csv /private/tmp/aclnn_moe_token_permute_golden_strict.csv` 通过，`SUMMARY total=1 ok=1 failed=0`。
- pytest：`/opt/anaconda3/envs/ZZH/bin/python -m pytest tests/ut/tools/pt_to_ir/test_op_mapper.py -q` 失败，原因是当前 conda 环境 `No module named pytest`。
- 在线搜索：未执行；本地 `/Users/zzh/Documents/ops-transformer` 已包含 CANN 文档和源码。
