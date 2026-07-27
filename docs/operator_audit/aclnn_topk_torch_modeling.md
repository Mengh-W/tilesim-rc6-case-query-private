# aclnnTopk / aclnnTok Torch Modeling Audit

## 通路结论

- route: `op_mapper reachable` for `torch.topk` and `torch.kthvalue`; `golden_adapter reachable` only for `aclnnKthvalue`.
- reachable from pytorch_examples: no source hit in `/Users/zzh/Documents/tilesim/examples/api/operator_api/pytorch_examples`.
- reachable from golden_adapter: `function_aclnn_kthvalue` is supported; `function_aclnnTopk` / `aclnn_function_topk` is not found in tilesim golden_adapter.
- reachable from op_mapper/expansion: `topk -> TileOpCode.TOPK`, `kthvalue -> TileOpCode.TOPK`.
- backend OpType only: `OpType.TopKV2` exists, but the torch path found here lowers to `TileOpCode.TOPK`, not a direct `TopKV2` theoretical OpType route.
- alias note: exact `aclnnTok` was not found locally. The plausible ordinary-topk name is `aclnnTopk`; if the intended operator is MoE token routing, candidates are `aclnnMoeTokenPermute`, `aclnnMoeTokenUnpermute`, and their grad/routing-map variants, which are different semantics.

## Golden/示例入口

- ATK_CIDA golden has `aclnnKthvalue` under `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/math/aclnnKthvalue`.
- ATK_CIDA did not show ordinary `aclnnTopk`; it did show MoE token permute/unpermute directories.
- Local `ops-nn` has ordinary `aclnnTopk` ST executor under `/Users/zzh/Documents/ops-nn/index/gather_elements/tests/st/aclnnTopk/executor_aclnnTopk.py`; CPU reference calls `torch.topk(x, k, dim, largest, sorted)`, but zeroes returned indices in the executor, so it should not be used as complete index-value golden semantics.
- Local `ops-nn` has `aclnnKthvalue` source under `/Users/zzh/Documents/ops-nn/index/gather_v2/op_api/aclnn_kthvalue.cpp`.

## tilesim 当前建模数学语义

Current torch mapper:

```text
torch.topk     -> TileOpCode.TOPK
torch.kthvalue -> TileOpCode.TOPK
median/nanmedian also reuse TOPK as order-statistic latency approximation
```

Evidence:

- `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:202`
- `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:205`

Golden adapter has a semantic model for `function_aclnn_kthvalue`:

```python
torch.kthvalue(self, int(k), dim=dim, keepdim=keepdim)
```

Evidence:

- shape-only fallback: `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/golden_adapter.py:531`
- semantic model: `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/golden_adapter.py:613`

Backend basic cost for `TileOpCode.TOPK`:

```text
sort_size = input.shape[-1]
row_count = prod(input.shape[:-1])
blocks_per_row = ceil(sort_size / 32)
merge_stages = ceil(log_4(blocks_per_row))
cycles = row_count * blocks_per_row * (VBS32 + merge_stages * VMS4V2) + overhead
```

Evidence: `/Users/zzh/Documents/tilesim/core/backend/tile_op_costmodel/plain_ops/vec_op.py:181`.

Semantic implication: current tilesim `TOPK` is mostly a sort/topk latency model over the last input dimension. It does not explicitly model output shape changes, `dim` not being the last axis, `largest`, `sorted`, index dtype cast, transpose, split, gather, copy, or special copy/full-sort/radix branches.

## CANN 源码核心数学语义

### aclnnTopk

Source: `/Users/zzh/Documents/ops-nn/index/gather_elements/op_api/aclnn_topk.cpp`.

Mathematical result:

```text
values, indices = topk(self, k, dim, largest, sorted)

values shape: self.shape with self.shape[dim] replaced by k
indices shape: same as values
values dtype: self dtype
indices dtype: int64 at API output
```

Major implementation branches:

- Normalize `dim` to `positiveDim`, handle zero-dim tensor by reshape, make input contiguous.
- If `k == axis_len == 1` on RegBase: copy values and output zero indices.
- If `k == axis_len` and `sorted == false` on RegBase: copy full values and synthesize indices by `Arange/Broadcast/Mod/Concat`.
- If supported non-last axis path is profitable: call L0 `Topk` directly on `positiveDim`.
- If `dim` is not last and direct non-transpose path is not used: transpose target axis to last, then compute, then transpose values and indices back.
- For full-sort or large sorted cases: use `Sort`, or `Sort + SplitV(first k)`.
- For radix-supported cases: use `Topk`, then `Sort(values)`, then recover original indices with `GatherElementsV2`.
- Otherwise call L0 `Topk`.
- Finally copy values to output; cast indices to int64 if needed, then copy.

Key evidence:

- main API and shape/dim setup: `/Users/zzh/Documents/ops-nn/index/gather_elements/op_api/aclnn_topk.cpp:643`
- axis-one copy and copy branch: `/Users/zzh/Documents/ops-nn/index/gather_elements/op_api/aclnn_topk.cpp:690`
- no-transpose/direct topk: `/Users/zzh/Documents/ops-nn/index/gather_elements/op_api/aclnn_topk.cpp:715`
- non-last transpose branch: `/Users/zzh/Documents/ops-nn/index/gather_elements/op_api/aclnn_topk.cpp:722`
- sort/sort+topk/radix branches: `/Users/zzh/Documents/ops-nn/index/gather_elements/op_api/aclnn_topk.cpp:733`
- final cast/copy: `/Users/zzh/Documents/ops-nn/index/gather_elements/op_api/aclnn_topk.cpp:816`

### aclnnKthvalue

Source: `/Users/zzh/Documents/ops-nn/index/gather_v2/op_api/aclnn_kthvalue.cpp`.

Mathematical result:

```text
values, indices = kthvalue(self, k, dim, keepdim)

Equivalent to selecting the k-th smallest element along dim.
If keepdim=false, squeeze dim.
values dtype: self dtype
indices dtype: int64
```

Major branches:

- RegBase native path: `KthValue(x, k, positiveDim)` directly for last axis or supported small non-last axes.
- Otherwise, transpose non-last axis to last, run `KthValue`, and transpose outputs back.
- Older path: stable ascending `Sort`, then `GatherV2(..., index=k-1)` for values and indices.
- If `keepdim=false`, squeeze values and indices.
- Cast indices to int64 and copy outputs.

Key evidence:

- direct KthValue path and transpose fallback: `/Users/zzh/Documents/ops-nn/index/gather_v2/op_api/aclnn_kthvalue.cpp:237`
- `Sort + GatherV2(k-1)` helper: `/Users/zzh/Documents/ops-nn/index/gather_v2/op_api/aclnn_kthvalue.cpp:264`
- main API branch selection: `/Users/zzh/Documents/ops-nn/index/gather_v2/op_api/aclnn_kthvalue.cpp:275`
- final squeeze/cast/copy: `/Users/zzh/Documents/ops-nn/index/gather_v2/op_api/aclnn_kthvalue.cpp:380`

## 差异分析

- gap level: `P1/P2`.
- P1 semantics gap: tilesim maps both `topk` and `kthvalue` to one coarse `TileOpCode.TOPK`, so `dim`, `keepdim`, non-last-axis transpose, output-shape behavior, `largest`, `sorted`, and indices dtype/cast are not explicit in the basic-op chain.
- P2 cost granularity gap: CANN branches include `Contiguous/ViewCopy`, `Transpose`, `Sort`, `SplitV`, `Topk`, `GatherElements/GatherV2`, `Arange`, `BroadcastTo`, `Mod`, `Cast`, and branch-specific copy paths. Current tilesim backend estimates only a bitonic-sort-like pattern on the last dimension.
- Route gap: ordinary `aclnnTopk` is present in local `ops-nn`, but tilesim golden_adapter currently only has `function_aclnn_kthvalue`. Therefore `aclnnTopk` is not golden-adapter reachable unless a new adapter entry is added.

## 修改方案

No code change in this audit.

Potential next modeling improvement:

- For `torch.kthvalue`, build an expansion closer to source semantics:
  - last-axis/direct case: `TOPK` or `SORT + GATHER` depending intended fidelity.
  - non-last axis: `TRANSPOSE -> TOPK/SORT -> GATHER -> TRANSPOSE -> optional SQUEEZE -> CAST(indices)`.
- For `torch.topk`, preserve the direct `TileOpCode.TOPK` route initially, but add a separate expansion path only when explicitly requested:
  - non-last dim: `TRANSPOSE -> TOPK -> TRANSPOSE`.
  - sorted/radix-like path: `TOPK -> SORT -> GATHER`.
  - full-k unsorted copy path: `COPY + RANGE/BROADCAST/MOD` if these basic ops are available.
- Add golden_adapter support for `function_aclnnTopk` / `aclnn_function_topk` only after confirming the actual golden source to use; the local ops-nn ST executor zeroes indices, so it is not a complete oracle.

## 新老建模对比

- shape/dtype/attrs: not run in this audit.
- old chain: `TOPK`.
- old latency: not run.
- new chain: no change.
- new latency: not run.

## 结论/待确认

If the user meant ordinary top-k, `aclnnTok` should be treated as `aclnnTopk` / `torch.topk`, with `aclnnKthvalue` as the only currently golden-adapter reachable adjacent operator. Current tilesim modeling is usable as coarse topk/sort cost, but it is not a faithful decomposition of CANN's main branches. The most important missing math/cost substeps are non-last-axis transpose, sorted/full-sort branch, `kthvalue` gather/squeeze, index gather/cast, and copy/index-generation fast paths.

If the user meant MoE token operators rather than TopK, this report should not be reused; the relevant route is `aclnnMoeTokenPermute` / `aclnnMoeTokenUnpermute` and the semantics are token reorder/scatter/gather, not order statistics.
