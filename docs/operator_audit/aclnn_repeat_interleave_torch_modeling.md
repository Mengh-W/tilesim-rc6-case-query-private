# aclnnRepeatInterleave Torch Modeling Audit

## 通路结论
- 通路分类：原始状态为 `unsupported`；本次新增后为 `op_mapper reachable`，通过 `repeat_interleave` composite expansion 接入。
- pytorch_examples 是否可达：未发现 `examples/api/operator_api/pytorch_examples` 中存在 `aclnnRepeatInterleave` 或 `repeat_interleave` 示例入口。
- golden_adapter 是否可达：未发现 `/Users/zzh/Documents/ATK_CIDA-main` 中存在 `aclnnRepeatInterleave` golden_adapter 路径。
- op_mapper/expansion 是否可达：本次新增 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/repeat_interleave.py`，并在 `op_mapper.py` 中加入 ACLNN/PyTorch 别名。
- 是否仅存在后端 OpType：不是。tilesim 中未发现 `RepeatInterleave` 后端 `OpType` 或独立理论模型；本次只在 torch frontend expansion 层建 approximate proxy。
- 别名/命名判断：CANN 官方 API 名为 `aclnnRepeatInterleave`；用户写法 `aclnnRepeatInterLeave` 也归一为 `repeat_interleave`。本次同时兼容 `RepeatInterleave`、`RepeatInterLeave`、`aclnn_repeat_interleave`、`aclnn_repeat_inter_leave` 等入口。

## Golden/示例入口

- tilesim 搜索：未命中 `RepeatInterLeave|RepeatInterleave|repeat_interleave|repeatInterleave`。
- ATK_CIDA 搜索：未命中相关 golden_adapter。
- 本地 CANN 搜索：
  - `/Users/zzh/Documents/ops-nn/index/repeat_interleave/docs/aclnnRepeatInterleave.md`：主接口将 `self` flatten 后，按 Tensor `repeats` 重复每个元素，输出为 1D。
  - `/Users/zzh/Documents/ops-nn/index/repeat_interleave/docs/aclnnRepeatInterleaveInt.md`：`repeats` 为 `int64_t`，flatten 后每个元素固定重复 `repeats` 次。
  - `/Users/zzh/Documents/ops-nn/index/repeat_interleave/docs/aclnnRepeatInterleaveWithDim.md`：沿指定 `dim` 重复，每个位置重复 Tensor `repeats` 中对应次数。
  - `/Users/zzh/Documents/ops-nn/index/repeat_interleave/docs/aclnnRepeatInterleaveTensor.md`：只输入 `repeats`，输出将索引 `i` 重复 `repeats[i]` 次，属于 index-generation 语义。
  - `/Users/zzh/Documents/ops-nn/index/repeat_interleave/op_api/aclnn_repeat_interleave.cpp`：host 层包含 flatten/reshape、contiguous、bool cast、`repeats == 1` ViewCopy 快路径、`RepeatInterleave` 与 `RepeatInterleaveV2` 分支。
  - `/Users/zzh/Documents/ops-nn/index/repeat_interleave/op_api/repeat_interleave.cpp`：L0 注册 `RepeatInterleave` 和 `RepeatInterleaveV2` AICORE 内核，输出 shape 为将 `axis` 维替换成 `outputSize`。

## tilesim 当前建模数学语义

旧状态下没有 torch-chain 建模：

- `op_mapper.py` 没有 `repeat_interleave` 或 `aclnnRepeatInterleave` alias。
- `EXPANSIONS` 中没有 `repeat_interleave`。
- 后端 `OpType`/theoretical_model 中没有可被 torch 链路直接触达的 `RepeatInterleave`。
- `repeat` 当前直接映射为 `TileOpCode.BROADCAST`，但 `repeat_interleave` 是按生成索引复制元素，不能等价为 broadcast。

## CANN 源码核心数学语义

主接口无 `dim`：

```text
flat = self.flatten()
out[j] = flat[src_index(j)]
```

其中：

- 固定整数 `repeats = r` 时，`src_index(j) = floor(j / r)`。
- Tensor `repeats` 时，令 `offsets = cumsum(repeats)`，`src_index(j) = searchsorted(offsets, j, right=True)`。

`WithDim` 变体类似，只是 `src_index(j)` 作用在指定 `dim` 轴，非 `dim` 维保持原布局。`Tensor` 变体没有 `self` 数据输入，相当于先生成 `self = arange(len(repeats))`，再执行同样的 repeat-interleave。

host 层重要分支：

- `repeats == 1` 时直接 `ViewCopy`。
- `self` 为 `bool` 时先 cast 到 `int8` 计算，再 cast 回 `bool`。
- 910B 大 shape 等场景可能选择 `RepeatInterleaveV2`。
- 空 Tensor 和 `outputSize == 0` 有特殊快速返回。

## 差异分析
- 差异等级：旧状态 `P3`，缺少 torch-chain route；显式出现该 op 时会 unsupported。
- 缺失语义：缺少 flatten/dim 选择、固定 repeats 的索引生成、Tensor repeats 的 prefix-sum/searchsorted 索引、`repeats == 1` 快路径、bool cast、空 Tensor、`RepeatInterleaveV2` 分支。
- 对建模的影响：完全 unsupported 会漏掉索引复制型数据搬运；直接映射到 `BROADCAST` 会错误描述语义。本次用 `RANGE/DIVS/CUMSUM/GATHER` 表达主数据搬运路径，但 Tensor repeats 的 searchsorted 没有精确低阶 op。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/repeat_interleave.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：
  - 固定整数 repeats、无 dim：`VIEW -> RANGE -> DIVS -> GATHER`
  - Tensor repeats、无 dim：`VIEW -> CUMSUM -> RANGE -> GATHER`
  - `dim` 非空时不做 flatten，核心仍是 `RANGE/DIVS/GATHER` 或 `CUMSUM/RANGE/GATHER`。
- 兼容性说明：
  - `repeats=1` 时 expansion 返回 `VIEW/COPY` 快路径近似。
  - Tensor repeats 的 `GATHER` attrs 记录 `searchsorted(cumsum(repeats), arange(output_size))`，但 tilesim 当前没有精确 `searchsorted`/lower_bound 基础 op，因此这是 approximate。
  - 未将 `aclnnRepeatInterleaveTensor` 单独归一到主 expansion，因为它没有 `self` 数据输入，语义更像 index generation；本轮报告记录但未接入该变体。

## 新老建模对比
- shape/dtype/attrs：
  - 固定 repeats smoke：`self=(2,3) FP16`，`repeats=2`，`outputSize=12`，输出 `(12,) FP16`。
  - Tensor repeats smoke：`self=(3,) INT32`，`repeats=(3,) INT64`，`output_size=6`，输出 `(6,) INT32`。
- 旧建模链路：无，`repeat_interleave/aclnnRepeatInterleave` 未在 torch-chain mapper/expansion 中注册。
- 旧建模 latency：未运行；旧链路 unsupported。
- 新建模链路：
  - 固定 repeats：`VIEW -> RANGE -> DIVS -> GATHER`
  - Tensor repeats：`VIEW -> CUMSUM -> RANGE -> GATHER`
- 新建模 latency：未运行完整 tilesim workload；本轮只验证 mapper expansion smoke。

## 结论/待确认

本次将 `aclnnRepeatInterleave` 从缺失通路补成 approximate torch-chain composite expansion。固定整数 repeats 的索引公式较明确，建模链路能表达主要数据复制代价；Tensor repeats 的核心语义也被记录为 `cumsum + searchsorted + gather`，但由于缺少 `searchsorted` 基础 op，只能作为带语义 attrs 的 gather 近似。

后续若要精确覆盖 per-element repeats，需要新增或复用可表达 `searchsorted/lower_bound` 的索引生成模型；若要覆盖 `aclnnRepeatInterleaveTensor`，建议单独建一个 index-generation expansion，而不是混入带 `self` 的主接口。

验证：

```text
/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/repeat_interleave.py core/frontend/adaptor/pytorch/expansions/__init__.py core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py
通过

direct smoke:
repeat_interleave
scalar: VIEW -> RANGE -> DIVS -> GATHER
tensor: VIEW -> CUMSUM -> RANGE -> GATHER
通过

/opt/anaconda3/envs/ZZH/bin/python -m pytest tests/ut/tools/pt_to_ir/test_op_mapper.py -q
失败：No module named pytest
```
