# aclnnRmsNormGrad Torch Modeling Audit

## 通路结论
- 通路分类：`golden_adapter reachable`。ATK_CIDA 存在 `gdd_function_rms_norm_grad`，本轮在 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/golden_adapter.py:741` 到 `:759` 为它补了 pure PyTorch semantic override，使其可进入 torch/export/IR 链路。
- pytorch_examples 是否可达：没有独立手写 example；本轮用 `examples/api/operator_api/pytorch_examples/golden_main.py` 直接运行 ATK_CIDA 的 GDD case。
- golden_adapter 是否可达：修补前不可稳定可达，case 0 报 `Tensor on device cpu is not on the expected device meta!`；修补后可达，`modeling_mode=semantic_override`，`skipped_ops=[]`。
- op_mapper/expansion 是否可达：exact fused `RmsNormGrad` 没有独立 op_mapper；semantic override 被分解为既有 PyTorch basic ops，包括 `to/CAST`、`MUL`、`mean` expansion、`SUB`、`REDUCE_SUM`。
- 是否仅存在后端 OpType：否。tilesim 只找到 RMSNorm forward 的 backend/theoretical model，例如 `/Users/zzh/Documents/tilesim/ops/theoretical_model/vector_fused_op/rms_norm.py`，没有 `RmsNormGrad` fused backend `OpType`。
- 别名/命名判断：CANN canonical 名称是 `aclnnRmsNormGrad` / `RmsNormGrad`；ATK/GDD Python 入口名称是 `gdd_function_rms_norm_grad`；NPU 执行分支调用 `torch_npu.npu_rms_norm_backward` 或 `torch.ops.aten.npu_rms_norm_backward`，但本地 torch 环境无 `torch_npu`，因此不能依赖该 custom op。

## Golden/示例入口

ATK_CIDA exact GDD 入口：

- `/Users/zzh/Documents/ATK_CIDA-main/gdd/Aclnn/norm/aclnnRmsNormGrad/gdd_exec_aclnnRmsNormGrad.py:232` 注册 `gdd_function_rms_norm_grad`。
- `/Users/zzh/Documents/ATK_CIDA-main/gdd/Aclnn/norm/aclnnRmsNormGrad/all_aclnnRmsNormGrad_Network.json:1` 起提供 network smoke cases。

ATK CPU 参考公式在 `/Users/zzh/Documents/ATK_CIDA-main/gdd/Aclnn/norm/aclnnRmsNormGrad/gdd_exec_aclnnRmsNormGrad.py:253` 到 `:316`：

```text
x_rstd = x.float() * rstd.float()
dy_rstd = dy.float() * x_rstd
dgamma = sum(dy_rstd.reshape([-1, s_dim]), dim=0)

dy_gamma = dy.float() * gamma.float()
mean = mean(dy_gamma * x_rstd, dim=-1, keepdim=True)
dx = (dy_gamma - x_rstd * mean) * rstd.float()
dx = dx.to(dy.dtype)
```

该公式与 CANN 文档的 `dx` / `dgamma` 数学语义一致。本轮 semantic override 直接复写这个公式，避免导入 `torch_npu` 或运行 golden 内部的 CPU allocation-only 分支。

## tilesim 当前建模数学语义

修补前：

- tilesim 搜不到 exact `RmsNormGrad` / `aclnnRmsNormGrad` / `rms_norm_grad` route。
- `golden_main.py` 能发现 ATK case，但没有 semantic override 时运行失败，错误为 `Tensor on device cpu is not on the expected device meta!`，旧 latency 不可得。

修补后：

`gdd_function_rms_norm_grad` 被降成现有 torch basic ops：

```text
CAST(dy,x,gamma,rstd to fp32)
x_rstd = MUL(x, rstd)
dy_gamma = MUL(dy, gamma)
prod = MUL(dy_gamma, x_rstd)
mean = MEAN(prod, dim=-1, keepdim=True)
tmp = MUL(x_rstd, mean)
sub = SUB(dy_gamma, tmp)
dx = MUL(sub, rstd)
CAST(dx to dy dtype)
dgamma = REDUCE_SUM(MUL(dy, x_rstd), dim=0 after flatten rows)
```

其中 `mean` 由现有 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/mean.py` expansion 表达为 reduction + divide；`sum` 由 `TileOpCode.REDUCE_SUM` 表达；dtype cast 由 IR builder 的 `CAST` 处理。

本轮没有新增 `RmsNormGrad` fused op，也没有触碰 backend theoretical model。

## CANN 源码核心数学语义

本地 CANN source 存在于 `/Users/zzh/Documents/ops-nn/norm/rms_norm_grad`。

文档 `/Users/zzh/Documents/ops-nn/norm/rms_norm_grad/docs/aclnnRmsNormGrad.md:26` 到 `:45` 给出核心公式：

```text
RmsNorm(x_i) = (1 / Rms(x)) * x_i * g_i

dx_i = (dy_i * g_i - (1 / Rms(x)) * x_i * Mean(y)) * (1 / Rms(x))
Mean(y) = (1 / n) * sum_i(dy_i * g_i * x_i * (1 / Rms(x)))

dg_i = (1 / Rms(x)) * x_i * dy_i
```

文档 `/Users/zzh/Documents/ops-nn/norm/rms_norm_grad/docs/aclnnRmsNormGrad.md:51` 到 `:60` 给出 ACLNN 两段式接口：

`dy, x, rstd, gamma, dxOut, dgammaOut`

shape/dtype 约束在同文档 `:97` 到 `:155`：

- `dy` / `x` dtype 支持 `FLOAT32/FLOAT16/BFLOAT16`，shape 2-8 维且两者相同。
- `rstd` dtype 为 `FLOAT32`，shape 为 `x_shape[0:n]`。
- `gamma` dtype 支持 `FLOAT32/FLOAT16/BFLOAT16`，shape 为 `x_shape[n:]`。
- `dxOut` shape 与 `dy/x` 相同；`dgammaOut` shape 与 `gamma` 相同，dtype 为 `FLOAT32`。

图定义 `/Users/zzh/Documents/ops-nn/norm/rms_norm_grad/op_graph/rms_norm_grad_proto.h:22` 到 `:49` 同样确认 4 输入、2 输出，`dgamma` 输出为 `FLOAT32`。

kernel dispatcher `/Users/zzh/Documents/ops-nn/norm/rms_norm_grad/op_kernel/rms_norm_grad.cpp:23` 到 `:48` 按 tiling key 选择 `WholeReduceN`、`WholeReduceD`、`SplitNHighPrecision`、`SplitDHighPrecision` 等实现。以 `rms_norm_grad_whole_reduce_n.h` 为例，代码中可见：

- `Mul(tmp_buf, dy, gamma)` 对应 `dy_gamma`。
- `Muls(x, x, rstdValue)` 对应 `x_rstd`。
- `WholeReduceSum(...)` 对应 last dim mean/sum。
- `Add(dgamma, ..., dgamma)` 对应跨 row 累加 `dgamma`。

这些 kernel 分支主要影响 tiling、精度和规约组织，不改变上述数学公式。

## 差异分析
- 差异等级：修补前为 `P3` route missing / adapter missing；因为 CANN 与 ATK 公式清楚，但 tilesim 的 torch golden route 不能运行。修补后为 `P2`：数学语义进入模型，但仍是 PyTorch basic-op decomposition，不是 exact fused kernel tiling/cost。
- 缺失语义：修补前缺 `gdd_function_rms_norm_grad` semantic override；修补后仍缺 CANN 的 `WholeReduceN/D`、`SplitN/D` branch selection、确定性同步、workspace 和 dgamma 分段规约成本细节。
- 对建模的影响：修补前无法得到 latency；修补后 ATK case 0 可 strict 运行，并把 `dx` 和 `dgamma` 的核心计算链纳入 tilesim。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/golden_adapter.py`
  - `/Users/zzh/Documents/tilesim/docs/operator_audit/aclnn_rms_norm_grad_torch_modeling.md`
- 新 op chain：`CAST/MUL/MUL/MUL/MEAN/MUL/SUB/MUL/CAST` for `dx`，以及 `MUL/RESHAPE/REDUCE_SUM` for `dgamma`。
- 兼容性说明：只对 `api_type == "gdd_function_rms_norm_grad"` 生效，不改变 RMSNorm forward、不新增 backend opcode、不触碰工程模型。

## 新老建模对比
- shape/dtype/attrs：ATK case 0，`dy=(39,1,1344) bf16`，`x=(39,1,1344) bf16`，`rstd=(39,1,1) fp32`，`gamma=(1344,) bf16`。
- 旧建模链路：发现 ATK case，但运行原 golden 失败：`Tensor on device cpu is not on the expected device meta!`。
- 旧建模 latency：不可得，`/private/tmp/aclnn_rms_norm_grad_old.csv` 中 case 0 为 failed。
- 新建模链路：`semantic_override` 的 PyTorch basic-op decomposition，`skipped_ops=[]`。
- 新建模 latency：`0.43691441441441436 us`，结果文件 `/private/tmp/aclnn_rms_norm_grad_strict.csv`。

## 结论/待确认

`aclnnRmsNormGrad` 有明确 ATK/GDD golden 和 CANN 源码公式，但 tilesim 原先没有可运行 torch route。本轮补的是 golden_adapter 层的 semantic route：用 pure PyTorch 复写 `dx` 和 `dgamma` 公式，让 case 能进入现有 mapper/expansion。

待确认项：如果后续要更接近 CANN kernel 成本，需要新增 fused/backend model 或更细的 branch-aware expansion，覆盖 `WholeReduceN/D`、`SplitN/D`、deterministic dgamma 输出顺序和 workspace 规约；本轮只保证数学公式和 torch-chain 可达性。

## 验证记录
- `py_compile`：`/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/golden_adapter.py` 通过。
- old `golden_main`：`/opt/anaconda3/envs/ZZH/bin/python examples/api/operator_api/pytorch_examples/golden_main.py --root /Users/zzh/Documents/ATK_CIDA-main/gdd/Aclnn/norm/aclnnRmsNormGrad --cases-per-api 1 --strict --output-csv /private/tmp/aclnn_rms_norm_grad_old.csv` 失败，`SUMMARY total=1 ok=0 failed=1`。
- new `golden_main`：同 root strict 运行通过，`SUMMARY total=1 ok=1 failed=0`，`modeling_mode=semantic_override`，`skipped_ops=[]`，latency `0.43691441441441436 us`。
- 数值 smoke：小 shape 上 semantic override 与 ATK CPU 参考公式对比，`dx_allclose=True`、`dgamma_allclose=True`、最大差异均为 `0.0`。
- pytest：本轮未运行；当前环境此前执行 `python -m pytest` 报 `No module named pytest`。
- 在线搜索：未执行；本地 `/Users/zzh/Documents/ops-nn/norm/rms_norm_grad` 已包含 CANN 文档和源码。
