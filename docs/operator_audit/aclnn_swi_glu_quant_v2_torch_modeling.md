# aclnnSwiGluQuantV2 Torch Modeling Audit

## 通路结论
- 通路分类：修改前为 `unsupported`；修改后为 `op_mapper reachable`，通过 `swi_glu_quant_v2` expansion 建模。
- pytorch_examples 是否可达：未发现 `examples/api/operator_api/pytorch_examples` 中有 `aclnnSwiGluQuantV2`、`SwiGluQuantV2` 或 `swi_glu_quant` 示例。
- golden_adapter 是否可达：tilesim `golden_adapter.py` 未发现专门入口；ATK_CIDA 本地只找到 `aclnnSwiGluQuant` 的 GDD executor，未找到 `aclnnSwiGluQuantV2` executor。
- op_mapper/expansion 是否可达：修改前不可达；修改后 `aclnnSwiGluQuantV2`、`SwiGluQuantV2` 等别名归一到 `swi_glu_quant_v2`。
- 是否仅存在后端 OpType：否。tilesim 后端已有 `OpType.Swiglu` 和 `OpType.DequantSwigluQuant`，但没有 `SwiGluQuantV2`；其中 `DequantSwigluQuant` 对应的是 `aclnnDequantSwigluQuant*` 方向，不等同于本算子。
- 别名/命名判断：`aclnnSwiGluQuantV2` 是 `SwiGLU + quant`，不是普通 `SwiGlu`，也不是 `DequantSwiGluQuant`。

## Golden/示例入口

ATK_CIDA 路径 `/Users/zzh/Documents/ATK_CIDA-main/gdd/Aclnn/activation/aclnnSwiGluQuant/gdd_exec_aclnnSwiGluQuant.py` 给出 V1 参考实现：将 `x` 沿最后一维二分为 `a, b`，`activateLeft=True` 时计算 `sigmoid(a) * a * b`，否则计算 `sigmoid(b) * b * a`，再进入量化分支。

未找到 `aclnnSwiGluQuantV2` 的 ATK executor，因此 V2 的新增属性主要以本地 CANN 文档和 kernel 为依据。

## tilesim 当前建模数学语义

修改前：

- torch frontend 没有 `aclnnSwiGluQuantV2` alias。
- `op_mapper.py`、`expansions/`、`golden_adapter.py` 均无 `swi_glu_quant_v2` route。
- 后端普通 `Swiglu` DSL 只覆盖 `SwiGLU` 激活，`DequantSwigluQuant` DSL 覆盖 dequant 后的 fused quant 场景，不能代表 `aclnnSwiGluQuantV2` 的输入/输出契约。

修改后：

- 新增 `core/frontend/adaptor/pytorch/expansions/swi_glu_quant.py`。
- dynamic 模式近似 op chain：

```text
VIEW -> VIEW -> optional CAST -> optional CAST ->
MULS -> EXP -> ADDS -> DIV -> MUL ->
BROADCAST/GATHER(smooth_scales) -> MUL ->
ABS -> REDUCE_MAX -> MAXS -> DIVS -> BROADCAST -> MUL -> ROUND -> CAST
```

- static 模式近似 op chain：

```text
VIEW -> VIEW -> optional CAST -> optional CAST ->
MULS -> EXP -> ADDS -> DIV -> MUL ->
BROADCAST/GATHER(smooth_scales) -> MUL ->
BROADCAST/GATHER(offsets) -> ADD -> ROUND -> CAST -> VEC_DUP(scaleOut=0)
```

其中：

- `VIEW` 拆分最后一维为 `A/B`，`activateLeft` 控制哪半边作为 Swish 输入。
- `MULS(-1) -> EXP -> ADDS(1) -> DIV` 表示 `Swish(A) = A / (1 + exp(-A))`。
- `MUL` 表示 `Act = Swish(A) * B`。
- dynamic 模式使用 `ABS -> REDUCE_MAX(reduce_axis=-1) -> MAXS(1e-8) -> DIVS(dstTypeScale)` 近似 `scaleOut = dstTypeScale / row_max(abs(Y_tmp))`。
- static 模式使用 `VEC_DUP(scaleOut=0)` 记录 kernel 中静态量化 scale 输出置零的行为。

## CANN 源码核心数学语义

本地 CANN 文档 `/Users/zzh/Documents/ops-nn/quant/swi_glu_quant/docs/aclnnSwiGluQuantV2.md` 给出 V2 公式：

```text
Act = SwiGlu(x) = Swish(A) * B
```

dynamic MoE/非 MoE：

```text
Y_tmp = Act * smooth_scales
scaleOut = dstTypeScale / row_max(abs(Y_tmp))
Y = Cast(Y_tmp * scaleOut)
```

static MoE/非 MoE：

```text
Y_tmp = Act * smooth_scales + offsets
Y = Cast(Y_tmp)
```

`dstType=2` 时 `dstTypeScale=127`，`dstType=29` 时 `dstTypeScale=7`。`groupIndexOptional` 控制 MoE 分组，V2 新增 `groupListType=0` cumsum 模式和 `groupListType=1` count 模式，并支持 groupIndex 为空的非 MoE 场景。

kernel 侧 `/Users/zzh/Documents/ops-nn/quant/swi_glu_quant/op_kernel/arch35/swi_glu_quant.h` 与 `swi_glu_quant_static.h` 显示：

- 输入会按 `activateLeft` 选择左右半边作为 `A/B`。
- 低精度输入会 cast 到 float 参与 Swish 和量化计算。
- dynamic 分支执行 `Abs`、`ReduceMax`、`Maxs(MIN_VALUE)`、`Div(constScale, rowMax)`、再乘回 `Y_tmp` 后量化 cast。
- static 分支执行 smooth scale 和 offsets 后量化 cast，并将 `scaleOut` 写 0。

## 差异分析
- 差异等级：修改前为 `P3`，因为 torch 链路完全缺入口；若误用普通 `Swiglu` 或 `DequantSwigluQuant`，则会变成 `P0`，因为输出数量、输出 dtype 和量化公式都不同。
- 缺失语义：修改前缺少 alias、`SwiGLU` 拆分、smooth scale、offsets、dynamic row max、`scaleOut`、`dstType` 和 `groupListType`。
- 对建模的影响：LLM/MoE 中该算子不只是激活函数，还包含动态或静态量化；不建模会导致 torch chain 无法继续，误建为普通 `Swiglu` 会少掉主要的 reduction 和 quant cast 成本。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/swi_glu_quant.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：见上面的 dynamic/static 链路。
- 兼容性说明：不新增后端 `OpType`，只在 torch frontend 用已有 `TileOpCode` 做 approximate composite；`swi_glu_quant` V1 名称也指向同一 expansion，但 V2 的 `groupListType/dstType` 会通过 attrs 记录。

## 新老建模对比
- shape/dtype/attrs：dynamic smoke 使用 `x=(4,64) BF16`，`smooth=(1,32) FP32`，`yOut=(4,32) INT8`，`scaleOut=(4,) FP32`，`activateLeft=True`，`quantModeOptional="dynamic"`，`groupListType=0`，`dstType=2`。
- 旧建模链路：无，`unsupported`。
- 旧建模 latency：无可重跑基线。
- 新建模链路：`VIEW -> VIEW -> CAST -> CAST -> MULS -> EXP -> ADDS -> DIV -> MUL -> BROADCAST -> MUL -> ABS -> REDUCE_MAX -> MAXS -> DIVS -> BROADCAST -> MUL -> ROUND -> CAST`。
- 新建模 latency：未跑完整 cost latency；已用直接 smoke 验证 op chain、alias、scaleOut 和 attrs。

## 结论/待确认

`aclnnSwiGluQuantV2` 本轮从 torch-chain `unsupported` 提升为 approximate composite。数学主线已经覆盖 CANN 文档和 kernel 的核心公式：`SwiGLU`、smooth scale、dynamic row max scale、static offsets、量化 cast、双输出 `yOut/scaleOut`。

仍然是近似模型：MoE `groupIndexOptional` 的 row-to-group 映射、`groupListType` 的 count/cumsum 前缀转换、per_tensor/per_channel kernel 模板、`int4` packing、workspace tiling、精确 cast round pipeline 没有完全拆成独立 basic ops。在线源码未搜索；本地 ops-nn 已包含目标文档和 kernel。

验证：

```text
/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/swi_glu_quant.py core/frontend/adaptor/pytorch/expansions/__init__.py core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py
```

结果：通过。

direct smoke：

```text
swi_glu_quant_v2 smoke ok ['VIEW', 'VIEW', 'CAST', 'CAST', 'MULS', 'EXP', 'ADDS', 'DIV', 'MUL', 'BROADCAST', 'MUL', 'ABS', 'REDUCE_MAX', 'MAXS', 'DIVS', 'BROADCAST', 'MUL', 'ROUND', 'CAST']
swi_glu_quant_v2 static smoke ok ['VIEW', 'VIEW', 'MULS', 'EXP', 'ADDS', 'DIV', 'MUL', 'GATHER', 'BROADCAST', 'MUL', 'GATHER', 'BROADCAST', 'ADD', 'ROUND', 'CAST', 'VEC_DUP']
```

`pytest`：当前环境无 `pytest`，报 `No module named pytest`，未安装新依赖。
