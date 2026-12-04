# 工程算子的原生输入

通过 ENG registry 按算子名称取得 handler，将输入字典交给 `op_input_convert()`，再构造算子并运行。目标架构决定实际使用的模型。张量接口按算子签名给出 `input_shapes`、`output_shapes` 和对应的 dtype 列表。用 `layout_format` 指定布局，用 `extra_param` 传语义参数。

```python
from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import BackendType, OpType
from core.common.op_registry import init_registry, op_registry

init_registry()
handler = op_registry.get_handler(OpType.RmsNorm, BackendType.ENG)
op_input = handler.op_input_convert({
    "target": BuiltinHardwareTarget(ArchName.N910B1),
    "input_shapes": [[2, 3, 128], [128]],
    "output_shapes": [[2, 3, 128], [2, 3, 1]],
    "input_dtypes": ["FLOAT16", "FLOAT16"],
    "output_dtypes": ["FLOAT16", "FLOAT32"],
    "layout_format": "ND",
    "extra_param": {"epsilon": 1e-6},
})
result = handler(op_input).run()
```

支持旧式 `input_dict` 的模型也接受对应的命名语义参数。使用 `StrictOperatorExtraParam` 的模型会拒绝未知的 `extra_param` 字段，以及两个入口对同一参数提供的冲突值。平台侧的 `dim`、`trans_a`、`eps` 等名称由调用适配器转换成模型接受的名称。

## MatMul 的存储形状和转置

布尔字段 `transpose_x1`（别名 `transpose_a`）和 `transpose_x2`（别名 `transpose_b`）依次作用于左、右矩阵。同一字段的别名必须取相同值。A2/A3 支持以下四种组合，`has_bias` 为 `False`。张量入口传实际存储形状，输出始终是 `[M,N]`。

| 左转置 | 右转置 | 左输入 | 右输入 |
| --- | --- | --- | --- |
| False | False | `[M,K]` | `[K,N]` |
| False | True | `[M,K]` | `[N,K]` |
| True | False | `[K,M]` | `[K,N]` |
| True | True | `[K,M]` | `[N,K]` |

例如 `[[48,32],[64,48]]` 配两个 `True`，计算得到 `[32,64]`。两个操作数转置后的 K 必须相等。旧式 `input_dict.m/k/n` 直接给逻辑乘法维度，DSL 将同一组标志传给矩阵乘指令。

A5 MatMul 只建模二维 ND 输入、BF16 输入和输出、`transpose_x1=False`、`transpose_x2=True`、`has_bias=False` 的分支。张量入口的两个转置标志默认均为 `False`，须显式打开右转置。旧式 `input_dict` 的右转置默认值为 `True`。

确定 M、N、K 和转置组合后，可按目标芯片核对 MatMul 的分块策略。[910B / 310P tiling](../../ops/eng/matmul_l0/a2a3/matmul_tiling_910b_310p.md) · [950PR_9599 tiling 与模型范围](../../ops/eng/matmul_l0/a5/matmul_tiling_950pr_9599.md)

## 归一化的轴、统计量和 epsilon

| 模型 | 张量签名与属性 |
| --- | --- |
| A2/A3 RmsNorm | 输入 `x, gamma`，输出 `y, rstd`。可单独传 `extra_param.epsilon` 或 `input_dict.epsilon`，取有限非负数值，拒绝布尔值。修改数值不改变既有计算工作量。若需表达标量搬运，第三输入可传形状为 `[]` 或 `[1]` 的 epsilon，其 dtype 参与搬运与转换。旧五输入形式的后三项为形状均为 `[1]` 的 `d_inv, eps, one`。 |
| A2/A3 LayerNormV3 | 输入 `x, gamma, beta`，输出 `y, mean, rstd`。也接受带三个 `[1]` 辅助张量的旧六输入形式。显式 epsilon 数值会报错。`variant` 接受 `LayerNormV3`（默认）或 `LayerNorm`。 |
| A5 RmsNorm | `epsilon` 接受有限非负数值，默认 `1e-6`，会传入 tiling 和 DSL。省略 `axis` 时支持与 x 尾部维度匹配的多维 gamma。显式指定最后一轴时 gamma 必须为一维。 |

A2/A3 两种归一化的 gamma 和 beta（如有）均为 `[x.shape[-1]]`。y 与 x 同形，统计量将末维保留为 1。若传 `axis`，须对应最后一轴，旧式 `row/col` 输入按二维解释。若传 `normalized_shape`，须与 gamma 同形。

## 其他常用参数

- A2/A3 MoeGatingTopK 接受 `x[tokens, experts]` 和可选的第二输入 `bias[experts]`。命名入口使用 `bias_shape`、`bias_dtype`。提供 bias 会在归一化后、专家选择前增加 GM→UB 搬运、按需转换到 FP32、广播和加法。该模型保留单输出，TopK 成本仍为占位估计。
- Add 的 `alpha` 接受数值 1（默认），拒绝布尔值。Softmax 和 Concat 的 `axis` 可省略，也可传指向末维的正整数轴索引或 `-1`（一维时索引为 0）。

可从仓库根目录运行 `python -m pytest -q tests/st/model_accuracy/test_native_input_extensions.py`，检查 A2/A3 四种转置对应的 MIR、epsilon 的值与张量形式、bias 搬运以及冲突参数。这组用例验证输入契约与仿真行为。
