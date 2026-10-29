# PyTorch Adaptor — 基于 torch.export ATen FX Graph 的 tilesim 建模

## 概述

PyTorch Adaptor 是 tilesim 的 PyTorch 前端，默认使用 `torch.export.export()` 将 PyTorch 模型导出为 ATen FX Graph，再转换为 tilesim `KernelIR` 做 Roofline 评估。

默认流程：

```text
PyTorch 模型/函数
  -> torch.export.export()
  -> 可选 ExportedProgram.run_decompositions()
  -> ATen FX Graph
  -> NodeInfo
  -> KernelIR
  -> tilesim Roofline 评估
```

旧的 `torch.fx.symbolic_trace` / concrete trace 路径仍保留为兼容入口，可通过 `frontend="legacy_fx"` 或 CLI `--frontend legacy_fx` 显式启用。

## 快速开始

### CLI 使用

```bash
python -m examples.api.operator_api.pytorch_examples.main \
    --script examples/api/operator_api/pytorch_examples/attention_model.py
```

指定 decomposition 粒度：

```bash
python -m examples.api.operator_api.pytorch_examples.main \
    --script examples/api/operator_api/pytorch_examples/elementwise_func.py \
    --decomposition aten
```

导出 ATen FX Graph 调试文件：

```bash
python -m examples.api.operator_api.pytorch_examples.main \
    --script examples/api/operator_api/pytorch_examples/elementwise_func.py \
    --dump-exported-graph /tmp/tilesim_export_dump
```

导出白盒 review CSV：

```bash
python -m examples.api.operator_api.pytorch_examples.main \
    --script examples/api/operator_api/pytorch_examples/attention_model.py \
    --export-whitebox-review
```

### API 调用

```python
from core.frontend.adaptor.pytorch import pt_to_roofline
import torch

result = pt_to_roofline(
    model_fn=lambda a, b: a @ b,
    sample_inputs=[
        torch.randn(1024, 512, dtype=torch.float16),
        torch.randn(512, 256, dtype=torch.float16),
    ],
    frontend="export",
    decomposition="none",
)

print(f"Latency: {result.latency:.2f} us")
print(f"AIC CUBE: {result.aic_cube_time:.2f} us")
print(f"AIV VEC:  {result.aiv_vec_time:.2f} us")
```

开启 `export_whitebox_review=True` 后会自动生成一张 `whitebox_review.csv`。
CSV 按 `torch -> mapping -> tileop -> memory -> sum` 展开，展示源码表达、shape/dtype、
后端 `TileOpCode`、workload、访存路径/搬运量/访存时间、实际 costmodel 返回的 cycles/time 和累计 cycles，供人工 review。
CSV 不会重新评估 TileOp；cycles/time 来自本次理论评估过程中记录的 `tile_op_dispatch` 结果。
也可以直接打开 `docs/tools/pytorch_whitebox_review.html`，选择任意 `whitebox_review.csv` 后按关系树查看。

## 脚本格式

CLI 支持三种脚本格式，按优先级自动探测。

### 格式 1：nn.Module + get_inputs

```python
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(64, 32, bias=False)
        self.linear.half()

    def forward(self, x):
        return self.linear(x)


def get_inputs():
    return [torch.randn(2, 64, dtype=torch.float16)]
```

### 格式 2：model 函数 + get_inputs

```python
import torch


def model(x, y):
    return torch.relu(x + y) * x


def get_inputs():
    return [
        torch.randn(2, 32, 64, dtype=torch.float16),
        torch.randn(2, 32, 64, dtype=torch.float16),
    ]
```

### 格式 3：自由入口

```python
import torch


def compute(a, b):
    return torch.matmul(a, b)
```

```bash
python -m examples.api.operator_api.pytorch_examples.main \
    --script examples/api/operator_api/pytorch_examples/simple_matmul_inline.py \
    --entry compute \
    --inputs-spec 2,64,512:f16 2,512,256:f16
```

`--inputs-spec` 格式为 `dim,dim,...:dtype`，支持 `f16/fp16/f32/fp32/bf16`。

## 前端与 decomposition

`pt_to_roofline()` 相关参数：

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `frontend` | `"export"` | 使用 `torch.export` 产生 ATen FX Graph。可设为 `"legacy_fx"` 启用旧 FX/concrete trace 兼容路径。 |
| `decomposition` | `"none"` | 可选 `"none"`、`"aten"`、`"core_aten"`、`"custom"`。 |
| `decomposition_table` | `None` | 用户自定义 export decomposition table。 |
| `custom_op_references` | `None` | custom op 的 PyTorch reference 实现映射。 |
| `dynamic_shapes` | `None` | 透传给 `torch.export.export()`。 |
| `export_strict` | `True` | 透传给 `torch.export.export(strict=...)`。 |
| `dump_exported_graph` | `None` | 保存 export graph 与 node report 的目录。 |

decomposition 模式：

| 模式 | 行为 |
|---|---|
| `none` | 保持 export 后的原始 ATen 粒度。 |
| `aten` | 调用 `ExportedProgram.run_decompositions()` 使用 PyTorch 默认 decomposition。 |
| `core_aten` | 尽量分解到 PyTorch core ATen decomposition table。 |
| `custom` | 使用用户传入的 `decomposition_table`。 |

## Custom Op 支持

export 前端对 custom op 使用分层策略：

```text
custom op
  -> 优先使用用户提供的 PyTorch reference
  -> 找不到 reference，则使用用户提供的 export decomposition
  -> 都没有则保持 unresolved，strict 模式下报 unsupported
```

### 方式一：用户提供 PyTorch reference

如果模型中有真实外部 custom op，可以提供一个语义等价的 PyTorch reference：

```python
def my_op_reference(x, weight):
    y = x * x
    y = torch.sum(y, dim=-1, keepdim=True)
    return x * torch.rsqrt(y + 1e-6) * weight


result = pt_to_roofline(
    model_fn=model,
    sample_inputs=inputs,
    custom_op_references={
        torch.ops.my_ns.my_op.default: my_op_reference,
    },
)
```

也可以全局注册：

```python
from core.frontend.adaptor.pytorch import register_custom_op_reference

register_custom_op_reference(torch.ops.my_ns.my_op.default, my_op_reference)
```

reference 会通过 `ExportedProgram.run_decompositions()` 展开成 ATen 子图，再进入普通 ATen 映射。

### 方式二：export decomposition table

如果已经有 decomposition table，可以直接传入：

```python
result = pt_to_roofline(
    model_fn=model,
    sample_inputs=inputs,
    decomposition_table={
        torch.ops.my_ns.my_op.default: my_op_decomposition,
    },
)
```

## 支持的算子映射

### 直接映射

| ATen/PyTorch canonical op | tilesim TileOpCode | 说明 |
|---|---|---|
| `matmul` / `mm` / `bmm` / `linear` / `addmm` | GEMM | 矩阵乘与线性层 |
| `add` / `sub` / `mul` / `div` | ADD / SUB / MUL / DIV | 逐元素 |
| `relu` / `abs` / `exp` / `log` / `sqrt` / `rsqrt` | 对应向量 TileOp | 逐元素 |
| `sum` / `max` / `min` / `amax` | REDUCE_* | 规约 |
| `transpose` / `permute` / `expand` / `cat` | 对应 layout TileOp | layout / assemble |
| `zeros` / `zeros_like` / `ones` / `ones_like` / `full` / `full_like` | VEC_DUP | materialized fill，只按输出 shape/dtype 建模，不读取 like 输入 |

### 复合算子 expansion

| canonical op | 说明 |
|---|---|
| `softmax` | reduce + broadcast + exp + div |
| `silu` / `sigmoid` / `gelu` | 逐元素组合 |
| `rmsnorm` / `mean` / `var` | 规约和逐元素组合 |

### metadata / allocation 算子

以下算子只登记 shape/dtype，不产生计算成本：

```text
view / reshape / contiguous / identity / detach / getitem
chunk / select / split / split_with_sizes / unsqueeze
empty / empty_like / new_empty
slice / diagonal / dropout
```

## 新增算子支持

### 方式一：直接映射（单算子对应）

如果 PyTorch 算子可以直接映射到一个 `TileOpCode`，在 `op_mapper.py` 的 `DIRECT_MAP` 中添加一行即可：

```python
# core/frontend/adaptor/pytorch/op_mapper.py

DIRECT_MAP = {
    # ... 已有映射 ...
    "exp": TileOpCode.EXP,   # 新增
}
```
```

`zeros/ones/full` 以及对应 `*_like` 属于 materialized fill，会产生 `VEC_DUP`
成本；`*_like` 的输入只用于获得输出 shape/dtype，不会作为真实数据输入搬入 UB。
`clone` 会展开为显式 copy，`repeat` 会映射为 broadcast 类成本。

## 严格模式与宽松模式

严格模式默认开启，未知算子会直接报错：

```python
pt_to_roofline(model_fn=model, sample_inputs=inputs, strict=True)
```

宽松模式会跳过未知算子，并在结果中记录 `skipped_ops`：

```python
pt_to_roofline(model_fn=model, sample_inputs=inputs, strict=False)
```

CLI：

```bash
python -m examples.api.operator_api.pytorch_examples.main \
    --script my_model.py \
    --lenient
```

## 架构

```text
core/frontend/adaptor/pytorch/
├── __init__.py              # 公共 API
├── pipeline.py              # 端到端入口，默认 frontend="export"
├── export_fx_graph.py       # torch.export -> ATen FX Graph -> NodeInfo
├── custom_op_registry.py    # custom op reference 注册和查询
├── tracer.py                # legacy_fx 兼容路径
├── op_mapper.py             # canonical op -> TileOp / expansion 映射
├── ir_builder.py            # NodeInfo -> KernelIR
└── expansions/              # 复合 ATen/PyTorch 算子 expansion
```

## 注意事项

1. 默认前端是 `torch.export`，输入不会被强制转成 meta tensor；旧 `legacy_fx` 路径仍会将 tensor 转成 meta tensor。
2. `torch.export` 不支持任意 Python data-dependent 控制流。需要改写为 export-friendly 代码，或显式使用 `frontend="legacy_fx"` 做兼容验证。
3. `torch.fx.wrap()` 不是 export custom op 方案。需要保留真实 fused op 时，应由外部运行时包通过 `torch.library` / C++ extension 注册该 custom op，并在 tilesim 侧提供 PyTorch reference 或 export decomposition。
4. 如果 `torch.library.Library` 在 Python 中注册 custom op，`Library` 对象需要保持模块级生命周期，不能在局部函数返回后被回收。
5. `dump_exported_graph` 会输出 `exported_graph.txt`、`exported_graph_readable.py` 和 `exported_graph_nodes.json`，用于 review ATen target、shape/dtype 和 custom op lowering 策略。
6. 当前 `/opt/anaconda3/envs/py310` 中 PyTorch 导入会出现 NumPy 2.0 兼容 warning，不影响 export 和当前 examples 运行。
