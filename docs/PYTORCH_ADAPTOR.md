# PyTorch Adaptor — 从 PyTorch 代码自动生成 tilesim 理论性能模型

## 概述

PyTorch Adaptor 是 tilesim 的前端适配器，能够从标准 PyTorch 代码自动构建理论性能模型（Roofline 分析）。

**流程：** `PyTorch 代码 → torch.fx trace → Op 映射 → KernelIR → tilesim Roofline 评估`

## 快速开始

### CLI 使用

```bash
# 评估一个 PyTorch 脚本（需要安装 torch）
python -m examples.api.operator_api.pytorch_examples.main --script examples/api/operator_api/pytorch_examples/attention_model.py

# 不依赖 torch 验证 pipeline
python -m examples.api.operator_api.pytorch_examples.main --mock
```

### API 调用

```python
from core.frontend.adaptor.pytorch import pt_to_roofline
import torch

result = pt_to_roofline(
    model_fn=lambda a, b: a @ b,
    sample_inputs=[torch.randn(1024, 512, dtype=torch.float16),
                   torch.randn(512, 256, dtype=torch.float16)],
)
print(f"Latency: {result.latency:.2f} us")
print(f"AIC CUBE: {result.aic_cube_time:.2f} us")
print(f"AIV VEC:  {result.aiv_vec_time:.2f} us")
```

## 脚本格式要求

目标 `.py` 文件**必须**暴露以下两个接口：

### 1. `class Model(nn.Module)`

必须实现 `forward()` 方法，接受 `get_inputs()` 返回的参数。

```python
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(64, 32, bias=False)
        self.linear.half()  # 如果输入是 fp16，模型也需转为 fp16

    def forward(self, x):
        return self.linear(x)
```

### 2. `def get_inputs() -> list[Tensor]`

返回用于 tracing 的示例输入 tensor 列表。

```python
def get_inputs():
    return [torch.randn(2, 64, dtype=torch.float16)]
```

### 完整示例

参考 `examples/api/operator_api/pytorch_examples/attention_model.py`。

## 支持的算子映射

### 直接映射

| PyTorch Op | tilesim TileOpCode | 说明 |
|---|---|---|
| `matmul` / `mm` / `bmm` / `linear` / `addmm` | GEMM | 支持高维（自动 flatten） |
| `add` / `sub` / `mul` / `div` | ADD / SUB / MUL / DIV | 逐元素 |
| `relu` / `abs` / `exp` / `log` / `sqrt` / `rsqrt` | 直接映射 | 逐元素 |
| `sum` / `mean` / `max` / `min` | REDUCE_* | 规约 |
| `neg` | MUL | 乘以 -1 |

### 复合算子展开

| PyTorch Op | 展开为 | 说明 |
|---|---|---|
| `softmax` | reduce_max + broadcast + sub + exp + reduce_sum + broadcast + div | 数值稳定版 |
| `silu` | exp + add + div + mul | SiLU(x) = x * exp(x) / (exp(x) + 1) |
| `rmsnorm` | vmul + reduce_sum + vsqrt + vdiv | RMSNorm(x) = x / sqrt(mean(x^2)) |

### 元数据算子（自动跳过，不产生计算）

`view` / `reshape` / `transpose` / `permute` / `contiguous` / `expand` / `repeat` / `identity` / `dropout` / `getattr` / `getitem`

### 严格模式

**任何不在上述映射表中的算子会导致报错。** 错误信息会明确告诉你：

```
ValueError: Unsupported PyTorch op: 'xxx'.
To fix, add a mapping in core/frontend/adaptor/pytorch/op_mapper.py:
  - Direct op: add 'xxx' to _OP_TABLE
  - Composite op: add expand_xxx() and register in EXPANSIONS
```

修复方式：
1. **直接映射** — 在 `op_mapper.py` 的 `_OP_TABLE` 中添加一行
2. **复合展开** — 写一个 `expand_xxx()` 函数并注册到 `EXPANSIONS`

## 架构

```
core/frontend/adaptor/pytorch/
├── __init__.py     # 公共 API（pt_to_roofline）
├── tracer.py       # torch.fx trace → NodeInfo
├── op_mapper.py    # Op 映射 + 复合算子展开
├── ir_builder.py   # NodeInfo → KernelIR
└── pipeline.py     # 端到端 pipeline（组装上述三步）
```

## 注意事项

1. **Dtype 一致性** — 输入 tensor 的 dtype 必须与模型参数的 dtype 匹配。如果输入是 `fp16`，需调用 `model.half()` 转换模型参数。
2. **不支持数据依赖控制流** — `torch.fx.symbolic_trace` 的限制，如 `if x.sum() > 0` 这类条件会 trace 失败。
3. **nn.Linear 权重** — 自动提取，无需手动声明为输入。
4. **标量运算** — 如 `x * self.scale`，标量乘法会被自动处理为单输入 MUL。
5. **内存模型** — PyTorch adaptor 产生的所有 TensorOp 的输入输出默认都在 GM（Global Memory）。tilesim 的 cache 复用分析会自动决定最优访存路径。只有复合算子（softmax、silu 等）展开后的内部中间变量才使用 UB/L0C。
6. **STORE 语义** — 最终输出自动添加 STORE 回 GM，中间 tensor 通过 cache 复用分析决定最小访存。
