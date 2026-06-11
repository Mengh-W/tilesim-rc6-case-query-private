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

## 脚本格式

tilesim 支持三种 PyTorch 脚本格式，CLI 会按优先级自动探测：

### 格式 1：nn.Module 格式（旧格式，完全兼容）

目标 `.py` 文件暴露 `class Model(nn.Module)` 和 `def get_inputs()`：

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

```bash
python -m examples.api.operator_api.pytorch_examples.main \
    --script examples/api/operator_api/pytorch_examples/attention_model.py
```

### 格式 2：函数格式

暴露 `def model(*args)` 和 `def get_inputs()`，无需继承 `nn.Module`：

```python
import torch

def model(x, y):
    return torch.relu(x + y) * torch.rsqrt(x)

def get_inputs():
    return [torch.randn(2, 32, 64, dtype=torch.float16),
            torch.randn(2, 32, 64, dtype=torch.float16)]
```

```bash
python -m examples.api.operator_api.pytorch_examples.main \
    --script examples/api/operator_api/pytorch_examples/elementwise_func.py
```

### 格式 3：自由格式

通过 `--entry` 指定脚本中的入口函数名，`--inputs-spec` 指定输入 tensor 规格。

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

`--inputs-spec` 格式：每个 tensor 为 `dim,dim,...:dtype`，空格分隔多个 tensor。
支持的 dtype：`f16`/`fp16`、`f32`/`fp32`、`bf16`。

### 完整示例

- nn.Module 格式：`examples/api/operator_api/pytorch_examples/attention_model.py`
- 函数格式：`examples/api/operator_api/pytorch_examples/elementwise_func.py`
- 自由格式：`examples/api/operator_api/pytorch_examples/simple_matmul_inline.py`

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

### 严格模式与宽松模式

**严格模式（默认）：** 任何不在上述映射表中的算子会导致报错。错误信息会明确告诉你如何添加支持。

**宽松模式：** 使用 `--lenient` CLI 参数或 `strict=False` API 参数，未支持的算子会以 warning 形式跳过，仅仿真已支持的算子部分：

```bash
# CLI 宽松模式
python -m examples.api.operator_api.pytorch_examples.main \
    --script my_model.py --lenient
```

```python
# API 宽松模式
result = pt_to_roofline(
    model_fn=lambda x: torch.gelu(x),  # gelu 不在映射表中
    sample_inputs=[torch.randn(1024, 512, dtype=torch.float16)],
    strict=False,  # 跳过未知算子
)
```

## 新增算子支持

### 方式一：直接映射（单算子对应）

如果 PyTorch 算子可以直接映射到一个 `TileOpCode`，在 `op_mapper.py` 的 `DIRECT_MAP` 中添加一行即可：

```python
# core/frontend/adaptor/pytorch/op_mapper.py

DIRECT_MAP = {
    # ... 已有映射 ...
    "sigmoid": TileOpCode.SIGMOID,   # 新增
}
```

### 方式二：复合算子展开（分解为子操作序列）

如果算子需要分解为多个子操作（如 softmax 分解为 reduce + exp + div），使用 `@register_expansion` 装饰器：

**1. 在 `expansions/` 下新建文件：**

```python
# core/frontend/adaptor/pytorch/expansions/gelu.py

from core.common.entity import MemLoc
from core.frontend.adaptor.pytorch.op_mapper import SubOpBuilder
from .registry import register_expansion


@register_expansion("gelu")
def expand_gelu(node, inputs, output, dtype_expr, shape_expr) -> SubOpBuilder:
    """Expand GELU: x * 0.5 * (1 + erf(x / sqrt(2)))."""
    b = SubOpBuilder()

    # 使用 SubOpBuilder 的方法构建子操作序列
    # 可用方法: gemm, vadd, vsub, vmul, vdiv, vexp, reduce_max,
    #          reduce_sum, broadcast, copy, store
    # 也可直接 append tuple: ("vsqrt", dst, [src], {}, MemLoc.GM)

    div_name = b._fresh("div")
    b._declare_tensor(div_name, shape_expr, dtype_expr, MemLoc.GM)
    b.vdiv(div_name, inputs[0], ...)  # x / sqrt(2)

    # ... 更多子操作 ...

    b._declare_tensor(output, shape_expr, dtype_expr, MemLoc.GM)
    b.vmul(output, inputs[0], ...)
    return b
```

**2. 在 `expansions/__init__.py` 中添加导入：**

```python
from . import gelu  # noqa: F401
```

只需这两步，不需要修改其他任何文件。

### 方式三：aten 算子别名

如果 aten 层算子名与 canonical 名不同（如 `t` → `transpose`），在 `op_mapper.py` 的 `ATEN_ALIASES` 中添加：

```python
ATEN_ALIASES = {
    # ... 已有别名 ...
    "erf": "erf",   # 示例：如果 aten 名与 canonical 名相同则不需要添加
}
```

## 架构

```
core/frontend/adaptor/pytorch/
├── __init__.py      # 公共 API（pt_to_roofline）
├── tracer.py        # 图追踪：symbolic trace + concrete trace fallback
├── op_mapper.py     # 算子注册表（DIRECT_MAP / METADATA_OPS / SUB_OP_MAP）+ SubOpBuilder
├── ir_builder.py    # NodeInfo → KernelIR
├── pipeline.py      # 端到端 pipeline
└── expansions/      # 复合算子展开（插件式，每个算子一个文件）
    ├── __init__.py   # 自动导入所有 expand 模块
    ├── registry.py   # @register_expansion 装饰器
    ├── softmax.py
    ├── rmsnorm.py
    └── silu.py
```

## 注意事项

1. **Dtype 一致性** — 输入 tensor 的 dtype 必须与模型参数的 dtype 匹配。如果输入是 `fp16`，需调用 `model.half()` 转换模型参数。
2. **数据依赖控制流** — 支持 `if x.sum() > 0` 等 tensor 条件分支。优先使用 `torch.fx` symbolic trace（无需实跑），遇到 tensor 条件分支时自动 fallback 到 concrete tracing（用真实输入执行，自动过滤条件判断 ops，只保留贡献到最终输出的计算 ops）。
3. **nn.Linear 权重** — 自动提取，无需手动声明为输入。
4. **标量运算** — 如 `x * self.scale`，标量乘法会被自动处理为单输入 MUL。
5. **内存模型** — PyTorch adaptor 产生的所有 TensorOp 的输入输出默认都在 GM（Global Memory）。tilesim 的 cache 复用分析会自动决定最优访存路径。只有复合算子（softmax、silu 等）展开后的内部中间变量才使用 UB/L0C。
6. **STORE 语义** — 最终输出自动添加 STORE 回 GM，中间 tensor 通过 cache 复用分析决定最小访存。
