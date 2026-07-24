# PyTorch Adapter 使用说明

这个目录用于演示如何把 PyTorch eager 模型导出成 `torch.export` 产生的 ATen FX Graph，再交给 tilesim 做理论 Roofline 仿真。

默认流程如下：

```text
PyTorch model/function
  -> torch.export.export()
  -> optional decomposition
  -> ATen FX Graph
  -> tilesim KernelIR
  -> theoretical roofline evaluation
```

## 环境准备

建议从 tilesim 仓库根目录执行：

```bash
python -m examples.api.operator_api.pytorch_examples.main --help
```

如果不在仓库根目录执行，需要确保仓库根目录在 `PYTHONPATH` 中。

## 快速运行

运行目录内的函数格式示例：

```bash
python -m examples.api.operator_api.pytorch_examples.main \
    --script examples/api/operator_api/pytorch_examples/elementwise_func.py
```

运行指定入口函数，并在命令行提供输入 shape/dtype：

```bash
python -m examples.api.operator_api.pytorch_examples.main \
    --script examples/api/operator_api/pytorch_examples/simple_matmul_inline.py \
    --entry compute \
    --inputs-spec 2,64,512:f16 2,512,256:f16
```

导出 ATen FX Graph 调试文件：

```bash
python -m examples.api.operator_api.pytorch_examples.main \
    --script examples/api/operator_api/pytorch_examples/elementwise_func.py \
    --dump-exported-graph build/pytorch_export_dump
```

命令输出中的主要字段：

| 字段 | 含义 |
|---|---|
| `Latency` | tilesim 预测的最终时延，单位为 us |
| `AIC time` | AIC 侧总时延 |
| `AIV time` | AIV 侧总时延 |
| `AIC CUBE` | Cube 计算相关时延 |
| `AIV VEC` | Vector 计算相关时延 |

## 示例脚本格式

CLI 支持三类 PyTorch 脚本，按以下优先级自动探测。

### 1. nn.Module + get_inputs

```python
import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, x, y):
        return torch.relu(x + y)


def get_inputs():
    return [
        torch.empty((2, 32, 64), dtype=torch.float16),
        torch.empty((2, 32, 64), dtype=torch.float16),
    ]
```

运行：

```bash
python -m examples.api.operator_api.pytorch_examples.main \
    --script path/to/model_script.py
```

### 2. model 函数 + get_inputs

```python
import torch


def model(x, y):
    return torch.relu(x + y) * x


def get_inputs():
    return [
        torch.empty((2, 32, 64), dtype=torch.float16),
        torch.empty((2, 32, 64), dtype=torch.float16),
    ]
```

运行方式与 `nn.Module` 格式一致。

### 3. 自由入口函数 + inputs-spec

```python
import torch


def compute(a, b):
    return torch.matmul(a, b)
```

运行：

```bash
python -m examples.api.operator_api.pytorch_examples.main \
    --script path/to/model_script.py \
    --entry compute \
    --inputs-spec 2,64,512:f16 2,512,256:f16
```

`--inputs-spec` 的格式是每个输入一个 `shape:dtype`：

```text
dim,dim,...:dtype
```

当前支持的 dtype 写法包括 `f16`、`fp16`、`f32`、`fp32`、`bf16`。

## CLI 配置开关

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--script` | 必填 | PyTorch 示例脚本路径。 |
| `--accelerator` | `core/config/arc_config/910B4/910B4.yaml` | 硬件配置文件路径。 |
| `--entry` | 自动探测 | 指定脚本中的入口函数名。未设置时会依次查找 `Model` 和 `model()`。 |
| `--inputs-spec` | 使用脚本内 `get_inputs()` | 在命令行提供输入 tensor 的 shape 和 dtype。 |
| `--frontend` | `export` | PyTorch 前端。`export` 使用 `torch.export` ATen FX Graph，`legacy_fx` 使用旧 FX/concrete trace 兼容路径。 |
| `--decomposition` | `none` | 控制 export 后是否进一步分解 IR。可选 `none`、`aten`、`core_aten`、`custom`。 |
| `--export-nonstrict` | 关闭 | 将 `torch.export.export(strict=False)` 传给 PyTorch，适合部分 strict export 失败的模型。 |
| `--lenient` | 关闭 | 宽松模式。遇到未支持 mapper 的 op 时跳过并继续仿真；关闭时会直接报错。 |
| `--effective-program-count` | 不限制 | 覆盖有效并行 program 数。适合小规模 fused/custom kernel，避免默认按全核并行估计。 |
| `--dump-exported-graph` | 不导出 | 指定目录保存 export graph 和节点报告，便于检查实际进入 tilesim 的 ATen 原语。 |

## decomposition 如何选择

建议优先使用默认值：

```bash
--decomposition none
```

它最接近 `torch.export` 直接生成的 ATen FX Graph，保留的算子粒度相对较粗，通常更容易对应到 PyTorch 原始语义。

如果遇到 unsupported op，可以尝试：

```bash
--decomposition aten
```

或：

```bash
--decomposition core_aten
```

这两种模式会把部分复合 ATen op 继续分解成更细的原语，可能提升 mapper 覆盖率，但也可能带来两个影响：

- 预测对象变成更细粒度的算子组合，不一定等价于硬件上的 fused kernel。
- decomposition 可能引入额外 reshape、view、copy、broadcast、index 等辅助节点，需要确认这些节点在 tilesim 中是否有准确 mapper。

`custom` 模式需要通过 Python API 传入 `decomposition_table`，CLI 只暴露枚举值，不负责构造 table。

## eager golden 转 Dynamo wrapper

为了方便用户对任意写法的 pytorch 代码进行仿真，本目录下的转换脚本可以生成一批 Dynamo/export 友好的 wrapper：

```bash
python examples/api/operator_api/pytorch_examples/convert_eager_to_dynamo.py \
    --root golden/gdd/Aclnn \
    --root golden/ascend/Aclnn \
    --output-dir build/golden_dynamo_wrappers \
    --report-csv build/golden_dynamo_wrappers/report.csv
```

生成的 wrapper 会把 tensor 参数提升为 `forward()` 的显式位置参数，非 tensor 参数固化为 Python 常量。对于依赖输入 shape 的控制流，脚本会按不同 JSON case 生成不同 wrapper，相当于对不同 shape 做静态专门化。

转换后立即用 tilesim 仿真：

```bash
python examples/api/operator_api/pytorch_examples/convert_eager_to_dynamo.py \
    --root golden/gdd/Aclnn \
    --root golden/ascend/Aclnn \
    --output-dir build/golden_dynamo_wrappers \
    --report-csv build/golden_dynamo_wrappers/report.csv \
    --simulate \
    --decomposition none \
    --retry-decomposition aten
```

转换脚本常用开关：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--root` | golden 的 `gdd/Aclnn` 和 `ascend/Aclnn` | golden Aclnn 根目录。可重复传入多个目录。 |
| `--output-dir` | `build/golden_dynamo_wrappers` | 生成 wrapper 的目录。 |
| `--report-csv` | `build/golden_dynamo_wrappers/report.csv` | 转换和仿真结果报告。 |
| `--cases-per-api` | `1` | 每个 API 转换的 case 数量，`0` 表示全量。 |
| `--simulate` | 关闭 | 生成 wrapper 后立即调用 tilesim PyTorch adapter 仿真。 |
| `--strict` | 关闭 | 仿真时使用 strict mapper，遇到 unsupported op 直接失败。 |
| `--decomposition` | `none` | 首次仿真使用的 decomposition 模式。 |
| `--retry-decomposition` | `aten` | 首次仿真失败后重试使用的 decomposition 模式；如果和 `--decomposition` 相同则不重试。 |
| `--max-real-input-bytes` | `67108864` | 小于该阈值的 meta tensor 会物化为真实 tensor，用于绕过部分 FakeTensor/meta `.to()` 问题。 |

## Python API

需要更细的控制时，可以直接调用 `pt_to_roofline()`：

```python
import torch
from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline


def model(x, y):
    return torch.relu(x + y) * x


inputs = [
    torch.empty((2, 32, 64), dtype=torch.float16),
    torch.empty((2, 32, 64), dtype=torch.float16),
]

result = pt_to_roofline(
    model_fn=model,
    sample_inputs=inputs,
    op_name="relu_add_mul",
    frontend="export",
    decomposition="none",
    strict=True,
    export_strict=True,
    dump_exported_graph="build/pytorch_export_dump",
)

print(result.latency)
print(result.frontend_report)
print(result.skipped_ops)
```

Python API 还支持 CLI 没有直接表达的高级选项：

| 参数 | 说明 |
|---|---|
| `decomposition_table` | 当 `decomposition="custom"` 时传入自定义 decomposition table。 |
| `custom_op_references` | 为 custom op 提供 PyTorch reference 实现。 |
| `dynamic_shapes` | 传给 `torch.export.export()` 的动态 shape 约束。 |
| `un_parallel_components` | 控制理论后端中哪些组件不能并行。 |
| `backend_config` | 直接传入自定义 tilesim `BackendConfig`。 |

## Custom Op 建议流程

PyTorch adapter 对 custom op 的推荐处理顺序是：

```text
custom op
  -> 用户提供 PyTorch reference
  -> 用户提供 export decomposition
  -> strict 模式下报 unsupported，lenient 模式下跳过
```

如果 custom op 没有真实硬件 fused kernel，建议不要在 tilesim 中额外补一个临时 expansion，而是提供语义等价的 PyTorch reference，让 export/decomposition 展开成普通 ATen 子图：

```python
import torch
from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline


def my_op_reference(x, weight):
    variance = torch.mean(x * x, dim=-1, keepdim=True)
    return x * torch.rsqrt(variance + 1e-6) * weight


result = pt_to_roofline(
    model_fn=model,
    sample_inputs=inputs,
    custom_op_references={
        torch.ops.my_ns.my_op.default: my_op_reference,
    },
)
```

如果 custom op 确实对应可上板执行的 fused kernel，并且需要按 fused kernel 建模，才建议为它补充 tilesim 侧的专用 mapper、expansion 或 DSL 模型。

## 常见问题

### torch.export 失败

可以先尝试：

```bash
--export-nonstrict
```

如果模型里有依赖 tensor value 的 Python 控制流，通常需要把控制流改写成可 export 的形式，或针对不同输入 shape 写成多份静态分支脚本。

### 遇到 unsupported op

优先排查实际导出的 graph：

```bash
--dump-exported-graph build/pytorch_export_dump
```

然后按顺序尝试：

1. 打开 `--decomposition aten` 或 `--decomposition core_aten`。
2. 为缺失 ATen 原语补充 op mapper。
3. 如果是 custom op，提供 PyTorch reference 或 export decomposition。
4. 临时评估整体流程时使用 `--lenient` 跳过未知 op。

### 预测时间和实测差距很大

需要先确认当前 graph 粒度是否匹配真实执行形态：

- 如果真实执行的是 fused kernel，但 FX graph 被分解成很多 ATen 原语，理论预测不一定能代表 fused kernel。
- 如果真实 kernel 只启动少量 program，而 tilesim 默认按全核并行，需要设置 `--effective-program-count`。
- 如果 mapper 是粗略近似，例如把复杂 backward 或 layout op 映射到简单 TileOp，需要补更准确的 mapper 或 DSL 模型。

更完整的设计说明见 docs/PYTORCH_ADAPTOR.md。
