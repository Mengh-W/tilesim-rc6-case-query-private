# TileSim

TileSim 是面向 NPU 算子的性能建模与仿真框架。它根据算子形状、数据类型、硬件配置和 tiling 参数，预测算子时延、各流水单元耗时、计算量、访存量与利用率，并输出可用于性能分析和调优的结果。

项目同时支持两类模型：

- **工程可达模型（`eng`）**：通过 Tile DSL、IR、调度优化和硬件代价模型估算实际可达性能。
- **理论极限模型（`theo`）**：根据计算量、访存量和硬件峰值估算性能上界。

此外，TileSim 提供算子级、PTO ISA 级和 Tile Op 级 API，并支持 TTIR、HIVM 与 PyTorch 等输入或适配流程。

## 快速开始

### 1. 环境准备

建议使用 Python 3.13。克隆项目后，在仓库根目录创建虚拟环境并安装依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

当前项目直接从源码目录导入模块，因此运行示例前需要将仓库根目录加入 `PYTHONPATH`：

```bash
export PYTHONPATH="$(pwd):${PYTHONPATH}"
```

以上命令应在 TileSim 仓库根目录执行。

### 2. 运行工程模型示例

```bash
cd examples/api/operator_api/eng_examples/01-matmul
python main.py
```

示例读取 `input_example.json`，并将预测结果写入 `output_example.json`。输入既可以使用 `input_shapes`、`output_shapes` 和精度字段描述，也可以通过 `input_dict` 直接绑定模型符号。

一个最小的 MatMul 请求如下：

```json
{
  "op_name": "MatMul",
  "input_shapes": [[2048, 512], [512, 1024]],
  "output_shapes": [[2048, 1024]],
  "input_precision": ["FLOAT16", "FLOAT16"],
  "output_precision": ["FLOAT32"],
  "backend_type": "eng",
  "accelerator": "core/config/arc_config/910B1/910B1.yaml",
  "extra_param": {
    "tuning_candidates": [
      {"tm": 128, "tn": 256, "tk1": 256, "tk0": 64}
    ]
  }
}
```

也可以直接调用 Python API：

```python
from api.operator_api.op_latency_predict import op_latency_predict

request = {
    "op_name": "MatMul",
    "input_shapes": [[2048, 512], [512, 1024]],
    "output_shapes": [[2048, 1024]],
    "input_precision": ["FLOAT16", "FLOAT16"],
    "output_precision": ["FLOAT32"],
    "backend_type": "eng",
    "accelerator": "core/config/arc_config/910B1/910B1.yaml",
    "extra_param": {
        "tuning_candidates": [
            {"tm": 128, "tn": 256, "tk1": 256, "tk0": 64}
        ]
    },
}

result = op_latency_predict(request)
print(result["latency"])
```

`accelerator` 可以是相对于仓库根目录的路径，也可以是有效的绝对路径。若未显式传入 `core_num`，TileSim 会使用对应硬件配置中的默认核数。

## 输入与输出

算子级 API 的常用输入字段如下：

| 字段 | 说明 |
| --- | --- |
| `op_name` | 算子名称，例如 `MatMul`、`Add` 或 `TTIR` |
| `backend_type` | `eng`（工程可达）或 `theo`（理论极限） |
| `input_shapes` / `output_shapes` | 输入和输出张量形状 |
| `input_precision` / `output_precision` | 输入和输出数据类型 |
| `input_dict` | 可选；直接向模型符号赋值，使用时可省略精度字段 |
| `accelerator` | `core/config/arc_config` 下的硬件 YAML 配置 |
| `core_num` | 可选；参与建模的核数 |
| `extra_param` | 算子专属参数和 tiling 候选配置 |

预测结果主要包含：

- 总时延 `latency`、算子体时延和 kernel launch 开销；
- CUBE、VEC、MTE、FIXPIPE 等组件时延；
- CUBE/VEC 利用率、计算 workload 和各层级访存量；
- 最优 tiling 信息及工程模型生成的优化提示。

参数的完整约束以各示例输入和对应算子实现为准。当前支持的工程算子和 Tile Op 列表见 [`ops/README.md`](ops/README.md)。

## 更多运行方式

### 理论极限模型

```bash
cd examples/api/operator_api/theo_examples
python theo_op_api_example.py
```

### TTIR 建模

```bash
cd examples/api/operator_api/ttir_examples
python ttir_eng_op_example.py   # 工程可达模型
python ttir_theo_op_example.py  # 理论极限模型
```

TTIR 请求使用 `op_name: "TTIR"`，并在 `extra_param` 中指定：

```json
{
  "ttir_path": "./ttir_code/triton_unk_fused_cat_8.ttir",
  "input_list": [[], [], 128, 568]
}
```

- `ttir_path`：待分析的 TTIR 文件路径；
- `input_list`：调用算子时传入的标量或编译期参数，没有时可留空。

示例目录还包含 HIVM、PyTorch、FlashAttention 和经典算子 API 的用法，可从 [`examples/api/operator_api`](examples/api/operator_api) 浏览。

## 硬件配置

硬件配置位于 [`core/config/arc_config`](core/config/arc_config)，当前包含 910B、David、GB200、H 系列、R 系列、MLU 系列等配置。配置文件描述核数、计算吞吐、内存层级和带宽等代价模型参数。

如需新增或调整配置，请参考 [`core/config/README.md`](core/config/README.md) 和 [`docs/tiling_config`](docs/tiling_config)。

## 开发与测试

运行全部测试：

```bash
python -m pytest tests/ut tests/st -v --tb=short
```

也可以分别执行：

```bash
python -m pytest tests/ut -v --tb=short
python -m pytest tests/st -v --tb=short
```

构建 Python 包：

```bash
python -m pip install build
python -m build
```

## 项目结构

```text
tilesim/
├── api/                 # 算子级、PTO ISA 级和 Tile Op 级接口
├── core/
│   ├── frontend/        # DSL/TTIR 等前端与 IR 构建
│   ├── backend/         # 工程代价模型、优化与评估
│   ├── pipeline/        # 端到端建模流水线
│   └── config/          # 硬件与模型配置
├── ops/                 # 工程模型和理论模型的算子实现
├── examples/            # API 使用与性能分析示例
├── tests/               # 单元测试与系统测试
└── docs/                # 架构、建模和适配文档
```

## 文档索引

- [工程架构](docs/ENGINEERING_ARCHITECTURE.md)：模块职责、核心数据流和关键类型。
- [算子建模指南](docs/OPERATOR_MODELING_GUIDE.md)：使用 Tile DSL 新增工程算子模型。
- [PyTorch 适配](docs/PYTORCH_ADAPTOR.md)：从 PyTorch 模型接入 TileSim。
- [Tile Op Cost Model API](api/tile_op_api/TILE_OP_COSTMODEL_API.md)：Tile Op 级代价模型接口。
- [同步操作说明](docs/SYNC_OPS.md)：同步原语及其建模语义。
- [SSA 测试说明](tests/SSA_TEST_README.md)：SSA 相关测试与覆盖范围。
