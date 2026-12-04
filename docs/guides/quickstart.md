# 快速开始

本页介绍如何从源码安装 TileSim，并通过公开的 `tilesim` Python API 完成一次工程可达性能仿真。

## 1. 安装

```bash
git clone <repo-url> tilesim
cd tilesim

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

验证公开入口：

```bash
python -c "import tilesim as ts; print(ts.ArchName.N910B1.value)"
```

## 2. 第一个模型

将以下内容保存为仓库根目录下的 `quickstart.py`。TileSim 会读取 DSL 函数的 Python 源码完成 lowering，因此不要直接在交互式解释器中定义该函数。

```python
import tilesim as ts


@ts.T.prim_func
def vec_add(
    a: ts.T.Tensor((1024,), "float16"),
    b: ts.T.Tensor((1024,), "float16"),
    c: ts.T.Tensor((1024,), "float16"),
):
    with ts.T.task("vadd", grid=(8,), core_type="AIV") as block:
        a_ub = ts.T.alloc.ub((128,), "float16")
        b_ub = ts.T.alloc.ub((128,), "float16")
        ts.T.copy(a[block * 128:(block + 1) * 128], a_ub)
        ts.T.copy(b[block * 128:(block + 1) * 128], b_ub)
        c_ub = ts.T.compute.add(a_ub, b_ub)
        ts.T.copy(c_ub, c[block * 128:(block + 1) * 128])


result = ts.simulate_operator(
    vec_add,
    target=ts.BuiltinHardwareTarget(
        ts.ArchName.N910B1,
        aic_core_num=1,
        aiv_core_num=2,
    ),
)

print(f"latency: {result.latency:.6f} us")
print(f"vector time: {result.aiv_vec_time:.6f} us")
print(f"events: {len(result.trace or [])}")
```

运行：

```bash
python quickstart.py
```

`OperatorResult` 包含 AIC/AIV 各流水单元耗时、数据搬运量、cycle 统计、事件 trace 和调优元数据。字段说明见 [Python API 参考](../reference/public_api_reference.md)。

## 3. 输出 trace 和 CSV

默认情况下，`simulate_operator` 只返回内存中的 `OperatorResult`。需要落盘分析文件时，显式传入 `OutputOptions`：

```python
result = ts.simulate_operator(
    vec_add,
    target=ts.BuiltinHardwareTarget(
        ts.ArchName.N910B1,
        aic_core_num=1,
        aiv_core_num=2,
    ),
    output_options=ts.OutputOptions(
        output_dir="output/quickstart_vec_add",
        export_chrome_trace=True,
        export_event_trace=True,
        export_pipe_utilization=True,
    ),
)
```

会生成：

| 文件 | 含义 |
|---|---|
| `trace.json` | Chrome / Perfetto trace，用于时间线可视化。 |
| `events.json` | TileSim 机器分析事件，保留事件、依赖和 summary。 |
| `OpBasicInfo.csv` | 类 msprof op 的算子级统计。 |
| `PipeUtilization.csv` | 类 msprof op 的每 CV / 每 pipe 利用率统计。 |

CSV 只填写 TileSim 当前能可靠给出的字段；没有来源的字段不会输出或保持为空。

## 4. 选择硬件配置

查询内置架构：

```bash
python -c "import tilesim as ts; print([a.value for a in ts.builtin_arch_names()])"
```

`arch` 可以传入 `ArchName`、内置名称字符串或自定义 YAML 路径。内置配置存在不等于所有模型都已在相应硬件上完成精度验证。

## 5. 运行方式速览

| 运行方式 | 入口 | 开关位置 |
|---|---|---|
| 算子封装运行 | `EngineeringOperator(...).run()` / `TheoreticalOperator(...).run()` | `OperatorInput`、`OperatorExtraParam`、子类属性 |
| 裸 DSL 直接运行 | `ts.simulate_operator(dsl_func, ...)` | 函数参数 |
| 注册/预测 API | `ts.predict_operator(...)` | class/instance/request dict/kwargs |
| TileOp 单独预测 | `ts.predict_tileop(...)` / `predict_tileop_with_selection(...)` | `TileOpRequest` 或关键字参数 |

详细说明见 [Python API 参考](../reference/public_api_reference.md)。

## 6. 运行仓库示例

从仓库根目录运行完整的工程可达示例集合：

```bash
python -m examples.api.operator_api.eng_examples.run_all
```

示例覆盖裸 DSL、算子类、注册/预测和 JSON/服务调用，包含 Add、Softmax、RmsNorm、MatMul、LayerNorm 和 FlashAttention。用法与输出说明见[工程可达示例](../../examples/api/operator_api/eng_examples/README.md)。

`api/` 是兼容现有 JSON/服务调用的包装层；新代码优先使用顶层 `tilesim` API。

## 7. 下一步

- [算子建模指南](operator_modeling_guide.md)：编写 DSL、task、存储、TileOp 与 CV pipe。
- [DSL API 参考](../reference/dsl_api_reference.md)：`T.*` 全部签名。
- 沿[工程前后端链路](../development/engineering_frontend_to_backend_flow.md)跟踪一次预测经过的模块。
- [已知问题](../development/known_issues.md)：了解当前能力边界。
