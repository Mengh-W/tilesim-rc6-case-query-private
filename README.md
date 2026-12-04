# TileSim

TileSim 是一个面向深度学习算子的轻量级性能建模与仿真工具。它根据算子的计算、数据搬运、任务划分和流水依赖，结合目标硬件的架构参数与 TileOp costmodel，估算算子时延、各硬件流水部件耗时、数据搬运量和事件时间线。

TileSim 的核心目标是：在不运行真实 kernel 的情况下，快速复现算子性能、定位瓶颈、比较 tiling / 分核 / 流水方案，并支撑离线调优。

## 能力

| 能力 | 说明 |
|---|---|
| 工程可达性能仿真 | 建模 task、tile、AIC/AIV 分工、数据搬运、同步与流水依赖，估算接近具体实现方案的执行时延。 |
| 理论极限评估 | 基于计算量、搬运量和 Roofline 模型估算算子的性能上界。 |
| Python 算子 DSL | 使用 `T.task`、`T.alloc.*`、`T.copy`、`T.compute.*` 和 pipe 描述 tile 级硬件执行过程。 |
| 多种前端输入 | 支持 Python DSL，并保留 PyTorch、TTIR 和 HIVM 等适配路径。 |
| TileOp costmodel | 对单个向量、Cube、搬运或规约 TileOp 进行时延评估，并记录模型 suite、版本、状态与 fallback。 |
| 架构配置 | 通过 YAML/CSV 描述核心数、存储容量、带宽、Cube 吞吐和向量指令周期。 |
| 性能分析输出 | 返回端到端 latency、组件耗时、cycle、搬运量、调度信息、Chrome/Perfetto trace 和 msprof 风格 CSV。 |

TileSim 只做性能建模，不执行真实张量计算，也不验证算子的数值正确性。

## 工作原理

```mermaid
flowchart LR
    A["Python DSL / PyTorch / TTIR / HIVM"] --> B["Frontend / adaptor"]
    B --> C["工程可达链路"]
    B --> D["理论极限链路"]
    C --> E["TS-MIR / ExecutionPlan / SchedulerEval"]
    D --> F["LogicalGraph / RooflineEval"]
    G["架构 YAML / CSV"] --> E
    G --> F
    H["TileOp costmodel"] --> E
    E --> I["OperatorResult / trace / CSV"]
    F --> I
```

| 链路 | 关注点 | 适用场景 |
|---|---|---|
| 工程可达模型 | tile 划分、task 顺序、核映射、流水重叠、同步和具体 TileOp 时延 | 评估一个接近实现的算子方案 |
| 理论极限模型 | 总计算量、总搬运量和 Roofline 上界 | 快速估算上限、比较算法或架构 |

## 安装

```bash
git clone <repo-url> tilesim
cd tilesim

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

验证安装：

```bash
python -c "import tilesim as ts; print(ts.ArchName.N910B1.value)"
```

## 第一个性能模型

将下面内容保存为 `quickstart.py`，然后从仓库根目录运行 `python quickstart.py`：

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
    output_options=ts.OutputOptions(
        output_dir="output/quickstart_vec_add",
        export_chrome_trace=True,
        export_pipe_utilization=True,
    ),
)

print(f"latency: {result.latency:.6f} us")
print(f"vector time: {result.aiv_vec_time:.6f} us")
print(f"events: {len(result.trace or [])}")
```

DSL 函数会读取其 Python 源码完成 lowering，因此应定义在 `.py` 文件中，而不是直接写在交互式解释器里。

## 运行方式

TileSim 的常用运行方式如下。

| 方式 | 入口 | 适用场景 |
|---|---|---|
| 算子封装运行 | `EngineeringOperator(...).run()` / `TheoreticalOperator(...).run()` | 正式算子模型和算子库调用 |
| 裸 DSL 直接运行 | `tilesim.simulate_operator(dsl_func, ...)` | 快速调试一个 `@T.prim_func` |
| 注册/预测 API | `tilesim.predict_operator(...)` | 按类、实例、注册名称或 request dict 运行 |
| Triton TTIR 预测 | `tilesim.predict_ttir(...)` | 使用 TileOp 标定数据预测 TTIR 内核耗时 |
| TileOp 单独预测 | `tilesim.predict_tileop(...)` / `predict_tileop_with_selection(...)` | 只评估单个 TileOp costmodel |

输出 artifact 通过 `OutputOptions` 控制，可生成：

- `trace.json`：Chrome/Perfetto trace；
- `events.json`：TileSim 机器分析事件；
- `OpBasicInfo.csv`、`PipeUtilization.csv`：msprof-op 风格统计表。

详细开关见 [Python API 参考](docs/reference/public_api_reference.md)。

完整可运行示例见[工程可达算子仿真示例](examples/api/operator_api/eng_examples/README.md)，从仓库根目录执行 `python -m examples.api.operator_api.eng_examples.run_all`。

## 项目结构

```text
tilesim/    推荐的 Python public API facade
api/        dict/JSON 服务包装
core/       DSL、IR、评估器、架构配置与 costmodel
ops/        工程可达和理论极限算子模型
examples/   可运行示例
tests/      单元测试与系统测试
docs/       使用指南、架构说明与 API 参考
```

## 文档

- [文档索引](docs/README.md)
- [快速开始](docs/guides/quickstart.md)
- [算子建模指南](docs/guides/operator_modeling_guide.md)
- [工程前后端链路](docs/development/engineering_frontend_to_backend_flow.md)
- [Python API 参考](docs/reference/public_api_reference.md)
- [DSL API 参考](docs/reference/dsl_api_reference.md)
- [TileOp 模型注册与选择](docs/costmodel/tileop_costmodel_registry.md)
- [已知问题](docs/development/known_issues.md)

## 开发

运行常用测试：

```bash
PYTHONPATH=. pytest tests/ut/ -q
```

源码打包：

```bash
python -m build
```


## Computer-Comm-Fuse-Model 通算融合算子 Case 查询

THEO 后端支持使用冻结的 Computer-Comm-Fuse-Model 1.0.0 拟合模型查询通算融合算子 Case。新 Case 无需手工准备
40+8 特征账本：TileSim 会从 Case 元数据自动生成 RC4 物理特征，再调用 Computer-Comm-Fuse-Model 两阶段模型，
返回 Mean / Persistent / Critical 的 Stage 1 四流水和 Stage 2 E2E 预测。

```bash
python scripts/query_computer_comm_fuse_model.py \
  --op MoeDistributeDispatchV3 \
  --case-json examples/computer_comm_fuse_model/new_v3_dispatch_ep2_b48.json \
  --target critical
```

支持的训练域、输入合同、模型假设及公共 API 见
[Computer-Comm-Fuse-Model Fusion Case Query](docs/computer_comm_fuse_model.md)。当前仅支持 AIV=48、`950DT_9582` 和已有的七个训练域；V2 的 Computer-Comm-Fuse-Model 特征 `q` 按训练元数据固定为 1（包括 BF16 类别），V3 为 0。
该 Case-to-feature 路径基于 `fit_rc4.py` 公式，不代表完整 Ascend C DSL/MIR/VF 特征等价验收。
