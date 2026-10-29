# TileSim 项目概览

TileSim 是一个**算子性能建模与仿真工具**，用于预测深度学习算子在特定硬件配置上的执行时间。

## 1. 核心抽象

- 用前端 DSL 或适配器（PyTorch / TTIR / HIVM）描述算子的 tile 级计算逻辑。
- DSL 编译为 TS-MIR，再进入评估链路。
- 后端依据硬件配置、tiling、分核、pipeline、TileOp costmodel 计算 latency。
- 通过统一 API 返回算子级 latency、组件耗时、访存量、trace 等结果。

TileSim 同时存在两条并行链路：

| 链路 | 定位 | 适用场景 |
|---|---|---|
| **理论极限模型** | roofline / optimal pipeline，估计理论上限 | 快速估极限性能、算法级容量分析 |
| **工程可达模型** | tile task / pipeline / sync / core placement，模拟接近实现的执行 | 模拟实现分支、tiling、核间同步 |

工程可达链路的后端接口设计见 `docs/design/evaluation_api_design.md`，整体结构见 `docs/design/architecture.md`。

## 2. 顶层目录

- `tilesim/`：推荐的公开 Python API facade，主入口包括 `simulate_operator`、`predict_operator`、`predict_tileop`。
- `api/`：dict/JSON 服务包装，兼容现有示例和服务调用。
- `core/common/`：公共枚举、注册中心、后端配置、TileOp 枚举。
- `core/frontend/`：DSL、IR、TTIR/HIVM/PyTorch 前端适配。
- `core/backend/`：工程 costmodel、理论 costmodel、TileOp costmodel、分核 mapping。
- `core/pipeline/`：Operator → DSL 编译 → eval 的端到端流水。
- `core/config/arc_config/`：硬件配置（如 `910B1/910B1.yaml`）。
- `ops/`：算子库（工程模型 / 理论模型 / 自定义模型）。
- `examples/`：API 调用样例。
- `tests/`：单测与系统测试。
- `docs/`：架构、建模、同步、适配器文档。

## 3. 统一 API 入口

新代码优先使用顶层 `tilesim` 包：

```python
import tilesim as ts

result = ts.simulate_operator(
    dsl_func,
    target=ts.BuiltinHardwareTarget(
        ts.ArchName.N910B1,
        aic_core_num=1,
        aiv_core_num=2,
    ),
)
```

常用运行方式：

| 运行方式 | 入口 |
|---|---|
| 算子封装运行 | `EngineeringOperator(...).run()` / `TheoreticalOperator(...).run()` |
| 裸 DSL 直接运行 | `ts.simulate_operator(dsl_func, ...)` |
| 注册/预测 API | `ts.predict_operator(...)` |
| TileOp 单独预测 | `ts.predict_tileop(...)` / `predict_tileop_with_selection(...)` |

可序列化服务层入口：

```python
from api.operator_api.op_latency_predict import op_latency_predict
```

输入关键字段：

- `op_name`：算子类型字符串，映射到 `OpType`。
- `backend_type`：`eng`（工程）或 `theo`（理论）。
- `target`：结构化硬件目标；内置架构使用 `{"type": "builtin", "arch": "910B1"}`，自定义配置使用 `{"type": "custom", "config_path": "..."}`。启动核数也放在该对象中。
- `input_shapes` / `output_shapes`、`input_precision` / `output_precision`。
- `extra_param`：算子自定义参数（tiling 分支、稀疏模式、是否拟合等）。

服务层主流程（`api/operator_api/op_latency_predict.py`）：`init_registry()` → 反序列化 `target` → 解析 `OpType`/`BackendType` → 取算子类 → `op_input_convert()` → `run()` → `_output_format()`。

## 4. 算子注册

注册中心在 `core/common/op_registry.py`，用装饰器注册：

```python
@op_registry.register(OpType.MatMul, BackendType.ENG)
class EngMatmulL0(EngineeringOperator):
    ...
```

算子基类：

- `core/pipeline/basic_operator.py`：`OperatorInput` / `OperatorExtraParam` / `OperatorResult` / `BasicOperator`。
- `core/pipeline/tilesim_eng/eng_operator.py`：`EngineeringOperator`。
- `core/pipeline/tilesim_theo/theo_operator.py`：`TheoreticalOperator`。

一个工程算子类通常实现：`operator_dsl`（绑定 DSL 函数）、`core_mapping`（分核策略，可选）、`_input_check()`、`_dynamic_shape_assign()`。输出 trace / CSV 时通过 `OperatorExtraParam.output` 传入 `OutputOptions`。端到端建模流程见 `docs/guides/operator_modeling_guide.md`。

## 5. 前端、IR、后端

**DSL 前端**（`core/frontend/dsl/`）：`language.py`（`T` 入口）、`ast_to_mir.py`（DSL→TS-MIR lowering）、`expr.py`、`region.py`、`builders.py`。DSL 用法见 `docs/guides/dsl_programming_guide_cn.md`。

**TS-MIR**（`core/frontend/ir/mir/`）：`core.py`（`Module`/`FuncOp`/`TaskOp`/`MirOp`/`ForOp`/`IfOp`）、`schedule/`（subtask、调度、EventEval、costmodel）、`verifier.py`。结构规格见 `docs/design/ts_mir_spec.md`、`docs/design/architecture.md`。

**工程评估链路**：`dsl_to_mir_eng_sim()` → `SubTaskGraph`（按 task grid 延迟展开）→ core mapping（CV group / AIV lane 绑定）→ `EventEvaluator`（按 TileOp costmodel、pipeline、sync、tensor dependency 算耗时）→ trace。

**理论评估链路**：`dsl_to_theo_sim()` → `LogicalGraph` → `RooflineEval`。

## 6. 硬件配置

硬件配置在 `core/config/arc_config/<arch>/<arch>.yaml`，字段包含时钟、存储容量、核拓扑和 `performance_models` 引用。910B3 的性能参数按 `bandwidth_910B3.yaml` / `cube_910B3.yaml` / `vec_910B3.yaml` 拆分；正式加载入口及配置类型位于 `core.arch`，带宽、Cube、Vec 性能函数位于 `core/arch/performance/`。

以 910B1 为例（`cube_core_num=24`、`vec_core_num=48`、`cv_bind=True`），语义为 `(1 AIC + 2 AIV) × 24`：

```text
cv_group_idx   = 0..23
aic_core_idx   = cv_group_idx
aiv_core_idx   = cv_group_idx * 2 + aiv_lane_idx   (aiv_lane_idx = 0..1)
```

CV 架构下 AIC core id 与 AIV core id **不是同一个 flat id**，trace 按 Core group 展示。

## 7. 相关文档

- 快速上手：`docs/guides/quickstart.md`
- DSL 编程：`docs/guides/dsl_programming_guide_cn.md` / `_en.md`
- Arch 模块参考：`docs/guides/arch_module_reference.md`
- 微架构配置扩展：`docs/guides/microarchitecture_config_extension_guide.md`
- 架构：`docs/design/architecture.md`、`ts_mir_spec.md`、`event_view_spec.md`、`evaluation_api_design.md`
- API 参考：`docs/reference/public_api_reference.md`、`docs/reference/dsl_api_reference.md`
