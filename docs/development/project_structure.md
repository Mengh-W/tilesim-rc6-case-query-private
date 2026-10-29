# TileSim 工程结构说明

本文描述当前 TileSim 工程目录结构。除微架构参数配置标准化外，基础结构已经收敛。

## 1. 顶层目录

| 目录 | 作用 | 当前状态 |
| --- | --- | --- |
| `tilesim/` | 面向用户的公开 Python API facade，供未来 whl 暴露稳定入口。 | 保留，当前 public API 权威入口。 |
| `api/` | 示例和服务层 API，包装 `core/` 能力并返回更格式化的响应。 | 保留，和 `tilesim/` 并存；长期是否合并后续评估。 |
| `core/` | 核心实现，包括 DSL、TS-MIR、planning、evaluation、TileOp costmodel、理论模型后端。 | 保留，主开发目录。 |
| `ops/` | 算子库，分工程可达和理论极限两类。 | 保留，新算子实现入口。 |
| `configs/` | 非微架构主配置，目前用于 trace diff registry 等轻量配置。 | 保留。 |
| `examples/` | API 和算子运行示例。 | 保留；示例输出不提交。 |
| `scripts/` | 项目维护、验证和校准脚本；按 `maintenance/`、`validation/`、`calibration/` 分类。 | 保留。 |
| `tests/` | 单测和系统测试。 | 保留。 |
| `docs/` | 当前指南、设计、参考和项目内 agent skill。 | 保留。 |
| `version/` | 版本元数据。 | 保留。 |

本地工具目录：

| 目录 | 说明 |
| --- | --- |
| `.claude/`、`.codeartsdoer/`、`.omc/` | agent / orchestration 本地工作配置。 |
| `.idea/` | IDE 配置。 |
| `.venv/` | 本地虚拟环境，已加入 `.gitignore`。 |

这些目录不属于发布包主体；如需要源码级极简工作区，可在本地自行移除 `.venv/` 和 IDE/agent 配置目录。

## 2. `core/` 结构

| 目录 | 作用 |
| --- | --- |
| `core/arch/` | 架构名称、架构配置加载和 arch facade。 |
| `core/config/arc_config/` | 现有微架构配置文件。微架构参数标准化后续专项会重点整理这里。 |
| `core/arch/performance/` | 独立的微架构性能请求、预测结果和可注册性能函数。 |
| `core/common/` | 共享 DTO、枚举、后端轻量配置、trace/export/summary 等工具。 |
| `core/frontend/dsl/` | 当前正式 Python DSL。 |
| `core/frontend/ir/mir/` | TS-MIR 节点、schema、effects、verifier、event view 等前端 IR 基础能力。 |
| `core/frontend/adaptor/` | HIVM / TTIR / PyTorch 等外部 IR 对接入口，目标是转到 TS-MIR 或 LogicalGraph。 |
| `core/backend/planning/` | 生成执行方案：分核 placement、subtask 排序、`ExecutionPlan`。 |
| `core/backend/evaluation/` | 消费确定的 `ExecutionPlan`，执行事件级 eval 和统计输出。 |
| `core/backend/tile_op_costmodel/` | TileOp 实体、统一 registry/dispatcher、共享 `vector_steps.py`，以及 plain、Ascend C costmodel。PLAIN 算子的步骤定义和 handler 放在同一个 `plain_ops/*_op.py` 文件。 |
| `core/backend/theoretical_costmodel/` | 理论极限模型后端，包含 LogicalGraph 和 roofline evaluation。 |
| `core/backend/vf_costmodel/` | VF 独立开发模块，明确保留。 |
| `core/pipeline/` | 工程可达、理论极限、HIVM、TTIR/Triton 等 pipeline 入口。 |

## 3. `ops/` 结构

| 目录 | 作用 |
| --- | --- |
| `ops/eng/` | 工程可达算子。统一走 DSL -> TS-MIR -> EventEval。 |
| `ops/eng/<op>/<arch>/dsl.py` | 工程可达 DSL kernel 实现。 |
| `ops/eng/<op>/a2a3/` | A2/A3 工程可达算子包装，CV 通信用 pipe `push/pop` 表达。 |
| `ops/eng/<op>/a2a3_ascend_c/` | A2/A3 Ascend C 模型，与 `a2a3`、`a5`、`common` 同级。 |
| `ops/eng/<op>/operator.py` | 多架构算子的分发入口，如 `rms_norm`、`moe_gating_topk`；单实现算子没有此文件。 |
| `ops/eng/<op>/<arch>/operator.py` | 实现类负责输入检查、动态参数、DSL 绑定、tiling 和 costmodel 选择。单实现使用类装饰器注册，多实现的具体类不注册。 |
| `ops/eng/<op>/a5/`、`ops/eng/<op>/common/` | A5 实现及共享实现，目录内 `__init__.py` 导出实现类。 |
| `ops/eng/adaptors/hivm/`、`ops/eng/adaptors/ttir/` | 工程可达 IR adaptor；`common/operator.py` 定义并注册实现类。 |
| `ops/theo/` | 理论极限算子。统一走 DSL -> TS-MIR -> LogicalGraph / RooflineEval。 |

## 4. `docs/` 结构

文档按用途分五类，集中在本目录（入口索引见 `docs/README.md`）：

- `docs/guides/`：操作指南（`project_overview`、`dsl_programming_guide_cn/en`、`operator_modeling_guide`、`cv_pipe_modeling_guide`、`frontend_adaptor_guide`、`sync_ops_guide`、`tiling/`、`msprof_profiling_guide`、`msprof_op_simulator_guide`）。
- `docs/design/`：架构设计（`architecture`、`ts_mir_spec`、`event_view_spec`、`op_schema_guide`、`verifier_rules`、`evaluation_api_design`、`tileop_costmodel_registry`、`low_latency_inference`）。
- `docs/reference/`：参考手册（`public_api_reference`、`tileop_costmodel_coverage`、`tileop_dsl_costmodel_matrix[_cn]`）。
- `docs/skills/`：Agent 技能和使用说明（`automatic_operator_modeling`、`tilelang_accuracy_validation`、`modeling/`、`usage/`）。
- `docs/development/`：贡献指南（`project_structure`、`code_review_guide`、`known_issues`）。

## 5. 已清理的本地产物

本次目录整理已删除以下未跟踪/忽略产物：

- `output/`
- `accuracy_artifacts/`
- `.pytest_cache/`
- 全部 `__pycache__/`
- `.DS_Store`
- `run.log`

`.gitignore` 已补充：

- `.venv/`
- `outputs/`
- `accuracy_artifacts/`
- `sim_output/`
- `prof_results*/`

## 6. 当前结构判断

当前结构已经满足当前基础目标：

- 工程可达、理论极限、TileOp、public API、trace diff 和 verifier 主链路已收敛。
- `core/backend/planning/` 和 `core/backend/evaluation/` 已分开：前者生成执行计划，后者只消费确定计划。
- 当前文档入口已切到操作指南和 public API 指南。

暂不建议继续做大规模目录迁移。后续结构调整应围绕专项展开，而不是再做泛化重排。

## 7. 后续可能的结构专项

1. **微架构模型继续校准**
   - 独立性能层位于 `core/arch/performance/`，架构参数位于 `core/config/arc_config/`
   - 910B3 已接入配置式带宽与 Cube 模型；新增架构可复用函数或注册新函数
   - 后续补充更多访存因素的实测数据，并统一微架构探索 API 输入

2. **TileOp costmodel 内部治理**
   - 继续减少内部旧命名
   - 保持单 registry 和 suite/fallback 两层查找逻辑简单

3. **`api/` 服务层与 `tilesim/` public API 的长期关系**
   - 当前 `tilesim/` 是权威公开面
   - `api/` 是服务层/示例层
   - 是否合并或保留双入口，待 whl 发布前再评估

4. **本地工具目录治理**
   - `.claude/`、`.codeartsdoer/`、`.omc/`、`.idea/` 是否保留在项目根目录，由本地工作流决定
   - 这些目录不影响 git 工作区清洁度
