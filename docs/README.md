# TileSim 文档

第一次使用请从 [快速开始](guides/quickstart.md) 进入；准备编写或迁移算子时，继续阅读 [算子建模指南](guides/operator_modeling_guide.md)。想查运行入口、开关和输出文件，看 [Python API 参考](reference/public_api_reference.md)。

## 使用指南

- [快速开始](guides/quickstart.md) — 安装、最小 DSL 示例、运行方式和输出 artifact。
- [项目总览](guides/project_overview.md) — TileSim 是什么、目录结构、API 和两条评估链路。
- [算子建模指南](guides/operator_modeling_guide.md) — DSL 建模流程、task、存储、TileOp 与 CV pipe。
- [DSL 编程指南中文](guides/dsl_programming_guide_cn.md) / [英文](guides/dsl_programming_guide_en.md) — DSL 完整写法。
- [CV pipe 建模指南](guides/cv_pipe_modeling_guide.md) — push/pop、broadcast fanout、2-lane split 和 pipe 容量。
- [同步操作指南](guides/sync_ops_guide.md) — barrier、fence、flag 和 pipe token。
- [TileOp costmodel suite 选型](guides/tileop_costmodel_suites.md) — plain、ascend_c_api 的使用场景、fallback 和状态语义。
- [前端 adaptor 指南](guides/frontend_adaptor_guide.md) — PyTorch 等外部前端输入与转换。
- [HiVM 地址与共享状态](reference/hivm_address_and_shared_state.md) — GM 物理地址、运行时输入、AIC/AIV 同步与 L2 建模边界。
- [msprof 采集指南](guides/msprof_profiling_guide.md) — msprof op 单算子统计采集。
- [msprof op simulator 指南](guides/msprof_op_simulator_guide.md) — CAModel / simulator trace 采集。

## 设计

- [架构设计](design/architecture.md) — DSL → TS-MIR → SubTaskGraph → EventEvaluator 分层。
- [TS-MIR 规格](design/ts_mir_spec.md) — FuncOp、TaskOp、MirOp 和 effects。
- [Event View 规格](design/event_view_spec.md) — Event、ResourceId、predecessor 和延迟展开。
- [Evaluation API 设计](design/evaluation_api_design.md) — BackendConfig、ResolvedBackend、EvaluationRequest、ExecutionPlan 和 Planner。
- [TileOp costmodel registry](design/tileop_costmodel_registry.md) — suite、fallback、版本和模型状态。
- [Verifier 规则](design/verifier_rules.md) — TS-MIR 静态校验规则。
- [微架构性能模型](design/microarchitecture_performance.md) — 架构配置与性能函数。

## 参考

- [Python API 参考](reference/public_api_reference.md) — 顶层 `tilesim` 公共入口、运行方式和输出开关。
- [DSL API 参考](reference/dsl_api_reference.md) — `T.*` DSL 的签名与语义。
- [TileOp costmodel 覆盖表](reference/tileop_costmodel_coverage.md) — 各 TileOp、suite 与模型状态。
- [DSL ↔ TileOp ↔ costmodel 矩阵中文](reference/tileop_dsl_costmodel_matrix_cn.md) / [英文](reference/tileop_dsl_costmodel_matrix.md)。
- [A5 MicroAPI 到微指令映射](reference/a5_microapi_to_micro_instruction_mapping.md)。

## Agent 技能

- [automatic_operator_modeling/](skills/automatic_operator_modeling/) — 自动化算子建模技能。
- [tilelang_accuracy_validation/](skills/tilelang_accuracy_validation/) — tilelang 精度验证流程。
- [a5_microapi_mapping/](skills/a5_microapi_mapping/) — A5 RegBase helper / MicroAPI 映射流程。
- [modeling/](skills/modeling/) — 理论与工程算子建模辅助说明。
- [usage/](skills/usage/) — 公开预测入口的使用说明。

## 开发

- [工程结构说明](development/project_structure.md)。
- [已知问题](development/known_issues.md)。

## Computer-Comm-Fuse-Model Fusion

- [Computer-Comm-Fuse-Model Fusion Case Query — Technical Design](computer_comm_fuse_model.md)
- [Computer-Comm-Fuse-Model Fusion Case Query — 中文使用说明](computer_comm_fuse_model_zh.md)
- [Computer-Comm-Fuse-Model Hardware Parameter Adjustment](computer_comm_fuse_model_hardware_calibration.md)
- [Computer-Comm-Fuse-Model Case Query — Test and Validation Report (2026-12-02)](computer_comm_fuse_model_test_report_20261203.md)
- [Computer-Comm-Fuse-Model Case Query Delivery Notes](computer_comm_fuse_model_delivery.md)
- [Computer-Comm-Fuse-Model PR Update Guide](computer_comm_fuse_model_pr_update.md)
