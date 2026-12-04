# TileSim 文档

首次运行从[快速开始](guides/quickstart.md)进入。新增算子先看[算子建模指南](guides/operator_modeling_guide.md)，再按下表选对应架构的 skill。查接口签名、模型选择规则或诊断结果时，可直接进入相应类别。

## 使用与建模 · guides/

| 任务 | 文档 |
| --- | --- |
| 安装、运行模型、导出 trace | [快速开始](guides/quickstart.md) |
| 从算子源码建立模型并验证 | [算子建模指南](guides/operator_modeling_guide.md) |
| 用 DSL 声明 task、计算和搬运 | [中文编程指南](guides/dsl_programming_guide_cn.md) · [English guide](guides/dsl_programming_guide_en.md) |
| 对齐 Cube、Vector 生产消费和 slot 复用 | [CV pipe 建模](guides/cv_pipe_modeling_guide.md) |
| 导入外部 IR，或从 PyTorch 计算理论极限 | [前端适配](guides/frontend_adaptor_guide.md) · [PyTorch 理论极限](guides/theo_limit_pytorch_guide.md) |

## 接口与建模约定 · reference/

| 查询内容 | 文档 |
| --- | --- |
| 运行入口、开关和结果 | [Python API](reference/public_api_reference.md) · [原生工程算子输入](reference/native_eng_inputs.md) |
| DSL 原语签名与语义 | [DSL API](reference/dsl_api_reference.md) |
| 工程仿真的带宽、缓存和时序选择 | [工程仿真策略](reference/engineering_policy.md) |
| SFA 稀疏与分页 KV 的物理地址和搬运 | [SFA 稀疏地址](reference/sfa_sparse_access_identity.md) |
| HiVM 物理地址与共享状态 | [地址、同步和 L2](reference/hivm_address_and_shared_state.md) |
| A5 VF 建模与指令映射 | [VF 建模与验证](reference/vf_modeling_and_validation_guide.md) · [MicroAPI 映射表](reference/a5_microapi_to_micro_instruction_mapping.md) |

## TileOp 成本与硬件参数 · costmodel/

- 查询已注册的 handler、选择 suite 和核对 fallback，见 [TileOp costmodel registry](costmodel/tileop_costmodel_registry.md)。
- 追踪性能参数从配置到预测的调用，见[微架构性能模型](costmodel/microarchitecture_performance.md)、[配置扩展](costmodel/microarchitecture_config_extension_guide.md)和[调用方](costmodel/microarchitecture_prediction_callers.md)。
- 查询特定架构或前端的模型，见 [910B3 带宽](costmodel/910b3_bandwidth_model.md)、[A5 外排](costmodel/a5_external_sort_model.md)和 [Triton TileOp](costmodel/triton_tileop_costmodel.md)。

## 性能分析与采集 · analysis/

- 从[瓶颈分析](analysis/bottleneck-analysis.md)查分析入口、输出和结果解释。专项诊断见[小包搬运](analysis/small_packets.md)和 [HiVM AIC 工作量](analysis/hivm-aic-workload.md)。
- 采集实机或模拟器数据，见 [msprof 指南](analysis/msprof_profiling_guide.md)。

## 内部设计 · design/

- 前端和 IR 开发：[TS-MIR 规格与 OpDef](design/ts_mir_spec.md)、[Verifier 规则](design/verifier_rules.md)、[标量 MIR 和图准备](design/scalar_mir_and_graph_preparation.md)。
- 后端开发：[Evaluation API 与执行计划](design/evaluation_api_design.md)、[Event View](design/event_view_spec.md)。

## 工程开发 · development/

- 按模块找代码，看[工程结构](development/project_structure.md)。沿一次预测跟踪调用，看[工程前后端链路](development/engineering_frontend_to_backend_flow.md)。
- 核对 950PR 的共享带宽调度和写入计费，看[全核共享带宽](development/shared_hbm.md)和 [GM 写入的 HIT/MISS 曲线](development/ub_store_hit_miss.md)。
- 排查已记录的限制，看[已知问题](development/known_issues.md)。

## Agent 按任务选 skill · skills/

| 当前任务 | 入口 |
| --- | --- |
| 将 Ascend C 算子建模为工程 DSL | [A5 算子建模](skills/ascend-c-a5-operator-modeling/SKILL.md) · [A2/A3 算子建模](skills/ascend_c_a2a3_operator_modeling/SKILL.md) |
| 将 A5 MicroAPI 对齐到微指令 | [A5 MicroAPI 映射](skills/a5_microapi_mapping/SKILL.md) |
| 为 Ascend C API 建立成本模型 | [Ascend C API TileOp 建模](skills/ascend_c_api_tileop_costmodel/SKILL.md) |
| 根据微基准数据拟合 TileOp 成本 | [从 microbench 建模](skills/tileop_costmodel_from_microbench/SKILL.md) |
| 用测量结果验证已注册的 Ascend C API 模型 | [Ascend C API 成本验证](skills/validate_ascend_c_api_costmodel/SKILL.md) |
| 对照 TileLang 源码和实测结果验证模型 | [TileLang 建模与精度验证](skills/tilelang_accuracy_validation/SKILL.md) |
| 审核 Torch 算子建模覆盖与证据 | [Torch 算子审计](skills/torch_op_modeling_audit/SKILL.md) |

## 閫氱畻铻嶅悎鎷熷悎妯″瀷

- [妯″瀷涓庢煡璇㈡帴鍙(computer_comm_fuse_model_zh.md)
- [DSL 鎺ュ叆鑼冨洿](computer_comm_fuse_model_dsl_integration_20261203.md)
- [鍚堝叆鍓嶆暣鏀逛笌楠岃瘉](computer_comm_fuse_model_review_hardening.md)
