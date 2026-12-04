# TileSim 工程结构

从用户调用定位代码时，先确定输入走工程仿真还是理论极限。工程算子或外部 IR 经 TS-MIR、执行计划和事件仿真得到时序；理论算子通过 LogicalGraph 和 Roofline 估算上限。完整示例见[工程前后端链路](engineering_frontend_to_backend_flow.md)和 [PyTorch 理论极限指南](../guides/theo_limit_pytorch_guide.md)。

| 要定位的行为 | 源码入口 |
| --- | --- |
| Python 公共接口与 dict/JSON 服务封装 | [tilesim/](../../tilesim/) · [api/](../../api/) |
| 工程算子输入绑定、tiling 和 DSL | [ops/eng/](../../ops/eng/) 下按算子和架构查找 `operator.py` 和 `dsl.py` |
| 理论算子与理论后端 | [ops/theo/](../../ops/theo/) · [theoretical_costmodel/](../../core/backend/theoretical_costmodel/) |
| DSL 原语、外部 IR 转换、共享 TS-MIR 和校验 | [dsl/](../../core/frontend/dsl/) · [adaptor/](../../core/frontend/adaptor/) · [ir/mir/](../../core/frontend/ir/mir/) |
| 分核、排序、事件时序 | [planning/](../../core/backend/planning/) 生成计划，[evaluation/](../../core/backend/evaluation/) 执行计划 |
| TileOp 和 VF 成本 | [tile_op_costmodel/](../../core/backend/tile_op_costmodel/) · [vf_costmodel/](../../core/backend/vf_costmodel/) |
| 硬件能力与架构配置 | [arch/](../../core/arch/) · [arc_config/](../../core/config/arc_config/) |
| 阶段编排与仿真后的诊断 | [pipeline/](../../core/pipeline/) · [performance_analysis/](../../core/performance_analysis/) |
| 运行示例、维护脚本和回归测试 | [examples/](../../examples/) · [scripts/](../../scripts/) · [tests/](../../tests/) |

增加算子从[算子建模指南](../guides/operator_modeling_guide.md)进入；维护成本模型从 [TileOp registry](../costmodel/tileop_costmodel_registry.md)进入。接口、内部设计和按任务选择的 skill 见[文档索引](../README.md)。
