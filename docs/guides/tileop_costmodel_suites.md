# TileOp CostModel Suite 选型

TileSim 目前有两类 TileOp costmodel suite。建模时先按精度需求选择 suite，再看生成的覆盖表；没有覆盖或状态不是 `real` 的数字，不应该直接当精度结论使用。

| Suite | 适用场景 | 说明 |
|---|---|---|
| `plain` | 快速工程估算和 smoke test。 | 默认 suite。主要按 TileOp shape、dtype、存储位置估时，不深度建模 Ascend C API attrs。 |
| `ascend_c_api` | 已覆盖 Ascend C API 的精度建模。 | 会消费 API attrs；未完全建模的 API 可能返回 `approximation` 或 `placeholder`。 |

推荐组合：

| 场景 | `suite` | `fallback_suite` |
|---|---|---|
| 普通 DSL / operator 开发 | `plain` | `default` |
| Ascend C API 精度分析 | `ascend_c_api` | `plain` |
| 精确检查 suite 是否覆盖 | 调单 suite 的 `dispatch_tileop` / `predict_tileop` | 无 |

Fallback 是显式的：`predict_tileop_with_selection` 先查 `suite`；如果没有注册模型，再查 `fallback_suite`。两层都没有就抛 `KeyError`。模型内部异常不会被 fallback 吞掉。

状态含义见生成的 [TileOp costmodel 覆盖表](../reference/tileop_costmodel_coverage.md)。默认只有 `real` 表示可用于精度判断。`approximation` 表示有估时但模型简化；`placeholder` 表示 handler 只是为了保持图能跑通，latency 不具备精度意义。

operator 级别会把非 `real` 状态数量汇总到 `OperatorResult.tuning_result["diagnostics"]["costmodel"]["non_real_status_count"]`。完整 fallback、placeholder 和 status 明细通过 `OutputOptions(export_diagnostics=True)` 写入 `diagnostics.json`。

覆盖审计时可以打开 `EvalConfig.strict_costmodel_status=True`。这个开关默认关闭，因为当前还在补全算子构建和 costmodel 覆盖；打开后，遇到 fallback、`approximation` 或 `placeholder` 会直接失败，而不是只记录到 `tuning_result`。
