# TileOp CostModel Registry

EventEval 将事件转换为 TileOp，后端根据操作、架构、suite 和版本选择 handler。handler 计算单条 TileOp 的延迟和各执行单元耗时，事件间的依赖、排队和重叠由 evaluator 调度。[注册与查找实现](../../core/backend/tile_op_costmodel/tile_op_registry.py)

## 选择 suite 和版本

在工程评估配置中使用 `CostModelSelection(suite=..., fallback_suite=..., version=...)`。直接调用后端 `predict_tileop_with_selection` 时使用 `TileOpModelSelection`。公共配置默认选择 `plain` 和 `latest`，允许回退到 `default`。[公共配置](../../core/common/backend_config.py)

| Suite | 用途 |
| --- | --- |
| `plain` | 内置 TileOp 模型，适用于通用搬运、计算等原语。 |
| `ascend_c_api` | 按 Ascend C API 语义选择对应 handler，如 DataCopyPad、Fixpipe。 |
| `triton` | 使用 Triton TileOp 模型。采样数据、分桶和推断范围见 [Triton 模型](triton_tileop_costmodel.md)。 |
| `default` | 内置 `plain` handler 同时注册在此 suite，便于其他 suite 显式回退。 |

1. 主 suite 按具体架构、架构族、通用注册项（`*`）依次查找。`latest` 取首个匹配层级的最高版本，整数版本要求精确匹配。
2. 主 suite 无法解析或缺少注册项时，在 `fallback_suite` 按相同架构顺序查找最新版本。传入 Python 的 `None` 会关闭回退。验证某个 suite 是否覆盖目标算子时，可以设置 `CostModelSelection(suite="ascend_c_api", fallback_suite=None)`，缺项会抛出 `KeyError`。
3. 找到 handler 后执行一次。输入校验或模型计算抛出的异常直接传给调用方。

直接调用时，从 `TileOpDispatchResult.metadata` 读取请求与实际选择的 suite、版本和状态。工程 trace 只在保留模型诊断的事件上显示 `costmodel`。导出 diagnostics 后，查看 `costmodel.fallbacks` 和 `costmodel.placeholders`。fallback 表示进入了备选查找，即使两次查找使用同一 suite 也可能发生。placeholder 表示选中的 handler 仅维持图连通。[事件记录](../../core/backend/evaluation/event_recording.py) · [评估结果汇总](../../core/backend/evaluation/result_builder.py)

## 查询指定架构的 handler

`GLOBAL_TILEOP_REGISTRY.get` 在指定 suite 中按架构和版本查找。以下示例查询 910B1 上 Ascend C Add 的注册信息。

```python
from tilesim import ArchName
from tilesim.tileop import GLOBAL_TILEOP_REGISTRY, TileOpCode, TileOpModelType

item = GLOBAL_TILEOP_REGISTRY.get(TileOpCode.ADD, ArchName.N910B1, TileOpModelType.ASCEND_C_API)
print(item.handler.__name__, item.key.version, item.status.value)
```

缺少匹配项时，`get` 抛出 `KeyError`。只需判断是否注册时可用 `has`。

| 状态 | 含义 |
| --- | --- |
| `real` | 有参数化计时模型，具体硬件精度需结合校验数据判断。 |
| `approximation` | 有计时实现，已知简化或代用关系见注册原因。 |
| `placeholder` | 占位实现维持图连通，缺少可信的时延。 |
| `metadata` | 表达状态、生命周期等语义，无独立计算成本。 |

## 增加 handler

1. 从实际 DSL 或外部输入确认 lowering 后的 `TileOpCode`、物理输入和执行单元。
2. 内置模型通过 `@tile_op_handler` 注册 `TileOpEntity -> TileOpLatency`，扩展模型可用 `@tileop_model` 注册 `TileOpRequest -> TileOpLatency`。确定 suite、版本、适用架构和模型状态，注明近似或占位原因。
3. PLAIN 向量算子的步骤和 handler 放在同一 `plain_ops/*_op.py`，共用计时逻辑沿用 `vector_steps.py`。
4. 对固定 TileOp 输入校验预测值、目标架构和版本选择，验证缺失主 suite 时的行为。[注册表回归测试](../../tests/ut/core/backend/tile_op_costmodel/test_tileop_public_api.py)
