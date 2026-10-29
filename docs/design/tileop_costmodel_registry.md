# TileOp CostModel Registry

本文记录 TileOp CostModel registry 的边界。目标是让 eval 不再手写 costmodel fallback 逻辑，而是通过后端唯一入口完成：

```text
op_name + arch_name + suite + version -> TileOp handler
```

## 1. 职责边界

| 模块 | 职责 | 不应该做 |
| --- | --- | --- |
| DSL / TS-MIR | 表达 TileOp 语义和 region | 不选择具体 costmodel suite |
| EventEval | event -> TileOpEntity，调用后端 TileOp 入口 | 不手写 registry fallback |
| TileOp Registry | 注册、查找、latest version、suite fallback | 不理解算子前端语义 |
| TileOp Handler | 计算单个 TileOp latency / component time | 不负责调度、流水、依赖 |

## 2. 核心数据结构

| 类 | 含义 |
| --- | --- |
| `TileOpModelKey` | registry key：`op_name / arch_name / model_type / version` |
| `TileOpModelSelection` | 一次调用选择的 `suite / fallback_suite / version` |
| `TileOpModelStatus` | 单个 handler 的可信度状态：`real / approximation / placeholder / metadata / unsupported` |
| `TileOpDispatchMetadata` | 实际解析到的 suite、version、是否 fallback |
| `TileOpDispatchResult` | `TileOpLatency + TileOpDispatchMetadata` |
| `TileOpRegistry` | handler 注册和查找容器 |

## 3. 查找逻辑

查找分成两个简单步骤：

```text
1. 对当前 TileOp，在主 suite 内按“具体架构 → 架构族 → 通用模型”查找：
   (op_name, arch, suite, version/latest)

2. 主 suite 没有模型时，对 fallback_suite 做同样查找，并选择其最新版本：
   (op_name, arch, fallback_suite, latest)

3. 还找不到，报错。
```

不会跨到未声明的 suite，也不会在 handler 执行失败后继续 fallback。架构族和通用
模型只用于复用同一套后端实现，不改变调用方选择的 suite。

## 4. Handler 错误不 fallback

fallback 只处理“registry 查不到模型”或“suite 名无法解析”。

如果某个 handler 已经注册，但执行时报错，错误会直接抛出，不会自动 fallback 到另一套模型。原因是这通常代表模型实现 bug、输入不合法、或精度口径不明确，静默 fallback 会掩盖问题。

## 5. DEFAULT suite

`DEFAULT` 与 `PLAIN` 指向同一批默认 handler：

```text
TileOpModelType.DEFAULT -> plain handler
```

这样可以保证 `fallback_suite=DEFAULT` 直接工作，不再经过额外 adapter 或第二套 registry。

## 6. Eval 接入方式

MIR EventEval 侧只做：

```python
result = predict_tileop_with_selection(
    request,
    selection=TileOpModelSelection(
        suite=selection.suite,
        fallback_suite=selection.fallback_suite,
        version=selection.version,
    ),
)
```

然后把 `result.metadata.to_dict()` 写入 event trace：

```text
event["costmodel"] = {
  "tileop": "copy",
  "requested_suite": "missing_suite",
  "used_suite": "plain",
  "arch": "910B1",
  "version": 0,
  "status": "real",
  "placeholder": false,
  "fallback": true,
  "reason": "...",
}
```

`OperatorResult.tuning_result["costmodel_fallbacks"]` 继续收集所有 fallback event，方便排查。
`OperatorResult.tuning_result["costmodel_placeholders"]` 会收集所有 `status=placeholder` 的 event，避免占位模型悄悄混入精度结论。

## 7. 覆盖表生成

TileOp 覆盖表由 registry 自动生成：

```bash
PYTHONPATH=. python scripts/maintenance/generate_tileop_coverage.py
PYTHONPATH=. python scripts/maintenance/generate_tileop_coverage.py --check
```

生成文件：

```text
docs/tileop_costmodel_coverage_generated.md
```

该表会列出所有 `TileOpCode`：

- 已注册 suite/version/arch 数量。
- `real / approximation / placeholder / metadata` 状态。
- 未注册的 op 标为 `unsupported`。
- placeholder 和 approximation 的原因来自 registry metadata。

## 8. 新增 TileOp CostModel 的步骤

1. 确认 DSL / TS-MIR 是否已经能 lowering 到目标 `TileOpCode`。
2. 内置模型使用 `TileOpEntity -> TileOpLatency`，通过 `@tile_op_handler` 注册；外部扩展模型可以使用 `TileOpRequest -> TileOpLatency` 和 `@tileop_model`。
3. 明确 suite、version，以及是否只适用于某个具体架构或架构族。
4. PLAIN 向量算子的步骤定义与 handler 放在同一个 `plain_ops/*_op.py` 文件；通用的步骤和计时工具使用 `vector_steps.py`，不要再创建根目录 `*_model.py` 中转层。
5. 补 registry 单测，覆盖 latest version 和指定 arch。
6. 如该 TileOp 是占位模型，必须在 `docs/development/known_issues.md` 或 TileOp 矩阵中注明。

## 9. 已知后续工作

- 梳理 plain / default 的真实覆盖范围。
- 把微架构拟合参数和 handler 注册关系进一步配置化。
- 对 approximation TileOp 建立精度校验报告，避免误认为已完全验证。
