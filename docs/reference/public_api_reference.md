# Python API 参考

`tilesim` 是 TileSim 的 canonical 公开 Python facade：

```python
import tilesim as ts
```

本页描述稳定入口、运行方式、开关控制和输出文件。`core/` 是实现层；除扩展 TileSim 本身外，不建议应用代码直接依赖其中的模块。

## 1. 运行方式总览

| 运行方式 | 入口 | 适用场景 | 返回 |
|---|---|---|---|
| 算子封装运行 | `EngineeringOperator(...).run()` / `TheoreticalOperator(...).run()` | 正式算子模型、算子库、服务层包装 | `OperatorResult` |
| 裸 DSL 直接运行 | `ts.simulate_operator(dsl_func, ...)` | 快速调试一个 `@T.prim_func` | `OperatorResult` |
| 注册/预测 API | `ts.predict_operator(...)` | 按类、实例、注册名称或 request dict 调用 | `OperatorResult` |
| Triton TTIR 预测 | `ts.predict_ttir(...)` | 使用 TileOp 标定数据预测 TTIR 内核耗时。[调用示例](../costmodel/triton_tileop_costmodel.md) | `dict` |
| TileOp 单独预测 | `ts.predict_tileop(...)` / `ts.predict_tileop_with_selection(...)` | 只评估单个 TileOp costmodel | `TileOpLatency` / `TileOpDispatchResult` |

内部后端入口 `evaluate` 不属于用户 API。公开 `BackendConfig` 会先在 pipeline 边界解析成内部 `ResolvedBackend`；`evaluate` 接收已经 lowering、规划好的后端 program、同一个已解析后端和 concrete execution plan。

## 2. 方式一：算子封装运行

正式算子模型通常写成 `EngineeringOperator` 或 `TheoreticalOperator` 子类：

```python
op_input = ts.OperatorInput(
    target=ts.BuiltinHardwareTarget(
        ts.ArchName.N910B1,
        aic_core_num=1,
        aiv_core_num=2,
    ),
    input_dict={"b": 1, "h": 1, "s": 64, "d": 32, "dtype": "float16"},
    param=ts.OperatorExtraParam(),
)

result = MyEngineeringOperator(op_input).run()
```

### 开关控制

| 开关 | 位置 | 含义 |
|---|---|---|
| 硬件配置 | `OperatorInput.target` | 使用 `BuiltinHardwareTarget` 或 `CustomHardwareTarget` 明确选择硬件。 |
| 启动核数 | `OperatorInput.target.aic_core_num` / `aiv_core_num` | 在 `HardwareTarget` 中设置；`OperatorInput` 上的同名字段是解析后的运行时结果，不是输入参数。 |
| shape / dtype / tiling | `OperatorInput.input_dict` 或 shapes/dtypes 字段 | 传给算子 wrapper，再由 `_dynamic_shape_assign()` 绑定 DSL 符号。 |
| 后处理拟合 | `OperatorExtraParam.enable_fit` | 是否启用 `_post_fit()`。 |
| VF fallback | `OperatorExtraParam.allow_vf_fallback` | VF 后端缺失时是否允许 fallback，仅用于结构验证。 |
| costmodel 状态严格检查 | `EvalConfig.strict_costmodel_status` | 默认关闭；打开后遇到 fallback、approximation 或 placeholder 状态会直接失败，用于覆盖审计。 |
| 输出文件 | `OperatorExtraParam.output` | 控制 trace / events / CSV 是否落盘。 |
| core mapping | 算子子类 `core_mapping` property | 返回 `ts.by_index(...)` 等 mapping。 |
| 跨 task 依赖 | DSL `pipe.push(...)` / `pipe.pop(...)` | task 之间必须显式 pipe 同步；task 内 tileop 的 RAW/WAR/WAW 由 TensorRegion 自动处理。 |

输出文件示例：

```python
op_input = ts.OperatorInput(
    target=ts.BuiltinHardwareTarget(
        ts.ArchName.N910B1,
        aic_core_num=1,
        aiv_core_num=2,
    ),
    input_dict={},
    param=ts.OperatorExtraParam(
        output=ts.OutputOptions(
            output_dir="output/my_case",
            export_chrome_trace=True,
            export_event_trace=True,
            export_pipe_utilization=True,
        ),
    ),
)
```

## 3. 方式二：裸 DSL 直接运行

`simulate_operator` 直接运行一个 `@T.prim_func`，链路为 DSL → TS-MIR → ExecutionPlan → EventEvaluator → TileOp costmodel。

```python
result = ts.simulate_operator(
    dsl_func,
    dynamic_shape=None,
    backend_config=None,
    target=ts.BuiltinHardwareTarget(
        ts.ArchName.N910B1,
        aic_core_num=1,
        aiv_core_num=2,
    ),
    scheduling_policy=None,
    core_mapping=None,
    execution_plan=None,
    costmodel_selection=None,
    cache_mode="off",
    output_options=None,
)
```

主要参数：

| 参数 | 含义 |
|---|---|
| `dsl_func` | 由 `@ts.T.prim_func` 标记的 DSL 函数。 |
| `dynamic_shape` | DSL 符号名到具体 shape / dtype / tiling 值的映射。 |
| `backend_config` | 直接传入后端配置；若为空，由 `target` 构造。 |
| `target` | 使用 `BuiltinHardwareTarget` 或 `CustomHardwareTarget`；启动核数也只在 target 中设置，未指定时从 YAML 读取。 |
| `core_mapping` | subtask 到 CV group / lane 的 placement 函数。 |
| `execution_plan` | 已构建的固定 placement 与顺序；提供后覆盖默认 planner。 |
| `scheduling_policy` | 可选的 `SchedulingPolicy`，当前内置 `LexicographicPolicy`。 |
| `costmodel_selection` | 首选与 fallback TileOp costmodel suite。 |
| `cache_mode` | 跟踪 L1、UB、L0 等本地存储容量，可选 `off`、`record`、`enforce`。工程 L2 策略由 `EvalConfig.l2_cache` 配置。 |
| `output_options` | 输出 artifact 开关。 |

`simulate_operator` 是快速调试 DSL 的推荐入口；正式算子仍建议封装成 operator class。

## 4. 方式三：注册/预测 API

`predict_operator` 可以接收算子类、算子实例、注册名称、request dict 或裸 DSL。

```python
result = ts.predict_operator(
    MyEngineeringOperator,
    target=ts.BuiltinHardwareTarget(ts.ArchName.N910B1),
)
```

注册名称：

```python
@ts.register_operator("MyVectorOp")
class MyVectorOp(ts.EngineeringOperator):
    operator_dsl = my_dsl

    def _input_check(self):
        return None

    def _dynamic_shape_assign(self):
        return {}


result = ts.predict_operator(
    op_name="MyVectorOp",
    target=ts.BuiltinHardwareTarget(
        ts.ArchName.N910B1,
        aic_core_num=1,
        aiv_core_num=2,
    ),
)
```

request dict：

```python
result = ts.predict_operator({
    "op_name": "MyVectorOp",
    "target": ts.BuiltinHardwareTarget(
        ts.ArchName.N910B1,
        aic_core_num=1,
        aiv_core_num=2,
    ),
    "input_dict": {},
    "extra_param": {
        "output": {
            "output_dir": "output/my_vector_op",
            "export_chrome_trace": True,
            "export_pipe_utilization": True,
        },
    },
})
```

`predict_operator` 的开关来源取决于传入对象：

| 传入形式 | 开关来源 |
|---|---|
| `EngineeringOperator` 实例 | 实例自己的 `OperatorInput`。 |
| `EngineeringOperator` 类 | `op_input` 参数，或 kwargs 生成的 `OperatorInput`。 |
| 注册名称 | registry 找到类或 DSL 后，再按对应路径处理。 |
| 裸 DSL 函数 | 透传到 `simulate_operator(...)`。 |

使用默认工程执行链路的算子类必须提供 `operator_dsl`。缺少定义时，`EngineeringOperator` 抛出 `NotImplementedError`。各流水的忙碌时间可以重叠。需要解释核间负载或小包搬运时，见[瓶颈分析入口与输出](../analysis/bottleneck-analysis.md)。

向 `ts.predict_operator` 传入工程算子类或实例时，`latency` 等于 `kernel_body_latency`，启动开销单列在 `kernel_launch_overhead`。同一工程预测通过服务入口 `op_latency_predict` 返回时，`latency` 在本体时延上加一次启动开销。向 `ts.predict_operator` 传入理论算子类或实例时，返回的 `latency` 已包含启动开销。[Python 入口](../../tilesim/api.py) · [服务入口](../../api/operator_api/op_latency_predict.py)

## 5. 方式四：TileOp 单独预测

TileOp API 不走 DSL / TS-MIR / EventEval，只调用单个 TileOp costmodel。

```python
result = ts.predict_tileop(
    tile_op=tile_op_entity,
    op_name="copy",
    arch=ts.ArchName.N910B1,
    model_type="plain",
)
```

需要知道实际解析到哪个 suite、是否 fallback 时，使用：

```python
selection = ts.TileOpModelSelection(
    suite="ascend_c_api",
    fallback_suite=ts.TileOpModelType.PLAIN,
)

result = ts.predict_tileop_with_selection(
    tile_op=tile_op_entity,
    op_name="add",
    arch=ts.ArchName.N910B1,
    selection=selection,
)

print(result.latency)
print(result.metadata.used_suite, result.metadata.fallback)
```

TileOp API 的开关主要来自 `TileOpRequest` 或关键字参数：`op_name`、`arch`、`model_type` / suite、version、TileOp 输入输出实体和上下文。其中 `arch` 只接受 `ArchName`，不接受字符串。它不输出 `trace.json` / CSV。

## 6. 输出 artifact 开关

统一输出配置类为 `ts.OutputOptions`：

```python
ts.OutputOptions(
    output_dir=None,
    export_chrome_trace=False,
    export_event_trace=False,
    export_pipe_utilization=False,
    export_diagnostics=False,
)
```

| 字段 | 默认 | 含义 |
|---|---|---|
| `output_dir` | `None` | 输出目录；为空时使用 `output/<op_name>/`。 |
| `export_chrome_trace` | `False` | 写 `trace.json`，Chrome / Perfetto 可视化格式。 |
| `export_event_trace` | `False` | 写 `events.json`，TileSim 机器分析格式。 |
| `export_pipe_utilization` | `False` | 写 `OpBasicInfo.csv` 和 `PipeUtilization.csv`。 |
| `export_diagnostics` | `False` | 写 `diagnostics.json` 和 `runtime_profile.json`。 |

输出文件：

| 文件 | 内容 |
|---|---|
| `trace.json` | Chrome Trace Event 格式，包含事件、线程名、CV group 和依赖 flow。 |
| `events.json` | TileSim 内部事件格式，包含 events、summary 和 tuning_result。 |
| `OpBasicInfo.csv` | 类 msprof op 的算子级信息，如 Op Name、Op Type、Task Duration、Block Dim、Architecture、CostModel Suite。 |
| `PipeUtilization.csv` | 类 msprof op 的 per-CV / per-sub-block pipe 利用率，如 AIC MTE/CUBE/FIXPIPE 和 AIV MTE/VEC。 |

CSV 只填写 TileSim 当前能可靠给出的字段；没有来源的字段不会输出或保持为空。`PipeUtilization.csv` 的 ratio 使用端到端 latency 作为分母，与 msprof op 的 pipe ratio 口径对齐。

## 7. Costmodel selection

工程可达 EventEval 的每个 TileOp duration 通过 `CostModelSelection` 查询：

```python
selection = ts.CostModelSelection(
    suite=ts.CostModelSuite.PLAIN,
    fallback_suite=ts.CostModelSuite.DEFAULT,
    version="latest",
)
```

模型选择按以下顺序进行。

1. 按 `suite` 查找当前 TileOp costmodel；
2. 查不到则按 `fallback_suite` 查找；
3. 再查不到就报错。

要查询指定 TileOp、架构和 suite 对应的模型及状态，见 [TileOp registry](../costmodel/tileop_costmodel_registry.md)。运行后，结果层只保留 `OperatorResult.tuning_result["diagnostics"]["costmodel"]["non_real_status_count"]` 摘要；完整 status、fallback 和 placeholder 明细通过 `export_diagnostics=True` 写入 `diagnostics.json`。

审计已选模型时，使用 `EvalConfig(strict_costmodel_status=True, copy_overlap=False)`。严格模式与 COPY overlap 互斥。遇到 fallback 或选中的 handler 状态为 `approximation`、`placeholder` 时，评估报错。

## 8. `OperatorResult`

常用字段：

| 字段 | 含义 |
|---|---|
| `latency` | 预测时延（µs）。工程算子经 `ts.predict_operator` 返回本体时延，经 `op_latency_predict` 返回本体时延加一次启动开销。 |
| `kernel_body_latency` | 上述两个入口返回的 kernel 本体时延（µs）。 |
| `kernel_launch_overhead` | 模型记录的 kernel 启动开销（µs）。 |
| `aic_time` / `aiv_time` | AIC/AIV 总时间。 |
| `aic_cube_time` | Cube busy time。 |
| `aic_mte1_time` / `aic_mte2_time` / `aic_fixpipe_time` | AIC 搬运流水分项。 |
| `aiv_vec_time` / `aiv_mte2_time` / `aiv_mte3_time` | AIV 向量与搬运流水分项。 |
| `data_transfer` | 按存储路径统计的搬运量。 |
| `trace` | 事件列表，包含开始/结束时间、资源和依赖。 |
| `tuning_result` | 后端调试和调优摘要，保留 `schedule`、`channel_actions`、`event_summary`、`data_transfer_summary.by_op` 及极简 diagnostics 摘要。 |
| `resource_busy_time` | 按资源统计的忙碌时间，强类型结果字段。 |
| `pipe_utilization` | 按 CV/sub-block 统计的流水利用率，强类型结果字段。 |
| `aic_cycles` / `aiv_cycles` | 按 TileOp costmodel 汇总的 cycle 信息。 |

注意：`OperatorResult.aic_cycles/aiv_cycles` 是 TileOp cycle 累计；CSV 中的 `aic_total_cycles/aiv_total_cycles` 是每个 sub-block active span 乘以频率的统计口径。

`tuning_result` 分组含义：

| 分组 | 含义 |
|---|---|
| `schedule` | subtask 顺序、policy、core mapping，以及开启 debug timeline 时的 subtask edges。 |
| `channel_actions` | push/pop 等无法从事件 trace 还原的通道动作。 |
| `event_summary` | 事件数量、算子数量、时长和前驱关系摘要。 |
| `data_transfer_summary` | 仅保留按算子统计的搬运摘要 `by_op`。 |
| `diagnostics` | 结果层只保留 `costmodel.non_real_status_count`；完整诊断另行导出。 |

## 9. Mapping 与调度类型

常用公开类型包括：

- `ts.by_index`、`RoundRobinMapping`、`Swizzle2DMapping`、`LinearIndexMapping`；
- `CoreBinding` 与 `MappingContext`；
- `LexicographicPolicy`；
- `CostModelSelection` 与 `CostModelSuite`。

默认 mapping 与 scheduling 足以完成基础仿真。只有在模型需要显式 placement、流水顺序或 costmodel suite 对比时才覆盖这些参数。

## 10. 架构 API

```python
arches = ts.builtin_arch_names()
config = ts.load_arch_config(ts.ArchName.N910B1)
backend = ts.build_backend_config(
    target=ts.BuiltinHardwareTarget(
        ts.ArchName.N910B1,
        aic_core_num=1,
        aiv_core_num=2,
    ),
)
```

`BackendConfig` 是未解析的公开输入，只保存 `HardwareTarget`、costmodel 选择和
`EvalConfig`。pipeline 会在边界调用一次 `resolve_backend`，后续 Planner、Evaluator
和 costmodel 共享同一个内部 `ResolvedBackend`。调用方不需要、也不能从顶层
`tilesim` API 构造 `ResolvedHardware` 或 `ResolvedBackend`。

`BuiltinHardwareTarget` 只接受 `ArchName`，用于内置硬件选择；自定义 YAML
必须显式使用 `CustomHardwareTarget(Path(...))`。核数未指定时从 YAML 的
`core_config` 读取；显式核数表示本次运行或回放拓扑，只校验为正整数。算子级
公开 API 不再接受 `arch`、`aic_core_num` 或 `aiv_core_num` 独立参数，统一通过 `target` 选择硬件并设置启动核数。

`ts.explore_arch()` 当前保留了名称但尚未实现，会抛出 `NotImplementedError`，不应作为可用搜索能力调用。

## 11. dict/JSON 服务层

服务请求使用可序列化的结构化 `target`：

```python
from api.operator_api.op_latency_predict import op_latency_predict

response = op_latency_predict({
    "op_name": "MatMul",
    "backend_type": "eng",
    "target": {
        "type": "builtin",
        "arch": "910B1",
        "aic_core_num": 24,
    },
    "input_shapes": [[64, 128], [128, 64]],
    "output_shapes": [[64, 64]],
    "input_precision": ["FLOAT16", "FLOAT16"],
    "output_precision": ["FLOAT32"],
    "extra_param": {},
})
```

`target.type="builtin"` 必须提供 `arch`；`target.type="custom"` 必须提供
`config_path`。启动核数只允许通过 `target.aic_core_num` 和
`target.aiv_core_num` 设置，未指定时读取硬件 YAML 默认值。

`backend_type` 支持 `eng` 与 `theo`。正常返回包含 `latency`、组件时延、搬运量、tiling 信息和优化提示；失败不会向调用方抛出原异常，而是返回 `{"error": ..., "error_stack": ...}`，调用方必须显式检查 `error`。

`api/` 是可序列化服务层；进程内的新代码优先使用 `tilesim` Python API。

## 12. 公共符号

顶层 `tilesim` 导出：

- 入口：`simulate_operator`、`predict_operator`、`predict_ttir`、`register_operator`、`build_backend_config`、`explore_arch`、`predict_tileop`、`predict_tileop_with_selection`、`tileop_model`。
- DSL：`T`。
- 算子：`EngineeringOperator`、`TheoreticalOperator`、`BasicOperator`、`OperatorResult`、`OperatorInput`、`OperatorExtraParam`、`OutputOptions`。
- TileOp：`TileOpRequest`、`TileOpModelSelection`、`TileOpModelStatus`、`TileOpModelType`、`TileOpDispatchResult`、`TileOpEntity`、`TileEntity`、`TileOpCode`、`TileOpLatency`、`TileOpType`。
- 架构：`ArchName`、`BuiltinHardwareTarget`、`CustomHardwareTarget`、`builtin_arch_names`、`load_arch_config`。
- 后端配置：`BackendConfig`、`EvalConfig`；已解析类型不对外导出。
- Mapping：`by_index`、`RoundRobinMapping`、`Swizzle2DMapping`、`LinearIndexMapping`、`CoreBinding`、`MappingContext`。
- Scheduling：`LexicographicPolicy`、`SchedulingPolicy`。
- Costmodel：`CostModelSelection`、`CostModelSuite`。

公共 API 边界测试：

```bash
PYTHONPATH=. pytest tests/ut/api/test_public_api.py -q
```
