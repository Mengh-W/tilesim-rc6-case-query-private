# 工程可达链路：从前端到后端怎么跑

这份文档只讲工程可达这条链路，也就是用户要估一个算子在某个硬件配置上的实际可达耗时。代码里它对应 `BackendType.ENG`、`EngineeringOperator`、`mir_module_to_eng_sim` 这一条路。

DSL 和外部工程 IR 在前端转为 [TS-MIR](../design/ts_mir_spec.md)。Verifier 检查操作与访问约束后，默认 Planner 展开 task，给每个 subtask 绑定核与 lane，并生成满足依赖的顺序。Evaluation 重放[执行计划](../design/evaluation_api_design.md)，根据资源、同步和 TileOp 成本计算事件时间，汇总到 `OperatorResult`。各模块目录见[工程结构](project_structure.md)。

## 先把几个代码名翻译成人话

这几个名字在代码里到处出现，先对齐一下：

- `DSL`：用 Python 写的算子步骤。它不是给用户看的页面，而是给 TileSim 看的“这个算子怎么干活”。
- `TS-MIR` / `MIR`：TileSim 自己用的内部步骤表。DSL、TTIR、HIVM、PyTorch 最后都要尽量变成这种表。
- `ts.add` / `ts.copy`：内部步骤表里的步骤名字。用户写 DSL 时不是这样写，用户写的是 `T.compute.add(...)` 或 `T.copy(...)`。
- `Event`：后端真正排时间线时的一条动作。可以理解成“某个核上的某一步”。
- `TileOp`：一个小的成本估算单位，比如一次 add、copy、gemm、reduce。后端会把 `Event` 转成 `TileOp` 去问耗时。
- `costmodel`：耗时估算模型。给它 shape、dtype、内存位置、硬件配置，它返回这一步大概要多久。
- `OperatorResult`：最后返回给用户的结果，里面有总耗时、分项耗时、搬运量、trace 等。

## 一条最常见的入口

JSON/服务 API 示例在这里；完整调用方式见[工程可达示例](../../examples/api/operator_api/eng_examples/README.md)：

- `examples/api/operator_api/eng_examples/04_op_latency_predict.py`
- `examples/api/operator_api/eng_examples/service_inputs.json`

用户请求大概长这样：

```json
{
  "op_name": "MatMul",
  "input_shapes": [[2048, 512], [512, 1024]],
  "output_shapes": [[2048, 1024]],
  "input_precision": ["FLOAT16", "FLOAT16"],
  "output_precision": ["FLOAT32"],
  "target": {
    "type": "builtin",
    "arch": "910B1",
    "aic_core_num": 24
  },
  "backend_type": "eng",
  "extra_param": {
    "tuning_candidates": [
      {"tm": 128, "tn": 256, "tk1": 256, "tk0": 64}
    ]
  }
}
```

这段请求表达的是：

- 我要算 `MatMul`。
- 输入、输出是什么形状和精度。
- 目标硬件是内置的 `910B1`，用 24 个 AIC。
- 我要走工程可达后端。
- 我给一个候选切分参数，后面算子 DSL 会用它决定一次处理多大块。

## 第 1 步：API 先把用户请求整理干净

入口是：

```python
# api/operator_api/op_latency_predict.py
def op_latency_predict(op_input_data: dict | OperatorPredictRequest) -> dict:
    init()
    ...
    op_type = OpType.from_str(op_input_data.get('op_name'))
    backend_type = BackendType.from_str(op_input_data.get('backend_type'))
    ...
    op_input_data['target'] = _target_from_serialized_input(target_raw)

    op_model = op_registry.get_handler(op_type, backend_type)
    op_input = op_model.op_input_convert(op_input_data)
    op_instance = op_model(op_input)
    predict_result = op_instance.run()
    predict_result = finalize_kernel_launch_overhead(predict_result, backend_type)
    ...
    return _output_format(op_name, predict_result)
```

这一段做的事很朴素：

1. 初始化注册表，让项目里的算子类都能被找到。
2. 把字符串里的 `op_name`、`backend_type` 变成代码里的枚举。
3. 把硬件配置整理成 `BuiltinHardwareTarget` 或 `CustomHardwareTarget`。
4. 找到这个算子在工程后端对应的类。
5. 把用户输入转成 `OperatorInput`。
6. 创建算子对象，调用 `run()`。
7. 把结果整理成对外返回的字典。

这里还没真正算耗时，只是在“把请求交给正确的人”。

## 第 2 步：注册表找到具体算子类

注册表在：

```python
# core/common/op_registry.py
class OpRegistry:
    def register(self, op_types, backend=BackendType.THEO):
        ...

    def get_handler(self, op_type: OpType, backend: BackendType = BackendType.THEO):
        if op_type not in self._mapping:
            raise ValueError(...)
        ret = self._mapping[op_type].get(backend)
        if ret is None:
            raise ValueError(...)
        return ret
```

工程算子一般这样注册：

```python
@op_registry.register(OpType.HcPreInvRms, BackendType.ENG)
class HcPreInvRms(EngineeringOperator):
    operator_dsl = hc_pre_inv_rms_l0
```

意思是：当用户请求某个 `OpType`，并且 `backend_type` 是 `eng`，就用这个类处理。

## 第 3 步：输入被转成 `OperatorInput`

`OperatorInput` 在：

```python
# core/pipeline/basic_operator.py
@dataclass
class OperatorInput:
    target: HardwareTarget
    input_dict: dict = None
    input_shapes: list[list[int]] = None
    output_shapes: list[list[int]] = None
    input_dtypes: list[DType] = None
    output_dtypes: list[DType] = None
    layout_format: str = None
    param: OperatorExtraParam = None
```

它就是一包整理后的输入：

- 硬件是谁。
- 输入输出形状是什么。
- 输入输出精度是什么。
- 有没有额外参数，比如 tuning 候选、是否导出 trace。

转换代码在同一个文件里：

```python
@classmethod
def op_input_convert(cls, op_input: dict[str, Any]) -> OperatorInput:
    ...
    ret = OperatorInput(
        target=op_input.get('target'),
        layout_format=op_input.get('layout_format', ''),
        param=extra_param,
    )
    if 'input_dict' in op_input:
        ret.input_dict = {k.lower(): v for k, v in op_input.get('input_dict').items()}
    else:
        ret.input_shapes = op_input.get('input_shapes')
        ret.output_shapes = op_input.get('output_shapes')
        ret.input_dtypes = [DType.from_str(d) for d in op_input.get('input_dtypes')]
        ret.output_dtypes = [DType.from_str(d) for d in op_input.get('output_dtypes')]
    return ret
```

人话解释：用户可以用两种方式描述输入。要么给 `input_shapes/output_shapes`，要么给 `input_dict`。后面算子类只看整理好的 `OperatorInput`。

## 第 4 步：工程算子开始运行

工程后端统一从这里跑：

```python
# core/pipeline/tilesim_eng/eng_operator.py
class EngineeringOperator(BasicOperator, ABC):
    @final
    def run(self) -> OperatorResult:
        self._input_check()
        dynamic_shape = self._dynamic_shape_assign()

        eval_config = self._set_eval_config()
        backend = ResolvedBackend(
            hardware=self.op_input.hardware,
            costmodel=costmodel_selection,
            eval_config=eval_config,
            layout_format=self.op_input.layout_format,
        )

        operator_dsl = getattr(self, "operator_dsl", None)
        ...
        op_result = dsl_to_mir_eng_sim(
            operator=operator_dsl,
            dynamic_shape=dynamic_shape,
            backend=backend,
            core_mapping=core_mapping,
            ...
        )
        ...
        return op_result
```

这一步做四件事：

1. 检查输入是否合法。
2. 算出 DSL 里会用到的动态 shape，比如 `M/K/N`。
3. 整理后端配置，包括硬件、拟合参数、costmodel 选择。
4. 拿到算子自己的 `operator_dsl`，交给下一步。

这里的 `operator_dsl` 可以理解为“这个算子怎么拆成小步骤”。比如 matmul 不是一句话就算完，里面可能有搬输入、做矩阵乘、搬输出、同步等步骤。

## 第 5 步：DSL 被转成 TileSim 内部步骤表

入口在：

```python
# core/pipeline/tilesim_eng/dsl_to_mir_eng_sim.py
def dsl_to_mir_eng_sim(operator, backend, dynamic_shape=None, ...):
    module = dsl_to_mir(operator, dynamic_shape)
    result = mir_module_to_eng_sim(
        module,
        backend,
        symbols=SymbolEnv(dynamic_shape or {}),
        ...
    )
    return result
```

真正做 DSL 转换的是：

```python
# core/frontend/dsl/ast_to_mir.py
def dsl_to_mir(...):
    ...
```

DSL 代码里通常写的是：

```python
T.compute.add(a, b)
T.copy(src, dst)
T.alloc.ub(...)
T.sync.barrier_all()
```

转换后内部步骤名字会变成：

```text
T.compute.add(...)       -> ts.add
T.compute.reduce_sum(...) -> ts.reduce_sum
T.copy(...)              -> ts.copy
T.alloc.ub(...)          -> ts.alloc
T.sync.barrier_all()     -> ts.barrier_all
```

注意：用户写 DSL 时不是 `ts.compute.add`。`ts.add` 是转换后的内部名字。

转换时会查一张表：

```python
# core/frontend/dsl/ast_to_mir.py
_COMPUTE_BINARY_OPS = {
    "add": "ts.add",
    "sub": "ts.sub",
    "mul": "ts.mul",
    ...
}

_COMPUTE_UNARY_OPS = {
    "abs": "ts.abs",
    "exp": "ts.exp",
    "sqrt": "ts.sqrt",
    ...
}
```

这张表的作用就是：看到 `T.compute.add` 时，知道要生成 `ts.add`。

## 第 6 步：每个内部步骤都要有“说明书”

内部步骤的说明书在：

```python
# core/frontend/ir/mir/op_defs.py
BUILTIN_OP_DEFS: dict[str, OpDef] = {
    "ts.add": _elementwise("ts.add", TileOpCode.ADD),
    "ts.copy": OpDef(...),
    "ts.gemm": OpDef(...),
    ...
}
```

这份说明书告诉后面几件事：

- 这个步骤叫什么。
- 它读哪些输入。
- 它写哪些输出。
- 它有哪些参数。
- 它应该用哪个成本模型。
- 它一般跑在哪类硬件单元上。

比如 `ts.add` 就是读两个输入、写一个输出；`ts.copy` 就是读一个输入、写一个输出；`ts.gemm` 就是读矩阵 A/B，写矩阵 C。

这一步很重要，因为后端不是直接读 DSL 源码，而是读这些统一步骤。

## 第 7 步：先检查步骤有没有写错

入口在：

```python
# core/pipeline/tilesim_eng/dsl_to_mir_eng_sim.py
def mir_module_to_eng_sim(...):
    verify_module(module, options=VerifyOptions(aiv_lanes_per_group=2))
    ...
```

检查的目的不是算性能，而是尽早发现这类问题：

- 某个步骤名字不存在。
- 参数名不对。
- 输入输出数量不对。
- 某个步骤声明会写输出，但实际没有输出。
- 同步或通道使用不合法。

检查通过后，才进入真正的后端仿真。

## 第 8 步：安排每个小步骤放哪、谁先谁后

入口还是：

```python
# core/pipeline/tilesim_eng/dsl_to_mir_eng_sim.py
concrete_plan = execution_plan or DefaultExecutionPlanner(
    cv_group_num=backend.cv_group_num,
    aiv_lanes_per_group=2,
    core_mapping=core_mapping,
    symbols=symbols,
).build_func(module.funcs[0])
```

`DefaultExecutionPlanner` 在：

```python
# core/backend/planning/default_planner.py
class DefaultExecutionPlanner:
    def build_func(self, func: FuncOp) -> ExecutionPlan:
        graph = SubTaskGraph.from_func(...)
        return ExecutionPlan(
            placement=PlacementPlan(...),
            ordering=OrderingPlan(subtask_order=tuple(self._build_order(graph))),
            ...
        )
```

人话解释：

- 先把内部步骤按 task 拆成若干小任务。
- 决定每个小任务放到哪个 CV group、哪个 AIV lane、哪个物理核。
- 根据依赖关系和 pipe push/pop，排出一个能跑的顺序。

这里还没有算每个步骤具体花多久。它只是在排队和分配位置。

## 第 9 步：后端开始给每一步排时间、算耗时

入口在：

```python
# core/backend/evaluation/engine.py
def evaluate(program: Module | FuncOp, request: EvaluationRequest) -> OperatorResult:
    evaluator = EventEvaluator(
        duration_provider=MirCostModelDurationProvider(backend),
        execution_plan=request.execution,
        symbols=request.inputs.symbols,
        ...
    )
    return evaluator.run_func(func).operator_result
```

这里最关键的对象是 `EventEvaluator`。可以把它理解成“按刚才排好的顺序，把每个步骤放到时间线上”的执行器。

它会做这些事：

- 看当前步骤最早什么时候能开始。
- 看它用的硬件单元什么时候空出来。
- 看它读写的数据有没有依赖。
- 调成本模型算这个步骤需要多久。
- 把这个步骤的开始时间、结束时间记录下来。
- 累加到总结果里。

## 第 10 步：一个内部步骤怎么变成成本模型输入

这一段在：

```python
# core/backend/evaluation/duration_provider.py
class MirCostModelDurationProvider:
    def estimate(self, event: Event) -> DurationResult:
        input_regions, output_regions = self._event_regions(event)
        tile_op = self._to_tile_op(event, input_regions, output_regions)
        latency, costmodel_info = self._predict_with_selection(tile_op, event)
        ...
        return DurationResult(...)
```

这里做了一个很实际的转换：

```text
内部步骤 Event
  -> TileOpEntity
  -> TileOp costmodel
  -> 这个步骤的耗时
```

为什么要转成 `TileOpEntity`？因为已有的底层成本模型吃的是这种格式。里面包含：

- op 类型，比如 ADD、COPY、GEMM。
- 输入 tile 的 shape、dtype、内存位置。
- 输出 tile 的 shape、dtype、内存位置。
- 当前有多少核参与。
- 硬件配置。
- op 自己的参数。

相关代码：

```python
def _to_tile_op(self, event, input_regions=None, output_regions=None) -> TileOpEntity:
    context = TileOpContext(
        arc_config=self.arc_config,
        core_num=core_num,
        barrier=False,
        enable_small_pkt_bw=True,
    )
    return TileOpEntity(
        magic=event.id,
        opcode=event.op_code,
        i_operand=[self._to_tile(region) for region in input_regions],
        o_operand=[self._to_tile(region) for region in output_regions],
        context=context,
        attrs=attrs,
    )
```

## 第 11 步：真正调用小步骤耗时模型

调用点在：

```python
# core/backend/evaluation/duration_provider.py
def _predict_with_selection(self, tile_op: TileOpEntity, event: Event):
    request = TileOpRequest(
        tile_op=tile_op,
        arch=ArchName.from_value(self.arc_config.spec_name),
        op_name=event.op_code,
    )
    result = predict_tileop_with_selection(
        request,
        selection=TileOpModelSelection(
            suite=selection.suite,
            fallback_suite=selection.fallback_suite,
            version=selection.version,
        ),
    )
    ...
    return result.latency, metadata
```

这一步才是真正算“这个小步骤要多久”。代码里把这种耗时模型叫 costmodel。

成本模型可能来自不同实现：

- `PLAIN`：简单直接的 TileOp 公式。
- `ASCEND_C_API`：更贴近 Ascend C API 的拆分模型，一个 TileOp 可能会拆成多条底层指令。

工程链路不关心具体用了哪个公式。它只问：这个步骤给定 shape、dtype、内存位置和硬件配置，要花多少时间？

## 第 12 步：把所有步骤汇总成结果

最后结果是：

```python
# core/pipeline/basic_operator.py
@dataclass
class OperatorResult:
    latency: float = 0.0
    aic_cube_time: float = 0.0
    aic_mte2_time: float = 0.0
    aic_mte1_time: float = 0.0
    aic_fixpipe_time: float = 0.0
    aiv_vec_time: float = 0.0
    aiv_mte2_time: float = 0.0
    aiv_mte3_time: float = 0.0
    data_transfer: dict = field(default_factory=dict)
    small_pkt_transfer: dict = field(default_factory=dict)
    trace: list = None
    tuning_result: dict = field(default_factory=dict)
    kernel_body_latency: float = 0.0
    kernel_launch_overhead: float = 0.0
```

对外 API 会把它整理成字典：

```python
# api/operator_api/op_latency_predict.py
def _output_format(op_type, predict_result: OperatorResult) -> dict:
    component_latency = {
        "CUBE": predict_result.aic_cube_time,
        "MTE1": predict_result.aic_mte1_time,
        "MTE2": predict_result.aic_mte2_time,
        "FIXPIPE": predict_result.aic_fixpipe_time,
        "VEC": predict_result.aiv_vec_time,
        "MTE2_AIV": predict_result.aiv_mte2_time,
        "MTE3": predict_result.aiv_mte3_time,
    }
    ...
    return asdict(op_output)
```

用户最后看到的是：

- 总 latency。
- CUBE、VEC、MTE 等部分各花多久。
- 搬运量。
- compute workload。
- tuning 信息。
- kernel body latency 和 kernel launch overhead。
- 如果打开输出选项，还能拿到 trace。

## 把主流程代码贴到一起看

下面这段不是新代码，只是把真实调用链压成一段，方便顺着看：

```python
# 1. 用户调用
result_dict = op_latency_predict(user_request)

# 2. API 入口：api/operator_api/op_latency_predict.py
init()
op_type = OpType.from_str(user_request["op_name"])
backend_type = BackendType.from_str(user_request["backend_type"])
user_request["target"] = _target_from_serialized_input(user_request["target"])

op_model = op_registry.get_handler(op_type, backend_type)
op_input = op_model.op_input_convert(user_request)
op_instance = op_model(op_input)
predict_result = op_instance.run()

# 3. 工程算子：core/pipeline/tilesim_eng/eng_operator.py
self._input_check()
dynamic_shape = self._dynamic_shape_assign()
backend = ResolvedBackend(...)
operator_dsl = self.operator_dsl
op_result = dsl_to_mir_eng_sim(operator_dsl, dynamic_shape, backend)

# 4. DSL 变内部步骤：core/pipeline/tilesim_eng/dsl_to_mir_eng_sim.py
module = dsl_to_mir(operator_dsl, dynamic_shape)
op_result = mir_module_to_eng_sim(module, backend, symbols=SymbolEnv(dynamic_shape))

# 5. 检查、排队、执行：core/pipeline/tilesim_eng/dsl_to_mir_eng_sim.py
verify_module(module, options=VerifyOptions(aiv_lanes_per_group=2))
execution_plan = DefaultExecutionPlanner(...).build_func(module.funcs[0])
request = EvaluationRequest(backend=backend, execution=execution_plan, ...)
op_result = evaluate(module, request)

# 6. 后端执行器：core/backend/evaluation/engine.py
evaluator = EventEvaluator(
    duration_provider=MirCostModelDurationProvider(backend),
    execution_plan=request.execution,
    ...
)
op_result = evaluator.run_func(func).operator_result

# 7. 每个步骤算耗时：core/backend/evaluation/duration_provider.py
tile_op = self._to_tile_op(event, input_regions, output_regions)
latency, info = self._predict_with_selection(tile_op, event)

# 8. 成本模型：core/backend/tile_op_costmodel
tileop_result = predict_tileop_with_selection(TileOpRequest(...), selection=...)

# 9. API 输出
result_dict = _output_format(op_name, op_result)
```

## 其他前端怎么接进来

前面讲的是 DSL 工程链路。项目里还有几类前端，它们的共同点是：最后都要变成同一类内部步骤，后端才好统一处理。

### PyTorch 前端

PyTorch 主要走理论链路，不是这份文档的工程可达主线。入口在：

```python
# core/frontend/adaptor/pytorch/pipeline.py
def pt_to_roofline(...):
    mir_result = pt_to_mir(...)
    return evaluate_mir_roofline(...)
```

它做的是：

1. 用 `torch.export` 或 legacy FX 把 PyTorch 图拿出来。
2. 把 PyTorch op 映射成 TileSim 内部步骤。
3. 再交给理论后端估 roofline。

如果以后要让 PyTorch 直接走工程可达后端，关键点不是后端重写，而是把 PyTorch 生成的内部步骤交给 `mir_module_to_eng_sim()`。

### TTIR / HIVM 前端

这两个更接近工程链路，因为它们本身就是外部 IR 到 TileSim 内部步骤的转换。

TTIR：

```python
# core/frontend/adaptor/ttir/ttir_to_ir.py
def build_mir_from_ttir(mlir_code: str, param, backend_config: ResolvedBackend) -> Module:
    ir_builder = TTIRToIrBuilder(mlir_code, param, backend_config)
    return ir_builder.parse_ttir_mir()
```

HIVM：

```python
# core/frontend/adaptor/hivm/hivm_to_ir.py
def parse_mir(self) -> Module:
    return adaptor_nodes_to_mir("HIVM", self.parse_nodes())
```

它们的前端工作是：读外部代码，解析出输入输出、循环、搬运、计算，再生成同一套内部步骤。后端仍然可以复用 `mir_module_to_eng_sim()`。

## 增加一个新工程算子时，每一步要做什么

如果你要让一个新算子走工程可达链路，通常按这个顺序来：

1. 写 DSL：描述这个算子具体分成哪些计算、搬运、同步步骤。
2. 写 Operator 类：继承 `EngineeringOperator`，设置 `operator_dsl`。
3. 注册 Operator 类：用 `@op_registry.register(OpType.X, BackendType.ENG)`。
4. 写输入转换：如果普通 shape 不够，就用 `input_dict` 转出 DSL 需要的动态 shape。
5. 确认 DSL 里的 `T.compute.xxx` 都能被 `ast_to_mir.py` 识别。
6. 确认生成的 `ts.xxx` 都在 `op_defs.py` 里有说明书。
7. 确认每个 `TileOpCode` 有成本模型，或者有明确 fallback。
8. 跑工程后端测试，看 `OperatorResult` 的总耗时和分项耗时是否合理。
9. 如需要定位问题，打开 trace 输出，看每个步骤的开始、结束和用到的硬件单元。

## 排查问题时按这个顺序看

如果工程链路跑不通，可以按下面顺序查：

1. API 报“不支持算子”：看 `op_registry` 有没有注册对应 `OpType + BackendType.ENG`。
2. 输入报错：看 `op_input_convert()` 和算子自己的 `_input_check()`。
3. DSL 报不认识某个调用：看 `ast_to_mir.py` 里有没有把 `T.compute.xxx` 映射到 `ts.xxx`。
4. MIR 检查失败：看 `op_defs.py` 里这个 `ts.xxx` 的输入、输出、attrs 是否和 DSL 生成的一致。
5. 后端排不出顺序：看 task 之间的依赖、pipe push/pop、同步是否成对。
6. 成本模型找不到：看 `TileOpCode` 是否注册了对应 `PLAIN` 或 `ASCEND_C_API` handler。
7. 结果不合理：打开 trace，看是哪个步骤耗时异常，再往下查对应 TileOp costmodel。
