# 工程可达算子仿真示例

本目录演示当前 Python DSL 工程链路的全部公开算子调用形式，以及 JSON/服务包装入口。示例使用小规模 shape，在 CPU 上完成离线性能仿真，不需要 NPU、CANN 编译器或真实输入 Tensor。它们验证模型的执行路径和输出，不执行张量计算，也不替代真机性能、数值验证。

## 运行

先按[仓库安装说明](../../../../README.md#安装)安装依赖，激活 Python 环境。从仓库根目录执行：

```bash
python -m examples.api.operator_api.eng_examples.run_all
```

默认生成 `output/eng_examples/`，该目录已被 Git 忽略。可自定义输出根目录：

```bash
python -m examples.api.operator_api.eng_examples.run_all --output-dir output/my_eng_run
```

每个示例都可以独立运行：

```bash
python -m examples.api.operator_api.eng_examples.01_simulate_operator
python -m examples.api.operator_api.eng_examples.02_operator_run
python -m examples.api.operator_api.eng_examples.03_predict_operator
python -m examples.api.operator_api.eng_examples.04_op_latency_predict
python -m examples.api.operator_api.eng_examples.05_simulate_operator_advanced
```

以上入口统一支持 `--output-dir`，并在其下创建各自的 `dsl`、`models`、`predict`、`service`、`options` 子目录。重复运行会更新对应文件。请用 `python -m ...` 运行模块，避免脚本路径和包导入依赖当前目录；安装为 editable package 后也可以从其他目录运行。内置 JSON、YAML 路径从示例文件定位。

## 调用方式覆盖

| 调用方式 | 可运行示例 | 重点 |
|---|---|---|
| `ts.simulate_operator(dsl, target=...)` | [01_simulate_operator.py](01_simulate_operator.py) | 自定义 Add、动态符号、尾块、AIV 搬运和计算 |
| `ts.simulate_operator(dsl, backend_config=...)` | [01_simulate_operator.py](01_simulate_operator.py) | 复用 MatMul DSL、显式 tiling、costmodel suite |
| `OperatorClass(OperatorInput(...)).run()` | [02_operator_run.py](02_operator_run.py) | 复用正式算子模型，由 wrapper 推导 DSL 参数 |
| `OperatorClass.op_input_convert(dict)` 后 `.run()` | [02_operator_run.py](02_operator_run.py) | shape/dtype 字符串转为正式输入 |
| `ts.predict_operator(Class, OperatorInput)` | [03_predict_operator.py](03_predict_operator.py) | 已构造的输入对象 |
| `ts.predict_operator(Class, **kwargs)` | [03_predict_operator.py](03_predict_operator.py) | 从 `target`、`input_dict`、`param` 构造输入 |
| `ts.predict_operator(Class, dict)` | [03_predict_operator.py](03_predict_operator.py) | 由类的 `op_input_convert` 转换请求 |
| `ts.predict_operator(instance)` | [03_predict_operator.py](03_predict_operator.py) | 使用实例持有的配置 |
| `ts.predict_operator("name", ...)` | [03_predict_operator.py](03_predict_operator.py) | 注册名称位置参数 |
| `ts.predict_operator(op_name="name", ...)` | [03_predict_operator.py](03_predict_operator.py) | 注册名称关键字参数 |
| `ts.predict_operator(request_dict)` | [03_predict_operator.py](03_predict_operator.py) | 字典包含注册名和 Python 硬件对象 |
| `ts.predict_operator(dsl, ...)` / 注册 DSL 名称 | [03_predict_operator.py](03_predict_operator.py) | DSL 路径使用 `dynamic_shape`，透传仿真参数 |
| `op_latency_predict(dict)` / JSON 批量读取 | [04_op_latency_predict.py](04_op_latency_predict.py)、[service_inputs.json](service_inputs.json) | 内置算子分发、结构化 target、shape 与 `input_dict` |
| `op_latency_predict(OperatorPredictRequest(...))` | [04_op_latency_predict.py](04_op_latency_predict.py) | `HardwareTargetSpec` 和 dataclass 请求 |
| 自定义硬件 YAML、核映射、调度策略、`execution_plan` | [05_simulate_operator_advanced.py](05_simulate_operator_advanced.py) | `CustomHardwareTarget`、`by_index`、固定计划 |
| `fast_mode=True`，关闭 trace | [05_simulate_operator_advanced.py](05_simulate_operator_advanced.py) | 按静态最重核快速估算 |

`03_predict_operator.py` 同时展示如何实现和注册一个 `EngineeringOperator`。注册名使用 `example.eng.*` 前缀；`ts.register_operator` 的公共 registry 与服务 API 的内置算子 registry 是两套入口。不能直接把服务里的 `"MatMul"` 名称当作已注册的公共 API 名称。

`execution_plan` 示例需要实现层的 planner/lowering；其他示例优先使用 `tilesim` 公共 API。提供计划时，要保持 DSL、动态符号、核数和计划一致。

TTIR/HIVM 文件适配器位于相邻的 [ttir_examples](../ttir_examples/) 和 [hivm_examples](../hivm_examples/)，不纳入本目录的运行集合。PyTorch 当前主要走理论链路。单 TileOp 的 `predict_tileop` 是成本模型接口，不是完整算子的工程仿真；其用法见 [Python API 参考](../../../../docs/reference/public_api_reference.md)。

## 典型算子

| 算子 | 示例 shape / 类型 | 建模内容 |
|---|---|---|
| Add | 自定义 `N=1000, BLOCK=128`；库算子 `[13,1024]`，FP16 | 逐元素运算、多个 AIV、尾块有效搬运 |
| Softmax | `[13,1024]`，FP16 | 规约、指数、归一化 |
| RmsNorm | `[13,1024]`，FP16，rstd FP32 | 多输入、多输出、规约；`input_dict` 简化参数 |
| MatMul | `[128,64] × [64,128]`，FP16 → FP32 | GM/L1/L0、Cube、32/64 两种 tile 的显式比较 |
| LayerNormV4 AscendC | `rows=17, cols=1024`，默认 FP16 | AscendC API costmodel、标量/向量路径、尾块 |
| FlashAttentionScore AscendC | `B=1,N=1,S1=128,S2=2048,D=64`，FP16，BSND | QK、Softmax、PV、输出更新及跨 AIC/AIV pipe |

默认多数示例固定 `910B1`、2 AIC/4 AIV。两个 AscendC 模型使用硬件默认核数，让模型自己的 host tiling/核映射生效。FlashAttention 示例针对模型已实现的 `s1s2_bn2gs1` 分支，不能随意把 `S2` 改为 `<=1024` 或把 `D` 改为 96。LayerNormV4 示例选择模型支持的 `cols=1024` 分支。其他架构/shape 应先核对对应模型的能力边界。

## 输入与参数

两类请求不可直接混用：

| 项目 | Python 算子 API | JSON/服务 API |
|---|---|---|
| 硬件 | `BuiltinHardwareTarget` / `CustomHardwareTarget` 对象 | `{"type":"builtin","arch":"910B1"}` 或 `{"type":"custom","config_path":"..."}`；也支持 `HardwareTargetSpec` |
| 核数 | 设置在 target 对象上 | 设置在 target 字典／spec 内 |
| shape 形式精度 | 转换字典用 `input_dtypes` / `output_dtypes` 字符串；直接 `OperatorInput` 对应字段用 `DType` 枚举 | `input_precision` / `output_precision` 字符串 |
| 简化形状参数 | `input_dict`，键由具体算子定义 | `input_dict`，提供后可省略 shape/precision 字段 |
| 额外选项 | `OperatorInput.param=OperatorExtraParam(...)`；转换字典用 `extra_param` | `extra_param` 字典 |
| 返回 | `OperatorResult` | 可序列化字典；失败时含 `error` / `error_stack` |

库算子的精度字符串使用示例中的 `"FLOAT16"`、`"FLOAT32"`；DSL Tensor 使用 `"float16"`、`"float32"`。具体 wrapper 可能有自己的 dtype 别名，不应假定所有入口通用。

MatMul 的显式 tile 可以放入 `input_dict` 的 `tm/tn/tk1/tk0`，也可以提供 `extra_param.tuning_candidates`。当前 A2/A3 wrapper 只取候选列表第一项；`02_operator_run.py` 用循环逐项仿真，结果才是两个候选的比较，不能把长列表视为自动寻优。

服务批量示例可读取自定义 JSON：

```bash
python -m examples.api.operator_api.eng_examples.04_op_latency_predict --input examples/api/operator_api/eng_examples/service_inputs.json --output-dir output/service_demo
```

JSON 顶层必须是非空请求列表。自定义硬件 YAML 的相对路径以该 JSON 所在目录为基准。示例中的 custom target 使用仓库已有 YAML 演示路径入口，替换文件时还需保留 YAML 引用的配置依赖。

## 结果与诊断

每组生成 `results.json`，总入口再生成一份汇总。开启导出的 case 还会生成：

| 文件 | 内容 |
|---|---|
| `trace.json` | Chrome / Perfetto 时间线 |
| `events.json` | 原始事件、调度和依赖信息 |
| `OpBasicInfo.csv`、`PipeUtilization.csv` | 算子与各核流水统计 |
| `diagnostics.json`、`runtime_profile.json` | costmodel 状态、fallback 和仿真程序自身运行耗时 |
| `optimization_hints.csv` | 服务返回提示时写出；提示也保留在 `results.json` 中 |

`03_predict_operator.py` 聚焦调用形式，只输出汇总；快速模式关闭事件保留。组件耗时可能互相重叠，不能简单相加得到总时延。时间单位为微秒，数据搬运量单位为字节。

直接 `.run()`、`predict_operator` 和 `simulate_operator` 返回的 `latency` 是仿真的 kernel body 时延。服务 API 会在边界把已记录的启动开销加到 `latency`，同时返回 `kernel_body_latency` 和 `kernel_launch_overhead`。因此跨入口比较时，应对齐 body 时延；本例两个 MatMul JSON 请求在 shape 和 `input_dict` 表达下应得到相同结果。trace/CSV 在服务最终加启动开销之前由模型导出，描述的也是 body 时间线。

这些输出是当前模型的预测值。诊断中的 approximation/fallback 状态应随结果一起解读；本目录不启用 VF fallback，也不保存容易过期的固定预测数值作为样例基准。

## 维护与验证

```bash
python -m pytest -q tests/ut/api/test_eng_examples.py tests/ut/api/test_examples_hardware_target.py
```

回归验证实际运行总入口，检查调用形式一致性、尾块搬运量、服务错误检测、结果文件和不同工作目录下的路径解析。原 `01-matmul/` 的两种请求已由服务示例覆盖；原 `dsl_e2e_demo.py` 的向量、矩阵和混合流水由新 DSL、算子类示例覆盖，因此删除旧入口及静态输出。
