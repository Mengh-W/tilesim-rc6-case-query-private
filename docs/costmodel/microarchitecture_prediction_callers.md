# TileSim 微架构性能调用指南

## 1. 总体结构

TileSim 中，微架构性能预测由 `core.arch.performance` 统一实现。调用方不读取
搬运耗时参数、核数表、Cube period 或 tail cycles，只构造硬件请求并消费预测结果。

```text
DSL / Adaptor
  -> TS-MIR
  -> Event
  -> MirCostModelDurationProvider
  -> TileOp dispatcher
  -> TileOp costmodel
  -> BandwidthRequest / CubeRequest / VectorRequest
  -> ArcConfig.performance 统一入口
  -> 微架构性能函数
  -> Prediction
  -> TileOpLatency
  -> Event duration
```

正式架构入口是：

```python
from core.arch import load_arch_config

arch = load_arch_config("910B3")
```

加载完成后，`ArcConfig` 持有：

```python
arch.performance.predict_bandwidth(request)
arch.performance.predict_cube(request)
arch.performance.predict_vector(request)
```

相关实现：

- `core/arch/config.py`：微架构配置对象，负责装配唯一的性能预测入口。
- `core/arch/loader.py`：YAML、性能参数和表格参数加载。
- `core/arch/performance/bandwidth.py`：带宽请求、结果和模型。
- `core/arch/performance/cube.py`：Cube 请求、结果和模型。
- `core/arch/performance/vector.py`：Vector 请求、结果、repeat 模型和指令表 fallback。
- `core/arch/performance/__init__.py`：`ArchitecturePerformance` 统一业务入口。

## 2. 从 Event 到 TileOp

入口位于 `core/backend/evaluation/duration_provider.py` 的
`MirCostModelDurationProvider`。

初始化阶段：

```python
self.arc_config = load_arch_config(backend_config.target)
self.arc_config.set_comp_coeff(...)
self.arc_config.set_bw_coeff(...)
```

每个需要计时的 Event 经过：

```text
estimate(event)
  -> _to_tile_op(event)
  -> TileOpEntity
  -> _predict_with_selection(...)
  -> predict_tileop_with_selection(...)
  -> 具体 TileOp costmodel
```

`_to_tile_op()` 负责生成 `TileOpContext`：

```python
TileOpContext(
    arc_config=self.arc_config,
    core_num=参与该事件的核数,
    barrier=False,
    enable_small_pkt_bw=True,
)
```

因此，TileOp costmodel 从 `tile_op.context.arc_config` 获得本次评估使用的微架构。

## 3. 工程可达调用点

### 3.1 COPY

文件：`core/backend/tile_op_costmodel/plain_ops/copy_op.py`

主要函数：`plain_copy()`。

#### 第一步：构造带宽请求

`_copy_request()` 将 Tile 转换为：

```python
BandwidthRequest(
    burst=矩阵行数,
    burst_len=单行字节数,
    src_mem=源存储层级,
    dst_mem=目标存储层级,
    core_type=AIC或AIV,
    core_count=参与核数,
)
```

普通二维 Tile 的转换规则是：

```text
burst     = product(shape[:-1])
burst_len = shape[-1] * dtype.size
```

当 DSL 中的 GM/L2/SHM 索引被表示为标量 region，而另一侧是完整 local Tile 时，
请求使用 local Tile 的范围。这避免把整块搬运误算成一个元素。

#### 第二步：调用 predictor

```python
if arc_config.performance.supports_bandwidth(src_mem, dst_mem):
    prediction = arc_config.performance.predict_bandwidth(request)
```

`BandwidthPrediction` 包含：

| 字段 | 含义 | 单位 |
| --- | --- | --- |
| `bandwidth` | 所有参与核的聚合有效带宽 | B/us |
| `latency` | 该搬运请求的时间 | us |
| `total_bytes` | 所有参与核的聚合数据量 | B |

TileOp 使用 `prediction.latency` 作为事件时间，并根据 AIC/AIV 时钟换算 cycles。

#### UB 到 UB

910B3 配置了实测的 `UB->UB` 带宽模型，因此走 bandwidth predictor。

910B4-1 和 950PR_9599 未配置该通路的带宽，使用 VCOPY 指令模型：

```python
prediction = arc_config.performance.predict_vector(
    VectorRequest(VecOpType.VCOPY, dtype, CycleType.COMPUTING_CYCLES)
)
cycles = prediction.cycles
```

除 `UB->UB` 的明确 VCOPY 处理外，未配置的 COPY 物理路径直接报错，不进行静默兜底。

### 3.2 MMAD

文件：`core/backend/tile_op_costmodel/plain_ops/cube_op.py`

主要函数：`plain_mmad()`。

调用代码：

```python
prediction = arc_config.performance.predict_cube(
    CubeRequest(m, k, n, dtype)
)
```

`CubePrediction` 包含：

| 字段 | 含义 |
| --- | --- |
| `cycles` | 当前架构模型预测的 Cube cycles |
| `latency` | `cycles / AIC clock`，单位 us |
| `work_units` | 根据物理 fractal 得到的模型工作量 |

TileOp 不读取 `fractal`、`period` 或 `tail_cycles`。这些参数由
`ConfiguredCubePredictor` 根据 dtype 和架构 profile 解释。

### 3.3 L1 GEMM

文件：`core/backend/tile_op_costmodel/plain_ops/cube_op.py`

主要函数：`plain_gemm_based_on_l1_pipe()`。

该 TileOp 同时调用带宽和 Cube 性能：

```text
L1 -> L0A full request
L1 -> L0B full request
L1 -> L0A first-tile request
L1 -> L0B first-tile request
CubeRequest(M, K, N, dtype)
```

随后由 TileOp 组合流水：

```python
copy_time = a_full.latency + b_full.latency
first_tile_copy_time = a_first.latency + b_first.latency
compute_time = cube_prediction.latency

latency = max(
    copy_time - first_tile_copy_time,
    compute_time,
) + first_tile_copy_time
```

这里的职责边界是：

- 微架构层分别预测搬运和 Cube 原语时间。
- GEMM TileOp 决定各阶段如何组成 L1 pipeline。

### 3.4 Vector TileOp

文件：`core/backend/tile_op_costmodel/plain_ops/vec_op.py`

Vector TileOp 通过：

```python
prediction = arc_config.performance.predict_vector(
    VectorRequest(vec_op, dtype, cycle_type)
)
```

读取架构加载时解析的向量指令参数。常见 `cycle_type`：

- `COMPUTING_CYCLES`
- `HEAD_CYCLES`
- `INTERVAL_CYCLES`

调用者包括普通逐元素计算、reduce、cast、round、broadcast 组合和部分复合向量
TileOp。TileOp 负责计算 repeat 数量，微架构配置提供每种指令、dtype 和周期类型的
cycles。`VectorPrediction` 同时提供 `cycles` 和按 AIV 时钟换算的 `latency`。

### 3.5 Scatter

文件：`core/backend/tile_op_costmodel/plain_ops/scatter_op.py`

Scatter 直接构造小包请求：

```python
arc_config.performance.predict_bandwidth(
    BandwidthRequest(1, 4, src_mem, dst_mem, CoreType.AIV, core_num)
)
```

预测器返回聚合带宽，Scatter 根据其串行语义换算单核有效带宽，再组合标量开销。

## 4. 理论极限调用点

### 4.1 TheoreticalRooflineEval

文件：`core/backend/theoretical_costmodel/evaluation/roofline_eval.py`

初始化时查询：

```text
UB -> L2
L2 -> UB
GM -> UB
L0C -> L2
```

调用形式是 `ArcConfig.performance.predict_bandwidth()`。得到的带宽用于理论 evaluator 中的
`data_size / bandwidth` 计算。

### 4.2 基础 Stage Roofline

文件：`core/backend/theoretical_costmodel/basic_stage_roofline/basic_cost_api.py`

调用内容：

- `GM->L2` 带宽，用于基础访存 roofline。
- `VectorRequest`，用于向量计算 roofline。

这些查询最终仍使用同一套架构 profile 和向量参数，不存在第二套硬件数据。

### 4.3 Snowcat Matmul Roofline

文件：
`core/backend/theoretical_costmodel/evaluation/snowcat_process/cube_roofline_by_min_access.py`

带宽通过 `BandwidthRequest` 查询，Cube 调用：

```python
arch_config.performance.predict_cube(
    CubeRequest(tm, tk, tn, input_dtype)
)
```

理论极限和工程可达共享同一个 Cube predictor。理论极限是否做稳态近似、
是否额外处理启动/尾段，应在理论极限自身的算法层表达，不作为 `CubeRequest`
的模式参数。

## 5. Predictor 内部如何得到性能

### 5.1 Bandwidth

`ConfiguredBandwidthPredictor.predict()` 的执行顺序：

```text
BandwidthRequest
  -> 生成物理路径名，例如 GM->UB
  -> 选物理通路和指令对应的耗时公式
  -> 固定参数直接求值，按核数标定时选取对应行计算每核带宽
  -> 按该通路的核数策略聚合为 aggregate_gbps
  -> 转成 B/us
  -> latency = total_bytes / aggregate_bandwidth
  -> BandwidthPrediction
```

当前注册模型包括：

| 模型 | 使用场景 |
| --- | --- |
| `percore_latency_shared_ceiling_v1` | 910、950 的 GM→UB 等通路共用。`local_peak_GBs` 控制与固定开销相加的传输耗时，`peak_gbps_per_core` 给出吞吐限制。`quantum_bytes` 和 `quantize_after_bytes` 控制按粒度计时的大小范围 |
| `percore_gated_quantized_latency_v1` | 950 的 L2→L1 格式转换、UB→L2。随着块变大，附加延迟按门控函数衰减 |
| `percore_alignment_latency_dual_ceiling_v1` | 950 的 L0C→GM 等写通路。根据每核字节长度的对齐情况及参与核数选带宽上限 |

例如 9579 的 L2→UB 共用统一完成耗时公式，1、2 核使用第一组系数，3 到 56 核使用第二组。950 的逐核表对缺少的中间核数按单核带宽插值。910B1、910B3 和复用 B3 的 910B4 设置 `nearest_aggregate`，沿用最近标定核数的聚合带宽。

### 5.2 Cube

`ConfiguredCubePredictor.predict()` 的执行顺序：

```text
CubeRequest(M,K,N,dtype,instruction=VInst.MAD)
  -> 按指令枚举查询配置并校验精度组合
  -> 按指令的 k_alignment 对齐逻辑 K
  -> 查询 dtype 的物理 fractal
  -> ceildiv 得到 M/K/N fractal 数量
  -> 计算 work_units
  -> PERFORMANCE_FUNCTIONS.evaluate(model_name, ...)
  -> cycles
  -> latency = cycles / clock_mhz
  -> CubePrediction
```

当前注册模型包括：

| 模型 | 使用场景 |
| --- | --- |
| `periodic_tail_pipeline_v1` | 910B3 MMAD 周期尾表模型 |
| `a5_mmad_v2` | 9579、9599、9582 共用的 MMAD 和 MMAD_MX 完成周期模型 |
| `fractal_repeat_v1` | 按物理分型数量乘每分型周期；910B4-1 使用此模型 |

A5 的 MX 请求使用实际计算精度，不需要额外的位宽字段：

```python
CubeRequest(m=32, k=65, n=32, dtype=DType.FP4, instruction=VInst.MAD_MX)
```

`DType.FP4.size` 表示每元素半字节的打包存储大小；此枚举不代表所有
前端、搬运路径和 vector 指令都已支持 FP4。这里新增的是硬件 Cube 预测入口。

硬件参数在 cube YAML 中声明，`model` 仍位于 `cube` 根节点：

| 参数 | 含义及单位 |
| --- | --- |
| `instructions.MAD_MX.k_alignment` | MX 的逻辑 K 发射对齐粒度，单位为元素 |
| `instructions.<指令>.dtypes` | 该硬件配置允许预测的指令与精度组合 |
| `dtypes.<精度>.fractal` | 存储分型的 M/K/N 元素数 |
| `dtypes.<精度>.k_elements_per_work` | 每个吞吐工作量对应的 K 元素数 |
| `startup_cycles` | 单条指令的固定启动开销，单位为 cycles |
| `min_long_side_fractals` | M/N 长边的最低计费分型数 |

K 对齐仅计算一次，存储分型和耗时模型共同使用该结果。未指定
`k_alignment` 的历史配置按一个元素对齐，即保留原始逻辑 K。

### 5.3 Vector

`ConfiguredVectorPredictor.predict()` 的执行顺序：

```text
VectorRequest(intrinsic,dtype,cycle_type,no_bank_conflict,repeat)
  -> 优先查询配置式 repeat 模型
  -> 未覆盖时选择普通指令表或无 bank conflict 指令表
  -> 得到本次 request 的总 cycles
  -> latency = cycles / AIV clock
  -> VectorPrediction
```

910B3 的已校准 vector 指令使用 `vec_910B3.yaml` 中的 repeat-aware 模型；
未覆盖指令显式 fallback 到 CSV 指令表。调用方只消费总 cycles，不再自行理解
`startup_cycles`、`cycles_per_beat` 或 cast 的 exp-fill 参数。

## 6. 调用点汇总

| 调用方 | 调用接口 | 模式 | 用途 |
| --- | --- | --- | --- |
| `plain_ops/copy_op.py` | `performance.predict_bandwidth()` | 工程可达 | 普通内存搬运 |
| `plain_ops/copy_op.py` | `performance.predict_vector()` | 工程可达 | 无带宽配置的 UB 内 VCOPY |
| `plain_ops/cube_op.py::plain_mmad` | `performance.predict_cube()` | 工程可达 | MMAD |
| `plain_ops/cube_op.py::plain_gemm_based_on_l1_pipe` | 两类 predictor | 工程可达 | L1 搬运与 Cube 流水组合 |
| `plain_ops/vec_op.py` | `performance.predict_vector()` | 工程可达 | Vector TileOp |
| `plain_ops/scatter_op.py` | `performance.predict_bandwidth()` | 工程可达 | Scatter 小粒度写入 |
| `roofline_eval.py` | `performance.predict_bandwidth()` | 理论极限 | 主要存储通路 roofline |
| `basic_cost_api.py` | Bandwidth/Vector predictor | 理论极限 | 基础 stage roofline |
| `cube_roofline_by_min_access.py` | `performance.predict_bandwidth()` | 理论极限 | Matmul 最小访存 |
| `cube_roofline_by_min_access.py` | `performance.predict_cube()` | 理论极限 | Matmul Cube 时间 |
| `instruction_visualizer.py` | `performance.predict_vector(no_bank_conflict=True)` | 工具 | UB bank conflict 对照 |

## 7. 新 TileOp 应该怎样调用

### 搬运类

```python
request = BandwidthRequest(
    burst=rows,
    burst_len=row_bytes,
    src_mem=src,
    dst_mem=dst,
    core_type=core_type,
    core_count=core_count,
)
prediction = tile_op.context.arc_config.performance.predict_bandwidth(request)
latency = prediction.latency
```

### Cube 类

```python
request = CubeRequest(m, k, n, dtype)
prediction = tile_op.context.arc_config.performance.predict_cube(request)
latency = prediction.latency
```

### Vector 类

```python
prediction = tile_op.context.arc_config.performance.predict_vector(
    VectorRequest(intrinsic, dtype, CycleType.COMPUTING_CYCLES, repeat=repeats)
)
cycles = prediction.cycles
latency = cycles / tile_op.context.arc_config.aiv_clock_freq
```

禁止在 TileOp 中：

- 读取 `vmax_gbps`、`period`、`tail_cycles` 等模型专属配置。
- 根据架构名写 `if arch == ...` 性能公式。
- 在 predictor 缺失时返回零延迟。
- 把逻辑 HIT/MISS 传给带宽模型；应先确定 GM 或 L2 真实物理路径。

如果现有 request 无法表达新硬件因素，应扩充 typed request，并为对应架构注册新的
性能函数，而不是把公式放进 TileOp。
