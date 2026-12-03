# Microarchitecture Configuration Extension Guide

本文说明开发者如何为 TileSim 扩展新的微架构配置、适配新的性能参数格式，以及新增对应的预测函数。

This guide explains how to add a new microarchitecture configuration to TileSim, how to support a new performance-parameter format, and which tests should be added.

## 中文说明

### 1. 核心原则

微架构配置扩展遵循三个原则：

1. **配置文件框架固定。**
   主配置始终是 `core/config/arc_config/<arch>/<arch>.yaml`。性能配置建议按 `bandwidth`、`cube`、`vector` 三类拆分。

2. **配置文件内容可变。**
   具体参数格式由 `model` 指定的预测函数决定。带宽可以按搬运耗时公式计算，也可以按核数表选取公式参数；Cube 可以是周期尾表，也可以是简单 repeat；Vec 可以是线性 repeat，也可以是 cast 的 exp-fill。

3. **TileOp 不解释参数。**
   TileOp costmodel 只构造 `BandwidthRequest` / `CubeRequest` / `VectorRequest`，然后调用 `arc_config.performance.predict_*()`。拟合公式和参数解释都放在 `core/arch/performance/`。

需要纠正一个容易误解的点：当前不是“每种配置格式一个注册器”，而是使用同一个轻量注册映射 `PERFORMANCE_FUNCTIONS`，通过不同的 `model` 名称注册不同处理函数。也就是说：

```text
YAML model 字段
  -> PERFORMANCE_FUNCTIONS 中的同名函数
  -> 函数读取 YAML 参数并计算预测值
```

### 2. 固定的配置框架

推荐的新架构目录结构：

```text
core/config/arc_config/<arch>/
├── <arch>.yaml
├── bandwidth_<arch>.yaml
├── cube_<arch>.yaml
├── vec_<arch>.yaml
└── ARCH_MODEL_SOURCE.md
```

主配置 `<arch>.yaml` 保存硬件事实和性能配置引用：

```yaml
spec_name: "910B3"
clock_freq: 1800
aiv_clock_freq: 1800

local_mem:
  L1: 512
  UB: 256
  L0A: 64
  L0B: 64
  L0C: 128

share_mem:
  L2: 196608

core_config:
  cube_core_num: 20
  vec_core_num: 40
  cv_bind: true

cube_config:
  cube_throughput: [16, 32, 16]
  cube_repeat_cycles:
    FP16: 1
    FP32: 2

vec_config:
  vec_size_single_repeat: 256

performance_models:
  bandwidth: ./bandwidth_910B3.yaml
  cube: ./cube_910B3.yaml
  vector: ./vec_910B3.yaml
```

说明：

- `local_mem` / `share_mem` 的单位是 KB，加载后会转换成 byte。
- `clock_freq` / `aiv_clock_freq` 单位是 MHz。
- `performance_models` 可以是单个 YAML 文件，也可以是三文件映射；新配置推荐三文件映射。
- `cube_config` 和 `vec_config` 当前仍有部分兼容用途，不能随意删除。
- `ARCH_MODEL_SOURCE.md` 不参与运行，用来说明数据来源、采集平台、拟合脚本和已知限制。

### 3. 可变的配置内容

性能配置的外层类别固定为 `bandwidth`、`cube`、`vector`，但类别内部的参数格式由 `model` 决定。

#### 3.1 Bandwidth 配置

以下示例取自 910B3 的 GM→UB 配置，展示 40 核标定行。

```yaml
bandwidth:
  model: percore_latency_shared_ceiling_v1
  paths:
    GM->UB:
      core_count_policy: nearest_aggregate
      per_core:
        "40":
          local_peak_GBs: 614.0
          latency_floor_ns: 14.6089978517
          shared_peak_GBs: 38.375
```

只提供计算模型的硬件使用空的访存路径表。910B4-1 和 950PR_9599 使用此配置，
调用方可用 `supports_bandwidth(src, dst)` 查询通路是否可用。

```yaml
bandwidth:
  paths: {}
```

在 `bandwidth.model` 或通路的 `model` 中指定公式。`per_core` 的每行保存一个标定核数的系数。`core_groups` 让一组核数共用一行系数，可以列出 `core_counts`，也可以用 `min_cores`、`max_cores` 指定闭区间。例如 9579 的 L2→UB 将 `core_counts: [1, 2]` 和 3 至 56 核分为两组，各组核数不能重叠。离线拟合为个别核数选用不同公式时，可以在对应行覆盖 `model`。

`percore_latency_shared_ceiling_v1` 同时支持下列配置。D 是每核字节数，P 的单位是 GB/s，每核时间单位为 ns。

| 配置 | 单次搬运耗时 |
| --- | --- |
| `latency_floor_ns`、`local_peak_GBs` | 固定开销加 D / 局部带宽。GM→UB 可再加饱和延迟，并通过 `shared_peak_GBs` 设置带宽上限 |
| `latency_floor_ns`、`peak_gbps_per_core` | 固定开销与 D / 每核峰值取较大者。配置 `quantum_bytes: 128` 后，129 B 按 256 B 计传输时间 |
| `latency_floor_ns`、`local_peak_GBs`、`quantum_bytes: 4096`、`quantize_after_bytes: 2048` | L0C→UB。2048 B 仍按固定开销加局部传输计时。从 2049 B 开始，完成时间还必须覆盖向上取整后的传输时间 |

统一完成耗时与门控延迟使用单核标定系数，每行以单核模式求值。对统一完成耗时公式，`shared_peak_GBs` 在 `per_core` 行或 `core_groups` 组内限制每核带宽，直接在通路上求值时限制聚合带宽。对齐与多核限速在组内使用实际核数，在逐核表内使用标定核数计算该行的每核带宽。950 的逐核数表对缺失的中间核数按单核带宽插值，按组配置则直接选组。910 的 `nearest_aggregate` 取最近标定行的聚合带宽。

迁移原量化和线性平台配置时，使用同一耗时模型，将 `t0_ns` 改为 `latency_floor_ns`，保留 `peak_gbps_per_core` 与已有的 `quantum_bytes`。旧延迟表的行内 `ceiling_GBs` 改为 `shared_peak_GBs`，用 `per_core` 保存标定行。

#### 3.2 Cube 配置

示例：910B3 周期尾表模型。

```yaml
cube:
  model: periodic_tail_pipeline_v1
  period: 85
  dtypes:
    FP16: {fractal: [16, 16, 16], work_per_fractal: 1}
    FP32: {fractal: [16, 8, 16], work_per_fractal: 2}
  tail_cycles:
    - {min_work: 1, max_work: 3, cycles: 51}
    - {min_work: 4, max_work: 16, cycles: 85}
```

示例：简单 fractal repeat。

```yaml
cube:
  model: fractal_repeat_v1
  dtypes:
    FP16: {fractal: [16, 16, 16], work_per_fractal: 1, cycles_per_work: 1}
    FP32: {fractal: [16, 8, 16], work_per_fractal: 1, cycles_per_work: 2}
```

#### 3.3 Vector 配置

示例：线性 repeat 模型。

```yaml
vector:
  intrinsics:
    VADD:
      FP16:
        model: linear_repeat_v1
        startup_cycles: 34.2843
        cycles_per_beat: 2.071245
```

910B1 的 `pipe_barrier_cycles` 固定为 **16 cycles**，表示有待完成向量工作时，
相邻串行阶段之间的 PIPE_V 边界增量。使用同一源码、mask、repeat 和循环的
单阶段/双阶段差分重新标定 intrinsic completion：

```text
B = 16
C(N) = T(two stages with PIPE_V) - T(one stage with PIPE_V) - B
```

该定义替代旧的「实测阶段减旧 completion」残差定义。当前 910B1 没有指令或
dtype 的 B 覆盖项，整数 Duplicate 也使用 16；它不表示空闲 barrier 的固定延迟。
`linear_repeat_v1` 和 `aligned_repeat_tail_v1` 的公式保持不变。

完整 count-mask 协议和最终完成观测从 intrinsic completion 中拆出，分别使用
全局 `mask_protocol_cycles: 4` 和 `completion_boundary_cycles: 2`。这两个值
来自 mask-only control 与阶段差分，不能由完整 API 的预测误差倒推。

```text
单条 count API，无内部 barrier：       4 + C(N) + 2
同一 count-mask 内 K 个串行阶段：       4 + K * (C(N) + 16) + 2
```

调度器在进入 count-mask epoch 时收取 4；同一 epoch 的子指令共享该开销。
显式 PIPE_V 和已有源码 API 分段边界等待所有生产者，随后收取配置的 B。
空/重复 barrier 不收取 B。`context.barrier=True` 完成向量工作后只收取一次
最终观测项 2，包括已经执行过内部 barrier 的 API。仅状态设置或无向量工作的
调用不收取这项。这个 2 对应当前 complete-call 观测契约，不是另一个硬件
barrier 延迟，不能按每条指令或每个内部 barrier 重复计费。

不同计时 harness 必须保留各自的 control。例如 mask 预置在循环外时，相邻
末尾/外层 fence 会合并，K 个阶段的净观测是 `K*C + (K-1)*16 + 2`。
FA Cast 的旧单末尾 fence 控制约 3 cycles，而共同 complete-call 控制约 14；
离线对比要换算这 11 cycles，不能为此在 API 源码展开中虚构一个内部 PIPE_V。

通用配置读取仍支持 `vector.pipe_barrier_cycles` 默认值和指令/dtype 同名覆盖，
显式 0 有效；两级缺省时为 0。另两个协议字段缺省也为 0，因此没有改动其他
芯片配置的原有行为。历史 `PIPE_V_DRAIN_RESTART` 行已从运行时 CSV 删除，
原始文件保存在外部 benchmark；其余 CCE 标量、事件和 LoadData 参数仍由
`cce_cycle_910B1.csv` 提供。新的校准观测和复现命令位于外部 Ascend C API benchmark 的
`calibration/910B1/README.md`。

向量单次 repeat 的字节数由架构配置中的
`vec_config.vec_size_single_repeat` 提供；性能配置不需要重复声明 `beat_bytes`。

示例：cast exp-fill 模型。

```yaml
vector:
  intrinsics:
    CONV_F162F32:
      FP16:
        model: exp_fill_v1
        c0: 25.70
        cs: 1.5041
        cf: 7.35
        tau: 6.71
        valid_repeat_max: 128
```

Vec 允许保留 CSV fallback：

```yaml
vec_intrinsics: ../910B1/vec_cycle_910B1.csv
vec_no_bank_conflict_intrinsics: ../910B1/vec_cycle_no_bank_conflict_910B1.csv
```

CSV fallback 用于暂时没有校准参数的 vector 指令。已在 `vec_<arch>.yaml` 中配置的 compute 模型优先级更高。

### 4. 如何新增一个模型函数

#### 4.1 Bandwidth 模型

文件：`core/arch/performance/bandwidth.py`

函数签名：

```python
@PERFORMANCE_FUNCTIONS.register("my_bandwidth_model_v1")
def _my_bandwidth_model(request: dict[str, Any], params: dict[str, Any]) -> float:
    ...
```

返回值必须是 **aggregate GB/s**。`ConfiguredBandwidthPredictor` 会把 GB/s 转成 B/us，并计算 latency。

当前传入的 request 字段：

| 字段 | 含义 |
| --- | --- |
| `burst` | 搬运次数 |
| `burst_len` | 单次搬运字节数 |
| `core_count` | 参与核心数 |
| `src_stride` / `dst_stride` | stride 信息 |

如果新模型需要 `core_type`、地址、cache 状态等额外输入，应先扩展 `BandwidthRequest` 和 `ConfiguredBandwidthPredictor.predict()`，再写模型函数。

#### 4.2 Cube 模型

文件：`core/arch/performance/cube.py`

函数签名：

```python
@PERFORMANCE_FUNCTIONS.register("my_cube_model_v1")
def _my_cube_model(request: dict[str, Any], params: dict[str, Any]) -> float:
    ...
```

返回值必须是 **cycles**。

当前传入的 request 字段：

| 字段 | 含义 |
| --- | --- |
| `work_units` | 根据 fractal 和 dtype 算出的工作量 |
| `m_fractals` / `k_fractals` / `n_fractals` | 三个方向的 fractal 数量 |
| `cycles_per_work` | dtype 配置中的可选字段 |

`CubeRequest` 只包含 `(m, k, n, dtype)`。不要把理论极限/工程可达模式塞回 `CubeRequest`；不同评估口径应由 evaluator 自身处理。

#### 4.3 Vector 模型

文件：`core/arch/performance/vector.py`

函数签名：

```python
@PERFORMANCE_FUNCTIONS.register("my_vector_model_v1")
def _my_vector_model(request: dict[str, Any], params: dict[str, Any]) -> float:
    ...
```

返回值必须是 **本次 request 的总 cycles**，不是单 repeat cycles。

当前传入的 request 字段：

| 字段 | 含义 |
| --- | --- |
| `repeat` | 本次 vector 指令 repeat 数 |
| `intrinsic` | `VecOpType` 名称 |
| `dtype` | dtype 字符串 |

如果新模型需要 mask、bank conflict、operand 个数等信息，应先扩展 `VectorRequest`，再把字段传入 `PERFORMANCE_FUNCTIONS.evaluate()`。

### 5. 新增一个内置微架构

步骤：

1. 在 `core/arch/names.py` 中增加 `ArchName` 枚举值。
2. 新建 `core/config/arc_config/<arch>/<arch>.yaml`。
3. 新建 `bandwidth_<arch>.yaml`、`cube_<arch>.yaml`、`vec_<arch>.yaml`。
4. 在 `<arch>.yaml` 的 `performance_models` 中引用三份配置。
5. 如果已有模型函数能表达新参数，只写 YAML。
6. 如果参数格式变化，在 `core/arch/performance/*.py` 中注册新模型函数。
7. 在 `core/config/arc_config/<arch>/ARCH_MODEL_SOURCE.md` 记录数据来源。
8. 增加测试。

如果只是临时试验一个外部配置，不一定要加 `ArchName`。`load_arch_config()` 支持直接传入 YAML 路径。

### 6. 需要测试什么

推荐测试文件位置：

```text
tests/ut/core/arch/test_<arch>_performance.py
tests/ut/core/arch/test_arch_loader.py
```

至少覆盖：

| 测试项 | 目的 |
| --- | --- |
| loader 能加载新架构 | 验证路径、YAML schema、三文件引用 |
| bandwidth smoke | 验证典型路径 latency > 0，单位正确 |
| bandwidth boundary | 验证小包、峰值、表格 fallback 或最近核数选择 |
| cube smoke | 验证 dtype/fractal/work_units/cycles |
| vector smoke | 验证 repeat-aware 模型和 CSV fallback |
| TileOp delegation | 验证 `copy_op` / `cube_op` / `vec_op` 没有直接读模型参数 |
| error path | 缺模型时明确抛错 |

推荐命令：

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ut/core/arch -q
PYTHONPATH=. .venv/bin/python -m pytest tests/ut/api/tile_op_api/test_tile_op_costmodel_api.py -q
```

新增模型函数时，应额外加一个小型公式单测。例如：

```python
def test_my_bandwidth_model_boundary():
    ...
```

### 7. 开发者检查清单

新增或适配配置前，确认：

- 主 YAML 只写硬件事实和性能配置引用。
- 性能参数写在 `bandwidth/cube/vector` 对应文件里。
- 每个配置式模型都有 `model` 字段。
- `model` 名称和 `PERFORMANCE_FUNCTIONS.register()` 名称一致。
- 模型函数返回单位正确：
  - bandwidth: aggregate GB/s
  - cube: cycles
  - vector: total cycles
- TileOp 没有读取模型私有参数。
- 新配置有单测覆盖。
- `ARCH_MODEL_SOURCE.md` 说明数据来源和限制。

## English Guide

### 1. Core Rules

Microarchitecture configuration follows three rules:

1. **The file framework is fixed.**
   The main file is always `core/config/arc_config/<arch>/<arch>.yaml`. Performance data should be split into `bandwidth`, `cube`, and `vector` files for new profiles.

2. **The parameter content is flexible.**
   The `model` field decides which prediction function interprets the parameters. A bandwidth config may specify a transfer completion curve or select its parameters from a core-count table. Cube may use a periodic-tail model or a simple repeat model. Vector may use linear repeat or exp-fill.

3. **TileOp code must not interpret fitted parameters.**
   TileOp costmodels build typed requests and call `arc_config.performance.predict_*()`. Formula logic and parameter interpretation live under `core/arch/performance/`.

One correction: TileSim currently does not use one registry per config format. It uses one lightweight registry, `PERFORMANCE_FUNCTIONS`, and registers multiple model functions under different model names.

```text
YAML model field
  -> function with the same name in PERFORMANCE_FUNCTIONS
  -> function reads YAML params and returns the prediction
```

### 2. Fixed File Framework

Recommended layout:

```text
core/config/arc_config/<arch>/
├── <arch>.yaml
├── bandwidth_<arch>.yaml
├── cube_<arch>.yaml
├── vec_<arch>.yaml
└── ARCH_MODEL_SOURCE.md
```

The main YAML contains hardware facts and references:

```yaml
spec_name: "910B3"
clock_freq: 1800
aiv_clock_freq: 1800

local_mem:
  L1: 512
  UB: 256
  L0A: 64
  L0B: 64
  L0C: 128

share_mem:
  L2: 196608

core_config:
  cube_core_num: 20
  vec_core_num: 40
  cv_bind: true

performance_models:
  bandwidth: ./bandwidth_910B3.yaml
  cube: ./cube_910B3.yaml
  vector: ./vec_910B3.yaml
```

Notes:

- Memory sizes in YAML are KB. `ArcConfig` converts them to bytes.
- Frequencies are MHz.
- `performance_models` may be a single combined YAML or a mapping to three files. New configs should use the three-file form.
- `ARCH_MODEL_SOURCE.md` is not used at runtime. It records benchmark source, fitting scripts, calibration platform, and known limitations.

### 3. Flexible Parameter Content

The outer categories are fixed: `bandwidth`, `cube`, and `vector`. The content inside each category is model-specific.

The following GM→UB example shows the 40-core row from the 910B3 configuration.

```yaml
bandwidth:
  model: percore_latency_shared_ceiling_v1
  paths:
    GM->UB:
      core_count_policy: nearest_aggregate
      per_core:
        "40":
          local_peak_GBs: 614.0
          latency_floor_ns: 14.6089978517
          shared_peak_GBs: 38.375
```

Use `per_core` for individual calibration rows. Use `core_groups` to share coefficients across a list of `core_counts` or an inclusive `min_cores` to `max_cores` range. The 9579 L2→UB path has two groups, `core_counts: [1, 2]` and the range from 3 to 56. Each count can belong to one group. The completion and gated curves use single-core calibration coefficients. For the completion curve, `shared_peak_GBs` caps per-core bandwidth in a calibration row or group and aggregate bandwidth when the path evaluates the formula directly. For alignment curves, evaluate the selected group at the requested count or the individual row at its calibrated count, then derive the per-core rate. A fitted row can override the path’s `model` when it uses a different formula.

Cube example:

```yaml
cube:
  model: periodic_tail_pipeline_v1
  period: 85
  dtypes:
    FP16: {fractal: [16, 16, 16], work_per_fractal: 1}
  tail_cycles:
    - {min_work: 1, max_work: 3, cycles: 51}
```

Vector example:

```yaml
vector:
  intrinsics:
    VADD:
      FP16:
        model: linear_repeat_v1
        startup_cycles: 34.2843
        cycles_per_beat: 2.071245
```

### 4. Adding A Model Function

Bandwidth models live in `core/arch/performance/bandwidth.py`:

```python
@PERFORMANCE_FUNCTIONS.register("my_bandwidth_model_v1")
def _my_bandwidth_model(request: dict[str, Any], params: dict[str, Any]) -> float:
    ...
```

Return aggregate GB/s.

Cube models live in `core/arch/performance/cube.py`:

```python
@PERFORMANCE_FUNCTIONS.register("my_cube_model_v1")
def _my_cube_model(request: dict[str, Any], params: dict[str, Any]) -> float:
    ...
```

Return cycles.

Vector models live in `core/arch/performance/vector.py`:

```python
@PERFORMANCE_FUNCTIONS.register("my_vector_model_v1")
def _my_vector_model(request: dict[str, Any], params: dict[str, Any]) -> float:
    ...
```

Return total cycles for the current request.

If a new model needs inputs that are not available in the current request dict, extend the corresponding typed request first:

- `BandwidthRequest`
- `CubeRequest`
- `VectorRequest`

Then pass the new field into `PERFORMANCE_FUNCTIONS.evaluate()`.

### 5. Adding A Built-In Architecture

Steps:

1. Add a value to `ArchName` in `core/arch/names.py`.
2. Create `core/config/arc_config/<arch>/<arch>.yaml`.
3. Create `bandwidth_<arch>.yaml`, `cube_<arch>.yaml`, and `vec_<arch>.yaml`.
4. Reference the three files from `<arch>.yaml`.
5. Reuse existing model functions if possible.
6. Register new model functions only when the parameter format really changes.
7. Add `ARCH_MODEL_SOURCE.md`.
8. Add tests.

For temporary experiments, you do not need to add `ArchName`; `load_arch_config()` accepts a YAML path directly.

### 6. What To Test

Add or update tests under:

```text
tests/ut/core/arch/test_<arch>_performance.py
tests/ut/core/arch/test_arch_loader.py
```

Minimum coverage:

| Test | Purpose |
| --- | --- |
| loader test | paths, YAML schema, split profile loading |
| bandwidth smoke | positive latency and correct units |
| bandwidth boundary | small packets, peak, table fallback, nearest core count |
| cube smoke | dtype/fractal/work_units/cycles |
| vector smoke | repeat-aware model and CSV fallback |
| TileOp delegation | TileOp calls predictors and does not read private params |
| error path | missing models fail explicitly |

Recommended commands:

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ut/core/arch -q
PYTHONPATH=. .venv/bin/python -m pytest tests/ut/api/tile_op_api/test_tile_op_costmodel_api.py -q
```

### 7. Checklist

Before considering a new config ready:

- The main YAML contains hardware facts and performance references only.
- Performance parameters are stored in `bandwidth/cube/vector` files.
- Every configured model has a `model` field.
- The `model` name matches `PERFORMANCE_FUNCTIONS.register(...)`.
- Return units are correct:
  - bandwidth: aggregate GB/s
  - cube: cycles
  - vector: total cycles
- TileOp code does not read private model parameters.
- Unit tests cover loader, predictor, and at least one TileOp delegation path.
- `ARCH_MODEL_SOURCE.md` records data source and limitations.
