---
name: validate_ascend_c_api_costmodel
description: 在当前可用的真实 NPU 上建立并运行 Ascend C API 指令微基准，验证 TileSim Ascend C API costmodel 的 lowering 正确性、数值正确性和 cycles 准确性，并把 kernel、case、原始采样、预测、环境清单和报告统一保存到 ascend_c_api_lib/benchmark。用于用户指定一个待评估指令及 ascend_c_api_lib 仓库路径，要求验证、复测、校准或分析该指令 costmodel 的场景；不预设具体 NPU 型号，由运行环境探测设备并选择匹配的源码、编译架构和 TileSim 配置。
---

# 验证 Ascend C API Costmodel

本流程从目标指令和可用 NPU 产出可复查的 kernel、原始 cycles 和预测对照。定位到 API 展开或参数问题后，分别参阅 [API handler 构建](../ascend_c_api_tileop_costmodel/SKILL.md) 和[微基准参数建模](../tileop_costmodel_from_microbench/SKILL.md)。

## 输入

开始前取得且只要求用户提供以下两个输入：

- `instruction`：待评估的 Ascend C API 指令，例如 `Exp`、`Ln`、`Add`。
- `ascend_c_api_lib`：`ascend_c_api_lib` 仓库的绝对路径。

缺少任一输入时先询问用户。根据本 skill 所在 Git 仓库确定 TileSim 根目录；只有无法确定时才询问路径。设备号、CANN 根目录和 AIV 频率优先从环境与设备查询，允许使用环境变量覆盖，不把它们设为必填输入。

## 核心口径

始终用“完整 Ascend C API 的净实测 cycles”评估对应 TileSim API costmodel：

```text
measured_api_cycles = slope(real_api) - slope(control)
```

将 TileSim 完整 API 预测与 `measured_api_cycles` 比较。裸 CCE primitive 只用于定位底层参数或调度误差，不参与完整 API costmodel 的最终准确性判定。不得在同一个最终门限中同时要求预测匹配裸 primitive 和完整 API。

将所有验证代码和产物放入：

```text
<ascend_c_api_lib>/benchmark/experiments/ascend_c_api_<instruction_lower>/
```

不得把新实验写回 `micro-benchmark`，也不得把临时数据写入 TileSim 仓库。参考已验证的 `benchmark/experiments/ascend_c_api_exp/` 组织工程，但按目标 API 的真实语义改造，禁止只做字符串替换。

## 工作流

### 1. 检查仓库与设备

1. 验证 `ascend_c_api_lib` 路径包含 `source_api/`、`mappings/` 和 Git 元数据。
2. 检查三个工作区的现有改动；保留用户改动，不覆盖无关文件。
3. 从 `npu-smi`、`torch_npu`、CANN 环境和 `bisheng --version` 获取 SoC、逻辑 device、AIV/AIC 数量、CANN/驱动版本和可用频率。
4. 对照 `ascend_c_api_lib` 源码版本与设备 CANN 版本。版本不一致时在 manifest 和报告中明确标注，不能把差异直接归因于 costmodel。
5. 读取 TileSim 的 `docs/skills/ascend_c_api_tileop_costmodel/SKILL.md`、目标 handler、CCE costmodel 和对应测试，确认正式预测入口。

### 2. 冻结验证对象

从 `mappings/api_file_index.*`、`source_api/` 和设备 CANN 头文件定位目标 API，记录：

- 完整 API 签名、overload 和 API 域；
- 目标架构及源码路径；
- dtype、shape/count、mask/repeat/stride 等参数语义；
- 源码展开后的 CCE/primitive 序列；
- TileSim handler、TileOpCode、架构配置和预测入口。

同名 API 有多个 overload 时，只验证已明确选定且与 TileSim 模型语义一致的 overload。无法建立一一对应关系时先修正验证对象定义，不开始计时。

### 3. 建立实验目录

为目标指令建立独立目录，至少包含：

```text
README.md
cases.json
build.sh
run_all.sh
run.py
export_tilesim.py
compare.py
manifest.py
kernels/<instruction>_kernel.cpp
.gitignore
output/                       # 运行时生成，保留在 ascend_c_api_lib 中
```

从 EXP 参考工程复用设备加载、Event 计时、MAD 清洗、线性拟合、manifest 和报告协议。把 API 调用、CCE lowering、正确性 oracle、dtype、内存布局和 case 字段改成目标指令的真实需求。

### 4. 设计 case 和 kernel

至少覆盖模型的关键分段：

- 支持的主要 dtype；
- 最小合法规模；
- 一个向量 repeat 的边界；
- 边界加一；
- 多 repeat 的较大规模；
- 影响 lowering 的广播、标量、stride、mask 或 shape 分支。

若 API 只取决于总元素数，增加总元素相同而 shape 不同的 TileSim 诊断 case，确认模型不存在意外 shape 依赖。

每个 dtype 至少构建以下四个变体：

1. `control`：保留同样的循环、buffer 和同步结构，不执行目标计算。
2. `bare_primitive`：只执行核心底层 primitive，用于诊断。
3. `explicit_sequence`：显式写出从 API 源码得到的完整 CCE 序列。
4. `real_api`：调用真实 `AscendC::<Instruction>(...)`。

把 GM↔UB 搬运放在计时循环外；循环内所有变体保持相同 barrier。将结果写回 GM，并执行功能检查，防止编译器删除目标计算。

### 5. 建立编译结构门禁

使用设备 CANN 的 `bisheng` 编译目标架构。保存 `.so`、抽取的 `.aicore` ELF、section/symbol 清单和 SHA256。若工具链支持反汇编，同时保存反汇编。

运行计时前确认：

- `real_api` 未被优化为空操作；
- 实际 dtype、参数模式和目标 primitive 与冻结的 lowering 一致；
- `real_api` 与 `explicit_sequence` 的 AICore 二进制一致；若合理原因导致二进制不完全一致，则必须用反汇编证明计算主体等价，并在报告中说明判据；
- 编译产物属于预期的 AIV/AIC 架构。

结构门禁失败时停止准确性结论，先修正 kernel 或 TileSim lowering。

### 6. 验证数值正确性

用确定性输入覆盖正常值、零、正负值以及 API 需要的边界域。使用独立 CPU oracle 计算期望值，根据 dtype 设置显式 `atol`/`rtol`，记录 finite、最大绝对误差和最大相对误差。

所有正式 case 必须通过数值门禁。数值失败时不得继续宣称 costmodel 验证通过。

### 7. 测量 cycles

默认使用：

- repetitions：`50000 100000 200000`；
- warmup：5 次；
- 每点至少 15 个 MAD 清洗后的有效样本；
- NPU Event 测量整次 kernel 时间；
- 对“中位时间—repetitions”做线性拟合，以斜率消除 launch 和固定开销；
- `cycles_per_call = slope_us_per_call * AIV_FREQ_MHZ`。

分别拟合四个变体，再扣除 control。不得用单次 kernel 总耗时直接充当指令 cycles。记录原始样本、清洗后样本、attempts、斜率和截距；拟合不稳定时增加 repetitions 或样本数并解释原因。

### 8. 导出 TileSim 正式预测

从 TileSim 仓库导入正式接口，典型路径为：

```python
lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
pred = predict_cce_cycles(arc, lowered.cce_list, barrier=ctx.barrier)
```

不得在实验脚本中复制或重写模型公式。每个 case 保存 shape、CCE 序列、repeat/参数和 predicted cycles，确保预测与实测使用相同 dtype、元素数和 API 语义。

### 9. 比较、诊断和必要校准

对完整 API 计算：

```text
abs_error = abs(predicted - measured_api)
APE = abs_error / abs(measured_api) * 100%
MAPE = mean(APE)
```

默认门限为：每 case `APE <= 15%`、绝对误差 `<= 8 cycles`，整体 `MAPE <= 10%`。可根据项目规范显式覆盖，但必须写入 summary 和报告。

最终“硬件准确性通过”必须同时满足：

- 所有数值 case 通过；
- 结构门禁通过；
- 完整 API 指标门限通过。

将 bare primitive 的误差标记为 `diagnostic`。若完整 API 通过而 primitive 不通过，仍可判定 API costmodel 通过，同时说明可能存在内部成本抵消；不得把 primitive 诊断误报成 API 失败。

若模型不通过，按证据依次检查 overload/参数语义、lowering 序列、count/repeat、mask、barrier 和架构参数。只有硬件与编译证据充分时才修改 TileSim handler/costmodel，并补充单元测试。保留修复前预测，完整重跑后报告 before/after；避免只调常数迎合单个 case。

### 10. 固化产物与结论

至少生成并保留：

```text
output/build/*.{so,aicore,txt}
output/build/aicore.sha256
output/correctness.json
output/raw_measurements.jsonl
output/slopes.jsonl
output/predictions.jsonl
output/comparison.csv
output/summary.json
output/manifest.json
output/validation_report.md
```

`manifest.json` 记录时间、设备、频率、CANN/编译器/驱动、两个仓库的路径/commit/status、case、采样参数和二进制结构门禁。不要清除这些中间产物；它们必须留在用户给定的 `ascend_c_api_lib` 项目中以供审计。

最终回复给出实验目录、复现命令、正确性/结构/准确性结论、MAPE、最大 APE、最大绝对误差及失败 case。明确区分完整 API 结论与 primitive 诊断。

## EXP 参考验收结果

使用 `benchmark/experiments/ascend_c_api_exp/` 作为工程契约示例。该参考实验验证 `AscendC::Exp<T>(dst, src, count)`：FP16/FP32 共 8 个 case，完整 API 实测是最终比较基准，裸 VEXP 仅作诊断。迁移到新的机器或 CANN 后必须重新运行，不得直接复用历史数值作为新结论。
