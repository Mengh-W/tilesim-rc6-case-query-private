# 用 msprof 对照设备时延与模拟器指令

设备采集给出指定板卡上某次任务的时延和硬件计数器。CANN simulator 可以展示同一 kernel 的指令及流水线，用来核对 TileSim 对计算、搬运和同步的建模。两种结果分别保留采集环境、输入 shape、dtype、布局、tiling、kernel 名和运行次数。

## 准备待测用例

在对应 CANN 环境中初始化工具。准备能单独运行并验证输出的应用。若需要编译不同目标，为设备与 simulator 分别准备与各自运行库匹配的程序。以下 Bash 命令中的 `APP` 和 `SIM_APP` 是参数数组，可放可执行文件，也可填写 Python 解释器、脚本路径及其参数。将示例路径和芯片型号换成实际值。

```bash
APP=(./build/operator_case)
SIM_APP=(./build-sim/operator_case)
SOC_VERSION="填入编译时选用的模拟器SoC型号"
OUT="$(mktemp -d "$PWD/profile.XXXXXX")"
msprof --help
msprof op --help
msprof op simulator --help
```

## 设备采集和解析

1. 运行应用级采集。在输出目录中找到相应的 `op_summary*.csv`，按 Op Name、stream、任务及调用序号确定要分析的 kernel。对包含预热和计时循环的用例，先划分预热与稳态样本，再比较同一输入的多次 `Task Duration(us)`（列名空格随版本而异）。该字段描述设备任务计时，应用端到端时间还可包含框架、排队和同步。[CANN 应用级采集命令](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/devaids/Profiling/atlasprofiling_16_0011.html)

   ```bash
   msprof --output="$OUT/device" --ascendcl=on --task-time=on --ai-core=on "${APP[@]}"
   find "$OUT/device" -name 'op_summary*.csv'
   ```

2. 将实际核函数名填入 `KERNEL`，对该核进行单算子采集。选中 `PipeUtilization` 时，先从 `OpBasicInfo*.csv` 记录执行时间与 block dim，再从 pipe 统计文件读取同一核的计算和搬运分项。不同 pipe 可以重叠，利用率只描述该单元在采样窗口的活动情况。比较热态数据时保留相同的预热条件、频率与输入复用方式。[CANN 单算子和模拟器命令](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/850/devaids/optool/atlasopdev_16_0082.html)

   ```bash
   KERNEL="填入目标核函数名"
   msprof op --output="$OUT/device-op" --aic-metrics=PipeUtilization \
     --kernel-name="$KERNEL" --launch-count=1 "${APP[@]}"
   find "$OUT/device-op" \( -name 'OpBasicInfo*.csv' -o -name 'PipeUtilization*.csv' \)
   ```

## 模拟器采集和解析

配置与 `SOC_VERSION` 匹配的 CANN simulator，在运行应用的环境中执行。如 kernel 由框架生成，先用同一输入和同一版本完成编译，核对生成的 kernel 名。若无匹配任务，先检查应用是否实际执行该分支、过滤的核函数名和程序目标。

```bash
msprof op simulator --output="$OUT/sim" --soc-version="$SOC_VERSION" \
  --kernel-name="$KERNEL" --launch-count=1 "${SIM_APP[@]}"
find "$OUT/sim" \( -name 'trace.json' -o -name '*instr_exe*.csv' \)
```

`simulator/trace.json` 汇总各核，`simulator/core*.cubecore*/`、`core*.veccore*/` 下有单核时间线和指令 CSV。先选定同一核、同一调用，从时间线看先后与重叠，再用指令表查计数。汇总 trace 与它包含的各单核 trace 只取一个层级统计。[CANN 模拟器输出字段](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/devaids/optool/docs/en/user_guide/msopprof_simulator_performance_data.md)

| 文件和字段 | 如何使用 |
| --- | --- |
| Chrome Trace 的 `name`、`pid`、`tid`、`ph` | 定位指令、核和 pipe。用 `ph="X"` 的完整事件分析持续时间，元数据事件只辅助辨认轨道。 |
| `ts`、`dur` | 在同一时间基准上比较开始与结束（`ts + dur`）。核对文件时间单位。计算区间内 pipe 的活动时间时应合并重叠区间。 |
| `args.detail`、`args.process_bytes`、`args.pc_addr`（如有） | 按源、目标、字节数核对搬运，并将同一 PC 的指令与指令表对齐。字段会随指令和工具版本变化。 |
| `*_instr_exe*.csv` 的 `instr`、`addr`、`pipe`、`call_count`、`cycles`、`running_time(us)` | 查某个 PC 在所选核上的执行次数和累计模拟周期。结合完整事件找等 flag、跨 pipe 依赖与空闲区间。 |
| `*_code_exe*.csv`、`visualize_data.bin` | 前者定位耗时源码行，后者可用 MindStudio Insight 检查指令流水和热点。 |

## 与 TileSim 对照

同一次对照只选一个架构、输入和统计范围。先比逐指令次数、各存储路径字节数，再看各 pipe 的工作量和时间区间。仓库脚本接收两份 trace 和调用者提供的映射 YAML，将 CAModel 的 `(name, tid)` 与 TileSim 的操作和资源映射到共同名称。按报告里的未映射项检查缺口。[对照脚本](../../scripts/validation/compare_traces.py) · [映射配置样例](../../tests/ut/scripts/test_compare_traces.py)

```bash
python scripts/validation/compare_traces.py --camodel-trace "$CAMODEL_TRACE" \
  --tilesim-trace "$TILESIM_TRACE" --mapping-config "$MAPPING_CONFIG"
```

验证设备时延时使用设备采集的同口径样本。模拟器给出的周期、重叠与等待用于解释指令行为，运行模拟器消耗的主机时间也应与这两类数据分开记录。
