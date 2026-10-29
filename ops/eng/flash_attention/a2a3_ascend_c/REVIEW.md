# FA / Ascend C API 校准报告 — 910B1，2026-09-07

> 2026-09-07 rebase 更新：当前代码已基于 `origin/dev_wxk/tilesim_refactor@b952bf07`。上游更换了 910B1 默认 vector/bandwidth 性能配置，本文此前的误差与通过率属于 rebase 前配置，不能直接代表当前默认精度。最新回归为 546 passed / 256 failed / 1 skipped；同一代码在测试进程中使用原性能配置时，这 256 个失败项全部通过。FA 接口、搬运与同步专项 51 项通过。

完成依赖 API 的源码修正、本机 NPU 校准、FlashAttentionAscendC 接入和回归验证。**API 层已建立独立硬件基线；整算子 E2E 尚未达到统一高精度。** 本报告保留改善和退化的用例，不使用 FA 总时间拟合补偿系数。

## 软件与硬件边界

硬件为本机 NPU 2 / Ascend 910B1 / dav-c220 / 24 AIC + 48 AIV，周期换算用 1850 MHz；未调整设备频率。API 使用真实 CANN 9.0.0，整算子使用系统算子包，目录名为 `cann-9.2.0-beta.1`、元数据实际为 **9.1.0**。9.0.0 开发包不含可执行 FA 包，两者不能混称同版本验证。

算子来源为 `/home/zsh/code/cann/ops-transformer` 的 arch22 `s1s2_bn2gs1`。已核对 small/full 的 tiling key `18322580528`、L1 reuse 位、核数、Cube 计数和主要数据量，但未证明安装二进制与源码 commit 精确一致。BF16 完成 Cast 硬件校验和模型运行，未跑完整 BF16 ACLNN FA。A3 没有真机校准。

`environment.json` 的旧冻结仓库 SHA gate 是 FAIL，原因仅为本轮两个仓库 commit 与旧实验冻结值不同；没有修改该历史结果。实际版本、硬件检查和本轮源码哈希由 `run_manifest.json`、各 build manifest、profiler dump 记录。

## API 测量、校准与独立验证

每种目标 kernel 有同形状控制组，预热后随机化执行顺序，采样多个循环次数；对每个重复次数分组做 MAD 过滤，再对组中位数做 OLS。报告 `目标斜率−控制斜率`，固定 launch 截距不计入 API。最终验证数据每组每个重复次数 40 个样本；Cast、LoadData 验证重复次数为 10000/20000/40000，Softmax 为 5000/10000/20000。

| 依赖 | 独立验证点 | MAPE | 最大 APE |
|---|---:|---:|---:|
| SoftmaxFlashV2 first/update | 20 | 5.64% | 11.75% |
| LoadData2D L1→L0A/B | 12 | 1.52% | 3.58% |
| Cast NONE/RINT（旁证） | 16 | 1.10% | 5.77% |
| Cast ROUND（FA 实际模式） | 16 | 1.10% | 5.83% |

最终基线包含 64 个点、15360 条目标/控制原始测量，其中按公开规则标记离群 2254 条（14.7%），原始样本全部保留；最小组中位数拟合 R²=0.995815。这是串行 API completion 范围的验证，不能解释为 issue throughput。回归门限明确为 max APE<15%、MAPE<10%，**不是原有 5% gate 的 PASS 声明**。

- FlashV2：10 组 M/K，各 first/update；basic 为 (8,64/128/256/512/1024)、(16,512)，generic 为 (4,128)、(4,1024)、(1,64)、(8,80)。源序列修正 max 合并顺序、历史 sum 与当前 sum、mask/reduce/barrier、默认 [M,8] statistics，去掉错误的内部归一化假设。每个目标做随机输入多轮数值检查，包括统计量和 rescale。
- LoadData：L0A/L0B 各 512/2048/8192/16384/32768/65536 B。27 cycle startup 仅在 910B1 非 transpose LoadData2D 启用；服务项沿用独立 L0A/L0B 带宽。长循环验证避开小循环控制组截距噪声。常量矩阵结果是 smoke check，不能视为强随机内存布局验证。
- Cast：FP32→FP16/BF16，各 64/128/256/512/1024/2048/4096/8192 元素。FA 源码 `CAST_ROUND` 对应 F322F16A/F322BF16A，单独测量和配置；NONE/RINT 数据作为独立旁证保存。CPU 位级参考区分 ties-away 和 ties-even。只用 64/128/512/4096/8192 拟合 exp_fill 曲线，其余三档为未参与拟合的形状；另有完整独立复测。11 cycle PIPE_V drain 单独计入比较。拟合程序为 `fa_fit_cast.py`，参数和原始输入见各 `fit.json`。
- GM↔UB、GM→L1、MMAD、Fixpipe、LoadData+MMAD+Fixpipe 链也完成探索测量，保留于 `components/raw.jsonl`。warm cache、事件往返、串行 completion 与真实多核 issue 的差别未能分离；这些结果**未用于更新通用 Cube/GM/Fixpipe 系数**。GM→L1 的数值检查仅覆盖初始化 smoke，不能证明每次测量的拷贝内容。

## 搬运 API 接入状态（后续修正）

本报告的 `trace_after.json` / after 数据是搬运 API 接入前的历史快照：GM→L1、GM↔UB、L0C→GM 使用通用 COPY 回退；full 的 1152 次 Fixpipe 资源事件当时未调用 Fixpipe API。

当前实现已改成显式 DataCopy/DataCopyPad/Fixpipe，FA 禁止默认回退。六组新预测 `trace_api.json` 的搬运回退均为零，MAPE 17.6726%→17.6664%；GM/Fixpipe 仍用原带宽模型，所以端到端误差基本不变。接入修正与独立时序校准分开记录，最新结果和复现命令见 [API_WIRING.md](/home/zsh/code/tilesim/ops/eng/flash_attention/a2a3_ascend_c/API_WIRING.md)。以下前期校准数据和 PMU 对比保留原样。

## FlashAttentionAscendC 集成

接入完整 FlashV2 多输出及 CAST_ROUND；统计量按 [M,8] 存储/写回；BMM1 L0C 按 baseN 排空复用；LoadData 用真实 512 B repeat 并补齐前端读写效果；K/V 在配对 AIV 请求之间复用 L1；核映射遵循 host doubled split；条件 token 规划只采用实际分支。取消原先未匹配任何 DSL role 的 L2 override。

FP16、BSND、dense、无可选项、scale=1/sqrt(D)。每次执行保留输入/输出，CPU FP32 attention 参考检查每个 batch/head 分散的 17 行，六组用例和独立复测均通过，最大绝对误差 8.40e-6。

下表使用第二次独立采集的 **msprof kernel Task Duration**，各 40 次、剔除 5 次预热；不是包含 host/launch 的 ACL event 时间。before 是本轮工作开始时保留的模型快照，用相同最终实测作比较。

| 用例 | B/N/S1/S2/D | 实测 median μs | 实测 p10–p90 μs | before μs | after μs | after APE |
|---|---|---:|---:|---:|---:|---:|
| batch | 2/4/512/4096/64 | 91.362 | 90.176–93.548 | 105.627 | 96.759 | 5.91% |
| d64 | 1/4/512/2048/64 | 45.111 | 44.407–46.745 | 31.013 | 29.109 | 35.47% |
| full | 1/8/1024/2048/128 | 99.662 | 98.138–100.610 | 120.569 | 112.459 | 12.84% |
| long | 1/8/1024/4096/128 | 173.154 | 171.358–176.920 | 227.168 | 220.896 | 27.57% |
| small | 1/1/128/2048/128 | 44.381 | 34.259–56.735 | 38.304 | 34.931 | 21.29% |
| tail_q | 1/2/232/2048/128 | 36.031 | 35.479–37.353 | 38.370 | 34.968 | 2.95% |

六组 MAPE：19.87% → 17.67%。并非所有用例改善。small 的两次采集 median 有明显漂移，原始数据都保留，不能选择最有利的单次作为精度结论。

PMU 是发射核的平均值；full/long 启动 24 AIC/48 AIV，真实 payload 为 16/32，故按 launch 核数比较。以下单位 μs，单元格为预测/实测：

| 用例 | VEC | CUBE | FIXPIPE |
|---|---:|---:|---:|
| batch | 49.60/48.15 | 17.71/20.46 | 59.29/51.89 |
| d64 | 12.17/11.92 | 4.43/5.32 | 14.82/18.56 |
| full | 33.27/32.59 | 23.62/25.11 | 41.85/38.93 |
| long | 67.81/66.09 | 47.23/50.24 | 83.71/77.73 |
| small | 12.48/12.27 | 8.86/10.48 | 15.69/23.65 |
| tail_q | 11.31/11.12 | 8.30/10.13 | 14.22/15.29 |

`msprof op Default` 的 small/full 锚点进一步确认：Cube 指令数每活跃 AIC 为 64/128；GM→L1 有效载荷为 1600/4352 KiB，硬件读数为 1616/4368 KiB，差额 16 KiB 为额外初始化/控制流量，精确用途未进一步定位；L0C→GM 为 1152/4608 KiB，与模型一致。small AIC 的 L2 读命中约 34.74%，full 约 95.76%，所以不能假设所有 workspace 读写均 L2 命中。`msprof op` replay 各轮时间未混入上表。

## L0–L6 结论与剩余问题

| 层 | 结论 |
|---|---|
| L0 case/软件 | shape/dtype/参数与 NPU 匹配；API9.0 与整算子9.1 分开记录，安装包精确源码版本仍有限制 |
| L1 tiling | 两个硬件锚点证实 ND/BSND/FP16、L1 reuse、核启动；完整 Matmul 内部 tiling 未解码 |
| L2 tasks/同步 | 1 AIC + 2 AIV，配对/head 尾块、条件 token、LoadData RAW 及 workspace 依赖已有回归测试 |
| L3 instructions | FlashV2/Cast 源展开及 Cube 锚点计数核对；全算子标量/事件序列未闭合 |
| L4 bytes | K/V 复用与主要 workspace 字节对齐；16 KiB 额外读、物理 stride/补齐和 L1 小块生命周期未完全展开 |
| L5 pipelines | VEC 总量接近 PMU；Cube/MTE1/Fixpipe completion、缓存、跨流水重叠仍有差距 |
| L6 kernel | 完成 6 组和独立复测；未通过统一 15% E2E 目标，不作全范围高精度承诺 |

优先继续处理 Matmul 内部 baseK/双缓冲与控制队列、跨核缓存与 Fixpipe 多核 completion。当前完整 KV tile token 可能过度串行，而未计时的标量/事件可能造成低估；两种方向同时存在，不能加统一修正项。模型中的 L1 cache 是逻辑引用，尚不能用来证明真实物理缓冲容量上界。具体分支契约见 TileSim 的 `MODELING.md`。

## 复现

在 `/home/zsh/code/ascend_c_api_lib` 下使用 `/home/zsh/code/.runtime/python-3.11/bin/python3`。脚本目录为 `benchmark/experiments/ascend_c_api_a2_accuracy`：

```bash
FA_PYTHON=/home/zsh/code/.runtime/python-3.11/bin/python3
FA_EXPERIMENT=benchmark/experiments/ascend_c_api_a2_accuracy
$FA_PYTHON $FA_EXPERIMENT/fa_calibration.py build
$FA_PYTHON $FA_EXPERIMENT/fa_calibration.py measure --samples 40 --label _replay
$FA_PYTHON $FA_EXPERIMENT/fa_components.py build
$FA_PYTHON $FA_EXPERIMENT/fa_components.py measure --only l12l0a l12l0b --samples 40 --repetitions 10000 20000 40000 --label _replay
$FA_PYTHON $FA_EXPERIMENT/fa_cast.py build --round
$FA_PYTHON $FA_EXPERIMENT/fa_cast.py measure --round --samples 40 --label _replay
$FA_PYTHON $FA_EXPERIMENT/fa_fit_cast.py --kind cast_round
$FA_PYTHON $FA_EXPERIMENT/fa_operator.py build
$FA_PYTHON $FA_EXPERIMENT/fa_operator.py run --profile --samples 40 --run-label _replay
$FA_PYTHON $FA_EXPERIMENT/fa_operator.py predict --label _after
$FA_PYTHON $FA_EXPERIMENT/fa_analyze.py
$FA_PYTHON $FA_EXPERIMENT/fa_report.py
```

`_replay` 保存新结果，避免替换本次基线；analyze/report 默认读取本次原始/复测基线，要纳入新批次须显式选择其文件。NPU 执行需要设备访问权限；无需安装 PyTorch、修改 CANN 默认 symlink 或重装软件。

数据入口：`report.json`、`run_manifest.json`、`softmax|cast|cast_round|components/raw*.jsonl`、各目录 `correctness*.json` / `build/manifest.json`；整算子 `operator/<case>_validation/msprof/.../op_summary.csv`，模型 `operator/<case>/tilesim_after.json` / `trace_after.json`；详细计数 `operator/small_op|full_op/msopprof/OPPROF*/`。

## 回归测试

619 passed in 16.45s。完整日志见 `pytest.log`。

```bash
cd /home/zsh/code/tilesim
PYTHONPATH=third_party/wheels/vfsimulator-0.1.0-py3-none-any.whl:. /home/zsh/code/.runtime/python-3.11/bin/python3 -m pytest -q tests/ut/core/backend/tile_op_costmodel tests/ut/core/arch tests/ut/core/frontend/dsl tests/ut/core/backend/evaluation tests/ut/core/backend/planning tests/ut/ops/engineering_model/test_flash_attention_ascend_c_calibration.py tests/ut/ops/engineering_model/test_flash_attention_ascend_c_pipe_sync.py --tb=short
```

本报告原始目录：[/home/zsh/code/ascend_c_api_lib/benchmark/experiments/ascend_c_api_a2_accuracy/output/fa_910b1_20260907](/home/zsh/code/ascend_c_api_lib/benchmark/experiments/ascend_c_api_a2_accuracy/output/fa_910b1_20260907)。
