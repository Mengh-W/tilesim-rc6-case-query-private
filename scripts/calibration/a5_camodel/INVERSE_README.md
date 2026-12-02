# 原公式精度优先标定（Ascend950PR_9599）

此流程是 finite_suite 的后续实验，使用原来的
`percore_inverse_power_saturation_v1`，没有整轮时间和 profiler 启动次数预算。
finite_suite 仅保留历史采集和原始产物解析；旧模型的拟合与发布入口已删除。

```bash
PY=/home/zsh/code/.runtime/tilesim-tests-20260907/bin/python
OUT=/home/zsh/code/benchmark/a5_camodel_bandwidth_inverse_sync_20260910
cd /home/zsh/code/tilesim
$PY scripts/calibration/a5_camodel/inverse_suite.py plan --output "$OUT"
$PY scripts/calibration/a5_camodel/inverse_suite.py run --output "$OUT"
$PY scripts/calibration/a5_camodel/inverse_suite.py fit --output "$OUT" --reference-config /archive/9599/performance_950PR_9599.yaml
cp -n "$OUT/reference/performance_950PR_9599.yaml" "$OUT/calibrated.yaml"
$PY scripts/calibration/a5_camodel/inverse_suite.py apply --output "$OUT" --apply-target "$OUT/calibrated.yaml"
```

新建运行使用已安装的 9599 拓扑。已有基线快照时，采集结束会自动拟合，也可以单独运行 `fit`。
新采集数据第一次与旧曲线比较时，用 `--reference-config` 指定保存了六条通路的旧性能 YAML。
`apply` 只写显式指定的外部档案副本。仓库内置架构配置和原始参考快照均受保护。
`run` 可断点续跑，`--max-batches` 仅供主动暂停。运行中的 ledger 不允许第二个采集器启动。
失败批次按缺失 kernel 各独立重试一次；错误样本保留原因，不作为耗时数值。
CANN 的单个 application 超时选项范围为 1–2880 分钟，此流程设为最大值 2880；
脚本不另设批次或整轮截止时间。

## 预注册矩阵

| 通路 | 训练核数 | 训练物理字节数/核 | 独立验证 |
|---|---|---|---|
| GM→L1 | 1,4,16,32 AIC | 512 B; 2,8,32,64,128,512 KiB | N=2,8,24 × D=4,16,64,256 KiB；N=1,32 × D=1,4,16,256 KiB |
| GM↔UB（两条） | 1,4,16,64 AIV | 512 B; 2,8,32,64,128,240 KiB | N=2,8,32,48 × D=4,16,64,192 KiB；N=1,64 × D=1,4,16,192 KiB |
| L1→L0A/B（两条） | 1 AIC | 512 B; 1,2,4,8,16,32,64 KiB | N=1 × D=3,12,24,48 KiB |
| L0C→UB | 1 AIC | 2,4,6,8,16,32,64 KiB | N=1 × D=10,12,24,48 KiB |

三条核内路径另做 N=8,32 × D=4,16,64 KiB 的逐核检查。
共 **205 个坐标，562 次基础 kernel，129 次基础 profiler**。
共享路径每点 3 次，核内每点 2 次，重复安排在不同 profiler 会话并固定随机种子打乱数据量顺序。
共享坐标的全范围超过 `max(5% 中位数, 0.02 µs)` 时，追加到 5 次、再到 9 次。
这是精度诊断的样本协议，不是时间预算；九次后仍波动会如实标为不稳定。
精度补测清单写入 ledger，断点续跑不会改变其成员或验证角色。

## 计量和拟合

每核一次 COPY，初始化、预装载后使用 dav_3510 的跨核硬件屏障，确保所有核的预装载
均已完成，才允许任何核发射目标 COPY。屏障没有 GM 轮询流量，其耗时不进入测量窗口。
初期未同步的探索数据单独保留在 `a5_camodel_bandwidth_inverse_20260910`，不参与正式拟合。
共享路径使用共同完成窗口，
核内路径拟合每核时长，保持运行时 N=1 的调用约定。D 是物理字节，N 是实际 AIC/AIV，
GB/s 使用十进制。跨核累加值 `summed_instruction_us` 仅用于时钟与指令统计校验，
不作为测量时间或拟合输入；持续吞吐样本不进入优化器。
本轮 AIV 使用默认连续分配，每组最多两个 AIV；分析器核验实际组数和每组活跃数量。
因此 32 AIV 是 16 个 AIC 组，64 AIV 是 32 个组；分散为每组单 AIV 的布局不在本轮校准范围。

```text
B_total = b0 * N**(1-alpha) / (1 + (d0/D)**beta)
T_us    = D * N**alpha * (1 + (d0/D)**beta) / (1000*b0)
```

离线拟合器和历史配置回放共用该公式。每个坐标取独立观测中位数并等权拟合，
采用有界 soft-L1 对数耗时残差、多初值。共享路径拟合四参数，核内固定 alpha=0。
训练与验证坐标完全隔离。报告通过 500 次训练坐标分层重采样和重复观测重采样得到的参数区间，
记录有效重采样次数及数值计算环境版本。
报告同时检查原公式要求的核数与数据量可分离性，以区分观测噪声与模型结构误差。

默认仅逐通路通过原验收标准才写入指定的档案副本：验证均值≤10%、最大≤20%、≥64 KiB≤10%，
重复稳定性及多核逐核检查合格。候选 YAML 包括未通过的最优拟合，不能视作已发布配置。
按用户要求选用 GM↔UB 误差最小版本时，使用：

```bash
$PY scripts/calibration/a5_camodel/inverse_suite.py apply --output "$OUT" --apply-target "$OUT/calibrated.yaml" --select-best-vectors
```

该显式选项比较首轮、完整重复采样的单组与分域候选，按最终验证坐标的平均归一化误差排序，
同均值时再比较最大误差。分域配置的顶层四参数适用于 N>1，嵌套 `single_core` 四参数仅用于 N=1，
两者均按历史配置中的 `percore_inverse_power_saturation_v1` 计算。
所选 GM→UB 为首轮分域参数，UB→GM 为完整采样分域参数，详情保存于 `vector_selection.json`
及 `vector_candidate_comparison.csv`。验证集用于版本选择，报告称其误差为选型复核误差。
重复波动依然记录，写入参数不表示全部严格验收通过。普通 `apply` 会保留同一数据集已显式发布的选择。

四条 L2 带宽参数保留，无历史流水样本混入。CAModel 时间基准为 1800 MHz，
当前架构的 AIC/AIV 时钟也已对齐至 1800 MHz；带宽直接使用实测微秒，不做频率比例缩放。
首次采集保存的架构快照仍是 1650 MHz，续跑保留原始元数据，新建运行记录当前架构时钟。

当前架构按平台物理上限配置为 36 AIC / 72 AIV；本轮固定矩阵仍只验证到 32 AIC / 64 AIV，
更高核数属于曲线外推。需要复现测量核数时显式指定 32 AIC / 64 AIV。

## 原始产物校验

沿用已验证的 AIC/AIV intrinsic；扩展 host 容量检查和独立地址区域，GM→L1 至 L1 容量
512 KiB，GM↔UB 至 240 KiB（小于 248 KiB UB 容量）。每次 launch 后同步。
当前架构容量已对齐为 UB=248 KiB、L0C=256 KiB，L1=512 KiB、L0A/L0B=64 KiB。
L2 按本轮实际 CAModel 配置的 `24 * 16384 * 512 B` 保持 192 MiB；
平台 INI 的 `l2_size=128 MiB` 与此不同，容量选择以保存的实际模拟器配置为准。
采集时关闭 L2 是运行设置，不表示物理 L2 容量为零。
分析器严格匹配 kernel、实际 SoC、活跃核数、动态指令数、长度寄存器、预装载依赖、
互不重叠的 GM 地址、全体核初始化结束早于最早目标指令、L2 关闭、成功标记及 1800 cycles/µs。
L0C 还逐核核验实际 MMAD、FP16→FP32 类型、完整 M/N/K 尺寸和累加器初始化标志。
GM↔UB 的 64 KiB 及以上不能改回会截断长度的包装接口。
FP32 FIXPIPE 为双 UB 分 M，总物理字节数按两 UB 合计，最小合法粒度 2 KiB。

采集时复用已解析的 attempt 缓存；最终 `fit`/`apply` 强制从所有原始 trace 与指令 CSV
重新校验。原始日志、trace、配置、源码和工具版本随输出目录保留。

历史配置若引用离线工具也不支持的模型，对照曲线读取原运行保存的 `fit_comparison.json/csv` 中的
`before_us`，并核验配置快照哈希及坐标匹配；这些历史对照文件应与原始数据一起保留。
此兼容读取不会重新注册或实现已删除的模型。
