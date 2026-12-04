# 910B3 访存耗时模型

910B1 和 910B3 按物理通路、参与核数各保存一条耗时曲线。两者共用 950 也在使用的 `percore_latency_shared_ceiling_v1` 公式，各自保留原先标定的通路、核数和大包平台带宽。910B4 引用 910B3 配置。

## 配置和来源

910B3 最初的三段带宽系数来自 `ascend_a2a3_microbench` 的裸 CCE 微基准，原始测量和拟合报告保存在外部工程：

```text
/Users/wangxingkai/CLionProjects/micro-benchmark/ascend_a2a3_microbench/output/reports/ALL_DATA_REVIEW.md
/Users/wangxingkai/CLionProjects/micro-benchmark/ascend_a2a3_microbench/output/params/bandwidth_percore_params.json
```

本次迁移以旧模型预测的完成时间为拟合目标。下例为 910B3 上 40 核并发的 GM 读 UB。表内的速率都是每核 GB/s（数值等于 B/ns），延迟为 ns。[910B3 配置](../../core/config/arc_config/910B3/bandwidth_910B3.yaml) · [运行时实现](../../core/arch/performance/bandwidth.py)

```yaml
bandwidth:
  model: percore_latency_shared_ceiling_v1
  paths:
    GM->UB:
      source_intrinsic: copy_gm_to_ubuf
      scenario: MISS
      core_count_policy: nearest_aggregate
      per_core:
        '40':
          local_peak_GBs: 614.0
          latency_floor_ns: 14.6089978517
          shared_peak_GBs: 38.375
```

## 当前覆盖路径

当前 910B3 配置覆盖 18 条带宽路径：

| TileSim path | source intrinsic | scenario |
|---|---|---|
| `L1->GM` | `copy_cbuf_to_gm` | `MISS` |
| `L1->L2` | `copy_cbuf_to_gm` | `HIT` |
| `GM->L1` | `copy_gm_to_cbuf` | `MISS` |
| `L2->L1` | `copy_gm_to_cbuf` | `HIT` |
| `GM->UB` | `copy_gm_to_ubuf` | `MISS` |
| `L2->UB` | `copy_gm_to_ubuf` | `HIT` |
| `L0C->L1` | `copy_matrix_cc_to_cbuf` | `ONCHIP` |
| `L0C->GM` | `copy_matrix_cc_to_gm` | `MISS` |
| `L0C->L2` | `copy_matrix_cc_to_gm` | `HIT` |
| `UB->GM` | `copy_ubuf_to_gm` | `MISS` |
| `UB->L2` | `copy_ubuf_to_gm` | `HIT` |
| `UB->UB` | `copy_ubuf_to_ubuf` | `ONCHIP` |
| `L1->L0A` | `load_cbuf_to_ca` | `ONCHIP` |
| `L1->L0B` | `load_cbuf_to_cb` | `ONCHIP` |
| `GM->L0A` | `load_gm_to_ca` | `MISS` |
| `L2->L0A` | `load_gm_to_ca` | `HIT` |
| `GM->L0B` | `load_gm_to_cb` | `MISS` |
| `L2->L0B` | `load_gm_to_cb` | `HIT` |

## 一次搬运怎么算

设每个核搬运 `D = burst × burst_len` 字节。对于选中的标定行 M，先算这组核同时完成所需的时间，再按实际参与核数 N 计算请求耗时：

```text
T_local_ns = t0 + A × (1 − exp(−D/s)) + D / P
T_row_ns   = max(T_local_ns, D / G)
B_GB/s     = M × D / T_row_ns
T_us       = N × D / (1000 × B_GB/s)
```

| 符号 | 对应配置 | 单位 | 含义 |
|---|---|---|---|
| t0 | `latency_floor_ns` | ns | 每次搬运的固定时间 |
| P | `local_peak_GBs` | GB/s/核 | 每多搬 1 字节，局部传输增加 1/P ns |
| A, s | `latency_rise_ns`, `latency_scale_bytes` | ns, B | 可选。随数据量增长的附加延迟，D=s 时达到 A 的约 63%，大包趋近 A。无这组参数时该项为 0 |
| G | `shared_peak_GBs` | GB/s/核 | 可选。此表在单核模式下求每行的速率，M 核合计上限为 M×G。未配置时采用 T_local_ns |

`nearest_aggregate` 选与 N 最接近的标定行 M，包括 N 超出表的范围时。如果 N=M，请求耗时就是 T_row_ns。如果 N≠M，保留标定行的聚合带宽，请求搬运的总字节数仍是 N×D，因此耗时为 (N/M)×T_row_ns。

例如上述 40 核每核读 256 B，固定开销加传输为 `14.609 + 256/614 = 15.026 ns`，带宽上限要求至少 `256/38.375 = 6.671 ns`，所以 40 核总共搬 10,240 B，需要 **15.026 ns**。每核读 4096 B 时带宽上限起作用，需要 `4096/38.375 = 106.736 ns`，聚合带宽为 1535 GB/s。

`predict_many(request, include_service=True)` 同时返回整笔请求的耗时 `latency` 和数据占用通路的时间 `service_us`，单位均为 µs。对于这些 910 曲线，当每个 burst 的字节数能对半拆分时，它用 `2 × (T(D) − T(D/2))` 估计数据传输所占的时间，上限为 T(D)。差值为零或负时取整笔耗时。因此两套拟合的单次耗时接近时，推算出的通路占用也可能相差较大。

## 与旧曲线的差异

旧模型按大小切换二次式、Hill 曲线和常数带宽段。部分通路在段边界出现数据量增加、预测耗时反而下降的现象。新曲线单调递增，保留了原先记录的大包渐近峰值。下表在旧微基准生成器的请求大小网格上比较同一路径、核数和数据量，百分比按 `|T_new/T_old − 1|` 计算。这里的基准是旧模型预测。

| 配置 | 标定行数 | 大小与核数等组合 | 平均偏差 | P95 | 最大偏差及输入 |
|---|---:|---:|---:|---:|---|
| 910B1 | 436 | 106,361 | 3.29% | 10.07% | 54.79%，GM→UB，48 核，每核 256 B，10.85→16.80 ns |
| 910B3 | 364 | 88,753 | 3.26% | 9.78% | 44.56%，GM→UB，40 核，每核 256 B，10.39→15.03 ns |

FIX 通路的请求大小会向上对齐到可搬运的矩阵形状。例如申请 17,408 B，实际搬运 25,600 B。按实际字节数去重后，两款硬件合计 178,194 个坐标，平均偏差 3.25%，P95 为 9.97%。

每三个请求网格点按大小留出一个，不参与参数拟合，910B1 和 910B3 在留出集的平均偏差分别为 3.30% 和 3.26%。此前单独标定的 910B3 满核 GM→UB / L2→UB 平台分别约 1535 / 4815 GB/s，GM→L1 / L2→L1 约 1541 / 4408 GB/s。MTE1 单核每核搬 64 KiB 时，新模型给出的 L1→L0A 和 L1→L0B 为 400.78 和 215.64 GB/s。

原 `percore_three_stage_v1` 注册入口已删除。使用该模型的自定义通路也需迁移参数，只替换模型名不能转换旧系数。在旧版本工作区保留三段模型的两个 YAML，运行下面命令可生成新参数以及含留出集和 1–255 B 外推差异的 `fit_summary.json`。每份输出 YAML 的文件头记录了输入文件的 SHA-256。[拟合脚本](../../scripts/calibration/refit_910_bandwidth.py)

```sh
python scripts/calibration/refit_910_bandwidth.py --baseline-dir ../tilesim-old/core/config/arc_config --output-dir ./refit-output
```
