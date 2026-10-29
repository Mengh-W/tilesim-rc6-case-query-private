# 910B3 Bandwidth Model Parameters

本文档说明 TileSim 当前 910B3 后端的带宽参数组织方式、拟合方程形式和运行时求值逻辑。

## 配置入口

910B3 带宽配置文件：

```text
core/config/arc_config/910B3/bandwidth_910B3.yaml
```

当前模型名：

```yaml
bandwidth:
  model: percore_three_stage_v1
```

对应实现：

```text
core/arch/performance/bandwidth.py
```

拟合数据来源：

```text
/Users/wangxingkai/CLionProjects/micro-benchmark/ascend_a2a3_microbench/output/reports/ALL_DATA_REVIEW.md
/Users/wangxingkai/CLionProjects/micro-benchmark/ascend_a2a3_microbench/output/params/bandwidth_percore_params.json
```

## 配置层级

带宽参数按三层组织：

```text
path -> core_count -> three-stage parameters
```

示例：

```yaml
GM->UB:
  source_intrinsic: copy_gm_to_ubuf
  scenario: MISS
  model: percore_three_stage_v1
  per_core:
    "40":
      vmax_gbps: ...
      k_bytes: ...
      hill_n: ...
      linear_slope: ...
      stage1_q: ...
      t1_bytes: ...
      t2_knee_bytes: ...
```

其中：

| 字段 | 含义 |
|---|---|
| `GM->UB` | TileSim 物理搬运路径 |
| `source_intrinsic` | micro-benchmark 对应的底层搬运指令名 |
| `scenario` | 访存场景，通常为 `MISS`、`HIT` 或 `ONCHIP` |
| `per_core` | 不同并发核数下独立拟合的参数 |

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

## 拟合方程

对每个 `path` 和每个 `core_count`，TileSim 使用一条独立的一维三阶段曲线。

设单核搬运数据量为：

```text
x = tile_bytes = burst * burst_len
```

三阶段带宽为：

```text
if x <= t1_bytes:
    B(x) = linear_slope * x - stage1_q * x^2

elif x < t2_knee_bytes:
    B(x) = vmax_gbps * x^hill_n / (k_bytes^hill_n + x^hill_n)

else:
    B(x) = vmax_gbps
```

这里 `B(x)` 的单位是 `GB/s`，且是对应 `core_count` 下的聚合带宽。

## 参数含义

| 参数 | 单位 | 含义 |
|---|---:|---|
| `vmax_gbps` | GB/s | 大数据量饱和后的平台带宽 |
| `k_bytes` | byte | Hill 阶段半饱和数据量 |
| `hill_n` | 无量纲 | Hill 曲线陡峭程度 |
| `linear_slope` | GB/s/byte | 小数据量阶段的一阶斜率 |
| `stage1_q` | GB/s/byte² | 小数据量阶段的二次凹形项 |
| `stage1_a0` | GB/s/byte | 连续性参考斜率，仅作为参数记录 |
| `t1_bytes` | byte | startup 阶段到 Hill 阶段的切换点 |
| `t2_knee_bytes` | byte | 99% 饱和点，超过后直接取 `vmax_gbps` |
| `t0_us` | us | 拟合辅助字段，当前运行时不直接使用 |

## 运行时求值

TileSim 的 `copy` costmodel 会先构造 `BandwidthRequest`：

```text
src_mem
dst_mem
core_type
core_count
burst
burst_len
```

然后执行：

```text
path = src_mem + "->" + dst_mem
x = burst * burst_len
```

根据 `path` 和 `core_count` 找到对应参数。如果没有精确的 `core_count`，当前实现会选择最近的已配置核数：

```text
core_key = core_count                    if exact match exists
         = nearest configured core count otherwise
```

带宽预测完成后，时间计算为：

```text
aggregate_bandwidth_B_per_us = B_GBps * 1000
total_bytes = x * core_count
latency_us = total_bytes / aggregate_bandwidth_B_per_us
```

注意：`B_GBps` 是该 `core_count` 下的聚合带宽，不是单核带宽。

## 设计边界

当前 910B3 带宽模型有几个重要边界：

1. 核数维度不是连续函数。

   当前不是拟合二维函数 `B(size, cores)`，而是对每个核数独立拟合：

   ```text
   B_path(size, cores) = three_stage_path,nearest_core(size)
   ```

2. HIT/MISS 由路径表达。

   例如：

   ```text
   GM->UB = MISS
   L2->UB = HIT
   ```

   如果前端/评估阶段希望表达 L2 命中，需要把实际物理路径或等效路径传到 costmodel，而不是仅依赖同一条 `GM->UB` 曲线。

3. 当前配置保存拟合系数，不保存运行时查表 CSV。

   micro-benchmark 原始结果是拟合输入；TileSim 运行时读取的是 `bandwidth_910B3.yaml` 中的三阶段参数。

4. 拟合质量不放入运行配置。

   质量审查以 micro-benchmark 的 `ALL_DATA_REVIEW.md`、`bandwidth_coverage_report.md` 和相关 CSV/图为准，避免运行配置膨胀。

## 已知口径

本轮新 micro-benchmark 的核心结论：

| 通路 | 关键变化 |
|---|---|
| `GM->UB` / `L2->UB` | 明确区分 MISS/HIT，满核平台约 `1535 GB/s` / `4815 GB/s` |
| `GM->L1` / `L2->L1` | 满核平台约 `1541 GB/s` / `4408 GB/s` |
| `L1->L0A` | 由新 MTE1 测试校准，64KB 时约 `401 GB/s` |
| `L1->L0B` | 由新 MTE1 测试校准，64KB 时约 `215 GB/s` |
