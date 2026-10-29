# FA 搬运 / Fixpipe API 接入验证

> 2026-09-07 rebase 更新：当前代码已基于 `origin/dev_wxk/tilesim_refactor@b952bf07`。上游更换了 910B1 默认 vector/bandwidth 性能配置，本文此前的误差与通过率属于 rebase 前配置，不能直接代表当前默认精度。最新回归为 546 passed / 256 failed / 1 skipped；同一代码在测试进程中使用原性能配置时，这 256 个失败项全部通过。FA 接口、搬运与同步专项 51 项通过。

本次修正 `T.copy → COPY → DEFAULT` 的分发缺口，FA 搬运全部显式调用 Ascend C API；`fallback_suite=None` 禁止静默回退。未修改 GM/Fixpipe 带宽表或新增拟合参数。

| 路径 | 当前 API | 参数口径 |
|---|---|---|
| Q/K/V、P：GM→L1 | DataCopy nd2nz | n/d 为有效行列，srcDValue 为源行距；dstNzC0Stride 按 16 行对齐 |
| BMM1/BMM2：L0C→GM | Fixpipe ROW_MAJOR | m/n 为有效行列，srcStride=align16(m)，dstStride=k_count 或 D；ndNum=1 |
| workspace GM↔UB、统计输出 | DataCopy params/count | params.blockLen 为 32 B 单位，count 为元素数 |
| attentionOut：UB→GM | DataCopyPad | blockLen=D×2 字节；BSND 的 dstStride=(N−1)×D×2 字节，BNSD 为 0；超 uint16 间距逐行调用 |
| UB 状态显式写回 | DataCopy → DataCopyUB2UB | 仍保留既有 SSA 状态物化近似 |
| L1→L0A/B | LoadData2D | 沿用已校准的非 transpose 路径 |

API 支持 `dst=` 写入原目标切片；动态尺寸/stride 在事件绑定时求值。MTE2/MTE3/Fixpipe 的资源和读写依赖保留。trace 的 `costmodel.transfer_instructions` 暴露搬运叶子参数，`data_transfer` 保留真实建模字节数。

以下沿用此前独立采集的 910B1 kernel Task Duration 中位数，只重新运行模型。接入前为 `trace_after.json`，接入后为 `trace_api.json`；原始 NPU 数据未覆盖。

| Case | NPU μs | 接入前 μs | 接入后 μs | 变化 μs | 接入后 APE | COPY 回退数：前→后 |
|---|---:|---:|---:|---:|---:|---:|
| batch | 91.362 | 96.759 | 96.670 | -0.089 | 5.81% | 11200→0 |
| d64 | 45.111 | 29.109 | 29.090 | -0.019 | 35.51% | 3072→0 |
| full | 99.662 | 112.459 | 112.435 | -0.024 | 12.82% | 11648→0 |
| long | 173.154 | 220.896 | 220.871 | -0.024 | 27.56% | 24192→0 |
| small | 44.381 | 34.931 | 34.920 | -0.011 | 21.32% | 208→0 |
| tail_q | 36.031 | 34.968 | 34.957 | -0.011 | 2.98% | 778→0 |

六组 MAPE：17.6726% → 17.6664%。GM/MTE1/Fixpipe 字节数与接入前完全一致，相关流水累计预测时间数值不变（浮点误差除外）。微小 E2E 变化来自 UB 内部 copy 的 API lowering/计时。

full 用例当前 API 事件数：`{'data_copy': 10368, 'load_data': 3200, 'fixpipe': 1152, 'data_copy_pad': 128}`，包括 1152 次真实 Fixpipe API 分发；全部无回退。

**接入完整性已修正，通用时序校准仍未完成。** DataCopy/Fixpipe 的搬运叶子仍查现有带宽表，Fixpipe setup、缓存/NoC、DMA completion 与跨流水重叠尚无独立通用校准。因此本次接入几乎不改变整算子误差，不能把 API 分发成功当作精度验证通过。既有 SoftmaxFlashV2、Cast、LoadData 硬件证据及软件版本边界见 [REVIEW.md](REVIEW.md)。

回归验证：744 tests passed，覆盖 API、架构、DSL/MIR、调度、分发及 FA；新增尾块 m/n/stride、BSND/BNSD 地址间距、目标切片 RAW 和禁止回退检查；原有 pipe 同步检查通过。

在 `/home/zsh/code/tilesim` 复现（脚本目录为相邻仓库 `ascend_c_api_lib/benchmark/experiments/ascend_c_api_a2_accuracy`）：

```bash
PYTHONPATH=third_party/wheels/vfsimulator-0.1.0-py3-none-any.whl:. /home/zsh/code/.runtime/python-3.11/bin/python3 ../ascend_c_api_lib/benchmark/experiments/ascend_c_api_a2_accuracy/fa_operator.py predict --label _api
/home/zsh/code/.runtime/python-3.11/bin/python3 ../ascend_c_api_lib/benchmark/experiments/ascend_c_api_a2_accuracy/fa_api_wiring_report.py
```

机器可读审计：[api_wiring.json](/home/zsh/code/ascend_c_api_lib/benchmark/experiments/ascend_c_api_a2_accuracy/output/fa_910b1_20260907/api_wiring.json)。保留各 trace 的 SHA256、分发计数、字节数和流水时间差。
