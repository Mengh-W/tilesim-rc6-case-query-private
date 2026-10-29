# Ascend C API 硬件精度基线

这里保存的是硬件实测值，不是 TileSim 预测快照。测试会读取每个 case 的
TileOp 构造规格，通过正式的 `ASCEND_C_API` 入口调用当前模型，再与
`measured_cycles` 比较。单点门禁只使用相对误差 `APE ≤ 5%`，不设置绝对
cycle 误差门限；cohort 整体门禁为 `MAPE ≤ 3%`。

搬运 API 使用 plain COPY 有效带宽计时。UB→UB 与 LoadData 的搬运规格用于
API/COPY 一致性测试，检查 cycles、latency、流水归属和实际搬运量，覆盖
`barrier=False/True`。净搬运完成耗时记录不参与硬件精度门禁。

每个 JSON 文件表示一个独立、同口径的测量 cohort，因此后续增加 API、数据
类型或硬件配置时只需新增基线文件，通用 pytest 不需要增加 API 分支。若规格
里出现枚举属性，使用 `{"$enum": "DType.FP16"}` 形式表达。

当新实验发现旧测量合约存在系统性边界污染时，在旧 cohort 的
`superseded_case_ids` 中保留原 case，并用新 case id 建立独立的新 cohort。
门禁不再使用 superseded case，但历史测量与来源仍完整保留。

`a2_910b1_cann9_rsqrt_completion_v1.json` 保存 2026-09-09 的 44 个独立
Rsqrt API 实测点（FP16/FP32 各 22 点），覆盖完整 repeat、对齐及未对齐尾块。
数据直接取自实验 `rsqrt_20260909/observations.json` 中 `VRSQRT_API` 的
`without_barrier_cycles`，未按误差筛选，也未参与原始 VRSQRT 指令参数拟合。
这里的 without_barrier 指 API 内部没有显式 PIPE_V；最终计时仍观察 API
完成，所以模型规格使用 `barrier: true`，包含 mask protocol 和 completion
boundary。文件保存原始数据、观测、正确性检查和编译清单的路径及 SHA256；
UT 只读本目录 JSON，无需 NPU 或外部实验目录。

从精度实验报告导入新 cohort：

```bash
python \
  scripts/calibration/ascend_c_api/import_hardware_baseline.py \
  --cases /path/to/output/cases.json \
  --report /path/to/output/validation_report.json \
  --output tests/ut/core/backend/tile_op_costmodel/ascend_c_api_accuracy_baselines/new_baseline.json \
  --baseline-id new_baseline_v1 \
  --family basic_vector \
  --status PASS \
  --status FAIL_ACCURACY \
  --max-ape-pct 5 \
  --ape-gate-pct 5 \
  --mape-gate-pct 3 \
  --expected-count 10
```

导入器会校验 case 唯一性、结构/正确性门禁、统计口径和条数，并在文件中记录
两个源文件的 SHA256。新增基线后运行：

```bash
python -m pytest -q \
  tests/ut/core/backend/tile_op_costmodel/test_ascend_c_api_hardware_baseline.py
```
