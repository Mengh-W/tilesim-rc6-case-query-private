# 05. 复现边界、脚本入口与交付清单 / Reproducibility and Scope

## 1. 本包可以直接做什么

- 加载冻结 JSON 并调用 `RC6Model.predict_case()`；
- 审计所有 Stage 1 / Stage 2 系数符号；
- 查看完整拟合系数、CV 选择、OOF 预测、历史 holdout 预测和 all-scale runtime 结果；
- 根据 `rc6_feature_schema.json` 对接下游 DSL 或服务层。

## 2. 本包没有包含什么

原始拟合输入 CSV 未打包。拟合输入路径与 SHA256 见 `provenance/source_inputs_and_hashes.md` 和 `provenance/fit_manifest.json`。因此，本包是可独立推理的正式模型交付，不是完全自包含的从原始数据一键重训数据包。

## 3. 依赖

- Runtime：Python 3 + NumPy。
- Fit / final nonnegative export：Python 3 + NumPy + SciPy（最终 Stage2 NNLS 导出明确要求 SciPy）。
- Validation：Python 3 + NumPy，且需提供 RC4/RC5 对应输入数据目录。

依赖不包含在压缩包中；离线环境请复用已有安装，不要在无网络环境尝试在线安装。

## 4. 拟合脚本入口

`fitting/fit_rc6_hybrid.py` 的位置参数依次为：

```text
ROOT RC4 RC5 V3 V2DIR OUT
```

示意：

```bash
python fitting/fit_rc6_hybrid.py \
  /path/to/MC2_modeling \
  /path/to/RC4_FourPipeComm \
  /path/to/RC5_SCALE_NESTED_CV_FIXED \
  /path/to/V3_89PASS_exploratory/predictions_rank_repeat.csv \
  /path/to/V2_CSV_SixTarget \
  /path/to/RC6_FIT_OUTPUT
```

## 5. 非负最终导出脚本入口

`fitting/export_rc6_final_model_targetwise_nonnegative.py` 通过环境变量读取路径：

```text
RC6_SOURCE, RC6_ROOT, RC6_RC4, RC6_RC5, RC6_V3, RC6_V2DIR, RC6_OUT
```

它会先校验输入 SHA256，再做 target-wise nested Group CV、Stage 1 NNLS full-train refit、Stage 2 nonnegative augmented Ridge、导出 JSON/CSV/manifest。Stage2 要求 SciPy NNLS 可用。

## 6. All-scale validation 脚本入口

`fitting/validate_rc6_nonnegative_all_scale.py` 读取：

```text
RC6_ROOT, RC6_OUT, RC6_RC4, RC6_RC5, RC6_MODEL_FILE, RC6_VALIDATION_OUT
```

它依赖 RC4 metadata/physical ledger 与 RC5 `meta_E` 恢复来源；具体字段和结果均记录在 `validation/` 与 `logs/`。

## 7. 服务器路径快照

拟合 manifest 记录的主要服务器根路径为 `/mnt/share/w00970503/MC2_modeling`，具体输入路径与哈希以 `provenance/source_inputs_and_hashes.md` 为准。这些是历史路径快照，不保证在其他服务器可直接访问。

## 8. 交付目录中的证据

- `results/final_fit/nested_cv_metrics.csv`：外层 OOF 指标；
- `results/final_fit/nested_cv_predictions.csv`：外层 OOF 明细；
- `results/final_fit/final_target_model_selection.csv`：最终 target-wise 架构与 alpha；
- `results/final_fit/historical_test_metrics.csv`：36 个 Single holdout 指标；
- `model/stage1_coefficients.csv` / `model/stage2_coefficients.csv`：全量系数；
- `model/stage2_nonnegative_sign_audit.csv`：Stage2 九模型符号审计；
- `validation/all_scale_runtime_report.json`：278 Case runtime 与 parity 汇总；
- `logs/`：拟合和验证原始日志。
