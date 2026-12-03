# 02. 非负系数约束与审计 / Nonnegative Coefficient Audit

## 1. 审计结果

| Component | Models / groups | Coefficient rows | Negative coefficient count | Result |
|---|---:|---:|---:|---|
| Stage 1 MTE2 | 1 × 3 targets | 684 | 0 | PASS |
| Stage 1 MTE3 | 1 × 3 targets | 900 | 0 | PASS |
| Stage 1 Scalar | 1 × 3 targets | 828 | 0 | PASS |
| Stage 1 Vector | 1 × 3 targets | 540 | 0 | PASS |
| Stage 2 | 3 scales × 3 targets | 1,143 | 0 | PASS |
| **Total** | **4 Stage 1 + 9 Stage 2 models** | **4,095** | **0** | **PASS** |

Stage 1 的 CSV 中 `coef_normalized` 和 `coef_effective` 均无负值；冻结 JSON 中四组 `coefficients_normalized` 数组也均无负值。Stage 2 的 `stage2_nonnegative_sign_audit.csv` 对九个模型逐一审计，`negative_standardized_count=0`、`negative_effective_count=0`，每个模型均 PASS。

## 2. Stage 2 约束口径

- Solver：`scipy_nnls_augmented_ridge`
- Constraint：`all_coefficients_including_intercept_nonnegative`
- Feature centering：`NONE`
- `feature_mean`：全部为 0
- `feature_sd`：全部为正；最小值为 0.1
- 每个 Stage 2 模型：126 个特征系数 + 1 个截距 = 127 个系数

## 3. 不要混淆的三个概念

- **系数符号**：本版本 Stage 1 和 Stage 2 全部非负。
- **特征变换**：运行时特征通过 workload 公式、非负 ledger、类别编码和 `log1p` 等方式构造；这与系数符号是不同层次。
- **预测值**：Stage 1 与 E2E 预测均显式保证非负。

非负系数约束并不自动意味着模型对任意原始 metadata 字段都全局单调；单个原始字段可能同时影响多个派生量或类别分支。

## 4. 可重复审计

执行：

```bash
python tests/verify_release.py
```

审计 CSV：`model/stage2_nonnegative_sign_audit.csv`。完整参数：`model/rc6_fitted_model.json`。全量可读系数：`model/stage1_coefficients.csv` 与 `model/stage2_coefficients.csv`。
