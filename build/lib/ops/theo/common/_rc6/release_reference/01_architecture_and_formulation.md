# 01. 模型架构与数学定义 / Architecture and Formulation

## 1. 模型结构

RC6 是两阶段通算融合性能模型。输入为 Case metadata 与 RC4 physical feature ledger。

- Stage 1：四条 Pipeline（`mte2`、`mte3`、`scalar`、`vec`），每条分别输出 `mean`、`persistent`、`critical`。
- Stage 2：读取 Stage 1 的 Mean/Critical 预测、metadata 派生特征和 communication 特征，预测三个 E2E duration。
- Stage 2 的 9 个 scale-target 组合为 `single/double/four × mean/persistent/critical`。

## 2. Stage 1

对 Pipeline \(p\)、target \(t\)，运行时先构造非负设计向量 \(x_p\)，并按模型 JSON 中的 RMS 向量逐列缩放：

\[
\widehat y^{(1)}_{p,t}=\max\left(\sum_j \frac{x_{p,j}}{rms_{p,j}}\,\beta^{(1)}_{p,j,t},\ 0\right).
\]

系数由非负最小二乘（NNLS）拟合，所有 Stage 1 系数非负。Stage 1 的特征列、顺序、RMS 与系数以 `model/rc6_fitted_model.json` 为准。

| Pipeline | Feature columns | Coefficient rows（×3 targets） |
|---|---:|---:|
| MTE2 | 228 | 684 |
| MTE3 | 300 | 900 |
| Scalar | 276 | 828 |
| Vector | 180 | 540 |
| **Total** | **984** | **2,952** |

## 3. Stage 2

每个 scale-target 模型含 126 个特征和 127 个系数（含截距）。最终模型统一选择 `M4_PARTIAL_POOL`，但 alpha 和系数按 scale-target 独立。

运行时先构造非负变换特征 \(x\)，模型保存 `feature_mean=0` 和正的 `feature_sd`，然后计算：

\[
\eta=\beta_0+\sum_{j=1}^{126}\beta_j\frac{x_j-\mu_j}{sd_j},
\qquad \mu_j=0,
\]

\[
\widehat T=\max\left(\exp\left(\operatorname{clip}(\eta,-10,15)\right)-1,\ 0\right).
\]

Stage 2 使用 `scipy_nnls_augmented_ridge`，对所有系数（包含截距）施加 \(\beta_j\ge0\) 约束。因为运行时特征由非负量的 `log1p`、one-hot 和非负 partial-pooling 项构造，且 `feature_mean=0`、`feature_sd>0`，该模型版本的 Stage 2 线性预测项不会因中心化产生负向系数贡献。

## 4. 非负性的准确含义

本版本保证：

1. Stage 1 拟合系数非负；
2. Stage 2 拟合系数非负，且包括截距；
3. Stage 1 与 E2E 最终预测值非负。

这不应被扩大解释为“任意原始 metadata 字段的全局单调性”。原始字段先经过 Dispatch/Combine 逻辑、拓扑拆分、类别编码、交互项和 `log1p` 等特征构造；非负约束直接作用于模型设计矩阵中的系数。

## 5. 唯一权威参数

`model/rc6_fitted_model.json` 是运行时唯一权威参数。CSV 系数表用于审计与解释；不要用 CSV 自行重排特征并重新实现推理。特征顺序可从 `model/rc6_feature_schema.json` 检索。
