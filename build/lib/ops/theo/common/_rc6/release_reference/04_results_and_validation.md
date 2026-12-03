# 04. 拟合结果与验证范围 / Results and Validation Scope

## 1. 数据覆盖

- Total Cases：278；Train：242；Historical Holdout：36。
- Node scale：Single 178、Double 64、Four 36。
- Domain：V2_C32_COMBINE 11、V2_D16_DISPATCH 64、V2_D32_DISPATCH 25、V3_SINGLE_COMBINE_EP2 46、V3_SINGLE_COMBINE_EP4 43、V3_SINGLE_DISPATCH_EP2 46、V3_SINGLE_DISPATCH_EP4 43。
- Nested Group CV：5 个 outer folds；每个 outer fold 内做 4-fold inner selection。

## 2. Acc@30 定义

对每条预测记录：

\[
Acc@30=\frac{1}{n}\sum_i \mathbf 1\left(\frac{|\hat y_i-y_i|}{\max(y_i,10^{-12})}\le0.30\right)\times100\%.
\]

## 3. Nested Group CV 结果

| Target | Pooled N | Pooled MAE (μs) | Pooled Acc@30 | Equal-scale Macro Acc@30 |
|---|---:|---:|---:|---:|
| Mean | 242 | 37.217 | 94.21% | 92.99% |
| Persistent | 242 | 43.851 | 96.28% | 95.31% |
| Critical | 242 | 76.488 | 91.74% | 90.04% |

Pooled 汇总所有 OOF Case；Macro 对三个 scale 的指标等权平均，降低样本量较大的 Single 对整体指标的支配。两者回答的问题不同，应同时保留口径。

### Scale-specific Acc@30

| Target | Single (N=142) | Double (N=64) | Four (N=36) |
|---|---:|---:|---:|
| Mean | 99.30% | 79.69% | 100.00% |
| Persistent | 100.00% | 85.94% | 100.00% |
| Critical | 97.89% | 75.00% | 97.22% |

## 4. Final full-train selection

最终在全训练集上进行 target-wise 五折选择，三个 target 的全局架构均为 `M4_PARTIAL_POOL`：

| Target | Macro Acc@30 | Double α | Four α | Single α |
|---|---:|---:|---:|---:|
| Mean | 93.52% | 80 | 5 | 1 |
| Persistent | 95.31% | 20 | 5 | 1 |
| Critical | 91.26% | 300 | 5 | 1 |

该表是最终全训练集模型选择分数，不是外层 Nested CV 的独立泛化评估；正式泛化表现请引用上面的 Nested Group CV。

## 5. Historical Holdout

36 个 historical holdout Case 全部属于 Single scale：

| Target | N | MAE (μs) | RMSE (μs) | Acc@30 |
|---|---:|---:|---:|---:|
| Mean | 36 | 15.014944 | 37.535540 | 97.22% |
| Persistent | 36 | 16.011644 | 39.374527 | 94.44% |
| Critical | 36 | 15.981480 | 39.337123 | 94.44% |

不能将该 holdout 结果外推为 Double/Four 的 holdout 精度。

## 6. All-scale Runtime / Historical Parity

| 项目 | 结果 |
|---|---:|
| Runtime cases | 278 |
| Stage 1 prediction rows | 3,336 |
| E2E prediction rows | 834 |
| Historical Stage 1 parity rows | 432 |
| Historical E2E parity rows | 108 |
| Stage 1 max abs parity error | 1.7053e-13 μs |
| E2E max abs parity error | 1.7053e-12 μs |
| Missing-E fallback cases | 64 |
| Runtime / parity | PASS |

Parity 是独立推理与冻结参考输出的数值一致性，不是 ground-truth 预测误差。All-scale runtime PASS 是覆盖与可执行性证据，不是全体 278 Case 的 holdout accuracy。

## 7. 运行环境边界

拟合 manifest 与验证报告记录 `npu_used=false`、`network_used=false`。模型训练和推理证据不应被描述为 NPU 真机实测。
