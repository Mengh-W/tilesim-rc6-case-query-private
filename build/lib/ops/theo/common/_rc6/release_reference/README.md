# RC6 Nonnegative Stage2 — Formal Delivery 1.0.0

**Release date:** 2026-11-30
**Model family:** `RC6_HYBRID`
**Frozen model version:** `RC6_FINAL_NONNEG_STAGE2`
**Data mode:** `RAW`

## 1. 交付结论

这是 RC6 的**非负系数冻结交付版**。请将 `model/rc6_fitted_model.json` 作为推理时唯一权威参数文件；不要与旧版 `RC6_FINAL_RAW`、旧版 Stage2 系数或旧 exporter 混用。

- Stage 1：MTE2 / MTE3 / Scalar / Vector 四个 Pipeline 模型；所有拟合系数均非负。
- Stage 2：Single / Double / Four × Mean / Persistent / Critical 共 9 个模型；全部采用 `M4_PARTIAL_POOL`。
- Stage 2 使用 `scipy_nnls_augmented_ridge`，**包含截距在内的全部系数均约束为非负**。
- Stage 2 不做特征中心化：`feature_mean` 全为 0，`feature_sd` 为正数。
- 预测耗时输出非负，单位为 μs。

## 2. 数据与参数规模

| 项目 | 数量 |
|---|---:|
| Total Cases | 278 |
| Train Cases | 242 |
| Historical Holdout | 36 |
| Single / Double / Four | 178 / 64 / 36 |
| Stage 1 coefficient rows | 2,952 |
| Stage 2 coefficient rows | 1,143 |
| Total coefficient rows | 4,095 |
| Stage 1 models | 4 |
| Stage 2 models | 9 |

## 3. 最终模型选择

三个 target 的跨节点规模统一架构均为 `M4_PARTIAL_POOL`。Alpha 按 scale-target 独立选择：

| Target | Single α | Double α | Four α | Architecture |
|---|---:|---:|---:|---|
| Mean | 1 | 80 | 5 | M4_PARTIAL_POOL |
| Persistent | 1 | 20 | 5 | M4_PARTIAL_POOL |
| Critical | 1 | 300 | 5 | M4_PARTIAL_POOL |

`M0_META` / `M1_PIPE` 不在最终候选架构中。

## 4. 核心验证结果

### Nested Group CV（242 个训练 Case 的外层 OOF）

| Target | Pooled Acc@30 | Equal-scale Macro Acc@30 |
|---|---:|---:|
| Mean | 94.21% | 92.99% |
| Persistent | 96.28% | 95.31% |
| Critical | 91.74% | 90.04% |

`Acc@30` 定义为单个样本的绝对相对误差 `|prediction-actual|/actual <= 30%` 的比例。Pooled 按 Case 汇总；Macro 对 Single / Double / Four 三个规模等权平均，不能混为同一个口径。

### Historical Holdout（36 Cases，全部为 Single）

| Target | N | MAE (μs) | RMSE (μs) | Acc@30 |
|---|---:|---:|---:|---:|
| Mean | 36 | 15.015 | 37.536 | 97.22% |
| Persistent | 36 | 16.012 | 39.375 | 94.44% |
| Critical | 36 | 15.981 | 39.337 | 94.44% |

该 holdout 不包含 Double/Four，不能将上述数字表述为多机 holdout 精度。

### All-scale Runtime / Parity

- 278 Cases 全规模运行：Single 178、Double 64、Four 36。
- Stage 1 输出 3,336 行；E2E 输出 834 行。
- 历史 holdout parity：Stage 1 432 行、E2E 108 行。
- 最大绝对 parity 差：Stage 1 `1.71e-13 μs`；E2E `1.71e-12 μs`。
- 64 个 Missing-E Case 的 fallback 路径覆盖；synthetic fallback probe PASS。
- All-scale runtime、historical parity、Stage2 nonnegative gate 均 PASS。

**注意：All-scale runtime PASS 证明推理可运行，不等于 278 个 Case 都有独立 holdout accuracy。**

## 5. 直接运行推理

运行时只需要 Python 3、NumPy 和冻结模型，不需要训练数据、SciPy、NPU 或网络。

```python
import sys
sys.path.insert(0, "model")
from rc6_model import RC6Model

model = RC6Model.load("model/rc6_fitted_model.json")
result = model.predict_case(metadata, physical_feature_rows)

print(result["stage1"]["mean"])
print(result["e2e"]["mean"])
```

输入字段与物理账本要求见 `docs/03_inference_contract.md`。特征名和特征顺序见 `model/rc6_feature_schema.json`。

## 6. 运行交付自检

```bash
python tests/verify_release.py
```

该测试检查文件哈希、模型结构、Stage 1/Stage 2 系数符号，并执行 6 组**合成接口 smoke cases**。合成 smoke 仅证明运行接口和非负输出，不是实测精度证据。

## 7. 目录说明

- `model/`：冻结模型 JSON、runtime、完整系数表、非负审计、特征顺序 schema。
- `fitting/`：拟合、非负导出、全规模验证源码。
- `results/final_fit/`：Nested CV、模型选择、历史 holdout 结果及拟合 manifest。
- `validation/`：278 Case 全规模推理结果与报告。
- `logs/`：拟合/导出日志与全规模验证日志。
- `provenance/`：源数据路径、SHA256 与原始 manifest。
- `tests/`：离线交付自检。

## 8. 重拟合边界

原始输入数据未包含在此交付包中。重拟合需要重新提供 `fit_manifest.json` 所记录的输入文件，并逐一核验 SHA256；最终 Stage2 非负导出要求 SciPy。具体脚本参数和环境变量见 `docs/05_reproducibility_and_scope.md`。本交付包本身可以独立加载模型并进行推理。
