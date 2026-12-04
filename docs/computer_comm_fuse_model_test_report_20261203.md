> 本文为先前版本历史记录；当前整改版的基线、接口限制和实际测试结果见 [合入整改报告](computer_comm_fuse_model_review_hardening.md)。

# TileSim Computer-Comm-Fuse-Model Fusion Case Query 1.0.0 测试与验证报告

- **报告日期：** 2026-12-03
- **交付标识：** Computer-Comm-Fuse-Model（模型文件 release metadata 仍为 1.0.0）
- **测试对象：** 基于上传的 TileSim 源码快照构建的 Computer-Comm-Fuse-Model Case Query 集成代码
- **测试性质：** 软件功能、特征公式回放、冻结模型调用和 Case Adapter 一致性验证
- **结论：** 在线 Case 查询专项验证、训练范围诊断和 TileSim THEO 目录回归通过。全仓 CI 尚未在本地环境完整通过，不将其标记为 PASS。

## 1. 测试目标与范围

验证用户给出一个**不要求存在于历史 278 Case 集合中的新 Fusion Case** 时，TileSim 能否从公共 `op_latency_predict()` 入口完成 Case 合同校验、自动生成 Computer-Comm-Fuse-Model 模型输入、调用冻结 Computer-Comm-Fuse-Model 1.0.0，并返回 Stage 1 与 Stage 2 预测。

本次覆盖：

1. 四个 V2/V3 Dispatch/Combine THEO 算子入口；
2. 七个冻结训练域的 Case 合同与拒绝逻辑；
3. 40 项物理特征 + 8 项通信特征自动生成；
4. 冻结 Computer-Comm-Fuse-Model Runtime / Schema / Coefficients 加载与预测；
5. Mean、Persistent、Critical 三种预测目标；
6. 278 Case 的源公式 AST 回放和 Case Adapter parity。

本次不覆盖：NPU 真机测量、编译器/ELF 生成验证、任意 OOD Case 精度保证、Native DSL/MIR/VF 与 Computer-Comm-Fuse-Model 特征逐项等价认证。

## 2. 测试基线与环境

### 2.1 TileSim 基线

| 项目 | 值 |
|---|---|
| 输入源码 | 用户上传的 TileSim 仓库快照 |
| 输入源码 SHA256 | `6b72ad37d759afe6f99c74978b005be3b3db559e69f1fbee55044bf0925ee2de` |
| 预期 Git 基线 | `ee5f068e5652bcd25a54cefc375f9ddebc258321`（来自用户此前推送日志；ZIP 不含 .git，无法从 ZIP 独立认证） |
| Computer-Comm-Fuse-Model 标识 | `computer_comm_fuse_model_nonnegative_stage2` |
| 目标架构 | `950DT_9582` |

源码 ZIP 不包含 `.git` 目录。补丁按该 ZIP 解压后的文件树生成，并在交付前对该文件树进行 patch apply 检查；提交前仍需在实际 PR 分支上核对 `upstream/master` 与最终 Compare Diff。

### 2.2 执行环境

| 组件 | 版本/状态 |
|---|---|
| Python | 3.13.5 |
| pytest | 9.0.2 |
| NumPy | 2.3.5 |
| SciPy | 1.17.0 |
| pandas | 2.2.3 |
| PyYAML | 6.0.3 |
| VFSim | 0.5.0，本地仓库 wheel 安装到临时目录用于全仓测试尝试 |
| pygad | 未安装；导致一个与 Computer-Comm-Fuse-Model 无关的全仓 UT 首个失败 |

本次测试没有联网安装依赖。VFSim 使用仓库内 `third_party/wheels/vfsimulator-0.5.0-py3-none-any.whl`，通过 `pip --no-index --no-deps --target` 安装到临时目录。

## 2.3 产品命名重构验证（2026-12-03）

本轮重构只统一产品、代码和接口命名，不重新拟合模型，不改变 Stage 1 /
Stage 2 数值系数及预测公式。

- Python 包目录：`ops/theo/common/computer_comm_fuse_model/`
- 模型文件：`fitted_model.json`、`feature_schema.json`、`training_support.json`
- Runtime：`model/model.py`
- 统一 API：`input_dict.computer_comm_fuse_model.case`
- 目标字段：`computer_comm_fuse_model_latency_target`
- 返回元数据：`tiling_info.computer_comm_fuse_model`
- CLI：`scripts/query_computer_comm_fuse_model.py`
- 原始系数载荷 SHA256：`925e7adfba7823231ab45289e7ef8905d88f1bce4cd3b52bd0b16e9d97855bc5`，与重构前完全一致。
- 专项测试：31 passed（8.75 s）；THEO 目录回归：33 passed（8.43 s）。
- Wheel 构建：PASS，SHA256 `82f81ac3070ee7ae01f949feddf86af8660ce63a878e82e7a9d008750568c59b`；wheel 中确认包含新模块及模型文件。

历史源发布证据被原样保存在
`ops/theo/common/computer_comm_fuse_model/provenance/original_model_release/`。
其中旧名称只作为不可变来源证据，不再作为当前模块、API、CLI、测试或产品文档名称。
旧的生成式 `build/lib` 快照不纳入本次源码交付；安装包从现役源码重新构建。

## 3. 专项测试结果

### 3.1 Computer-Comm-Fuse-Model Case Query + CLI 单元测试

命令：

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q \
  tests/ut/ops/theo/test_computer_comm_fuse_model.py \
  tests/ut/ops/theo/test_computer_comm_fuse_model_cli.py
```

结果：**31 passed**（8.75 s，最终命名及哈希更新后复测）。新增测试覆盖训练范围诊断、V2 Missing-E 的 OOD 处理、严格拒绝无效通用参数、无 stdout 副作用及系数载荷哈希。

### 3.2 TileSim THEO 目录回归

命令：

```bash
PYTHONPATH=<local-vfsim-0.5.0>:. \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q tests/ut/ops/theo --tb=short
```

结果：**33 passed**（8.43 s，最终命名及哈希更新后复测）。其中包含 Case Query API/CLI 测试及 THEO 目录中原有的相关测试。

### 3.3 Wheel 打包验证

命令：

```bash
python -m pip wheel . --no-deps --no-build-isolation -w /tmp/tilesim-wheel
```

结果：**PASS**。生成 `tilesim-0.1.0-py3-none-any.whl`，SHA256 为 `82f81ac3070ee7ae01f949feddf86af8660ce63a878e82e7a9d008750568c59b`；检查确认 wheel 内包含 `ops/theo/common/computer_comm_fuse_model/model/training_support.json` 与拟合模型 JSON。当前容器没有安装 `build` 模块，因此使用仓库已有 setuptools 构建后端通过 `pip wheel` 完成离线打包验证；没有下载依赖。

### 3.4 新 Case CLI 端到端查询

命令：

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/query_computer_comm_fuse_model.py \
    --op MoeDistributeDispatchV3 \
    --case-json examples/computer_comm_fuse_model/new_v3_dispatch_ep2_b48.json \
    --target critical --summary-only
```

结果：**PASS**。该样例是在线新 Case 查询，`query_mode=new_case_online_inference`，模型自动生成 48 项特征并返回三种 E2E 目标。

| 输出项 | 预测值 |
|---|---:|
| Mean | 36.681799 μs |
| Persistent | 37.313041 μs |
| Critical（选中） | **37.499677 μs** |
| Critical MTE2 | 2.069505 μs |
| Critical MTE3 | 23.051588 μs |
| Critical Scalar | 3.961655 μs |
| Critical Vector | 0.716592 μs |

上述数值是模型预测，不是真机实测耗时，也不代表新 Case 已完成 OOD 精度验证。

### 3.5 九个新 Case 的训练范围诊断

使用重命名后的 CLI `scripts/query_computer_comm_fuse_model.py` 重新查询此前九个新 Case。九个查询均返回有效预测和训练支持诊断（9/9 PASS）。该检查只做单字段数值 min/max 和类别成员关系检查，不阻断推理。

| Case | Domain | Critical (μs) | 诊断 | 超出字段 |
|---|---|---:|---|---|
| `new-v2-dispatch-ep16-b8` | `V2_D16_DISPATCH` | 620.521912 | `MARGINAL_OOD` | K |
| `new-v2-dispatch-ep16-int8-b8` | `V2_D16_DISPATCH` | 632.963545 | `MARGINAL_OOD` | K |
| `new-v2-dispatch-ep32-b8` | `V2_D32_DISPATCH` | 1591.091818 | `MARGINAL_OOD` | K |
| `new-v2-combine-ep32-b8` | `V2_C32_COMBINE` | 999.529726 | `MARGINAL_OOD` | K |
| `new-v2-combine-ep32-bf16-mxfp8-b18` | `V2_C32_COMBINE` | 1005.790326 | `MARGINAL_IN_RANGE` | — |
| `new-v3-dispatch-ep2-b48-demo` | `V3_SINGLE_DISPATCH_EP2` | 37.499677 | `MARGINAL_IN_RANGE` | — |
| `new-v3-dispatch-ep4-b8` | `V3_SINGLE_DISPATCH_EP4` | 5.668912 | `MARGINAL_OOD` | B, G, H, K |
| `new-v3-combine-ep2-b8` | `V3_SINGLE_COMBINE_EP2` | 5.691372 | `MARGINAL_OOD` | B, G, H, K |
| `new-v3-combine-ep4-b8` | `V3_SINGLE_COMBINE_EP4` | 5.624043 | `MARGINAL_OOD` | B, G, H, K |

**结果：9/9 Case 均能完成推理；其中 7 个被标记为边际 OOD，2 个处于边际范围内。** OOD 状态不会阻断查询，但响应会列出超出训练范围的字段并明确提示不保证精度。`MARGINAL_IN_RANGE` 也不是精度保证，因为该方法不检查多变量联合分布。

## 4. 278 Case 源公式回放

验证脚本：`validation/computer_comm_fuse_model_l2_feature_generator_20261202/replay.py`

数据来源：随验证证据包提供的 `fit_rc4.py` 源码快照及 278 条输入 metadata 快照。该检查通过 AST 提取原始 `physical()` 函数并执行，与 TileSim 移植后的生成器逐项比较。

| 指标 | 结果 |
|---|---:|
| 输入 Case | 278 |
| 每 Case 特征 | 40 physical + 8 communication = 48 |
| 生成特征总行数 | 13,344 |
| 原始 `physical()` AST 最大绝对差 | **0.0** |
| Computer-Comm-Fuse-Model `predict_case()` 成功数 | 278/278 |
| V2 quant/dtype 类别检查 | 100 条 |
| V2 Missing-E | 100/100 保留 |
| AIV=48 | 278/278 |
| 七个训练域覆盖 | 全部覆盖 |
| 是否需要 `physical_feature_ledger.csv` | 否 |

七个域的 Case 数量：

| Domain | Case 数 |
|---|---:|
| `V2_D16_DISPATCH` | 64 |
| `V2_D32_DISPATCH` | 25 |
| `V2_C32_COMBINE` | 11 |
| `V3_SINGLE_DISPATCH_EP2` | 46 |
| `V3_SINGLE_DISPATCH_EP4` | 43 |
| `V3_SINGLE_COMBINE_EP2` | 46 |
| `V3_SINGLE_COMBINE_EP4` | 43 |

**结果解释：** 这证明 `fit_rc4.py::physical()` 公式移植在该 278 Case 输入快照上的逐项 parity；不是与历史持久化 `physical_feature_ledger.csv` 独立文件的比较，也不是 Native DSL/MIR/VF parity。

## 5. 278 Case 新 Case Adapter parity

验证脚本：`validation/computer_comm_fuse_model_l2_feature_generator_20261202/verify_case_adapter_278.py`

| 比较项目 | 结果 |
|---|---:|
| Case Adapter 成功数 | 278/278 |
| 生成特征行 | 13,344 |
| Feature parity Case | 278/278 |
| Metadata / Feature / Prediction mismatch | **0** |
| Stage 2 比较 | Mean / Persistent / Critical 全部 |
| Stage 1 比较 | 4 Pipelines × 3 targets 全部 |

该比较将 Case Adapter 生成的 metadata、40+8 特征、全部 3 个 E2E 预测和 12 个 Stage 1 预测，与冻结输入 metadata 路径的结果逐项比较，未发现差异。

## 6. 全仓测试状态与环境阻塞

本次尝试按仓库 CI 的 UT 范围执行 `pytest tests/ut/`，但**不能将全仓 UT 记为通过**：

1. 首次收集时，环境没有安装 VFSim，10 个测试模块因 `ModuleNotFoundError: vfsimulator` 无法收集。
2. 使用仓库自带 VFSim 0.5.0 wheel 离线安装后，全仓 UT 开始运行；300 秒限制的完整尝试推进至约 64% 后超时，因此没有全仓总结结果。
3. 随后用 `--maxfail=1` 隔离首个失败，定位到 `tests/ut/api/operator_api/test_vllm_quant_lightning_indexer.py::test_deepseek_dsa_main_path`。错误为环境缺少 `pygad`，而 `requirements.txt` 声明了 `pygad>=3.6`。这不是 Computer-Comm-Fuse-Model Case Query 路径，但仍意味着全仓 CI 状态尚未验证为绿。
4. 本次专项 Computer-Comm-Fuse-Model 测试和整个 `tests/ut/ops/theo` 目录均通过。全仓 UT/ST 最终结果必须以 PR 目标仓库的 CI 为准。

因此，正式 PR 仍应以目标仓库 GitHub Actions 的 UT/ST 结果作为最终全仓验收；如 CI 环境也失败，应按失败日志单独处理，不得用专项测试 PASS 替代全仓 CI PASS。

## 7. Computer-Comm-Fuse-Model 输入合同与风险边界

- V2 Case 的 `E` 用于输入合法性检查，但传给 Computer-Comm-Fuse-Model 的 E 仍为 Missing-E，以匹配 100 条 V2 训练 metadata。
- V2 `q=1`，包括 BF16/BF16；V3 `q=0`。`q` 不等于 `quantized` 布尔标志。
- AIV 固定为 48；目标架构固定为 `950DT_9582`。
- 只支持表列七个训练域、训练拓扑和均匀 per-rank Batch。
- 路由特征是 expected uniform routes，不消费任意实测 route matrix，也不代表 skewed routing 预测。
- 未覆盖的 GroupSend、非零 Ps/shared experts、非均匀 Batch、非训练拓扑和未知类别应 fail closed。
- `native_dsl_feature_parity_certified=false`：当前没有完成 Ascend C Source → DSL → MIR → TileOp/VF → Computer-Comm-Fuse-Model 特征的等价认证。

## 8. 模型文件公开分发与完整性

为避免公开 TileSim 仓库暴露内部服务器绝对路径，模型 JSON 的训练输入 provenance 键名继续采用逻辑路径。此次产品化重命名更新了 `model_name`、`model_version`、`family` 等身份字段，并同步重命名 Runtime、Schema、API 与文件路径；Stage 1 / Stage 2 数值系数和推理公式均未重新拟合、未改变。因身份字段及源码命名更新，当前打包模型文件、Runtime 和 Schema 的 SHA256 与旧发布文件不同；系数载荷 SHA256 保持完全一致。

| 校验对象 | SHA256 | 说明 |
|---|---|---|
| 原始发布模型 JSON | `bd808d04f790264590f91f0cf61958a5407ac4697e80c6f270984309a3e41a2a` | 归一化前原始文件哈希 |
| TileSim 打包模型 JSON | `d4ccfb171f9ba02b102951558e2b893ec04e107c11e432681a452e27804ccf15` | 产品命名与模型身份字段更新后的打包模型文件哈希 |
| Stage 1 + Stage 2 系数载荷 | `925e7adfba7823231ab45289e7ef8905d88f1bce4cd3b52bd0b16e9d97855bc5` | 规范化 JSON 后的数值模型载荷哈希 |
| 推理 Runtime（打包版） | `8f3c4887b32a960d536cd3c2529ecb8073bca242e169e3695d53a1131292b10a` | 含 Stage 1 硬件调整入口的推理 Runtime 哈希 |
| Hardware Calibration Runtime | `8796fd39db8831581078393517b6fa8e1f50a7fa026fb032c68d4487b4eb64cc` | TileSim 硬件参数调整实现哈希 |
| Feature Schema | `17d7fe823b46f9e2b202f727bd110906ff55daedd69dc8c3da96480cf685a7a3` | 产品模型标识更新后的 Schema 哈希 |
| 训练范围配置 | `f4a6dd366d94bf4b2ccf225df878bc0812835539b33e291687d0c8c46d9df0c4` | 从 242 条训练 split metadata 生成；文件描述字段已同步改名 |

运行时分别校验打包模型、Runtime、Schema、训练范围配置，并额外校验 Stage 1/Stage 2 系数载荷哈希。

## 9. TileSim 硬件参数调整验证

本次新增 `hardware_calibration.py`，以 `950DT_9582` 作为冻结模型参考硬件，
读取选中 TileSim `ArcConfig` 的 AIV 时钟与 GM→UB、UB→GM 带宽预测，生成
MTE2/MTE3/Scalar/Vector 四个 Stage 1 调整因子。调整后的 Stage 1 再进入原 Stage 2；
模型系数 JSON 和系数载荷哈希不变。

| 验证 | 结果 |
|---|---|
| 内置参考配置四因子 | MTE2/MTE3/Scalar/Vector 均为 1.0 |
| 内置配置在线预测 | 与未调整预测完全一致，37.499676536843346 us |
| 关闭硬件调整开关 | 与默认参考配置预测一致 |
| MTE2/MTE3 局部字节份额公式 | 单元测试 PASS |
| AIV 时钟比例 | 单元测试 PASS |
| Stage 1 调整后重新计算 Stage 2 | PASS |
| 自定义同 SKU TileSim 配置 | 真实 TileSim 带宽 API E2E 测试 PASS，因子非恒等 |

自定义配置测试只验证配置驱动调整链路和公式执行，不代表 950DT_9582 的新真机测量。
MTE2 仅修正 `local_input_bytes` 份额，MTE3 仅修正 `local_output_bytes` 份额；Remote
Window/HCCL、AIC/Cube、缓存容量和竞争效应不在本次校准范围。

## 10. 最终验收结论

| 验收层次 | 结论 |
|---|---|
| 新 Case 在线查询链路 | **9/9 PASS** |
| 新 Case 训练范围诊断 | **9/9 PASS；7 个 OOD 被识别** |
| 40+8 特征自动生成 | **PASS** |
| 两阶段拟合模型调用 | **PASS；系数载荷哈希一致** |
| TileSim THEO 专项回归（硬件参数调整后） | **38 passed** |
| 278 Case 源公式 AST parity | **PASS，最大差 0.0** |
| 278 Case Adapter parity | **PASS，0 mismatch** |
| 全仓 UT/ST CI | **待目标仓库 CI 验证** |
| NPU 真机验证 | 本次未执行，非软件接入阻塞 |
| TileSim Hardware Parameter Adjustment | **PASS；配置相对估计，不是新增真机校准** |
| Native DSL/MIR/VF parity | 后续独立工作 |

**本报告支持的结论是：TileSim 的 Computer-Comm-Fuse-Model Case 级在线软件接入已经完成并通过专项验证。它不支持“全仓 CI 已通过”“新 Case 真机精度已验证”或“完整 A5 DSL Skill 已验收”的表述。**


## 11. Historical DSL1 logical-contract verification (superseded, 2026-12-03)

### 8.1 TileSim DSL → TS-MIR lowering

All four registered THEO operators now bind `operator_dsl`. Each Case query
lowers the operator's logical payload contract through `dsl_to_mir()` and
returns the function/task/MIR operation summary. The DSL scope is explicitly
`logical_payload_contract`; it is not source-faithful A5 Kernel DSL.

- Dispatch: `(P,B,H)` payload fan-out to `(P,B,K,H)` logical Top-K slots.
- Combine: `(P,B,K,H)` payload and `(P,B,K)` weights through FP32 weighted
  reduction to `(P,B,H)` output.
- MIR counts are diagnostic only and are not fed into RC6's 40+8 feature
  generator or latency evaluator.

### 8.2 Frozen RC6 output parity

The original uploaded Feature branch and the DSL-enabled worktree were run in
separate Python processes with the same environment and seven domain examples.
All selected Critical predictions and the full `e2e_us` maps matched exactly:

| Domain | Baseline Critical (us) | DSL branch Critical (us) | Delta (us) |
|---|---:|---:|---:|
| V2_D16_DISPATCH | 620.5219121545666 | 620.5219121545666 | 0 |
| V2_D32_DISPATCH | 1591.0918177025671 | 1591.0918177025671 | 0 |
| V2_C32_COMBINE | 999.5297262147241 | 999.5297262147241 | 0 |
| V3_SINGLE_DISPATCH_EP2 | 6.073452046656266 | 6.073452046656266 | 0 |
| V3_SINGLE_DISPATCH_EP4 | 5.668912244422696 | 5.668912244422696 | 0 |
| V3_SINGLE_COMBINE_EP2 | 5.691371618134876 | 5.691371618134876 | 0 |
| V3_SINGLE_COMBINE_EP4 | 5.624042576649269 | 5.624042576649269 | 0 |

Result: **7/7 exact software parity; max absolute delta = 0 us**. This proves
that adding the DSL lowering path does not alter the frozen RC6 prediction. It
does not prove DSL workload parity with the original A5 kernels.

### 8.3 Tests

Command:

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q tests/ut/ops/theo --tb=short
```

Result: **39 passed in 6.05 s**. The seven-domain query test now also asserts
that DSL lowering reached TS-MIR, that the expected logical task and MIR
operations exist, and that the DSL is not represented as a source-faithful A5
model or as an RC6 feature/latency source. The quantized V2 tests additionally
check BF16→INT8 and MXFP8 payload dtype binding.

Combined regression command covering `tests/ut/ops/theo`,
`tests/ut/core/frontend/dsl`, `tests/ut/core/frontend/ir/mir`,
`tests/ut/api/test_public_api.py` and
`tests/ut/api/operator_api/test_op_latency_predict_api.py` returned
**299 passed in 7.66 s**.

### 8.4 Remaining non-claims

This increment does not complete the A5 operator modeling Skill. Source Host/
Kernel branch reachability, API→TileOpCode→A5 Handler mapping, exact per-AIV
workloads, Window/Flag/Count/Atomic/FullMesh semantics, source-specific
StageDAG, 278-case native DSL feature parity, ELF/VF validation and NPU
validation remain open. The DSL status and next-stage source requirements are
recorded in `computer_comm_fuse_model_dsl_integration_20261203.md`.

## 12. Latest source-derived DSL candidate

55 THEO tests passed; 246 shared tests passed, 3 failed due to missing pygad. 30 paired API queries retain exact frozen-model output and ledger parity. Native instruction parity, ENG scheduling and hardware validation remain open. Full report: [current integration](computer_comm_fuse_model_dsl_integration_20261203.md).
