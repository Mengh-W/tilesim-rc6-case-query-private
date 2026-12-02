# TileSim RC6 Fusion Case Query 1.0.0 测试与验证报告

- **报告日期：** 2026-12-02
- **交付版本：** TileSim RC6 Case Query 1.0.0
- **测试对象：** 基于上传的 TileSim 源码快照构建的 RC6 Case Query 集成代码
- **测试性质：** 软件功能、特征公式回放、冻结模型调用和 Case Adapter 一致性验证
- **结论：** RC6 在线 Case 查询专项验证通过；TileSim THEO 相关测试通过。全仓 PR CI 尚未在本地环境完整通过，不将其标记为 PASS。

## 1. 测试目标与范围

验证用户给出一个**不要求存在于历史 278 Case 集合中的新 Fusion Case** 时，TileSim 能否从公共 `op_latency_predict()` 入口完成 Case 合同校验、自动生成 RC6 模型输入、调用冻结 RC6 1.0.0，并返回 Stage 1 与 Stage 2 预测。

本次覆盖：

1. 四个 V2/V3 Dispatch/Combine THEO 算子入口；
2. 七个冻结训练域的 Case 合同与拒绝逻辑；
3. 40 项物理特征 + 8 项通信特征自动生成；
4. 冻结 RC6 Runtime / Schema / Coefficients 加载与预测；
5. Mean、Persistent、Critical 三种预测目标；
6. 278 Case 的源公式 AST 回放和 Case Adapter parity。

本次不覆盖：NPU 真机测量、编译器/ELF 生成验证、任意 OOD Case 精度保证、Native DSL/MIR/VF 与 RC6 特征逐项等价认证。

## 2. 测试基线与环境

### 2.1 TileSim 基线

| 项目 | 值 |
|---|---|
| 输入源码 | `tilesim-master (1).zip` |
| 输入源码 SHA256 | `42b1ae7ce4e2b7dfd398c4fdf46a63d07b3602365fb9c513d109864854d60fe5` |
| ZIP 内 Git archive commit 标记 | `449c220340cce5ccc71cab13932764225c9db47f` |
| RC6 模型版本 | `RC6_NONNEGATIVE_RELEASE 1.0.0` |
| 目标架构 | `950DT_9582` |

源码 ZIP 不包含 `.git` 目录。补丁按该 ZIP 解压后的文件树生成，并在交付前对该文件树进行 patch apply 检查；PR 命令仍会要求先同步实际 `upstream/master` 并检查 patch 是否可应用。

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
| pygad | 未安装；导致一个与 RC6 无关的全仓 UT 首个失败 |

本次测试没有联网安装依赖。VFSim 使用仓库内 `third_party/wheels/vfsimulator-0.5.0-py3-none-any.whl`，通过 `pip --no-index --no-deps --target` 安装到临时目录。

## 3. 专项测试结果

### 3.1 RC6 Case Query + CLI 单元测试

命令：

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q \
  tests/ut/ops/theo/test_rc6_case_query.py \
  tests/ut/ops/theo/test_rc6_case_query_cli.py
```

结果：**25 passed**（6.08 s）。

### 3.2 TileSim THEO 目录回归

命令：

```bash
PYTHONPATH=<local-vfsim-0.5.0>:. \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q tests/ut/ops/theo --tb=short
```

结果：**27 passed**（5.61 s）。其中包含 RC6 API/CLI 测试及 THEO 目录中原有的相关测试。

### 3.3 新 Case CLI 端到端查询

命令：

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/query_rc6_case.py \
    --op MoeDistributeDispatchV3 \
    --case-json examples/rc6_case_query/new_v3_dispatch_ep2_b48.json \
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

上述数值是 RC6 模型预测，不是真机实测耗时，也不代表新 Case 已完成 OOD 精度验证。

## 4. 278 Case 源公式回放

验证脚本：`validation/rc6_l2_feature_generator_20261202/replay.py`

数据来源：随验证证据包提供的 `fit_rc4.py` 源码快照及 278 条输入 metadata 快照。该检查通过 AST 提取原始 `physical()` 函数并执行，与 TileSim 移植后的生成器逐项比较。

| 指标 | 结果 |
|---|---:|
| 输入 Case | 278 |
| 每 Case 特征 | 40 physical + 8 communication = 48 |
| 生成特征总行数 | 13,344 |
| 原始 `physical()` AST 最大绝对差 | **0.0** |
| RC6 `predict_case()` 成功数 | 278/278 |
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

验证脚本：`validation/rc6_l2_feature_generator_20261202/verify_case_adapter_278.py`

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
3. 随后用 `--maxfail=1` 隔离首个失败，定位到 `tests/ut/api/operator_api/test_vllm_quant_lightning_indexer.py::test_deepseek_dsa_main_path`。错误为环境缺少 `pygad`，而 `requirements.txt` 声明了 `pygad>=3.6`。这不是 RC6 Case Query 路径，但仍意味着全仓 CI 状态尚未验证为绿。
4. 本次专项 RC6 测试和整个 `tests/ut/ops/theo` 目录均通过。全仓 UT/ST 最终结果必须以 PR 目标仓库的 CI 为准。

因此，正式 PR 仍应以目标仓库 GitHub Actions 的 UT/ST 结果作为最终全仓验收；如 CI 环境也失败，应按失败日志单独处理，不得用专项测试 PASS 替代全仓 CI PASS。

## 7. RC6 输入合同与风险边界

- V2 Case 的 `E` 用于输入合法性检查，但传给 RC6 的 E 仍为 Missing-E，以匹配 100 条 V2 训练 metadata。
- V2 `q=1`，包括 BF16/BF16；V3 `q=0`。`q` 不等于 `quantized` 布尔标志。
- AIV 固定为 48；目标架构固定为 `950DT_9582`。
- 只支持表列七个训练域、训练拓扑和均匀 per-rank Batch。
- 路由特征是 expected uniform routes，不消费任意实测 route matrix，也不代表 skewed routing 预测。
- 未覆盖的 GroupSend、非零 Ps/shared experts、非均匀 Batch、非训练拓扑和未知类别应 fail closed。
- `native_dsl_feature_parity_certified=false`：当前没有完成 Ascend C Source → DSL → MIR → TileOp/VF → RC6 特征的等价认证。

## 8. 最终验收结论

| 验收层次 | 结论 |
|---|---|
| 新 Case 在线查询链路 | **PASS** |
| RC6 40+8 特征自动生成 | **PASS** |
| 冻结 RC6 两阶段模型调用 | **PASS** |
| TileSim THEO 专项回归 | **27 passed** |
| 278 Case 源公式 AST parity | **PASS，最大差 0.0** |
| 278 Case Adapter parity | **PASS，0 mismatch** |
| 全仓 UT/ST CI | **待目标仓库 CI 验证** |
| NPU 真机验证 | 本次未执行，非软件接入阻塞 |
| Native DSL/MIR/VF parity | 后续独立工作 |

**本报告支持的结论是：TileSim 的 RC6 Case 级在线软件接入已经完成并通过专项验证。它不支持“全仓 CI 已通过”“新 Case 真机精度已验证”或“完整 A5 DSL Skill 已验收”的表述。**
