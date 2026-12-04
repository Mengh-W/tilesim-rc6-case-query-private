# 通算融合拟合模型：DSL 接入合入整改（2026-12-04）

## 范围与决策

基线为用户提供的 `tilesim-master(3)(1).zip`，不是实时远端 HEAD。功能来源为 `TileSim_RC6_Source_DSL_20261203(1).zip`；冻结参数来源为 `RC6_NONNEGATIVE_RELEASE_1.0.0_20261130(4)(1).zip`。仅保留通算融合功能与所需公共 DSL/MIR/API 支撑。950DT_9582 和其他硬件 YAML、公共调度器、其他算子、架构加载和带宽模型保留原始基线内容。正式 PR 须在实际目标 HEAD 上检查补丁并再次运行 CI；未推送远端。

正式入口为 `backend_type=theo` 的四个 MoeDistribute 算子，覆盖 V2 Dispatch EP16/32、V2 Combine EP32、V3 Dispatch/Combine EP2/4；具体量化分支和局限见原 DSL 文档。Case 经源级 DSL、TS-MIR verifier、签名绑定、原 40+8 特征公式、冻结 Stage1/Stage2 预测。禁止 Case-only fallback。不声称 native instruction parity、ENG 调度闭环、独立 NPU 精度或完整 A5 Skill 验收。

## Review 整改

| 项目 | 实现 | 验证 |
|---|---|---|
| P1 无关修改 | 从上传 master 快照重建，保留原公共依赖效果构建器；不合入其他算子或硬件参数变更 | 文件级基线对比，公共回归 |
| P1 输入合同 | Host/DSL 属性严格非负整数、布尔、字符串验证；alias 先验证再比较；Dispatch/Combine 拒绝对方专属字段；V2 comm_alg 只允许默认空字符串 | 15 个非法属性负向测试、3 个合法属性一致性测试；原有分支测试 |
| P1 未定价成本 | Remote Window、未解析动态 Copy、原子 Copy、动态 Duplicate/Mins/ReduceSum、Sum/CumSum placeholder 及直接 SourceEvent 计时明确 NotImplementedError；普通本地 Copy 保持原有路径 | 8 个 Copy 拒绝、2 个静态 Copy 正向、7 个未定价计算拒绝测试 |
| P2 原始模型 | 模型、Runtime、40+8 特征生成器、schema、硬件相对适配代码不变 | 5 个冻结文件 SHA256；10 Case × 3 API 目标与历史 JSON 完全一致；150 项原始独立 Runtime 数值完全一致 |

属性选择：正数 ccl_buffer_size 仍只提供结构诊断，未验证真实 CCL allocation；ep_rank_id 是代表 rank 结构参数，不预测真实路由。拒绝不适用于目标算子的属性，包括显式 false/0，不保证上一版非法输入的向后兼容。V2 缺少 Host 源码，不声明非默认 comm_alg 支持；历史 N=48 与 V3 DSL 硬件容量 64 的差异继续暴露，后者不是已实测 blockDim。原有 response_metric_availability 保留，通用返回字段的默认值不能解释为真机计数。硬件相对修正保持上一版默认开启及关闭开关，仅为同 SKU 一阶敏感性适配，不变更 Remote Window/HCCL 系数；硬件基线来自本次原始 master，非 12-03 混合仓新 YAML。原始模型数值对照关闭相对修正。

## 本轮实际验证

| 范围 | Candidate | Original master |
|---|---|---|
| THEO 与专项 guard | 90 passed | 不适用 |
| 公共 DSL/IR/API/Pipeline/选定 Ascend C costmodel | 497 passed, 6 failed, 1 skipped | 497 passed, 6 failed, 1 skipped |
| 历史 10 Case/30 API 结果 | PASS，完全一致 | 不适用 |
| 原始独立 Runtime 150 数值 | PASS，最大绝对差 0 us | 不适用 |

6 项失败的 nodeid 与异常原因相同，缺少可选 `pygad`，未安装依赖，也未修改或跳过失败测试。完整全仓 CI、VFSim、真机和 Host/kernel 逐行验证未执行。上一轮保留的 `validation/fusion_dsl_20261203/` 是历史证据，不是本次执行结果。

## 离线复现（在仓库根目录）

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q tests/ut/ops/theo tests/ut/core/backend/tile_op_costmodel/test_fusion_unpriced_guard.py
python scripts/validation/verify_fusion_dsl_integration.py --out /tmp/fusion_case_query.json --baseline validation/fusion_dsl_20261203/current_case_query.json
sha256sum -c validation/fusion_dsl_20261203/frozen_artifacts.sha256
python -m pytest -q tests/ut/core/frontend/dsl tests/ut/core/frontend/ir tests/ut/api/operator_api tests/ut/core/pipeline tests/ut/core/backend/tile_op_costmodel/test_ascend_c_api.py tests/ut/core/backend/tile_op_costmodel/test_ascend_c_api_full_coverage.py tests/ut/core/backend/tile_op_costmodel/test_copy_timing.py
```

原始 Runtime 对照脚本 `scripts/validation/verify_fusion_original_runtime.py` 需要原始 release 的 `model/` 目录，自动校验独立 Runtime 与模型文件哈希。输出报告包含每项预测值。以上均无需 NPU、外网或 VFSim。

## 未关闭事项

- TileSim 维护者尚未确认定制 THEO 拟合扩展方式；真实目标 Git 分支与 CI 未核实。
- V2 Host、源级 helper、真实路由/Poll、原生 L1–L6 和 VF 对齐不在已验收范围；工程计时不能使用结构化 placeholder 冒充有效成本。
- 当前不修改公共返回 schema 或加入缓存，避免扩大 PR；使用已有 availability 合同，后续独立讨论。
- 未开展新真机采集或精度拟合，历史精度不等于新 Case 精度。
