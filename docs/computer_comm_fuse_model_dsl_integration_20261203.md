> 2026-12-04 整改说明：本文件保留 12-03 历史建模证据；当前计时、输入合同和回归结果以 [合入整改报告](computer_comm_fuse_model_review_hardening.md) 为准。Remote Window、未解析动态操作及未定价原子操作在计时入口明确拒绝，结构化 DSL/MIR 仍保留。

# A5 通算融合：源码派生 DSL 接入冻结模型（2026-12-03）

## 1. 当前交付边界

本版本实现的是 **THEO 路径必经 DSL → TS-MIR verifier → MIR 张量签名绑定 → 原 RC4 40+8 特征公式 → 冻结两阶段模型**。不是把真实逐指令工作量替换到冻结系数，也不是完整 ENG 仿真。对源级 DSL 不支持的分支或 lowering/verifier 失败，公共 THEO API 显式报错，不再返回静默 Case-only fallback。Stage1/Stage2 公式、拟合系数、特征生成器及硬件相对调整公式不变；未增加新的 Remote Window 或 HCCL 硬件参数。

```text
op_latency_predict (backend_type=theo)
  -> Case 合同校验（保留原训练语义）
  -> 四个源级 DSL 入口之一（source-only/partial）
  -> dsl_to_mir + verify_module
  -> bind_case_to_mir (B,H,K,dtype / tensor capacity / task grid)
  -> unchanged physical(c,False/True) + ledger parity guard
  -> frozen Stage1/Stage2 -> OperatorResult
```

RC6 特征使用历史期望均匀路由、均衡 Rank placement 和 N=48；源码 DSL 描述的 per-AIV 数据流、实际 Poll、Pack/Flag 和 runtime route 不等价于这些代理量。尤其是 Dispatch 的 `Ns` 与 Combine 的 `Nr/Ns` 是旧公式定义，不是统一的真实 DSL 调度结果。不能通过匹配名称、把字节除以核数或简单调整系数来证明 native parity。

## 2. 基线、源证据与硬件

- 本地 Git 快照 `1ac03ea`，原用户 Feature ZIP，非上游 commit；无 remote、未提交 PR。
- `V2(20261203-085738).zip` SHA256 `3c5799867945d094d66932f327c7c9a79f601b0f1f7ec5c333b372e10b66ddac`。SGLang V2 device entry / A5 header / tiling data headers；**缺 Host tiling 实现、MX helper/Window 依赖头**。500xx key 是 device entry 候选，不是 Host 可达性认证。
- `V3(20261203-085729).zip` SHA256 `0480f456c06a8335d9cfd3ab9ab78bb7335858d89c4a38274829b8824e3b51d4`。包含四个 CANN V2/V3 Dispatch/Combine 子目录、V3 Host delegation、A5 kernel headers；不含完整编译环境和真实 TilingData。
- `core/config/arc_config/950DT_9582/950DT_9582.yaml`：A5，32 AIC / 64 AIV 容量，UB 248 KiB，AIV 1650 MHz。V2 DSL 使用 Case 声明的 N=48（Host 未证实）；V3 Host 源路径读取 `GetCoreNumAiv`，本模型以目标配置 64 建图，和冻结 N=48 不一致，明确报告 mismatch。没有历史 runtime blockDim/AIV 证据，不将 64 当作历史实际启动核数。两条口径均不自动改变冻结模型。

## 3. 分支矩阵（当前交付范围）

| ID | 源码/路径 | 模型支持和限制 | 正向/负向测试 |
|---|---|---|---|
| D2-0 | SGLang `moe_low_latency_dispatch_v2.cpp` 50000, `moe_distribute_dispatch_v2_a5.h` SendToMoeExpert/SetStatus/LocalWindowCopy | BF16, no shared/mask/elastic; partial, source-only；Host 未证实 | EP16, EP32; conflicting quantMode 拒绝 |
| D2-Q | device 50002 INT8、50005 dynamic non-MX FP8、50003 MXFP8、50004 MXFP4 | frozen Case 只接受已训练类别；INT8 示例通过；MX helper/scale/packet 实际计算未完整，50004 未认证训练联合路径 | INT8 example; 其余未作全分支验收 |
| C2-0 | SGLang `moe_low_latency_combine_v2.cpp` 50000, A5 header InitRankMajorSendRange/ProcessSendRange/LocalWindowCopyAsync | BF16, no shared/TP; Async partial；真实路由、原子争用、ready/poll 未知 | EP32; invalid commQuantMode 拒绝 |
| C2-Q | 50030 MXFP8 E4M3 communication quant | expand_x BF16，通信 FP8；MX helper/packet service 仍未展开 | EP32 MXFP8; 不声称精确量化工作量 |
| D3-N | V3 Host `moe_distribute_dispatch_v3_tiling_a5.cpp` -> CANN V2 `moe_distribute_dispatch_v2_tiling_arch35.cpp`, kernel normal MTE | default/fullmesh_v1, UNQUANT, no shared/mask; ExpertTokenNumsType=1; partial | EP2, EP4; fullmesh_v2/type0 拒绝 |
| C3-N | V3 Host `moe_distribute_combine_v3_tiling_a5.cpp` -> CANN V2 `moe_distribute_combine_tiling_arch35.cpp`; `moe_distribute_combine_v2_a5_mte.h` | default, UNQUANT, HasAddRmsNorm=false; 480+32 packet; Early/Late split; runtime dispatchBufferNum/ready/Poll 未知 | EP2, EP4; AddRmsNorm 拒绝 |
| Other | V3 FullMesh Serial/Non-Serial, quantized V3, V2 ordinary/non-Async, shared, mask, elastic, CCU | 不属于当前已实现/验证范围；不是断言 Host 必然拒绝 | 通过合同/源 DSL guard 拒绝部分输入 |

## 4. 本轮修复及 API 映射状态

- `CalTokenSendExpertCnt`：源 V2 header 784–808，CANN 普通 V2 header 748–778。保留源中的 float reduction / int32 reinterpret，并用标量差值和 clamp 表达结果，不再将减法伪装成 VEC register mul/add；V2 首 token 不进行前缀扫描，按源 825–839。
- `SetStatus`：V2 1076–1120、CANN 普通 V2 1070 起，按 expert quotient/remainder 分核计算，不由每核重复扫描所有 E。V2 状态发布由 per-core 32B copy 表达。
- V2 `LocalWindowCopy` 源 1440–1505：`epSendCountsOut` 是接收侧 cumulative count，不是发送计数。当前按明确的均匀路由场景写每核切片；真实 `GetCumSum`、private workspace 和跨核依赖仍未完整。`UpdateTokenNumsOut` 由 lastCore 写出，源 495/1622–1700。该修复不认证 native route/依赖完整性。
- V2 C2 50030：源 `ExpandXType` 输入读入（A5 header 903–927）和 MXFP8 发送/量化 helper（1166、1310）分离，修复将 FP8 通信 dtype 当成 expand_x dtype 的错误。实际 MX packet layout 与 helper 成本仍不完整。
- `DataCopy`/`DataCopyPad` 对应 `T.compute.data_copy`/`data_copy_pad` → `ts.data_copy`/`ts.data_copy_pad` → ASCEND_C_API A5 handlers；修正本地 transport 标识为 `local`。Remote Window 请求为 `remote_window`，相关 handler 不计本地 GM proxy、未校准跨卡链路。动态 copy 参数、source_event 和 helper 保留显式未定价记录，不是完整成本覆盖。
- `Duplicate/Sub/Abs/Mins/ReduceSum/Sum/Cast` 等有对应 DSL/MIR 表达，但实际 overload、VF 分组、tail/quant/compile fusion 仍未逐条完成编译验证。`SyncAll/PipeBarrier/Atomic` 局部表达不证明跨 Task RAW/WAR/WAW/可见性已经闭环。
- 复用旧模型接口字段；补充 cube/vec utilization 与 L2 hit 的 availability 说明，不改通用 API 默认输出语义。

本轮将原工作树中尚未通过验证的新增 ENG 注册撤下；保留源 DSL 和未注册实验 wrapper。旧 A2/A3 Combine 入口及 shared ENG pipeline 恢复原基线。当前包仍包含前序开发为 source_event 和相关 API lowering 增加的公共 core/handler 改动；这些属于单独 review 的共享前置，不宣称已获维护者批准。

## 5. 验证与复现

Python 3.13.5，本地 CPU，使用既有依赖，未联网、未使用 NPU。

- `tests/ut/ops/theo`: **55 passed**，基线 39。新增 16 项覆盖 verifier、AIV 口径、alias、source guard 及强制失败不回退。
- 公共 DSL / IR / API / ENG & THEO pipeline：**246 passed, 3 failed**。失败均为 GEMM GA 所需的可选 `pygad` 缺失。完整全仓 UT/ST 未跑。
- 原 Feature 树与当前树分别运行相同 10 个示例 × 3 targets（共 30 个请求）。全部 48 项特征行（哈希）、12 个 Stage1 输出、3 个 E2E 输出及选中 latency 完全一致；关闭硬件相对调整以隔离冻结预测；最大差 0 μs。直接公式 runtime 与 API 同样一致。不是 278 Case 原持久化 ledger 或真实 Native DSL parity。
- ENG 实验在撤下注册前实际运行：初始两个 Dispatch 因 REG/VEC 错误失败；标量修正后均能通过 MIR verifier，但随后出现 WAW/RAW 跨 Task 图依赖失败；Combine 两个入口缺 `vfsimulator`。后续局部调整不等于完整 ENG 图验收，不能把这些失败记为成功。保留原日志作为诊断。

```bash
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/ut/ops/theo --tb=short
python scripts/validation/verify_fusion_dsl_integration.py \
  --baseline validation/fusion_dsl_20261203/baseline_case_query.json \
  --out output/fusion_dsl_parity.json
python -m pytest -q tests/ut/core/frontend/dsl tests/ut/core/frontend/ir \
  tests/ut/api/operator_api/test_op_latency_predict_api.py \
  tests/ut/core/pipeline/tilesim_eng tests/ut/core/pipeline/tilesim_theo --tb=short
```

## 6. Skill 验收与闭环

| 验收 | 结论 |
|---|---|
| 源码入口与分支选择 | 部分，V2 Host 缺失，V3 只覆盖指定普通 MTE |
| L0 工作量 | 部分，源码阶段/局部字节/核分配，真实路由、prefix、poll、量化 helper 未齐 |
| L1 依赖 | 部分，跨 Task / Rank 可见性未闭环 |
| L2 调度 | 未完成，无原生 ENG 完整图或 trace |
| L3 DSL → TS-MIR / verifier | 所有十个例子 PASS；真实 TileOp handler/VF 成本验收未完成 |
| L4 硬件模型 | RC6 原有相对调整保留；原生 Remote Window/Atomic/同步未校准 |
| L5 软件功能 | THEO 55 PASS；公共回归三项依赖失败；未取得编译和真实 VF 证据 |
| L6 真机 / CAModel | 未运行，无新的准确率结论 |
| 48 特征 native parity | NOT CERTIFIED；目前是 MIR 签名绑定与原公式 parity |

迭代记录：baseline 39 THEO UT、前序 source DSL lower 但未 verifier；hypothesis 源分支错配和 REG 标量伪装导致隐藏失败；change 修复 AIV、量化 dtype、分支守卫、MIR verifier、prefix/状态分核及隔离实验 ENG；expected_delta 既有冻结预测不变且错误必须可见；observed_delta 55 THEO UT、30/30 API 对照无差异、公共回归 246 PASS/3 缺依赖；decision 保留可用 THEO DSL 集成，禁止宣称完整原生 A5 工程仿真或 Skill 全验收。

后续只需针对真实缺口补证据，不重复拟合：V2 Host/quant helper，目标 Case 的 runtime AIV/route/tiling/poll，真实 VFSim/编译产物。若目标是保持现有拟合方案，源指令工作量不需要强行替换已训练的代理特征；若必须完成完整 Skill，则需要独立 Native 依赖、VF 和 runtime 验收。
