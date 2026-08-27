# Classic ENG 成本模型优化 — MR 总结报告

## 分支
`dev_wxk/master_fix`（基于 `5b755c5`），共 5 个提交，每条 commit message 均含完整阶段报告。

## 提交链（按时间序）
| 提交 | 内容 | 阶段结果 |
|---|---|---|
| `554a60e` | gap.md 9 算子首轮 CANN 源码对齐 | gap.md 53→124/144 |
| `73d2cf6` | gap_dsv3.md 9 算子优化 | dsv3 37→64/77 |
| `7dc067c` | dsv3 残余收尾 | dsv3 64→72/77，gap.md→128/144 |
| `0ae12ff` | **回退**：全量 ST 发现 zhanlu 11 个回退，7 个冲突文件回基线 | zhanlu 恢复 55/55 |
| `35054af` | **三方守护重做**：SFA/GMM 机制带结构 gate 重新生效 | gap.md 62→92/144，zhanlu 保持 |
| `96f424d` | RmsNorm 补 mix-dtype 入口/逐核下发开销 | gap.md→94/144，zhanlu 保持 |

## 最终状态（三方全绿）

| 基准 | 基线(5b755c5) | 最终 | 变化 |
|---|---|---|---|
| **zhanlu ST（CI 门禁）** | 55/55 | **55/55** | 无回退 ✅ |
| **gap.md**（DSV2 精度明细，144 行） | 53/144 (37%) | **94/144 (65%)** | +41 行 |
| **gap_dsv3.md**（DSV3 精度明细，77 行） | 37/77 (48%) | **69/77 (90%)** | +32 行 |
| classic ST 两套（新增） | — | **28/28** | 新增守护 |
| UT | 480 passed | **480 passed** | 无回退 |

## 各算子最终成绩
- **gap.md**：SparseAttnSharedkv 24/24、RmsNorm 8/8、GroupedMatmul 4/4、
  MoeInitRoutingCustom 4/4、MoeTokenUnpermute 4/4、DynamicQuant 22/24、
  MatMulV2 7/24、QBMV3 19/48、TBM 2/4
- **gap_dsv3.md**：Slice 15/17、QBMV3 11/14、DynamicQuant 6/6、GMM 5/5、
  MoeGatingTopK 4/4、AddRmsNorm 4/4、GatherV2 4/4、GreaterEqual 4/4、
  SFA 2/2、FIA 2/2、TBM 2/2、LayerNormV3 2/2、AscendQuantV2 6/6、RINGMLA 1/1、Equal 1/1

## 方法论（本轮确立的约束）
1. **三方守护**：任何模型改动必须同时验证 zhanlu ST + gap.md + gap_dsv3.md，
   一方回退即回滚（`0ae12ff` 教训：首轮只看 gap 基准，zhanlu 崩 11 个）
2. **结构性 gate**：机制按输入信息的结构可得性分流（如 seqused_kv 标量 vs
   list 区分重建请求与真实变长调用），不做数据集名字特判
3. **常量纪律**：所有常量须 CANN 文件+符号引用，或工程既有结构化口径
   （kernel_launch_overhead / KERNEL_ENTRY_US / PER_CORE_DISPATCH_US）
4. **带宽类问题暂停**：多核聚合带宽是全局耦合量（一改影响所有 MTE 计时算子），
   需先补测 GM→L1 多核曲线再动

## 诚实残余（已记录在提交信息）
- **MatMulV2 17 行**：多核 GM 聚合带宽缺失。隐含聚合 806 GB/s（[64,4096]×
  [16160,4096] 行）vs 模型每核独立 165 GB/s；csv GM→UB 曲线证明 ~2000 GB/s
  封顶。首轮 AGG_STREAM_SAT=6 修法在 zhanlu FP32 上过预测 4.6x 已回退；
  正确修法（逐核查表 + L2 命中分流）待带宽数据补齐
- **QBMV3 gap.md 29 行**：ping-pong 重叠（pertoken_basic.h:244）与结构化
  launch 均为真实 CANN 机制，但 zhanlu 校准形状与 gap.md prefill 直接重叠，
  无结构判别式，两数据集不可同时满足
- **TBM 2 行 / DynamicQuant 2 行 / ConcatD dsv3 2 行 / Cumsum 1 行**：均为
  已归因的个案（非单调实测、AiCPU 回退、同构 shape 11x 带宽差等），详见提交信息
