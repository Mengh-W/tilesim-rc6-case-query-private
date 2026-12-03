# Computer-Comm-Fuse-Model 通算融合 Case 查询使用说明

## 1. 功能目标

本功能在 TileSim 的 THEO Fusion 路径中接入冻结的 Computer-Comm-Fuse-Model 1.0.0 拟合模型。调用方只需提供一个新的 Fusion Case 描述，TileSim 即可完成：

1. 校验算子、EP、Batch、Hidden、Top-K、Experts、AIV、dtype 与拓扑合同；
2. 根据 Case 元数据生成 Computer-Comm-Fuse-Model 所需的 40 项物理特征和 8 项通信特征；
3. 调用冻结的 `ComputerCommFuseModel.predict_case()`，不重新拟合系数；
4. 返回 Stage 1 四条 Pipeline 的耗时，以及 Stage 2 的 Mean、Persistent、Critical E2E 预测。

**不需要调用方提供 `physical_feature_ledger.csv`，也不需要手工准备 48 项特征。**

## 2. 支持范围

| Fusion 算子 | EP | Node Scale | Computer-Comm-Fuse-Model Domain |
|---|---:|---|---|
| `MoeDistributeDispatchV2` | 16 | double / 2 nodes | `V2_D16_DISPATCH` |
| `MoeDistributeDispatchV2` | 32 | four / 4 nodes | `V2_D32_DISPATCH` |
| `MoeDistributeCombineV2` | 32 | four / 4 nodes | `V2_C32_COMBINE` |
| `MoeDistributeDispatchV3` | 2 | single / 1 node | `V3_SINGLE_DISPATCH_EP2` |
| `MoeDistributeDispatchV3` | 4 | single / 1 node | `V3_SINGLE_DISPATCH_EP4` |
| `MoeDistributeCombineV3` | 2 | single / 1 node | `V3_SINGLE_COMBINE_EP2` |
| `MoeDistributeCombineV3` | 4 | single / 1 node | `V3_SINGLE_COMBINE_EP4` |

当前冻结模型目标硬件为 `950DT_9582`，且要求 `AIV=48`。其他 EP、Node Scale、硬件或 AIV 设置不属于当前训练覆盖范围，输入校验会拒绝，而不是静默外推。

## 3. 最简 CLI 查询

在 TileSim 仓库根目录运行：

```bash
python scripts/query_computer_comm_fuse_model.py \
  --op MoeDistributeDispatchV3 \
  --case-json examples/computer_comm_fuse_model/new_v3_dispatch_ep2_b48.json \
  --target critical \
  --summary-only
```

`--target` 支持 `mean`、`persistent`、`critical`。默认启用 TileSim 硬件参数调整；如需与冻结参考预测对照，可增加 `--no-hardware-calibration`。自定义硬件参数 what-if 使用 `--hardware-config <yaml>`，但该 YAML 的 `spec_name` 必须仍为 `950DT_9582`。不传 `--summary-only` 时会返回完整的预测来源信息；调试特征时可额外传入 `--include-feature-ledger`。

## 4. Python API 查询

```python
from api.operator_api.op_latency_predict import op_latency_predict

request = {
    "op_name": "MoeDistributeDispatchV3",
    "backend_type": "theo",
    "target": {"type": "builtin", "arch": "950DT_9582"},
    "input_dict": {
        "computer_comm_fuse_model": {
            "case": {
                "case_id": "new-v3-dispatch-ep2-b48",
                "family": "V3",
                "P": 2,
                "B": 48,
                "H": 4096,
                "K": 4,
                "E": 14,
                "N": 48,
                "dtype": "BF16",
                "G": 96
            }
        }
    },
    "extra_param": {"computer_comm_fuse_model_latency_target": "critical"}
}

result = op_latency_predict(request)
print(result["latency"])                         # selected Stage 2 latency, us
print(result["tiling_info"]["computer_comm_fuse_model"]["stage1_us"]) # four pipelines
print(result["tiling_info"]["computer_comm_fuse_model"]["e2e_us"])    # mean/persistent/critical
```

## 5. Case 字段与校验规则

| 字段 | 含义 | 规则 |
|---|---|---|
| `case_id` | Case 标识 | 建议提供稳定且唯一的字符串 |
| `family` | 算子家族 | `V2` 或 `V3`，必须与算子名一致 |
| `P` | EP Rank 数 | 必须命中上表中的训练域 |
| `B` | 每 Rank Token 数 | 正整数；各 Rank 必须均匀 |
| `H` | Hidden Size | 正整数 |
| `K` | Top-K | 正整数且 `K <= E` |
| `E` | Experts 总数 | 用于 Case 合法性校验；必须满足训练合同 |
| `N` | AIV 数 | 必须为 48 |
| `dtype` | Activation dtype | 当前支持合同为 BF16/FP16；V2 默认自动生成路径为 BF16 |
| `G` | Global Batch | 若提供，必须等于 `sum(tokens_per_rank)`；不能独立覆盖 |
| `tokens_per_rank` | 每 Rank Token 数 | 可选；长度必须等于 P，所有元素必须相等且为正数 |
| `node_ids` | Rank 到 Node 映射 | 可选；必须符合均衡连续分块的训练拓扑假设 |

`nodes`、`node_scale` 若显式提供，必须与 EP 对应的训练域一致。`tokens_per_rank` 与 `B` 同时提供时，二者必须一致；`G` 由逐 Rank Batch 求和得到。

## 6. 必须保留的 Computer-Comm-Fuse-Model 训练语义

- **V2 的 E：** Case 必须提供 E，以便校验 `K <= E` 等输入约束；但 V2 的 100 条训练 metadata 均缺失 E，因此进入 Computer-Comm-Fuse-Model 的 metadata 仍保持 `E=None`。
- **V3 的 E：** V3 训练 metadata 有真实 E，按 Case 值传入 Computer-Comm-Fuse-Model。
- **q：** V2 训练数据全部使用 `q=1`，包括 BF16/BF16；V3 使用 `q=0`。不能把 q 直接解释成 `quantized` 布尔值。
- **AIV：** 278 条训练 metadata 全部为 `N=48`，其他值拒绝。
- **路由：** Computer-Comm-Fuse-Model 使用训练时的 expected-uniform route 语义；不是基于运行时测得的精确路由矩阵，也不支持任意倾斜路由的条件预测。
- **特征生成：** 唯一生产生成器是 `feature_generator.py`，按 `physical(c, False)` 后 `physical(c, True)` 的历史顺序合并，重复键采用 last-write-wins。

非零 `Ps`、非零 `shared_experts`、GroupSend、非均匀 Batch、不平衡/交错 Rank-to-Node、未知量化类别、训练域外 EP/硬件/拓扑会 fail closed。

## 7. 返回结果

`result["latency"]` 是选定的 Stage 2 E2E 预测值，单位微秒。`result["tiling_info"]["computer_comm_fuse_model"]` 提供：

- `stage1_us`：MTE2、MTE3、Scalar、Vector 四条 Pipeline，分别对应 Mean、Persistent、Critical；
- `e2e_us`：Mean、Persistent、Critical 三种 Stage 2 预测；
- `selected_latency_target`：当前请求选择的目标；
- `feature_generation`：特征生成器版本、特征数量、来源哈希、metadata binding 和场景假设；
- `native_dsl_feature_parity_certified`：当前固定为 `false`，表示没有宣称原生 DSL/MIR/VF 与 Computer-Comm-Fuse-Model 训练特征已完成等价认证。
- `training_support`：按当前训练域的训练集 metadata 检查数值字段 min/max 和类别取值；超出范围仍返回预测，但会标记为外推。

`training_support.status` 有两种值：

- `MARGINAL_IN_RANGE`：已检查字段均位于各自训练范围内，类别也曾在训练集中出现。
- `MARGINAL_OOD`：至少一个字段超出训练范围或类别未在训练集中出现。

该检查使用 242 条训练集 metadata，不使用验证集/测试集。它只检查单字段边界，不检查多变量联合分布；即使为 `MARGINAL_IN_RANGE`，也不代表预测精度有保证。V2 的 `E` 不进入模型 metadata，因此不会被误判为 OOD。

Computer-Comm-Fuse-Model 不生成 Compute Workload、GM Volume、Memory Volume 等其他通用指标。TileSim 响应中的默认数值零不能被解释为 Computer-Comm-Fuse-Model 已预测出零工作量；请结合 `response_metric_availability` 判断字段是否可用。

## 8. 预计算历史 Case 与在线新 Case 的区别

本接口只执行在线路径：

`新 Case → 自动生成 40+8 特征 → 冻结 Computer-Comm-Fuse-Model 推理 → TileSim API 返回`

历史 278 Case 的预计算结果属于独立产品，不混入该 API。两种结果来源不同，不应伪装成同一条 Case-to-feature 计算链路。

## 9. DSL 边界

本次完成的是 Computer-Comm-Fuse-Model Case 级在线推理接入。Computer-Comm-Fuse-Model 输入特征仍按原 `fit_rc4.py::physical()` 公式生成。当前没有完成 Ascend C Source → DSL → MIR → TileOp/VF → Computer-Comm-Fuse-Model 特征的逐项等价认证，也没有完成编译后 ELF/VF 计数验证。Native DSL/VF 工作量建模是后续独立工作，不得将其描述为本次已完成内容。

## 10. 相关文档

- [技术实现说明](computer_comm_fuse_model.md)
- [测试与验证报告](computer_comm_fuse_model_test_report_20261203.md)
- [交付说明](computer_comm_fuse_model_delivery.md)

## 11. TileSim 硬件参数调整

拟合系数文件保持冻结。默认情况下，接入层从所选 TileSim `ArcConfig`
计算四条 Stage 1 Pipeline 的有效调整因子，再使用调整后的 Stage 1
重新计算 Stage 2。内置 `950DT_9582` 是模型参考配置，因此默认配置下四个
因子均为 1，原拟合预测保持不变。可以使用 `spec_name` 仍为
`950DT_9582` 的自定义 YAML 做硬件参数 what-if；当前不支持跨 SKU 预测。

调整范围仅包括：MTE2 的本地 GM→UB 数据份额、MTE3 的本地 UB→GM 数据份额，
以及 Scalar/Vector 的标称 AIV 时钟比例。Remote Window/HCCL、AIC/Cube、缓存容量、
UB 容量阈值和 A5 指令级时序均不调整。这些因子是相对于 TileSim 配置的估计，
不是新的真机测量结果。公式、开关和限制见
[硬件参数调整说明](computer_comm_fuse_model_hardware_calibration.md)。
