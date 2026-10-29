# PyTorch 理论建模 API：与旧 DSL 服务接口的对齐草案

## 目标与边界

目标是以 PyTorch 函数或 `torch.nn.Module` 表达理论建模逻辑，并继续使用现有
TS-MIR 与理论 Roofline 后端，向调用方返回与现有 `op_latency_predict` 一致的
时延、分组件时延、搬运量和诊断信息。

本设计不把 PyTorch 前端送入工程可达（ENG）后端，也不尝试让服务端接收任意
Python 源码字符串。首期只支持 `backend_type="theo"`；模型由仓库内算子 wrapper
注册，不让服务请求传入模块路径或 callable。

这里的 sunset 对象是历史 `ops/theoretical_model/**` 中“每个算子手写 DSL +
wrapper”的建模方式，以及旧的 DSL-theo 专用兼容入口；**不是**移除当前
`core/frontend/dsl`。后者仍是现有工程模型和已迁移理论模型的内部前端。

## 现状对比

| 维度 | 旧 DSL 理论模型 | 已有 PyTorch 前端 | 对齐后的公开接口 |
| --- | --- | --- | --- |
| 用户表达 | `op_name` 对应仓库内 `TheoreticalOperator + operator_dsl` | `nn.Module` / callable | 两者均按 `op_name` 注册；wrapper 内选择 PyTorch 模型 |
| 前端产物 | DSL AST 降为 TS-MIR | `torch.export` ATen FX 图降为 TS-MIR | 统一以 TS-MIR 为后端边界 |
| 后端 | `mir_to_logical_graph -> TheoreticalRooflineEval` | 同一理论后端 | 不改 costmodel / response formatter |
| 输入 | `input_shapes`、precision、`input_dict`、`extra_param` | 当前需要真实或 meta `sample_inputs` | JSON 用 tensor spec；进程内 API 可直接传 tensor |
| 返回 | 服务层标准 dict | `OperatorResult + frontend_report` | 标准 dict + 可选 `frontend_report` |
| 自定义算子 | 新增 DSL + wrapper + registry | `custom_op_references` / decomposition | 首期暴露 reference/decomposition 配置 |

## 推荐接口

保留 `op_latency_predict(request)` 作为服务入口。注册器按
`OpType.FlashAttentionV2 + BackendType.THEO` 命中 PyTorch 理论薄封装：

```json
{
  "op_name": "FlashAttentionV2",
  "backend_type": "theo",
  "layout_format": "BNSD",
  "input_shapes": [[1, 32, 2048, 128], [1, 32, 2048, 128], [1, 32, 2048, 128]],
  "output_shapes": [[1, 32, 2048, 128]],
  "input_precision": ["BF16", "BF16", "BF16"],
  "output_precision": ["BF16"],
  "target": {"type": "builtin", "arch": "910B1", "aiv_core_num": 24},
  "extra_param": {
    "head_num": 32,
    "scale_value": 0.08838834764831843,
    "pytorch": {
      "frontend": "export",
      "decomposition": "none",
      "strict": true,
      "fallback_to_legacy_fx": false,
      "dynamic_shapes": null,
      "loop_handling": "auto"
    },
    "output": {"export_diagnostics": true}
  }
}
```

兼容规则：

1. 旧 DSL 与 PyTorch 前端都遵循 `op_name -> registry -> operator wrapper`；服务 dispatcher
   不知道也不关心前端类型。
2. FA2 复用旧的 `input_shapes/output_shapes/input_precision/output_precision`，并按 CANN
   FlashAttentionScore 的 Query、Key、Value 顺序传入三个 BNSD tensor。
3. `head_num` 与 `scale_value` 使用 CANN 属性名称，放在 `extra_param` 中；前者必须与
   Query 的 N 轴相等，后者默认 1.0。
4. `backend_type` 在 PyTorch 路径必须为 `theo`；其它值立即报清晰错误。
5. 首期禁止真实 NPU 随机输入生成；wrapper 只创建 meta sample inputs。需要数值语义验证时
   由离线 golden 工具完成。
6. 服务仅开放 `decomposition`、`loop_handling` 与白盒 artifact 开关；`export`、严格映射和
   禁用 legacy FX 回退固定为默认值。custom reference、decomposition table 等 Python 对象仅
   保留在进程内高级 API。

建议服务正常响应继续保留旧字段，并仅追加不会破坏旧消费者的字段：

```json
{
  "op_name": "FlashAttentionV2",
  "latency": 0.0,
  "component_latency": {},
  "l2_hit_rate": 0.0,
  "mem_volume": {},
  "compute_workload": {},
  "tiling_info": {},
  "optimization_hints": [],
  "kernel_body_latency": 0.0,
  "kernel_launch_overhead": 0.0,
  "frontend_report": {
    "source": "pytorch",
    "frontend": "export",
    "fallback_from": null,
    "unsupported_ops": [],
    "approximations": [],
    "mir_op_count": 0
  }
}
```

`frontend_report` 必须是诊断字段，不能混入 `tiling_info`；后者仍只表达后端调优/建模信息。

## Python API

将现有 `pt_to_roofline` 作为底层能力，并在顶层 `tilesim` 增加一个与
`simulate_operator` 平行的薄封装：

```python
result = ts.simulate_pytorch_theoretical(
    model=Model(),
    sample_inputs=[x, 32, True, w_q, w_k, w_v, w_o],
    op_name="FlashAttentionV2",
    backend_config=ts.build_backend_config(target=target),
    frontend_config=ts.PyTorchTheoFrontendConfig(
        frontend="export", strict=True, fallback_to_legacy_fx=False,
    ),
    output_options=ts.OutputOptions(export_diagnostics=True),
)
```

这里的 `PyTorchTheoFrontendConfig` 是现有 `TheoFrontendConfig` 的公开稳定名称；
应避免让服务/API 用户依赖 `core.frontend...` 私有路径。`pt_to_mir` 与
`evaluate_mir_roofline` 继续作为高级两段式 API，供重复评估同一模型时复用 MIR。

## 实现拆分

### P0：稳定化已有 PyTorch API

- 将 `TheoFrontendConfig`、`PtMirResult` 和 `pt_to_roofline` 从 `core` 以稳定名导出。
- 修正文档示例：当前 `pt_to_roofline` 接收 `theo_frontend_config`，不是直接接收
  `frontend`、`decomposition` 等关键字参数。
- 定义并测试 `OperatorResult.frontend_report` 的标准字段和 JSON 可序列化规则。
- 将 `flash_attention_v2/ref_impl.py` 补成可运行的受控 module 示例（模型入口、纯 shape
  sample-input 构造、服务请求样例）；模型本体不应依赖 `.npu()`。

### P1：注册式 PyTorch 理论封装

- 增加独立 `OpType`，避免覆盖已有同名 DSL 理论模型；在 `ops/theo/<op>/operator.py`
  注册 PyTorch wrapper。
- 新增共享 `PytorchTheoreticalOperator`，在其 `run()` 中调用 `pt_to_roofline`；
  `op_latency_predict` 无需分流修改。
- 复用 `_target_from_serialized_input` 和 `_output_format`，并以统一 formatter 追加
  `frontend_report`。
- 对 shape/dtype、算子语义参数和 `backend_type` 做请求前校验；失败仍遵循
  当前服务约定返回 `error` / `error_stack`。

### P2：可观测性与兼容验证

- `extra_param.output.export_diagnostics=true` 时导出 ATen/TS-MIR 摘要和白盒 CSV；路径回填
  到 `frontend_report.artifacts`。
- 以当前 DSL Theo 请求的 golden JSON 验证既有注册路径响应不变。
- 为 matmul、elementwise、FlashAttentionV2、unsupported custom op 各提供 service E2E 测试。
- 对同一语义的旧 DSL/新 PyTorch 模型记录对比，比较 TileOp 序列、搬运量和 latency；它是
  回归基线，不要求两个前端的图粒度完全相同。

## 已知风险与决策点

1. PyTorch export 会分解或重写图，故“与 DSL 一样”只能保证请求/响应和理论后端一致，不能
   承诺每一个 TileOp 与手写 DSL 一致。`frontend_report` 必须暴露实际 frontend、fallback、
   approximation 与 unsupported 信息。
2. 当前 PyTorch 路径具备 `legacy_fx` fallback。服务默认应关闭 fallback，以避免同一请求在
   环境变化时静默改用不同图；需要兼容时显式打开，并在响应中标记。
3. Python `for` 会在 export/FX 中展开。已有 loop compression 只适合结构可证明稳定的 range
   loop；FlashAttention 的 block loop 必须先以小、中、大 shape 验证压缩/展开后的模型规模与
   时延语义。
4. 外部 custom op 需要 reference 或 decomposition，不能把未知 op 当零成本跳过。服务默认
   `strict=true`。
5. 一个 `OpType × BackendType` 只能注册一个 handler；PyTorch 模型不能复用已经被 DSL
   模型占用的键，必须新增独立算子名或显式制定切换策略。

## 需要对齐的产品决策

1. FlashAttentionV2 的理论对象是“Python 参考实现按导出图建模”，还是“语义识别后替换为一个
   fused attention TileOp/专用 expansion”？前者通用且透明，后者更接近 fused kernel，但需要
   单独校准与维护。
