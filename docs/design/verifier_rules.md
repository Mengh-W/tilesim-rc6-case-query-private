# TS-MIR Verifier 规则文档

本文档**完整**记录 `core/frontend/ir/mir/verifier.py` 中 TS-MIR 静态校验器的全部规则：每条规则的触发条件、严重级别、示例报错消息，以及本轮（Task 5）新增和后续待补项。

校验器目标：在 lowering 之后、调度执行之前，尽早发现 DSL/MIR 层的结构与数据流错误，并附带 `func / task / op / channel / source line` 上下文，方便定位。

---

## 1. 概述

- **实现**：`core/frontend/ir/mir/verifier.py`
- **错误类型**：所有校验失败抛 `VerificationError(ValueError)`，不返回错误码。
- **错误消息格式**：`<上下文前缀>: <消息>`，前缀按出现的字段拼接，例如：
  ```
  func 'kernel' task 'qk' channel 'qk_pipe' line 12:3: pop token(s) [5] have no matching producer
  ```
  上下文字段（按存在性拼接）：`func` → `task` → `op` → `channel` → `line L:C`。
- **严重级别**：当前所有规则均为 **error**（失败即终止），不存在 warn 级别。

### 当前执行位置

| 入口 | 说明 |
|------|------|
| `verify_module(module, *, options)` | 顶层入口，遍历每个 `FuncOp`。 |
| `verify_func(func, *, options)` | 单函数校验：符号、channel 定义、channel flow、函数体。 |
| `mir_module_to_eng_sim(module, backend_config, ...)` | `core/pipeline/mir_to_eng.py`，工程可达主链路调用，进入 EventEval 前先 verify。 |
| `tilesim.simulate_operator(...)` | public DSL 端到端入口，DSL lowering 后、eval 前先 verify。 |

> 当前工程可达主链路和 public DSL 入口已接入 verify。TTIR/HIVM 等 adaptor 最终也会经过 `mir_module_to_eng_sim`，因此会共享同一套 TS-MIR 结构校验。

### 配置：`VerifyOptions`

```python
@dataclass(frozen=True)
class VerifyOptions:
    aiv_lanes_per_group: int = 2   # 来自 arch/mapping 配置；本轮已可由调用方注入
```

- `aiv_lanes_per_group` 控制 AIV lane 范围检查（R-LANE-02）。
- 真实 lane 数应来自 `MappingContext.aiv_lanes_per_group` / 微架构配置；默认值 `2` 仅为占位。
- 工程可达主链路和 public API 均应在 EventEval 前传入 `VerifyOptions`。

---

## 2. 规则总表

| ID | 校验项 | 位置 | 触发条件（摘要） |
|----|--------|------|------------------|
| R-MOD-01 | 函数名重复 | `verify_module` | module 内出现重名 `FuncOp` |
| R-FUNC-01 | 符号名重复 | `verify_func` | 同一 func 内重名 symbol |
| R-CHAN-01 | channel 对象类型非法 | `_verify_channels` | 非 `ChannelDef` 实例 |
| R-CHAN-02 | channel 名重复 | `_verify_channels` | 同名 channel 定义 |
| R-CHAN-03 | capacity 非正 | `_verify_channels` | `capacity <= 0` |
| R-CHAN-04 | fanout 非正 | `_verify_channels` | `fanout <= 0` |
| R-CHAN-05 | producers 非正 | `_verify_channels` | `producers <= 0` |
| R-CHAN-06 | FIFO fanout 必须 1 | `_verify_channels` | FIFO 且 `fanout != 1` |
| R-CHAN-07 | Broadcast fanout ≥ 2 | `_verify_channels` | BROADCAST 且 `fanout < 2` |
| R-CHAN-08 | bind 取值非法 | `_verify_channels` | `bind` 不在 `{same_cv_group, global}` |
| R-FLOW-01 | pop 无 producer | `_verify_channel_flow` | 有 pop 无 push 且 channel 非 external |
| R-FLOW-02 | broadcast fanout ≠ consumer 数 | `_verify_channel_flow` | 静态可解析的 consumer 数与 fanout 不等 |
| R-FLOW-03 | **【新增】** token 无匹配 producer | `_verify_token_coverage` | 静态可解析的 pop token 不在 push token 集合内 |
| R-TASK-01 | task indices/ranges 数量不匹配 | `verify_task` | `len(indices) != len(ranges)` |
| R-TASK-02 | task core_type 非法 | `verify_task` | `core_type` 不在 `{AIC, AIV, MIX}` |
| R-BODY-01 | 不支持的 MIR 节点 | `_verify_body` | 节点类型未知 |
| R-OP-01 | op schema 校验失败 | `verify_op` | `OpDef.normalize_attrs` 抛错（未知 attr / 类型不符） |
| R-OP-02 | 操作数数量不符 | `_verify_operand_count` | input/output 数量与 schema 不符 |
| R-ALLOC-01 | alloc mem_loc 非法 | `_verify_alloc` | `mem_loc` 无法解析 |
| R-ALLOC-02 | alloc shape 非法 | `_verify_alloc` | shape 非非空 list |
| R-CHANOP-01 | 引用未知 channel | `_verify_channel_op` | push/pop 的 `channel` 未定义 |
| R-MMAD-01 | mmad 操作数 mem_loc 非法 | `_verify_mmad` | acc 不在 L0C / a 不在 L0A / b 不在 L0B |
| R-LANE-01 | aiv_lane 为负 | `_verify_aiv_lane` | `aiv_lane < 0` |
| R-LANE-02 | aiv_lane 超出 group lane 数 | `_verify_aiv_lane` | `aiv_lane >= aiv_lanes_per_group` |
| R-GEMM-01 | gemm 输入 mem_loc 不支持 | `_verify_mem_loc_policy` | gemm 读 region 不在 `{GM,L2,L1,L0A,L0B,UB}` |
| R-VEC-01 | vec op region 不在 UB/GM | `_verify_mem_loc_policy` | vec 类算子 region 不在 `{GM,UB}` |
| R-REGION-01 | tensor region offsets/sizes rank 不一致 | `_verify_effect` | `len(offsets) != len(sizes)` |
| R-REGION-02 | raw_shape rank 与 region rank 不符 | `_verify_effect` | `len(raw_shape) != region.rank` |
| R-REGION-03 | region 存在非正 size | `_verify_effect` | 任一 size 静态可解析且 `<= 0` |

---

## 3. 规则详解

### 3.1 Module / Func 级

**R-MOD-01 函数名重复**
- 触发：module 内出现同名 `FuncOp`。
- 消息：`func 'kernel': duplicate function name: kernel`

**R-FUNC-01 符号名重复**
- 触发：同一 `FuncOp.symbols` 内出现重名 symbol。
- 消息：`func 'kernel': duplicate symbol name: tiles`

### 3.2 Channel 定义（`_verify_channels`）

对 `FuncOp.channels` 中每个 `ChannelDef` 依次校验（部分约束同时在 `ChannelDef.__post_init__` 里强校验）：

- **R-CHAN-01** 非 `ChannelDef`：`channel 'x': invalid channel object: dict`
- **R-CHAN-02** 重名：`channel 'x': duplicate channel name`
- **R-CHAN-03** `capacity <= 0`：`channel 'x': capacity must be positive`
- **R-CHAN-04** `fanout <= 0`：`channel 'x': fanout must be positive`
- **R-CHAN-05** `producers <= 0`：`channel 'x': producers must be positive`
- **R-CHAN-06** FIFO 且 `fanout != 1`：`channel 'x': FIFO fanout must be 1`
- **R-CHAN-07** BROADCAST 且 `fanout < 2`：`channel 'x': Broadcast fanout must be at least 2`
- **R-CHAN-08** `bind` 非法：`channel 'x': invalid bind: cross_core`（合法值 `same_cv_group`、`global`）

### 3.3 Channel Flow（`_verify_channel_flow`）

遍历函数体（递归进入 task/for/if），收集所有 `ts.channel_push` / `ts.channel_pop` 访问，按 channel 分组校验。同一 Task 不允许对同一 channel 同时执行 push 和 pop；具体 token 覆盖关系由 channel verifier 统一校验。

**R-FLOW-01 pop 无 producer**
- 触发：某 channel 有 pop、无 push，且 `channel.attrs.external` 不为真。
- 消息：`channel 'qk': pop has no producer; mark channel attrs external=True to allow external input`
- 例外：`external=True` 的 channel 允许只有 pop（外部输入）。

**R-FLOW-02 broadcast fanout 与 consumer 数不符**
- 触发：BROADCAST channel，且能**静态**解析出所有 pop 的 consumer 集合时，consumer 数量 ≠ `fanout`。
- 消息：`channel 'qk': broadcast fanout 2 does not match consumers [0]`
- 解析方式：`_static_consumers` + `_expand_static_consumer`，对每个 pop 的 `consumer` 表达式在 task index 网格上枚举求值；任一不可静态解析则整体跳过（不报错）。

**R-FLOW-03 【本轮新增】 token 无匹配 producer**
- 触发：非 external channel，push 与 pop 的 token 集合**都能静态解析**时，存在 pop token 不在 push token 集合内。
- 消息：`channel 'qk': pop token(s) [5] have no matching producer`
- 实现要点（`_verify_token_coverage` + `_static_token_set`）：
  - token 复用 `_expand_static_consumer` 的 task-index 枚举求值，符号 token（如 `"i"`）在静态 range 下展开。
  - **保守策略**：push 或 pop 任一侧存在不可静态解析的 token → 整体跳过，交给运行时。**不会对合法程序产生误报**。
  - 忽略 `cv_group` 维度：只会漏报（不同 cv_group 同 token 值被视为同一），不会误报。
  - 该检查把运行时 `RuntimeError: Pop without live token`（`event_evaluator.py`）这类错误前移到 verify 阶段并附带 source line。

### 3.4 Task（`verify_task`）

**R-TASK-01** `len(indices) != len(ranges)`：`task 'qk': indices/ranges mismatch: 2 != 1`
**R-TASK-02** `core_type` 非法（默认 AIV；合法集合 `{AIC, AIV, MIX}`）：`task 'bad': invalid core_type: GPU`

### 3.5 函数体遍历（`_verify_body`）

**R-BODY-01** 未知节点类型：`<ctx>: unsupported MIR node: SomethingElse`

### 3.6 Op 通用（`verify_op` / `_verify_operand_count`）

**R-OP-01 op schema 校验**
- 触发：`get_op_def(op.op).normalize_attrs(op.attrs)` 抛 `KeyError/TypeError/ValueError`（如未知 attr、attr 类型不符）。
- 消息：`op 'ts.exp': <底层异常消息>`（例如 `Unknown attrs: ...`）

**R-OP-02 操作数数量**
- 触发：input/output 数量与 op schema 不符。
  - `ts.channel_push` 特例：只校验 input 数量**超过** schema（允许少于，因为 push 的输入可选）。
- 消息：`op 'ts.copy': input count mismatch: 2 != 1` / `output count mismatch: ...`

### 3.7 特殊算子（`_verify_special_op`）

**R-ALLOC-01** alloc `mem_loc` 无法解析：`op 'ts.alloc': invalid mem_loc: BAD`
**R-ALLOC-02** alloc `shape` 非非空 list：`op 'ts.alloc': requires non-empty shape list`
**R-CHANOP-01** push/pop 引用未定义 channel：`channel 'missing': unknown channel`
**R-MMAD-01 mmad mem_loc**
- 触发：`ts.mmad` 的累加器不在 `L0C`、A 不在 `L0A`、B 不在 `L0B`。
- 消息：`op 'ts.mmad': expects acc in L0C, got UB`
- 区域来源：按 `inputs[1]=A, inputs[2]=B, outputs[0] 或 inputs[0]=acc` 的 `origin_name/name` 匹配 effect region。

**R-LANE-01 / R-LANE-02 AIV lane**
- 校验 op 的 `aiv_lane` attr（仅当存在且可静态解析为 int 时）。
- **R-LANE-01** 负值：`aiv_lane must be non-negative, got -1`
- **R-LANE-02** 超出 group lane 数：`aiv_lane 3 exceeds lanes per group 2`
- 阈值由 `VerifyOptions.aiv_lanes_per_group` 决定（本轮已可注入，见 §1）。

### 3.8 mem_loc 策略（`_verify_mem_loc_policy`）

**R-GEMM-01** `ts.gemm` 读 region 必须在 `{GM, L2, L1, L0A, L0B, UB}`：`op 'ts.gemm': unsupported gemm input mem_loc: L0C`
**R-VEC-01** vec 类算子（`CoreUnit.VEC` 在 `core_units` 中）region 必须在 `{GM, UB}`：`op 'ts.exp': vec op expects UB/GM fallback region, got L1`

### 3.9 Effect / TensorRegion（`_verify_effect`）

对每个 op 的 effect 中的 `TensorRegion` 校验：

- **R-REGION-01** `len(offsets) != len(sizes)`：`malformed tensor region for 'x': offsets/sizes rank mismatch`
- **R-REGION-02** `raw_shape` rank 与 `region.rank` 不符：`tensor region 'x' rank 1 does not match raw_shape rank 2`
- **R-REGION-03** 任一 size 静态可解析且 `<= 0`：`tensor region 'x' has non-positive size: 0`

---

## 4. 静态求值约定

多条规则依赖 `_static_int` / `_eval_static_expr` / `_expand_static_consumer`：

- 表达式在受限 namespace（`__builtins__` 禁用，提供 `T.ceildiv`、`ceildiv`、`min`、`max`）下 `eval`。
- task index 表达式在其 task 的 `indices/ranges` 网格上用 `itertools.product` 枚举求值。
- **任何不可静态解析（抛异常 / 依赖未知符号 / range 不可解析）一律返回 `None`，对应规则跳过**——这是 verifier 不产生误报的根本保证。

---

## 5. 本轮（Task 5）变更

| 项 | 状态 | 说明 |
|----|------|------|
| (a) channel token / workspace_slot producer-consumer 一致性 | **部分实现** | token 维度的 producer/consumer 覆盖已实现（R-FLOW-03，保守策略）。`workspace_slot` 写写别名检测未实现（见 §6）。 |
| (b) if/for 静态展开的精确 channel flow | **已融合** | token/consumer 求值本身已按 task index 网格展开；func-body 级 for/if 的展开见 §6。 |
| (c) symbolic task range 诊断增强 | **未单独实现** | 现有策略是"不可解析即跳过"；更细的 symbolic 诊断见 §6。 |
| (d) `aiv_lanes_per_group` 从配置注入 | **已实现** | `VerifyOptions` 可由调用方注入；artifacts 入口已透传 `verify_options`。工程可达主链路当前按既有 planner 约定使用 2 lanes/group。 |
| (e) verify 接入主评估链路 | **已实现** | `mir_module_to_eng_sim` 与 `tilesim.simulate_operator` 已在 eval 前调用 `verify_module`，无效 channel flow 会在 EventEval 前失败。 |

新增测试：`tests/ut/core/frontend/ir/mir/test_verifier.py`（6 例，覆盖 token 覆盖的 accept/reject/skip-symbolic/external，以及 lane 注入）。

---

## 6. 后续待补（不在本轮）

- **workspace_slot 写写别名检测**：显式 `T.copy` 写入 pipe workspace 后，尚未静态检测两个 copy 写同一 `(workspace, slot)` 的冲突。需要结合并发性/依赖分析，风险较高，暂缓。
- **func-body 级 for/if 展开**：`_iter_channel_accesses` 当前对函数体里的 for/if 是"平铺"递归，不展开循环、不求值 if 条件。token/consumer 检查的枚举是针对 **task 内** index 网格的；函数体级别的精确展开留待后续。
- **symbolic task range 诊断**：目前 range 不可静态解析时静默跳过；可增强为在"producer/consumer 网格维度疑似不对齐"时给出提示性诊断（非 error）。
- **更完整的 lane 数来源**：工程可达主链路当前沿用 planner 的 2 lanes/group 约定；后续如支持非 1AIC+2AIV 的架构，应从 arch/mapping profile 注入真实 lane 数。
- **producer 数量一致性**：`channel.producers > 1` 时，同一 token 的多个 producer 是否来自预期源，尚未静态校验。

---

## 7. 相关文件

- 实现：`core/frontend/ir/mir/verifier.py`
- 调用：`core/frontend/ir/mir/pipeline.py`（artifacts 路径）
- 测试：`tests/ut/core/frontend/ir/mir/test_verifier.py`、`tests/ut/core/frontend/ir/mir/test_mir_core_and_event.py`
- channel 模型：`core/frontend/ir/mir/channel.py`（`ChannelDef`）
- 运行时 token 语义参考：`core/backend/evaluation/evaluator.py`（`_ChannelRuntime`）
